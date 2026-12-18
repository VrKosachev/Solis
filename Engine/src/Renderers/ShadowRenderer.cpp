#include "pch.h"
#include "ShadowRenderer.h"
#include "Rendering/Renderer.h"
#include "Scene/Scene.h"
#include "Scene/Entity.h"
#include "Scene/Components.h"
#include "Rendering/SceneRenderer.h"
#include "FrameGraph/FrameGraph.h"
#include "FrameGraph/FrameGraphData.h"
#include "FrameGraph/FrameGraphUtils.h"
#include "glm/glm.hpp"
#include "Editor/EditorContext.h"
#include "Utils/Camera.h"
#include "Core/Variables.h"
#include "Rendering/GlobalBufferCache.h"

void ShadowRenderer::addCullViews(GpuTable<CullViewGPU> &cull_views, Camera *camera)
{
	shadow_views.clear();

	auto components = Scene::getCurrentScene()->getEntitiesWith<TransformComponent, LightComponent>();

	for (auto &&[entity, transform, light] : components.each())
	{
		if (!transform.isEnabled())
			continue;

		glm::vec3 position = glm::vec3(transform.getWorldTransform()[3]);

		ShadowViews shadow{};
		shadow.light_entity = entity;
		shadow.shadow_map = light.getShadowMap();
		shadow.type = light.getType();

		if (light.getType() == LIGHT_TYPE_DIRECTIONAL)
		{
			glm::vec3 light_dir = transform.getLocalDirection(glm::vec3(0, 0, 1));
			update_cascades(light, light_dir, camera);

			if (Renderer::isRayTracedShadowsEnabled())
				continue;

			int cascades_count = GFXOPTIONS(shadows).cascades_count;
			CullViewGPU cascade_views[SHADOW_MAP_MAX_CASCADE_COUNT]{};
			for (int cascade = 0; cascade < cascades_count; cascade++)
			{
				cascade_views[cascade].view_projection = light.getCascadeViewProj(cascade);
				cascade_views[cascade].lod_scale = Renderer::calcMeshletLodScale(light.cascades[cascade].proj, light.shadow_map_size) / GFXOPTIONS(shadows).lod_error_scale;
				cascade_views[cascade].pass_mask = PASS_MASK_DIRECTIONAL_SHADOW;
				cascade_views[cascade].is_ortho = true;
				cascade_views[cascade].near_clip = false;
			}
			shadow.first_view_id = cull_views.addArray({cascade_views, (size_t)cascades_count});
		} else
		{
			//debug_renderer->addSphere(position, POINT_SHADOW_Z_NEAR, 16, glm::vec3(1, 0.4, 0));
			//debug_renderer->addSphere(position, light.attenuation_radius, 32, glm::vec3(1, 1, 0));

			glm::mat4 faces_transforms[6] = {
				glm::lookAtLH(position, position + glm::vec3(1, 0, 0), glm::vec3(0, 1, 0)),
				glm::lookAtLH(position, position + glm::vec3(-1, 0, 0), glm::vec3(0, 1, 0)),
				glm::lookAtLH(position, position + glm::vec3(0, 1, 0), glm::vec3(0, 0, -1)),
				glm::lookAtLH(position, position + glm::vec3(0, -1, 0), glm::vec3(0, 0, 1)),
				glm::lookAtLH(position, position + glm::vec3(0, 0, 1), glm::vec3(0, 1, 0)),
				glm::lookAtLH(position, position + glm::vec3(0, 0, -1), glm::vec3(0, 1, 0)),
			};
			glm::mat4 light_projection = glm::perspectiveLH(glm::radians(90.0f), 1.0f, light.attenuation_radius, POINT_SHADOW_Z_NEAR); // Swapped intentionally, Inverse-Z

			CullViewGPU face_views[6]{};
			for (int face = 0; face < 6; face++)
			{
				face_views[face].view_projection = light_projection * faces_transforms[face];
				face_views[face].origin = position;
				face_views[face].lod_scale = Renderer::calcMeshletLodScale(light_projection, light.shadow_map_size) / GFXOPTIONS(shadows).lod_error_scale;
				face_views[face].pass_mask = PASS_MASK_POINT_SHADOW;
			}
			shadow.first_view_id = cull_views.addArray({face_views, 6});
		}

		shadow_views.push_back(shadow);
	}
}

void ShadowRenderer::addShadowMapPasses(FrameGraph &fg, uint32_t max_draw_calls_count)
{
	OpaqueGeometryPass opaque;
	OpaqueGeometryPass::ShaderSet shaders = OpaqueGeometryPass::ShaderSet::fromFile(L"shaders/lighting/shadows.hlsl");

	ShadowPasses &shadow_passes = fg.getBlackboard().add<ShadowPasses>();

	for (const ShadowViews &shadow : shadow_views)
	{
		GraphicsResourceName shadow_map_resource = GFXRID_ID(ShadowMap, (uint32_t)shadow.light_entity);
		fg.importTexture(shadow_map_resource, shadow.shadow_map);
		shadow_passes.shadow_maps.push_back(shadow_map_resource);

		uint32_t shadow_size = shadow.shadow_map->getWidth();

		OpaqueGeometryPass::DepthOutput output;
		output.depth = shadow_map_resource;

		if (shadow.type == LIGHT_TYPE_POINT)
		{
			for (int face = 0; face < 6; face++)
			{
				OpaqueGeometryPass::RenderView view;
				view.view_id = shadow.first_view_id + face;
				view.pass_mask = PASS_MASK_POINT_SHADOW;
				view.instance_count = max_draw_calls_count;
				view.render_size = glm::ivec2(shadow_size);
				view.layer = face;
				view.use_two_pass_occlusion = false;
				view.cull_mode = CullMode::NONE;
				view.shaders = shaders;

				opaque.renderDepth(fg, view, output);
			}
		} else
		{
			TextureDescription hiz_description = HiZ::createDescription(glm::ivec2(shadow_size / 4), SHADOW_MAP_MAX_CASCADE_COUNT);

			for (int cascade = 0; cascade < GFXOPTIONS(shadows).cascades_count; cascade++)
			{
				OpaqueGeometryPass::RenderView view;
				view.view_id = shadow.first_view_id + cascade;
				view.pass_mask = PASS_MASK_DIRECTIONAL_SHADOW;
				view.instance_count = max_draw_calls_count;
				view.render_size = glm::ivec2(shadow_size);
				view.hiz = GFXRID_ID(CascadeHiZ, (uint32_t)shadow.light_entity);
				view.hiz_description = hiz_description;
				view.layer = cascade;
				view.use_two_pass_occlusion = true;
				view.depth_func = CompareFunc::LESS_EQUAL;
				view.depth_clip = false;
				view.cull_mode = CullMode::NONE;
				view.shaders = shaders;

				opaque.renderDepth(fg, view, output);
			}
		}
	}
}

void ShadowRenderer::addRayTracedShadowPasses(FrameGraph & fg, Ref<RayTracingScene> rt_scene, uint32_t sun_light_index)
{
	if (!rt_scene || !rt_scene->getTopLevelAS() || sun_light_index == INVALID_LIGHT_INDEX)
		return;

	fg.addCallbackPass("Ray Traced Shadows Pass",
	[&](RenderPassBuilder &builder)
	{
		builder.createTexture(GFXRID(RayTracedVisibility), Renderer::getRenderWidth(), Renderer::getRenderHeight(), gDynamicRHI->getSwapchainTexture(0)->getDescription().format);
		builder.writeUAVTexture(GFXRID(RayTracedVisibility)); // was transfer

		builder.readTexture(GFXRID(GBufferDepth));
	},
	[=](const RenderPassResources &resources, RHICommandList *cmd_list)
	{
		auto visiblity = resources.getTexture(GFXRID(RayTracedVisibility));

		gGlobalPipeline->setupComputePipeline(gDynamicRHI->createShader(L"shaders/rt/rt_shader.hlsl", ShaderType::COMPUTE, "CSMain"));
		gGlobalPipeline->flushAndBind(cmd_list);

		struct Constants
		{
			uint32_t light_index;
			uint32_t depth_texture_id;
			uint32_t output_texture_id;
		} constants;
		constants.light_index = sun_light_index;
		constants.depth_texture_id = resources.getReadTexture(GFXRID(GBufferDepth));
		constants.output_texture_id = visiblity->getUnorderedAccessView()->getBindlessIndex();
		gDynamicRHI->setConstantBufferData(1, &constants, sizeof(constants));

		cmd_list->dispatch(Math::divideRoundUp(Renderer::getRenderResolution(), 8));

	});
}

void ShadowRenderer::update_cascades(LightComponent &light, glm::vec3 light_dir, Camera *camera)
{
	int cascades_count = GFXOPTIONS(shadows).cascades_count;
	float cascade_splits[SHADOW_MAP_MAX_CASCADE_COUNT];

	float near_clip = std::min(camera->getNear(), camera->getFar());
	float far_clip = std::max(camera->getFar(), camera->getNear());
	far_clip = std::min(far_clip, GFXOPTIONS(shadows).cascades_distance);


	glm::mat4 camera_projections[SHADOW_MAP_MAX_CASCADE_COUNT];


	float clip_range = far_clip - near_clip;

	float minZ = near_clip;
	float maxZ = near_clip + clip_range;

	float range = maxZ - minZ;
	float ratio = maxZ / minZ;

	// Calculate split depths based on view camera frustum
	// Based on method presented in https://developer.nvidia.com/gpugems/GPUGems3/gpugems3_ch10.html
	for (int i = 0; i < cascades_count; i++)
	{
		float fi = (i + 1) / static_cast<float>(cascades_count);
		float l = near_clip * pow(far_clip / near_clip, fi);
		float u = near_clip + (far_clip - near_clip) * fi;
		cascade_splits[i] = glm::mix(u, l, GFXOPTIONS(shadows).cascades_logarithmic_weight);
	}

	camera_projections[0] = glm::perspective(glm::radians(camera->getFov()), camera->getAspect(), near_clip, cascade_splits[0]); // Not Swapped intentionally, reconstruct non-reverse-z projection
	for (int i = 1; i < cascades_count; i++)
	{
		float blend_start = glm::mix(cascade_splits[i - 1], i > 1 ? cascade_splits[i - 2] : 0.0f, GFXOPTIONS(shadows).cascades_blend);
		camera_projections[i] = glm::perspective(glm::radians(camera->getFov()), camera->getAspect(), blend_start, cascade_splits[i]);
	}
	
	// Calculate orthographic projection matrix for each cascade
	float last_split_dist = 0.0;
	for (int i = 0; i < cascades_count; i++)
	{
		float split_dist = cascade_splits[i];

		glm::vec3 frustum_corners[8] = {
			glm::vec3(-1.0f, 1.0f, 1.0f),
			glm::vec3(1.0f, 1.0f, 1.0f),
			glm::vec3(1.0f, -1.0f, 1.0f),
			glm::vec3(-1.0f, -1.0f, 1.0f),

			glm::vec3(-1.0f, 1.0f,  0.0f),
			glm::vec3(1.0f, 1.0f,  0.0f),
			glm::vec3(1.0f, -1.0f,  0.0f),
			glm::vec3(-1.0f, -1.0f,  0.0f),
		};

		// Project frustum corners into world space
		glm::mat4 inv_cam = glm::inverse(camera_projections[i] * camera->getView());
		for (uint32_t j = 0; j < 8; j++)
		{
			glm::vec4 inv_corner = inv_cam * glm::vec4(frustum_corners[j], 1.0f);
			frustum_corners[j] = inv_corner / inv_corner.w;
		}

		// Get frustum center
		glm::vec3 frustum_center = glm::vec3(0.0f);
		for (uint32_t j = 0; j < 8; j++)
		{
			frustum_center += frustum_corners[j];
		}
		frustum_center /= 8.0f;

		float radius = 0.0f;
		for (uint32_t j = 0; j < 8; j++)
		{
			float distance = glm::length(frustum_corners[j] - frustum_center);
			radius = glm::max(radius, distance);
		}
		radius = std::ceil(radius * 8.0f) / 8.0f;

		glm::vec3 max_extents = glm::vec3(radius);
		glm::vec3 min_extents = -max_extents;

		glm::mat4 light_view_matrix = glm::lookAtRH(frustum_center, frustum_center + light_dir * radius, glm::vec3(0.0f, 1.0f, 0.0f));
		glm::mat4 light_ortho_matrix = glm::orthoRH(min_extents.x, max_extents.x, min_extents.y, max_extents.y, min_extents.z - 1.2f * radius, max_extents.z * 1.2f);


		/*
		glm::vec3 color;
		if (i == 0)
			color = glm::vec3(1, 0, 0);
		else if (i == 1)
			color = glm::vec3(0, 1, 0);
		else if (i == 2)
			color = glm::vec3(1, 1, 0);
		else if (i == 3)
			color = glm::vec3(1, 1, 1);
		debug_renderer->addFrustum(glm::inverse(camera_projections[i]), color);
		*/


		// Fix shimmering
		glm::vec2 shadow_origin = (light_ortho_matrix * light_view_matrix * glm::vec4(0, 0, 0, 1)) * (float)light.shadow_map_size / 2.0f;
		glm::vec2 round_offset = glm::round(shadow_origin) - shadow_origin;
		round_offset = round_offset * 2.0f / (float)light.shadow_map_size;
		light_ortho_matrix[3] += glm::vec4(round_offset, 0, 0);

		// Store split distance and matrix in cascade
		light.cascades[i].split_depth = split_dist;
		light.cascades[i].view_proj = light_ortho_matrix * light_view_matrix;
		light.cascades[i].proj = light_ortho_matrix;

		last_split_dist = cascade_splits[i];
	}
}
