#include "pch.h"
#include "VolumetricRenderer.h"
#include "DDGIRenderer.h"
#include "Core/Variables.h"
#include "Rendering/Renderer.h"
#include "Rendering/GlobalPipeline.h"
#include "FrameGraph/FrameGraphData.h"
#include "Assets/AssetManager.h"
#include "Scene/Scene.h"
#include "Scene/Entity.h"
#include "Scene/Components.h"

struct VolumetricConstants
{
	uint32_t depth_tex_id;
	uint32_t ray_length_tex_id;
	uint32_t ray_coords_tex_id;
	uint32_t ray_scattering_tex_id;
	uint32_t ray_transmittance_tex_id;
	uint32_t scattering_tex_id;
	uint32_t transmittance_tex_id;
	uint32_t history_scattering_tex_id;
	uint32_t history_transmittance_tex_id;
	uint32_t sampling_noise_tex_id;
	uint32_t noise_tex_id;
	uint32_t sky_irradiance_tex_id;
	uint32_t sun_light_index;
	uint32_t local_volumetrics_buffer_id;
	uint32_t local_volumetric_count;
	glm::uvec2 reconstruct_resolution;
	float height_fog_density;
	float height_fog_anisotropy;
	float height_fog_base_height;
	float height_fog_falloff;
	float ambient_intensity;
	float max_distance;
	float noise_size;
	float noise_min;
	float noise_max;
	glm::vec3 height_fog_albedo;
	glm::vec3 noise_speed;
};

VolumetricRenderer::VolumetricRenderer()
{
	sampling_noise = AssetManager::getTextureAsset("assets/textures/noise/real_uniform_box5x5.png");
	local_volumetrics_table.init(GFXRID(LocalVolumetricsBuffer), 64, ReplicationPolicy::Copy);
}

void VolumetricRenderer::addPasses(FrameGraph &fg, uint32_t sun_light_index)
{
	glm::ivec2 resolution = Renderer::getRenderResolution();
	bool is_full_resolution = GFXOPTIONS(volumetric).full_resolution;
	
	// Half resolution fog (1/4 of output resolution) and rays marched at (1/4 of fog resolution). Total is 1/16 of rays marched

	// Aka output resolution. Half is enough for good quality
	glm::ivec2 reconstruct_resolution = is_full_resolution ? resolution : Math::divideRoundUp(resolution, 2);
	// Only one ray per 2x2 block of reconstruct pixels ray marched per frame (so after 4 frames it would be full block). Aka interleaved
	glm::ivec2 gather_resolution = is_full_resolution ? resolution : Math::divideRoundUp(reconstruct_resolution, 2);

	VolumetricSettings &settings = GFXOPTIONS(volumetric);
	auto get_noise_tex_id = [](VolumetricNoiseSettings &noise)
	{
		RHITexture *texture = noise.texture.load<RHITexture>();
		if (!texture || texture->getDescription().dimension != TextureDimension::TEXTURE_3D)
			return 0u;
		return texture->getShaderResourceView()->getBindlessIndex();
	};
	uint32_t noise_tex_id = settings.noise_enabled ? get_noise_tex_id(settings.noise) : 0;

	// Local volumetrics
	eastl::vector<LocalVolumetricGPU> local_volumetrics;
	for (entt::entity entity_id : Scene::getCurrentScene()->getEntitiesWith<LocalVolumetricComponent>())
	{
		Entity entity(entity_id);
		if (!entity.getTransform().isEnabled())
			continue;

		auto &volume = entity.getComponent<LocalVolumetricComponent>();
		LocalVolumetricGPU volume_gpu{};
		volume_gpu.iworld_transform = entity.getWorldInverseTransformMatrix();
		volume_gpu.albedo = glm::vec4(volume.albedo, 1.0f);
		volume_gpu.emission = glm::vec4(volume.emission, 0.0f);
		volume_gpu.density = volume.density;
		volume_gpu.anisotropy = volume.anisotropy;
		volume_gpu.falloff = volume.falloff;

		const VolumetricNoiseSettings &noise = volume.noise_mode == LocalVolumetricNoise::CUSTOM ? volume.noise : settings.noise;
		if (volume.noise_mode == LocalVolumetricNoise::CUSTOM)
			volume_gpu.noise_tex_id = get_noise_tex_id(volume.noise);
		else if (volume.noise_mode == LocalVolumetricNoise::GLOBAL)
			volume_gpu.noise_tex_id = noise_tex_id;
		volume_gpu.noise_size = noise.size;
		volume_gpu.noise_min = noise.min;
		volume_gpu.noise_max = noise.max;
		volume_gpu.noise_speed = glm::vec4(noise.speed, 0.0f);
		local_volumetrics.push_back(volume_gpu);
	}
	uint32_t local_volumetric_count = local_volumetrics.size();
	if (local_volumetric_count > 0)
	{
		local_volumetrics_table.setArray(0, eastl::span<const LocalVolumetricGPU>(local_volumetrics.data(), local_volumetrics.size()));
		local_volumetrics_table.upload(fg);
	}
	uint32_t local_volumetrics_buffer_id = local_volumetrics_table.getBindlessIndex();

	if (!is_full_resolution)
	{
		// Ray lengths in checkerboard of closest/farthest of 4taps of original render resolution (screen resolution, not fog)
		// Result using it would be upsampled into screen resolution (4x save in rays)
		fg.addCallbackPass("Volumetric Ray Length",
		[=](RenderPassBuilder &builder)
		{
			builder.createTexture(GFXRID(VolumetricRayLength), reconstruct_resolution.x, reconstruct_resolution.y, Format::R16_SFLOAT);
			builder.writeUAVTexture(GFXRID(VolumetricRayLength));
			builder.readTexture(GFXRID(GBufferDepth));
		},
		[=](const RenderPassResources &resources, RHICommandList *cmd_list)
		{
			gGlobalPipeline->setupComputePipeline(gDynamicRHI->createShader(L"shaders/volumetric/ray_coords.hlsl", ShaderType::COMPUTE, "CSRayLength"));
			gGlobalPipeline->flushAndBind(cmd_list);

			VolumetricConstants constants{};
			constants.depth_tex_id = resources.getReadTexture(GFXRID(GBufferDepth));
			constants.ray_length_tex_id = resources.getReadWriteTexture(GFXRID(VolumetricRayLength));
			constants.reconstruct_resolution = reconstruct_resolution;
			constants.max_distance = GFXOPTIONS(volumetric).max_distance;
			gDynamicRHI->setConstantBufferData(0, &constants, sizeof(constants));

			cmd_list->dispatch(Math::divideRoundUp(reconstruct_resolution, 8));
		});

		// Interleaved inside ray lengths texture. For every 2x2 says which ray would be traced this frame. Full cycle after 4 frames
		// Result using it would be reconstructed into fog resolution (additional 4x save in rays)
		fg.addCallbackPass("Volumetric Ray Coords",
		[=](RenderPassBuilder &builder)
		{
			builder.createTexture(GFXRID(VolumetricRayCoords), gather_resolution.x, gather_resolution.y, Format::R32G32_SFLOAT);
			builder.writeUAVTexture(GFXRID(VolumetricRayCoords));
			builder.readTexture(GFXRID(VolumetricRayLength));
		},
		[=](const RenderPassResources &resources, RHICommandList *cmd_list)
		{
			gGlobalPipeline->setupComputePipeline(gDynamicRHI->createShader(L"shaders/volumetric/ray_coords.hlsl", ShaderType::COMPUTE, "CSRayCoords"));
			gGlobalPipeline->flushAndBind(cmd_list);

			VolumetricConstants constants{};
			constants.ray_length_tex_id = resources.getReadTexture(GFXRID(VolumetricRayLength));
			constants.ray_coords_tex_id = resources.getReadWriteTexture(GFXRID(VolumetricRayCoords));
			constants.reconstruct_resolution = reconstruct_resolution;
			gDynamicRHI->setConstantBufferData(0, &constants, sizeof(constants));

			cmd_list->dispatch(Math::divideRoundUp(gather_resolution, 8));
		});
	}

	// Ray march selected ray coords for current frame (or every pixel in full resolution)
	fg.addCallbackPass("Volumetric Gather",
	[=](RenderPassBuilder &builder)
	{
		builder.createTexture(GFXRID(VolumetricRayScattering), gather_resolution.x, gather_resolution.y, Format::R16G16B16A16_SFLOAT);
		builder.createTexture(GFXRID(VolumetricRayTransmittance), gather_resolution.x, gather_resolution.y, Format::R16G16B16A16_SFLOAT);
		builder.writeUAVTexture(GFXRID(VolumetricRayScattering));
		builder.writeUAVTexture(GFXRID(VolumetricRayTransmittance));
		builder.readTexture(is_full_resolution ? GFXRID(GBufferDepth) : GFXRID(VolumetricRayCoords));
		builder.readTexture(GFXRID(IBLIrradiance));
		if (local_volumetric_count > 0)
			builder.readBuffer(GFXRID(LocalVolumetricsBuffer));
		if (builder.isTextureCreated(GFXRID(DDGIIrradiance)))
			DDGIRenderer::readAtlases(builder);
	},
	[=](const RenderPassResources &resources, RHICommandList *cmd_list)
	{
		const VolumetricSettings &settings = GFXOPTIONS(volumetric);
		bool ddgi = resources.has(GFXRID(DDGIIrradiance));
		gGlobalPipeline->setupComputePipeline(gDynamicRHI->createShader(L"shaders/volumetric/gather.hlsl", ShaderType::COMPUTE, is_full_resolution ? "CSMain" : "CSGatherHalf", {
			{"DDGI", ddgi ? "1" : "0"},
		}));
		gGlobalPipeline->flushAndBind(cmd_list);

		VolumetricConstants constants{};
		constants.depth_tex_id = is_full_resolution ? resources.getReadTexture(GFXRID(GBufferDepth)) : 0;
		constants.ray_coords_tex_id = is_full_resolution ? 0 : resources.getReadTexture(GFXRID(VolumetricRayCoords));
		constants.ray_scattering_tex_id = resources.getReadWriteTexture(GFXRID(VolumetricRayScattering));
		constants.ray_transmittance_tex_id = resources.getReadWriteTexture(GFXRID(VolumetricRayTransmittance));
		constants.sampling_noise_tex_id = sampling_noise->getShaderResourceView()->getBindlessIndex();
		constants.noise_tex_id = noise_tex_id;
		constants.sky_irradiance_tex_id = GFXOPTIONS(sky).enabled ? resources.getReadTexture(GFXRID(IBLIrradiance)) : 0;
		constants.sun_light_index = sun_light_index;
		constants.local_volumetrics_buffer_id = local_volumetrics_buffer_id;
		constants.local_volumetric_count = local_volumetric_count;
		constants.reconstruct_resolution = reconstruct_resolution;
		constants.height_fog_density = settings.height_fog.density;
		constants.height_fog_anisotropy = settings.height_fog.anisotropy;
		constants.height_fog_base_height = settings.height_fog.base_height;
		constants.height_fog_falloff = settings.height_fog.falloff;
		constants.ambient_intensity = settings.ambient_intensity;
		constants.max_distance = settings.max_distance;
		constants.noise_size = settings.noise.size;
		constants.noise_min = settings.noise.min;
		constants.noise_max = settings.noise.max;
		constants.height_fog_albedo = settings.height_fog.albedo;
		constants.noise_speed = settings.noise.speed;
		gDynamicRHI->setConstantBufferData(0, &constants, sizeof(constants));
		if (ddgi)
			DDGIRenderer::setAtlasConstants(resources);

		cmd_list->dispatch(Math::divideRoundUp(gather_resolution, 8));
	});

	if (!is_full_resolution)
	{
		// Fills half resolution (of screen) texture, which is checkerboared.
		// Currently selected by ray coords pixel just written in this pixel (+ some history)
		// Not selected takes history or same value as around of it (for first frames/disocclusion)
		// In 4 frames each pixel gets its own real ray
		fg.addCallbackPass("Volumetric Reconstruct",
		[=](RenderPassBuilder &builder)
		{
			TextureDescription history_desc;
			history_desc.width = reconstruct_resolution.x;
			history_desc.height = reconstruct_resolution.y;
			history_desc.format = Format::R16G16B16A16_SFLOAT;
			history_desc.usage_flags = TextureUsage::UNORDERED_ACCESS;
			builder.createPingPongTexture(GFXRID(VolumetricHistoryScattering), GFXRID(OldVolumetricHistoryScattering), history_desc);
			builder.createPingPongTexture(GFXRID(VolumetricHistoryTransmittance), GFXRID(OldVolumetricHistoryTransmittance), history_desc);
			builder.readTexture(GFXRID(OldVolumetricHistoryScattering));
			builder.readTexture(GFXRID(OldVolumetricHistoryTransmittance));
			builder.readTexture(GFXRID(VolumetricRayScattering));
			builder.readTexture(GFXRID(VolumetricRayTransmittance));
			builder.readTexture(GFXRID(VolumetricRayCoords));
			builder.readTexture(GFXRID(VolumetricRayLength));
			builder.writeUAVTexture(GFXRID(VolumetricHistoryScattering));
			builder.writeUAVTexture(GFXRID(VolumetricHistoryTransmittance));
		},
		[=](const RenderPassResources &resources, RHICommandList *cmd_list)
		{
			gGlobalPipeline->setupComputePipeline(gDynamicRHI->createShader(L"shaders/volumetric/reconstruct.hlsl", ShaderType::COMPUTE, "CSReconstruct"));
			gGlobalPipeline->flushAndBind(cmd_list);

			VolumetricConstants constants{};
			constants.ray_length_tex_id = resources.getReadTexture(GFXRID(VolumetricRayLength));
			constants.ray_coords_tex_id = resources.getReadTexture(GFXRID(VolumetricRayCoords));
			constants.ray_scattering_tex_id = resources.getReadTexture(GFXRID(VolumetricRayScattering));
			constants.ray_transmittance_tex_id = resources.getReadTexture(GFXRID(VolumetricRayTransmittance));
			constants.scattering_tex_id = resources.getReadWriteTexture(GFXRID(VolumetricHistoryScattering));
			constants.transmittance_tex_id = resources.getReadWriteTexture(GFXRID(VolumetricHistoryTransmittance));
			constants.history_scattering_tex_id = resources.getReadTexture(GFXRID(OldVolumetricHistoryScattering));
			constants.history_transmittance_tex_id = resources.getReadTexture(GFXRID(OldVolumetricHistoryTransmittance));
			constants.reconstruct_resolution = reconstruct_resolution;
			gDynamicRHI->setConstantBufferData(0, &constants, sizeof(constants));

			cmd_list->dispatch(Math::divideRoundUp(reconstruct_resolution, 8));
		});
	}


	GraphicsResourceName scattering = is_full_resolution ? GFXRID(VolumetricRayScattering) : GFXRID(VolumetricHistoryScattering);
	GraphicsResourceName transmittance = is_full_resolution ? GFXRID(VolumetricRayTransmittance) : GFXRID(VolumetricHistoryTransmittance);

	// Just apply (in full res), or upsample by depth
	fg.addCallbackPass("Volumetric Apply",
	[=](RenderPassBuilder &builder)
	{
		builder.readTexture(scattering);
		builder.readTexture(transmittance);
		if (!is_full_resolution)
			builder.readTexture(GFXRID(GBufferDepth));
		builder.writeTexture(GFXRID(FinalNoPostTexture));
	},
	[=](const RenderPassResources &resources, RHICommandList *cmd_list)
	{
		cmd_list->setRenderTargets({resources.getTexture(GFXRID(FinalNoPostTexture))}, nullptr, 0, 0, false);

		BlendState blend;
		blend.enabled = true;
		blend.src_color = BlendFactor::ONE;
		blend.dst_color = BlendFactor::SRC1_COLOR;

		gGlobalPipeline->setupGraphicsPipeline(cmd_list, gDynamicRHI->createShader(L"shaders/quad.hlsl", ShaderType::VERTEX), gDynamicRHI->createShader(L"shaders/volumetric/apply.hlsl", ShaderType::FRAGMENT, is_full_resolution ? "PSMain" : "PSMainUpsample"), VertexInputsDescription{}, true, false, CullMode::BACK);
		gGlobalPipeline->setBlendState(blend);
		gGlobalPipeline->flushAndBind(cmd_list);

		VolumetricConstants constants{};
		constants.depth_tex_id = is_full_resolution ? 0 : resources.getReadTexture(GFXRID(GBufferDepth));
		constants.scattering_tex_id = resources.getReadTexture(scattering);
		constants.transmittance_tex_id = resources.getReadTexture(transmittance);
		constants.reconstruct_resolution = reconstruct_resolution;
		constants.max_distance = GFXOPTIONS(volumetric).max_distance;
		gDynamicRHI->setConstantBufferData(0, &constants, sizeof(constants));

		cmd_list->drawInstanced(6, 1, 0, 0);
		cmd_list->resetRenderTargets();
	});
}
