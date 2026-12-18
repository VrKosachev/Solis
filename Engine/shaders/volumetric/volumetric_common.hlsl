#include "../common.h"

cbuffer Constants : register(b0)
{
	uint depth_tex_id;
	uint ray_length_tex_id;
	uint ray_coords_tex_id;
	uint ray_scattering_tex_id;
	uint ray_transmittance_tex_id;
	uint scattering_tex_id;
	uint transmittance_tex_id;
	uint history_scattering_tex_id;
	uint history_transmittance_tex_id;
	uint sampling_noise_tex_id;
	uint noise_tex_id;
	uint sky_irradiance_tex_id;
	uint sun_light_index;
	uint local_volumetrics_buffer_id;
	uint local_volumetric_count;
	uint2 reconstruct_resolution;
	float height_fog_density;
	float height_fog_anisotropy;
	float height_fog_base_height;
	float height_fog_falloff;
	float ambient_intensity;
	float max_distance;
	float noise_size;
	float noise_min;
	float noise_max;
	float3 height_fog_albedo;
	float3 noise_speed;
};

float getRayLength(float2 uv, float depth)
{
	return depth == 0.0 ? max_distance : min(NativeDepthToLinear(uv, depth), max_distance);
}

float3 getViewDir(float2 uv)
{
	return normalize(mul(iview, float4(GetVSPosition(uv, 1.0), 0.0)).xyz);
}

float getPixelRayLength(int2 pixel)
{
	Texture2D<float> ray_length = ResourceDescriptorHeap[ray_length_tex_id];
	return ray_length.Load(int3(clamp(pixel, 0, int2(reconstruct_resolution) - 1), 0));
}
