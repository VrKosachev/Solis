#include "volumetric_common.hlsl"

static Texture2D<float4> scattering_texture = ResourceDescriptorHeap[scattering_tex_id];
static Texture2D<float4> transmittance_texture = ResourceDescriptorHeap[transmittance_tex_id];

struct VSInput
{
	float2 uv : TEXCOORD0;
	float4 position : SV_POSITION;
};

struct PSOutput
{
	[[vk::location(0), vk::index(0)]] float4 scattering : SV_Target0;
	[[vk::location(0), vk::index(1)]] float4 transmittance : SV_Target1;
};

PSOutput PSMain(VSInput input)
{
	int3 pixel = int3(input.position.xy, 0);

	PSOutput output;
	output.scattering = float4(scattering_texture.Load(pixel).rgb, 0.0);
	output.transmittance = float4(transmittance_texture.Load(pixel).rgb, 1.0);
	return output;
}

static const float DEPTH_TOLERANCE = 0.25;

// Upsamples half res volumetric texture onto full res screen
PSOutput PSMainUpsample(VSInput input)
{
	Texture2D<float> depth_texture = ResourceDescriptorHeap[depth_tex_id];
	int2 pixel = input.position.xy;
	float2 uv = (pixel + 0.5) * render_resolution.zw;
	int2 size = reconstruct_resolution;
	float ray_length = getRayLength(uv, depth_texture.Load(int3(pixel, 0)));

	// First try to get weighted average of 4 nearest, skip separate surfaces (by depth)
	float2 position = uv * size - 0.5;
	int2 base_pixel = floor(position);
	float4 bilinear_weights = getBilinearWeights(frac(position));
	float3 scattering_sum = 0.0;
	float3 transmittance_sum = 0.0;
	float weight_sum = 0.0;
	for (int i = 0; i < 4; i++)
	{
		int3 reconstruct_pixel = int3(clamp(base_pixel + int2(i & 1, i >> 1), 0, size - 1), 0);
		float4 tap_scattering = scattering_texture.Load(reconstruct_pixel);
		if (!isSimilarDepth(ray_length, tap_scattering.a, DEPTH_TOLERANCE))
			continue;

		scattering_sum += tap_scattering.rgb * bilinear_weights[i];
		transmittance_sum += transmittance_texture.Load(reconstruct_pixel).rgb * bilinear_weights[i];
		weight_sum += bilinear_weights[i];
	}

	// If no similar sample found, search 3x3 pixels around
	if (weight_sum == 0.0)
	{
		int2 center = uv * size;
		float3 nearest_scattering = 0.0;
		float3 nearest_transmittance = 1.0;
		float nearest_difference = 1e30;
		for (int y = -1; y <= 1; y++)
		{
			for (int x = -1; x <= 1; x++)
			{
				int3 reconstruct_pixel = int3(clamp(center + int2(x, y), 0, size - 1), 0);
				float4 tap_scattering = scattering_texture.Load(reconstruct_pixel);
				float3 tap_transmittance = transmittance_texture.Load(reconstruct_pixel).rgb;
				float difference = abs(ray_length - tap_scattering.a);
				if (difference < nearest_difference)
				{
					nearest_difference = difference;
					nearest_scattering = tap_scattering.rgb;
					nearest_transmittance = tap_transmittance;
				}
				if (!isSimilarDepth(ray_length, tap_scattering.a, DEPTH_TOLERANCE))
					continue;

				scattering_sum += tap_scattering.rgb;
				transmittance_sum += tap_transmittance;
				weight_sum += 1.0;
			}
		}

		// If even in 3x3 not found any sample, just take nearest by depth
		if (weight_sum == 0.0)
		{
			scattering_sum = nearest_scattering;
			transmittance_sum = nearest_transmittance;
			weight_sum = 1.0;
		}
	}

	PSOutput output;
	output.scattering = float4(scattering_sum / weight_sum, 0.0);
	output.transmittance = float4(transmittance_sum / weight_sum, 1.0);
	return output;
}
