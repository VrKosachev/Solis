#include "volumetric_common.hlsl"

// Sharper history when moving, 48 texture loads instead of 8. Very corner case
#define HISTORY_CATMULL_ROM 0

[[vk::image_format("rgba16f")]]
static RWTexture2D<float4> scattering_texture = ResourceDescriptorHeap[scattering_tex_id];
[[vk::image_format("rgba16f")]]
static RWTexture2D<float4> transmittance_texture = ResourceDescriptorHeap[transmittance_tex_id];
static Texture2D<float4> history_scattering_texture = ResourceDescriptorHeap[history_scattering_tex_id];
static Texture2D<float4> history_transmittance_texture = ResourceDescriptorHeap[history_transmittance_tex_id];

static const float MAX_HISTORY_LENGTH = 4.0;
static const float CLAMP_SIGMA = 2.0;
static const float REJECTED_HISTORY_WEIGHT = 0.2;
static const float DEPTH_TOLERANCE = 0.1;
static const float MIN_DEPTH_WEIGHT = 0.0001;
static const float MOMENTS_DEPTH_TOLERANCE = 0.5;

static const int GROUP_SIZE = 8;
static const int RADIUS = 2;
static const int SHARED_SIZE = GROUP_SIZE / 2 + 2 * RADIUS;

groupshared float4 reconstruct_scattering[SHARED_SIZE][SHARED_SIZE];
groupshared float4 reconstruct_transmittance[SHARED_SIZE][SHARED_SIZE];
groupshared int2 reconstruct_ray_pixel[SHARED_SIZE][SHARED_SIZE];

struct VolumetricHistory
{
	float3 scattering;
	float3 transmittance;
	float length;
};

VolumetricHistory sampleHistoryBilinear(float2 old_position, float ray_length)
{
	float2 old_pixel = old_position - 0.5;
	int2 base_pixel = floor(old_pixel);
	float4 bilinear_weights = getBilinearWeights(frac(old_pixel));

	VolumetricHistory history = (VolumetricHistory)0;
	float weight_sum = 0.0;
	[unroll]
	for (int i = 0; i < 4; i++)
	{
		// offsets (0, 0), (1, 0), (0, 1), (1, 1)
		int2 sample_pixel = base_pixel + int2(i & 1, i >> 1);
		float4 scattering = history_scattering_texture[sample_pixel];
		float4 transmittance = history_transmittance_texture[sample_pixel];

		float sample_weight = bilinear_weights[i];

		// Outside of the screen
		sample_weight *= all(sample_pixel >= 0) && all(sample_pixel < reconstruct_resolution);

		// Disocclusion by depth, and when dense fog hides the surface
		bool similar_depth = isSimilarDepth(ray_length, scattering.a, DEPTH_TOLERANCE);
		bool surface_hidden = all(transmittance.rgb < 0.05);
		sample_weight *= similar_depth || surface_hidden;

		history.scattering += scattering.rgb * sample_weight;
		history.transmittance += transmittance.rgb * sample_weight;
		history.length += transmittance.a * sample_weight;
		weight_sum += sample_weight;
	}
	if (weight_sum < 0.01)
		return (VolumetricHistory)0;

	history.scattering /= weight_sum;
	history.transmittance /= weight_sum;
	history.length /= weight_sum;
	return history;
}

VolumetricHistory sampleHistoryCatmullRom(float2 old_position, float ray_length)
{
	VolumetricHistory plain = sampleHistoryBilinear(old_position, ray_length);
	if (plain.length == 0.0)
		return plain;

	CatmullRomSamples samples = getCatmullRomSamples(old_position);
	VolumetricHistory history = (VolumetricHistory)0;
	float weight_sum = 0.0;
	[unroll]
	for (int i = 0; i < 5; i++)
	{
		VolumetricHistory tap = sampleHistoryBilinear(samples.position[i], ray_length);
		float tap_weight = samples.w[i] * (tap.length > 0.0);

		history.scattering += tap.scattering * tap_weight;
		history.transmittance += tap.transmittance * tap_weight;
		weight_sum += tap_weight;
	}
	if (weight_sum < 0.01)
		return (VolumetricHistory)0;

	history.scattering /= weight_sum;
	history.transmittance /= weight_sum;
	history.length = plain.length;
	return history;
}

// Fills volumetric resolution texture with 1/4 rays traced.
// Uses history and 5x5 neighbours
[numthreads(GROUP_SIZE, GROUP_SIZE, 1)]
void CSReconstruct(uint3 thread_id : SV_DispatchThreadID, uint3 group_id : SV_GroupID, uint3 group_thread_id : SV_GroupThreadID, uint thread_index : SV_GroupIndex)
{
	// Fill shared
	{
		Texture2D<float2> ray_coords = ResourceDescriptorHeap[ray_coords_tex_id];
		Texture2D<float4> ray_scattering = ResourceDescriptorHeap[ray_scattering_tex_id];
		Texture2D<float4> ray_transmittance = ResourceDescriptorHeap[ray_transmittance_tex_id];
		int2 ray_size;
		ray_coords.GetDimensions(ray_size.x, ray_size.y);

		int2 offset = int2(thread_index % SHARED_SIZE, thread_index / SHARED_SIZE);
		int2 ray = clamp(int2(group_id.xy) * GROUP_SIZE / 2 - RADIUS + offset, 0, ray_size - 1);
		reconstruct_scattering[offset.y][offset.x] = ray_scattering[ray];
		reconstruct_transmittance[offset.y][offset.x] = ray_transmittance[ray];
		reconstruct_ray_pixel[offset.y][offset.x] = getInterleavedPixel2x2(ray, uint(ray_coords[ray].x));
	}
	GroupMemoryBarrierWithGroupSync();

	int2 pixel = thread_id.xy;
	if (any(pixel >= int2(reconstruct_resolution)))
		return;

	float2 uv = (pixel + 0.5) / reconstruct_resolution;
	float ray_length = getPixelRayLength(pixel);
	int2 center = int2(group_thread_id.xy) / 2 + RADIUS;

	// Collect info from Neighbours
	float4 scattering = 0.0; // a = scattering depth
	float3 transmittance = 0.0;
	float weight_sum = 0.0;
	Moments<float3> scattering_moments = (Moments<float3>)0;
	Moments<float3> transmittance_moments = (Moments<float3>)0;
	for (int y = -RADIUS; y <= RADIUS; y++)
	{
		for (int x = -RADIUS; x <= RADIUS; x++)
		{
			int2 ray = center + int2(x, y);
			float4 ray_scattering = reconstruct_scattering[ray.y][ray.x];
			float4 ray_transmittance = reconstruct_transmittance[ray.y][ray.x];
			float2 ray_offset = reconstruct_ray_pixel[ray.y][ray.x] - pixel;
			float distance_squared = dot(ray_offset, ray_offset);
			float relative_difference = abs(ray_transmittance.a - ray_length) / ray_length;

			// Average may be needed for pixels without history
			// Weight by depth difference and by distance in 2D pixels
			float depth_weight = max(saturate(1.0 - relative_difference / DEPTH_TOLERANCE), MIN_DEPTH_WEIGHT);
			float weight = depth_weight / (1.0 + distance_squared * distance_squared);
			scattering += ray_scattering * weight;
			transmittance += ray_transmittance.rgb * weight;
			weight_sum += weight;

			// Moments to check if history is valid
			if (relative_difference <= MOMENTS_DEPTH_TOLERANCE)
			{
				float moment_weight = 1.0 / (1.0 + 2.0 * distance_squared);
				scattering_moments.add(ray_scattering.rgb, moment_weight);
				transmittance_moments.add(ray_transmittance.rgb, moment_weight);
			}
		}
	}
	scattering /= weight_sum;
	transmittance /= weight_sum;

	// If current pixel was traced in this frame, just take its result
	bool traced = all(reconstruct_ray_pixel[center.y][center.x] == pixel);
	if (traced)
	{
		scattering = reconstruct_scattering[center.y][center.x];
		transmittance = reconstruct_transmittance[center.y][center.x].rgb;
	}

	// History
	float3 position = camera_position.xyz + getViewDir(uv) * scattering.a;
	float2 old_uv = uv + getScreenUV(old_view_projection_unjittered, position) - getScreenUV(view_projection_unjittered, position);
	float history_length = 1.0;
	if (scattering_moments.weight_sum > 0.0)
	{
		float2 old_position = old_uv * reconstruct_resolution;
		#if HISTORY_CATMULL_ROM
			VolumetricHistory history = sampleHistoryCatmullRom(old_position, ray_length);
		#else
			VolumetricHistory history = sampleHistoryBilinear(old_position, ray_length);
		#endif
		if (history.length > 0.0)
		{
			// Clamp history to the range of current neighbours
			float3 clamped_scattering = scattering_moments.clampToDeviation(history.scattering, CLAMP_SIGMA);
			float3 clamped_transmittance = transmittance_moments.clampToDeviation(history.transmittance, CLAMP_SIGMA);

			// Don't trust history if clamped is far from history (it means volumetric too changed)
			float window = max(CLAMP_SIGMA * Luminance(scattering_moments.getStdDev()), 0.01 * Luminance(scattering_moments.getMean()) + 1e-6);
			float clamp_distance = abs(Luminance(history.scattering - clamped_scattering));
			float rejection = saturate(clamp_distance / window - 1.0);

			// History is accumulated in 'traced' ray
			history_length = min(ceil(history.length) + traced, MAX_HISTORY_LENGTH);
			float history_weight = traced ? 1.0 - 1.0 / history_length : 1.0;
			history_weight = lerp(history_weight, REJECTED_HISTORY_WEIGHT, rejection);

			scattering.rgb = lerp(scattering.rgb, clamped_scattering, history_weight);
			transmittance = lerp(transmittance, clamped_transmittance, history_weight);
		}
	}

	scattering_texture[pixel] = float4(scattering.rgb, ray_length);
	transmittance_texture[pixel] = float4(transmittance, history_length);
}
