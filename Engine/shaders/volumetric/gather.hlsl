#include "volumetric_common.hlsl"
#include "../ddgi/ddgi_common.hlsl"

#include "../ray_tracing.h"
#include "../lighting/lighting.h"

#define SUN_SHADOW_RAY_TRACED 0

static const float MIN_TRANSMITTANCE = 0.001;

static Texture2D<float> depth_texture = ResourceDescriptorHeap[depth_tex_id];
static Texture2D sampling_noise = ResourceDescriptorHeap[sampling_noise_tex_id];
[[vk::image_format("rgba16f")]]
static RWTexture2D<float4> ray_scattering_texture = ResourceDescriptorHeap[ray_scattering_tex_id];
[[vk::image_format("rgba16f")]]
static RWTexture2D<float4> ray_transmittance_texture = ResourceDescriptorHeap[ray_transmittance_tex_id];

struct MarchSample
{
	float3 position;
	float3 view_dir;
	float distance;
	float step_start;
	float step_length;
	float offset;
};

int getSunCascade(Light sun, float3 position)
{
	float depth = -mul(view, float4(position, 1.0)).z;
	if (sun.shadow_map_tex_id == 0 || depth > sun.cascade_splits[sun.cascades_count - 1])
		return -1;
	return getCascadeIndex(sun, depth);
}

float sampleSunShadow(Light sun, int cascade, float3 shadow_coord)
{
	if (shadow_coord.z > 1.0)
		return 1.0;
	Texture2DArray shadow_map = ResourceDescriptorHeap[sun.shadow_map_tex_id];
	return shadow_map.SampleCmpLevelZero(shadow_clamp_sampler, float3(shadow_coord.xy, cascade), shadow_coord.z);
}

float getSunShadowTap(Light sun, float3 position)
{
	#if SUN_SHADOW_RAY_TRACED
		RayDesc ray;
		ray.Origin = position;
		ray.Direction = normalize(sun.direction.xyz);
		ray.TMin = 0.0;
		ray.TMax = 10000.0;
		return traceVisibility(ray);
	#else
		int cascade = getSunCascade(sun, position);
		if (cascade < 0)
			return 1.0;
		return sampleSunShadow(sun, cascade, getCascadeShadowCoord(sun, cascade, position));
	#endif
}

// Do multiple shadow taps for one step.
// Its needed when looking towards sun or marching closely
static const float SUN_SHADOW_MAX_TAPS = 8.0;
static const float SUN_SHADOW_MIN_TAPS = 2.0;
static const float SUN_SHADOW_TAPS_FADE_START = 16.0;
static const float SUN_SHADOW_TAPS_FADE_LENGTH = 14.0;
static const float SUN_SHADOW_MIN_TAP_SPACING = 0.1;
float getSunVisibility(Light sun, MarchSample march_sample)
{
	float toward_sun = dot(march_sample.view_dir, normalize(sun.direction.xyz)) * 0.5 + 0.5;
	float near_taps = lerp(SUN_SHADOW_MIN_TAPS, SUN_SHADOW_MAX_TAPS, toward_sun);
	float far_fade = saturate((march_sample.distance - SUN_SHADOW_TAPS_FADE_START) / SUN_SHADOW_TAPS_FADE_LENGTH);
	uint tap_count = round(lerp(near_taps, 1.0, far_fade));
	tap_count = min(tap_count, ceil(march_sample.step_length / SUN_SHADOW_MIN_TAP_SPACING));

	float3 tap_step = march_sample.view_dir * march_sample.step_length / tap_count;
	float3 first_position = camera_position.xyz + march_sample.view_dir * march_sample.step_start + tap_step * march_sample.offset;
	float visibility = 0.0;
	#if !SUN_SHADOW_RAY_TRACED
		// No shadow map or farther than cascades
		int first_cascade = getSunCascade(sun, first_position);
		if (first_cascade < 0)
			return 1.0;

		// Inside one cascade fast path
		float3 last_position = first_position + tap_step * (tap_count - 1);
		if (first_cascade == getSunCascade(sun, last_position))
		{
			float3 first_coord = getCascadeShadowCoord(sun, first_cascade, first_position);
			float3 coord_step = getCascadeShadowCoord(sun, first_cascade, first_position + tap_step) - first_coord;
			for (uint i = 0; i < tap_count; i++)
				visibility += sampleSunShadow(sun, first_cascade, first_coord + coord_step * i);
			return visibility / tap_count;
		}
	#endif

	for (uint i = 0; i < tap_count; i++)
		visibility += getSunShadowTap(sun, first_position + tap_step * i);
	return visibility / tap_count;
}

// Mediums
struct LocalVolumetric
{
	float4x4 iworld_transform;
	float4 albedo;
	float4 emission;
	float4 noise_speed;
	float density;
	float anisotropy;
	float falloff;
	float noise_size;
	float noise_min;
	float noise_max;
	uint noise_tex_id;
	uint pad;
};

static StructuredBuffer<LocalVolumetric> local_volumetrics = ResourceDescriptorHeap[local_volumetrics_buffer_id];

// Distances of the start of first local volume and the end of last volume
float2 getVolumesRange(float3 view_dir)
{
	float2 volumes_range = float2(max_distance, 0.0);
	for (uint i = 0; i < local_volumetric_count; i++)
	{
		float4x4 iworld_transform = local_volumetrics[i].iworld_transform;
		float3 local_origin = mul(iworld_transform, float4(camera_position.xyz, 1.0)).xyz;
		float3 local_dir = mul((float3x3)iworld_transform, view_dir);

		float3 min_planes = (-0.5 - local_origin) / local_dir;
		float3 max_planes = (0.5 - local_origin) / local_dir;
		float enter = max(max3(min(min_planes, max_planes)), 0.0);
		float exit = min3(max(min_planes, max_planes));
		if (enter < exit)
		{
			volumes_range.x = min(volumes_range.x, enter);
			volumes_range.y = max(volumes_range.y, exit);
		}
	}
	return volumes_range;
}

struct Medium
{
	float3 scattering;
	float3 extinction; // absoption coeff + scattering coeff
	float3 emission;
	float anisotropy;
	float anisotropy_weight;
};

void addMedium(inout Medium medium, float3 scattering, float3 extinction, float anisotropy)
{
	float weight = max3(scattering);
	medium.scattering += scattering;
	medium.extinction += extinction;
	medium.anisotropy += anisotropy * weight;
	medium.anisotropy_weight += weight;
}

static const float NOISE_DETAIL_SCALE = 2.3;
static const float NOISE_DETAIL_SPEED = 1.5;
static const float NOISE_DETAIL_STRENGTH = 0.5;

static const float NOISE_FADE_START = 4.0;
static const float NOISE_FADE_END = 12.0;

float getNoise(float3 position, uint tex_id, float3 speed, float size, float min_value, float max_value)
{
	if (tex_id == 0)
		return 1.0;

	float fade = saturate((length(position - camera_position.xyz) / size - NOISE_FADE_START) / (NOISE_FADE_END - NOISE_FADE_START));

	// Average density of this noise, when faded use it
	float center = (min_value + max_value) * 0.5;
	float mean = smoothstep(center - 0.45, center + 0.45, 0.5);
	if (fade >= 1.0)
		return mean;

	Texture3D<float> noise_texture = ResourceDescriptorHeap[NonUniformResourceIndex(tex_id)];
	float3 uvw = (position - speed * time) / size;
	float noise = noise_texture.SampleLevel(linear_wrap_sampler, uvw, 0);

	// Smaller (detail) noise for pretty pattern with different speed and size
	float3 detail_uvw = (position - speed * NOISE_DETAIL_SPEED * time) / size * NOISE_DETAIL_SCALE;
	float detail = noise_texture.SampleLevel(linear_wrap_sampler, detail_uvw, 0);
	noise += (detail - 0.5) * NOISE_DETAIL_STRENGTH;

	return lerp(smoothstep(min_value, max_value, noise), mean, fade);
}

Medium getMedium(float3 position)
{
	Medium medium = (Medium)0;

	// Global fog
	//addMedium(medium, height_fog_density * height_fog_albedo, height_fog_density, height_fog_anisotropy);

	// Height fog
	float height_fog = height_fog_density * exp(-height_fog_falloff * (max(position.y - height_fog_base_height, 0.0)));
	height_fog *= getNoise(position, noise_tex_id, noise_speed, noise_size, noise_min, noise_max);
	addMedium(medium, height_fog * height_fog_albedo, height_fog, height_fog_anisotropy);

	// Local volumes
	for (uint i = 0; i < local_volumetric_count; i++)
	{
		LocalVolumetric volume = local_volumetrics[i];
		float3 local = mul(volume.iworld_transform, float4(position, 1.0)).xyz;

		float3 edge_fade = saturate((0.5 - abs(local)) / max(0.5 * volume.falloff, 1e-4));
		float volume_weight = edge_fade.x * edge_fade.y * edge_fade.z;
		if (volume_weight == 0.0)
			continue;
		volume_weight *= getNoise(position, volume.noise_tex_id, volume.noise_speed.xyz, volume.noise_size, volume.noise_min, volume.noise_max);

		float density = volume.density * volume_weight;
		addMedium(medium, density * volume.albedo.rgb, density, volume.anisotropy);
		medium.emission += volume.emission.rgb * volume_weight;
	}

	medium.anisotropy = medium.anisotropy_weight > 0.0 ? medium.anisotropy / medium.anisotropy_weight : height_fog_anisotropy;
	return medium;
}

float getPhase(float cos_theta, Medium medium)
{
	return henyeyGreenstein(cos_theta, medium.anisotropy);
}

float3 getSkyAmbientRadiance()
{
	if (sky_irradiance_tex_id == 0)
		return 0.0;

	TextureCube irradiance_tex = ResourceDescriptorHeap[sky_irradiance_tex_id];
	float3 irradiance = irradiance_tex.SampleLevel(linear_wrap_sampler, float3(0, 1, 0), 0).rgb + irradiance_tex.SampleLevel(linear_wrap_sampler, float3(0, -1, 0), 0).rgb;
	return irradiance * sky_intensity / (2.0 * PI);
}

// Returns light that got to position
float3 getRadiance(MarchSample march_sample, Medium medium, Light sun, float3 sky_ambient)
{
	float3 radiance = 0;

	// Sun radiance
	if (sun_light_index != INVALID_LIGHT_INDEX)
	{
		float cos_theta = dot(march_sample.view_dir, normalize(sun.direction.xyz));
		float visibility = getSunVisibility(sun, march_sample);
		radiance = sun.radiance.rgb * getPhase(cos_theta, medium) * visibility;
	}

	// Ambient
	float3 ambient = sky_ambient;
	#if DDGI
		DDGIVolume volume = ddgi_volume;
		float volume_weight = GetVolumeWeight(march_sample.position, volume);
		if (volume_weight > 0.0f)
		{
			float4 mean_radiance = SampleCascadesMeanRadiance(march_sample.position, volume);
			if (mean_radiance.a > 0.0f)
				ambient = lerp(ambient, mean_radiance.rgb / mean_radiance.a, volume_weight);
		}
	#endif
	radiance += ambient * ambient_intensity;

	return radiance;
}

// Returns how much light is scattered to eye
float3 getInScattering(MarchSample march_sample, Medium medium, Light sun, float3 sky_ambient)
{
	return medium.scattering * getRadiance(march_sample, medium, sun, sky_ambient);
}

static const float MARCH_FRAME_OFFSETS[4] = {0.0, 0.5, 0.25, 0.75};

float getMarchOffset(uint2 pixel)
{
	return frac(sampleFastNoiseFloat(sampling_noise, pixel) + MARCH_FRAME_OFFSETS[(frame + frame / 4) & 3]);
}

static const float MIN_STEP_LENGTH = 0.1;
static const float REFINED_STEP_SCALE = 0.25;
static const int MAX_REFINED_STEPS = 32;

// Refine steps when inside local volumes (they often small and need better quality)
float getMarchStepLength(float ray_distance, float2 volumes_range, inout int refined_steps)
{
	float step_length = min(0.1 * ray_distance, 125);

	if (ray_distance < volumes_range.x)
	{
		// Stop step just before first volume
		step_length = min(step_length, volumes_range.x - ray_distance);
	} else if (ray_distance < volumes_range.y && refined_steps < MAX_REFINED_STEPS)
	{
		// Make smaller step
		step_length *= REFINED_STEP_SCALE;
		refined_steps++;
	}
	return max(step_length, MIN_STEP_LENGTH);
}

struct MarchResult
{
	float3 scattering;
	float3 transmittance;
	float scattering_depth;
};

MarchResult marchRay(float3 view_dir, float ray_length, float noise)
{
	float3 scattering = 0.0f;
	float3 transmittance = 1.0f;

	Light sun = (Light)0;
	if (sun_light_index != INVALID_LIGHT_INDEX)
		sun = getLight(sun_light_index);
	float3 sky_ambient = getSkyAmbientRadiance();
	float2 volumes_range = getVolumesRange(view_dir);

	float depth_sum = 0.0;
	float depth_weight = 0.0;

	float ray_distance = 0.0f;
	int refined_steps = 0;

	const int MAX_STEPS = 128;
	for (int i = 0; i < MAX_STEPS && ray_distance < ray_length && any(transmittance > MIN_TRANSMITTANCE); i++)
	{
		float remaining = ray_length - ray_distance;
		MarchSample march_sample;
		march_sample.view_dir = view_dir;
		march_sample.step_start = ray_distance;
		march_sample.step_length = i == MAX_STEPS - 1 ? remaining : min(getMarchStepLength(ray_distance, volumes_range, refined_steps), remaining);
		march_sample.offset = noise;
		march_sample.distance = ray_distance + noise * march_sample.step_length;
		march_sample.position = camera_position.xyz + view_dir * march_sample.distance;

		Medium medium = getMedium(march_sample.position);
		float3 in_scattering = getInScattering(march_sample, medium, sun, sky_ambient) + medium.emission;

		float3 optical_depth = medium.extinction * march_sample.step_length;
		float3 step_transmittance = exp(-optical_depth);
		float3 current_contribution = transmittance * in_scattering * (1.0 - step_transmittance) / max(medium.extinction, 1e-6);

		scattering += current_contribution;
		transmittance *= step_transmittance;

		float contribution_luminance = Luminance(current_contribution);
		depth_sum += contribution_luminance * march_sample.distance;
		depth_weight += contribution_luminance;

		ray_distance += march_sample.step_length;
	}

	transmittance = saturate((transmittance - MIN_TRANSMITTANCE) / (1.0 - MIN_TRANSMITTANCE)); // Drop to zero on min transmittance

	MarchResult result;
	result.scattering = scattering;
	result.transmittance = transmittance;
	result.scattering_depth = depth_weight > 0.0 ? depth_sum / depth_weight : ray_length;
	return result;
}

[numthreads(8, 8, 1)]
void CSMain(uint3 pixel : SV_DispatchThreadID)
{
	float depth = depth_texture.Load(int3(pixel.xy, 0));
	float2 uv = (pixel.xy + 0.5) * render_resolution.zw;

	float ray_length = getRayLength(uv, depth);
	float3 view_dir = getViewDir(uv);

	MarchResult result = marchRay(view_dir, ray_length, getMarchOffset(pixel.xy));

	ray_scattering_texture[pixel.xy] = float4(result.scattering, result.scattering_depth);
	ray_transmittance_texture[pixel.xy] = float4(result.transmittance, ray_length);
}

// Take selected for tracing ray from 2x2 interleaved grid and marches it
[numthreads(8, 8, 1)]
void CSGatherHalf(uint3 ray : SV_DispatchThreadID)
{
	if (any(ray.xy * 2 >= reconstruct_resolution))
		return;

	Texture2D<float2> ray_coords = ResourceDescriptorHeap[ray_coords_tex_id];
	float2 ray_coord = ray_coords.Load(int3(ray.xy, 0));
	int2 pixel = getInterleavedPixel2x2(ray.xy, uint(ray_coord.x));
	float2 uv = (pixel + 0.5) / reconstruct_resolution;

	float ray_length = ray_coord.y;
	float3 view_dir = getViewDir(uv);

	MarchResult result = marchRay(view_dir, ray_length, getMarchOffset(ray.xy));

	ray_scattering_texture[ray.xy] = float4(result.scattering, result.scattering_depth);
	ray_transmittance_texture[ray.xy] = float4(result.transmittance, ray_length);
}
