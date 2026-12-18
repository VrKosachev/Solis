#include "volumetric_common.hlsl"

static Texture2D<float> depth_texture = ResourceDescriptorHeap[depth_tex_id];
[[vk::image_format("r16f")]]
static RWTexture2D<float> ray_length_texture = ResourceDescriptorHeap[ray_length_tex_id];
[[vk::image_format("rg32f")]]
static RWTexture2D<float2> ray_coords_texture = ResourceDescriptorHeap[ray_coords_tex_id];

// Half resolution (in both axes) of screen resolution used
// Every second pixel gets farther/nearest of 4 taps of full resolution
// It helps to get near and far samples on edges and upsample better
[numthreads(8, 8, 1)]
void CSRayLength(uint3 pixel : SV_DispatchThreadID)
{
	if (any(pixel.xy >= reconstruct_resolution))
		return;

	bool farthest = getCheckerboard(pixel.xy) == 0;
	float depth = farthest ? 1.0 : 0.0;
	for (uint i = 0; i < 4; i++)
	{
		int2 render_pixel = min(getInterleavedPixel2x2(pixel.xy, i), int2(render_resolution.xy) - 1);
		float sample_depth = depth_texture.Load(int3(render_pixel, 0));
		depth = farthest ? min(depth, sample_depth) : max(depth, sample_depth);
	}

	float2 uv = (pixel.xy + 0.5) / reconstruct_resolution;
	ray_length_texture[pixel.xy] = getRayLength(uv, depth);
}

static const float DEPTH_TOLERANCE = 0.25;
static const uint MIN_SIMILAR_NEIGHBOURS = 2;

uint countSimilarNeighbours(int2 pixel, float ray_length)
{
	// Find how much pixels like this in its 3x3 neighbourhood (by depth heuristic)
	// This helps to skip not really helpful rays
	uint count = 0;
	for (int y = -1; y <= 1; y++)
	{
		for (int x = -1; x <= 1; x++)
		{
			float neighbour_length = getPixelRayLength(pixel + int2(x, y));
			if ((x != 0 || y != 0) && isSimilarDepth(ray_length, neighbour_length, DEPTH_TOLERANCE))
				count++;
		}
	}
	return count;
}

// Half resolution (in both axes) of volume resolution used
// Selects ray to trace from checkerboarded texture (full circle every 4th frame)
[numthreads(8, 8, 1)]
void CSRayCoords(uint3 ray : SV_DispatchThreadID)
{
	if (any(ray.xy * 2 >= reconstruct_resolution))
		return;

	uint block_pixel = getInterleavedIndex2x2(ray.xy);
	int2 pixel = getInterleavedPixel2x2(ray.xy, block_pixel);
	float ray_length = getPixelRayLength(pixel);

	uint similar_count = countSimilarNeighbours(pixel, ray_length);
	
	// If not enough similars, then take nearest/farthest pixel of a block, which is more relevant
	if (similar_count < MIN_SIMILAR_NEIGHBOURS)
	{
		float lengths[4];
		uint nearest = 0;
		uint farthest = 0;
		for (uint i = 0; i < 4; i++)
		{
			lengths[i] = getPixelRayLength(getInterleavedPixel2x2(ray.xy, i));
			if (lengths[i] < lengths[nearest])
				nearest = i;
			if (lengths[i] > lengths[farthest])
				farthest = i;
		}

		uint nearest_similar_count = countSimilarNeighbours(getInterleavedPixel2x2(ray.xy, nearest), lengths[nearest]);
		uint farthest_similar_count = countSimilarNeighbours(getInterleavedPixel2x2(ray.xy, farthest), lengths[farthest]);
		// Just take most similar and would trace this
		block_pixel = farthest_similar_count > nearest_similar_count ? farthest : nearest;
		ray_length = lengths[block_pixel];
	}

	ray_coords_texture[ray.xy] = float2(block_pixel, ray_length);
}
