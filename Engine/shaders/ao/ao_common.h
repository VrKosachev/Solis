#pragma once
#include "../common.h"

int2 getScaledRenderResolution(int scale)
{
	return (int2(render_resolution.xy) + scale - 1) / scale;
}

float2 getScaledPixelUV(int2 pixel, int scale)
{
	return (pixel * scale + 0.5) * render_resolution.zw;
}

static float3 view_ray_origin = GetVSPositionFromViewZ(float2(0.0, 0.0), 1.0);
static float3 view_ray_dx = GetVSPositionFromViewZ(float2(1.0, 0.0), 1.0) - view_ray_origin;
static float3 view_ray_dy = GetVSPositionFromViewZ(float2(0.0, 1.0), 1.0) - view_ray_origin;

float3 getScaledPixelViewPosition(int2 pixel, float view_z, int scale)
{
	float2 uv = getScaledPixelUV(pixel, scale);
	return (view_ray_origin + uv.x * view_ray_dx + uv.y * view_ray_dy) * view_z;
}

static const float PLANE_TOLERANCE = 0.01;
