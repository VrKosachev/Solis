#pragma once
#include "FrameGraph/FrameGraph.h"
#include "Rendering/GpuTable.h"

struct LocalVolumetricGPU
{
	glm::mat4 iworld_transform;
	glm::vec4 albedo;
	glm::vec4 emission;
	glm::vec4 noise_speed;
	float density;
	float anisotropy;
	float falloff;
	float noise_size;
	float noise_min;
	float noise_max;
	uint32_t noise_tex_id;
	uint32_t pad;
};

class VolumetricRenderer
{
public:
	VolumetricRenderer();

	void addPasses(FrameGraph &fg, uint32_t sun_light_index);

private:
	RHITextureRef sampling_noise;
	GpuTable<LocalVolumetricGPU> local_volumetrics_table;
};
