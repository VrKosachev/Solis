#pragma once
#include "FrameGraph/FrameGraph.h"
#include "Rendering/GpuTable.h"

struct LocalVolumetricGPU
{
	glm::mat4 iworld_transform;
	glm::vec4 albedo;
	glm::vec4 emission;
	float density;
	float anisotropy;
	float falloff;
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
