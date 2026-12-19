#include "pch.h"
#include "EditorApplication.h"

int main(int argc, char *argv[])
{
	EditorApplication app(argc, argv);
	app.run();
	return 0;
}

#ifdef D3D12_PREVIEW_SDK
	extern "C" { __declspec(dllexport) extern const UINT D3D12SDKVersion = D3D12_PREVIEW_SDK_VERSION;}
#else
	extern "C" { __declspec(dllexport) extern const UINT D3D12SDKVersion = D3D12_SDK_VERSION;}
#endif
extern "C" { __declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\"; }