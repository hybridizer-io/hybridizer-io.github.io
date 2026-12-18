---
id: hip
title: HIP Backend (AMD GPUs)
description: Targeting AMD GPUs with the Hybridizer HIP flavor (ROCm 7). Available in early access.
keywords: [Hybridizer, HIP, ROCm, AMD, GPU, hipcc, Radeon, Instinct]
---

# HIP Backend (AMD GPUs)

The **HIP** flavor generates HIP C++ from your .NET assembly, which `hipcc` (ROCm) compiles into a native satellite library for AMD GPUs. The programming model is the same as for CUDA: the same `[EntryPoint]` methods, the same `threadIdx` / `blockIdx` / `blockDim` / `gridDim`, the same `HybRunner`. A kernel written for CUDA runs on HIP without changes, within the [known limitations](../reference/known-limitations#hip).

:::caution Early access
The HIP backend of the C# toolchain is available in early access. It is not in a published NuGet package or in
the `hybridizer` dotnet tool yet: early-access users build the transcoder and the runtime from the sources they
receive (see [Building the early-access toolchain](#building-the-early-access-toolchain)).

For Python, HIP is already available in the published package: see [Hybridizer Python](../python/overview).
:::

## Requirements

| | |
|---|---|
| GPU | An AMD GPU supported by ROCm 7 (validated on a Radeon RX 9060 XT, `gfx1200`) |
| OS | Linux x86_64 |
| Toolchain | ROCm 7 (`hipcc`, `libamdhip64.so`), validated with ROCm 7.2.4 |
| .NET | .NET 8 SDK |
| Containers | Pass the devices: `--device /dev/kfd --device /dev/dri`; the user must be in the `video` and `render` groups |

## How it works

```mermaid
flowchart LR
    A[C# assembly] -->|Hybridizer --flavors HIP| B[hybridizer.all.hip.cpp]
    B -->|hipcc --offload-arch=gfx...| C[Satellite .so]
    C -->|HybRunner.HIP| D[AMD GPU]
```

1. The transcoder reads the MSIL of your `[EntryPoint]` methods and writes HIP C++ (`hybridizer.all.hip.cpp` and the Hybridizer HIP header `hybridizer.hip.h`).
2. `hipcc` compiles it for one or more GPU architectures (`--offload-arch`) into a shared library.
3. At run time, `HybRunner.HIP(...)` loads that library and marshals arguments exactly as for CUDA.

HIP has no run-time compiler in this pipeline (no NVRTC equivalent): the satellite is compiled ahead of time, for the architectures you list.

## Generating and compiling

Transcode for the `HIP` flavor, with the C builtins:

```bash
dotnet Hybridizer.Application.dll \
  --dll-fullpaths "Hybridizer.Runtime.CUDAImports.dll;MyApp.dll" \
  --use-function-pointers \
  --working-directory generated-sources \
  --builtins "hybridizer.c.builtins" \
  --flavors HIP
```

Then compile the generated sources with `hipcc`:

```bash
cd generated-sources
hipcc -O3 -std=c++17 --offload-arch=gfx1200 -mprintf-kind=buffered \
      -I. -I.. hybridizer.all.hip.cpp -shared -fPIC -o ../MyApp_HIP.so
```

- `--offload-arch` is explicit so the build does not need a GPU on the build machine. Several are allowed (`--offload-arch=gfx1200 --offload-arch=gfx1100`).
- `-mprintf-kind=buffered`: device `printf` (null checks, pure virtual calls, user `Console.Out.Write`) uses the *hostcall* mechanism by default, which needs PCIe atomics end to end. A GPU behind a chipset port fails every such launch with `hipErrorIllegalState`. Buffered printf avoids this, but in ROCm 7.2 it needs constant formats and exact argument counts.

## Running

Reference `Hybridizer.Runtime` and the HIP backend, `Hybridizer.Backends.HIP`. A HIP-only project needs nothing from CUDA.

```csharp
using Hybridizer.Runtime.CUDAImports;

class Program
{
    [EntryPoint]
    public static void Add(int n, double[] a, [In] double[] b)
    {
        for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < n; i += blockDim.x * gridDim.x)
            a[i] += b[i];
    }

    static void Main()
    {
        int n = 1 << 24;
        double[] a = new double[n], b = new double[n];

        HybRunner runner = HybRunner.HIP("MyApp_HIP.so").SetDistrib(256, 256);
        dynamic wrapped = runner.Wrap(new Program());
        wrapped.Add(n, a, b);
        gpu.Check(gpu.DeviceSynchronize());
    }
}
```

### The common GPU API: `gpu.*`

The runtime exposes a GPU API common to CUDA, HIP and Metal: `gpu.Malloc`, `gpu.Memcpy`, `gpu.DeviceSynchronize`, streams, events, `gpu.GetDeviceProperties`… Code written against `gpu.*` and `HybRunner.Create(flavor)` runs on any GPU backend. `gpu` picks its backend from the `HYBRIDIZER_GPU_RUNTIME` environment variable (`cuda`, `hip` or `metal`), else Metal on macOS and CUDA elsewhere:

```bash
HYBRIDIZER_GPU_RUNTIME=hip dotnet run
```

The HIP-specific API (the ROCm runtime) is in `hip.*`, as the CUDA one is in `cuda.*`. CUDA and HIP runners can live in the same process: each `HybRunner` carries its own runtime (`HybRunner.Runtime`).

### Runtime packages

| Package | Contents |
|---|---|
| `Hybridizer.Runtime` | Attributes, kernel types, `HybRunner`, marshalling, the common `gpu.*` API |
| `Hybridizer.Backends.HIP` | AMD GPUs: `hip.*` (ROCm) |
| `Hybridizer.Runtime.CUDAImports` | Compatibility facade: the former all-in-one package, forwards to the assemblies above |

`HybRunner.Create(HybridizerFlavor.HIP)` (or `HybRunner.HIP()`) finds the backend in the loaded assemblies, or loads `Hybridizer.Backends.HIP` from the application directory; when it is missing, the error names the package to add.

## Building the early-access toolchain

Until the HIP backend is published, build the runtime and the transcoder of the early-access sources into one directory:

```bash
SUITE=path/to/hybridizer-software-suite   # the early-access sources
DIR=$PWD/hybridizer-build
dotnet build $SUITE/Hybridizer/Runtime/CUDAImports/src/Hybridizer.Runtime.CUDAImports.csproj \
  -c Release -property:Platform=x64 -p:PlatformTarget=AnyCPU -p:VERSION=3.7.0.0 -o $DIR
dotnet build $SUITE/Hybridizer.Application/Hybridizer.Application.csproj \
  -c Release -property:Platform=x64 -p:PlatformTarget=AnyCPU -p:MyConstants=HYBRIDIZER_MAIN -o $DIR
```

The suite's `makefiles/Makefile` has `generate-tests-hip`, `compile-tests-hip` and `run-tests-hip` recipes (`HIP_OFFLOAD_ARCH`, `HIP_COMPILE_FLAGS`) that show the full chain on the test suite.

## Differences with CUDA

What works on CUDA but not (yet) on HIP, as of the last feature-matrix run (2026-11-25, ROCm 7.2.4, gfx1200):

- **Cooperative groups** (tiles, `coalesced_group`, `grid.sync()`): the header is only included for CUDA, so they do not compile.
- **Warp intrinsics** `__shfl_*_sync`, `__ballot_sync`: HIP takes 64-bit masks; an intrinsic declared with a 32-bit mask, as for CUDA, does not compile.
- **`new T[n]` in device code**: `hybridizer::HeapAllocator` is missing from the HIP header.
- **`ResidentArray`** loads `libcudart` and fails.
- **Block reduction in shared memory** returns 0 in the feature-matrix probe.
- **`try`/`catch` and `throw`** do not compile.
- **`half2`**: the header includes `cuda_fp16.h`, which ROCm does not have.
- Floating point: like CUDA, `a * b + c` is contracted into a fused multiply-add, a few ulps from .NET.

The full matrix is on the [Known Limitations](../reference/known-limitations) page.

## Next Steps

- [Metal Backend](./metal) — Apple GPUs
- [Platforms Overview](./overview) — All flavors
- [Known Limitations](../reference/known-limitations) — What each backend supports
