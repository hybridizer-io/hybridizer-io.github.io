---
id: metal
title: Metal Backend (Apple GPUs)
description: Targeting Apple Silicon GPUs with the Hybridizer METAL flavor. Available in early access.
keywords: [Hybridizer, Metal, Apple, Apple Silicon, M1, M5, macOS, MSL, GPU]
---

# Metal Backend (Apple GPUs)

The **METAL** flavor runs your C# kernels on the GPU of Apple Silicon Macs. The transcoder writes the kernels in the Metal Shading Language (MSL) and a small host-side wrapper; the wrapper is compiled with `clang++` into a satellite `.dylib` that embeds the MSL source, which the Metal runtime compiles at the first launch of each kernel. No Metal toolchain is needed — only the Xcode command line tools.

:::caution Early access
The Metal backend of the C# toolchain is available in early access. No published
`Hybridizer.Runtime.CUDAImports` package has it yet, and the Essentials (BASIC) transcoder shipped by the
`hybridizer` dotnet tool does not handle METAL: early-access users build the transcoder and the runtime from the
sources they receive (see [Building the early-access toolchain](#building-the-early-access-toolchain)).

For Python, Metal is already available in the published package: see [Hybridizer Python](../python/overview).
:::

## Requirements

| | |
|---|---|
| Hardware | Apple Silicon, M1 or later (GPU family Apple7, Metal 3: arrays are passed as GPU addresses) |
| OS | macOS 15 or later (residency sets, and kernel logging through `os_log`) |
| Virtual machines | **Not supported**: a VM (Tart, Anka, UTM, Parallels, GitHub-hosted runners) sees a paravirtual GPU without Metal 3 |
| Toolchain | Xcode command line tools (`clang++`), .NET 8 SDK, `brew install libomp` |
| To build the runtime | The [metal-cpp](https://developer.apple.com/metal/cpp/) headers, in `/opt/homebrew/include/metal_cpp` or `METAL_CPP` |

## How it works

```mermaid
flowchart LR
    A[C# assembly] -->|Hybridizer --flavors METAL| B[MSL kernels + host wrappers]
    B -->|clang++ build-satellite.sh| C[MyApp_METAL.dylib<br/>MSL embedded]
    C -->|HybRunner.Metal| D[libhyb_metal_rt.dylib]
    D -->|compiles MSL at first launch| E[Apple GPU]
```

- **Satellite**: `<Name>_METAL.dylib`, the host side of the kernels, with their MSL embedded.
- **Runtime**: `libhyb_metal_rt.dylib`, built with the `Hybridizer.Backends.METAL` package from metal-cpp. It must sit next to the program.
- **JIT**: the MSL is compiled by the Metal runtime the first time a kernel is launched.

## Building the early-access toolchain

Build the runtime and the transcoder of the early-access sources into one directory, on the Mac:

```bash
SUITE=path/to/hybridizer-software-suite   # the early-access sources
DIR=$PWD/hybridizer-build
export METAL_CPP=$($SUITE/Transcoder.Metal/ci/get-metal-cpp.sh)   # fetches the pinned metal-cpp
dotnet build $SUITE/Hybridizer/Runtime/CUDAImports/src/Hybridizer.Runtime.CUDAImports.csproj \
  -c Release -property:Platform=x64 -p:PlatformTarget=AnyCPU -p:VERSION=3.7.0.0 -o $DIR
dotnet build $SUITE/Hybridizer.Application/Hybridizer.Application.csproj \
  -c Release -property:Platform=x64 -p:PlatformTarget=AnyCPU -p:MyConstants=HYBRIDIZER_MAIN -o $DIR
export HybridizerDir=$DIR
```

`$DIR` then holds the runtime assemblies, the transcoder (`Hybridizer.Application.dll`), `libhyb_metal_rt.dylib` and `native/build-satellite.sh`.

## Generating and compiling

```bash
dotnet $HybridizerDir/Hybridizer.Application.dll \
  --dll-fullpaths "bin/Hybridizer.Runtime.CUDAImports.dll;bin/MyApp.dll" \
  --generate-line-info --use-function-pointers \
  --working-directory generated-sources \
  --flavors METAL --builtins "hybridizer.metal.builtins"

bash $HybridizerDir/native/build-satellite.sh generated-sources bin/MyApp_METAL.dylib $HybridizerDir
```

### MSBuild integration

The early-access version of [hybridizer-basic-samples](https://github.com/hybridizer-io/hybridizer-basic-samples) wires these two steps into MSBuild: on macOS, `HybridizerFlavor` defaults to `METAL`, and `src/Hybridizer.Metal.targets` transcodes the project after the build and writes the satellite next to the program. You can reuse it in your own projects:

| Property | Role |
|---|---|
| `HybridizerFlavor` | `METAL` (default on macOS) or `CUDA` |
| `HybridizerDir` | The build of the suite described above (required) |
| `HybridizerAssemblies` | Extra assemblies to transcode with the project |
| `HybridizerOptions` | Extra transcoder options (e.g. `--use-hybrid-arrays`) |
| `HybridizerBuiltins` | Extra builtins files |
| `HybridizerMetal=false` | Leaves out a project that only runs on CUDA |

```bash
cd hybridizer-basic-samples/src/1.Simple/HelloWorld
HybridizerDir=$DIR dotnet run
```

## Running

The program is the same as for CUDA; only the runner changes. Use the common `gpu.*` API rather than `cuda.*` so the same code runs on CUDA, HIP and Metal:

```csharp
using Hybridizer.Runtime.CUDAImports;

class Program
{
    [EntryPoint]
    public static void Run(int n, double[] a, [In] double[] b)
    {
        Parallel.For(0, n, i => { a[i] += b[i]; });
    }

    static void Main()
    {
        int n = 1 << 24;
        double[] a = new double[n], b = new double[n];

        gpu.GetDeviceProperties(out gpuDeviceProp prop, 0);
        HybRunner runner = HybRunner.Metal("MyApp_METAL.dylib")
                                    .SetDistrib(prop.multiProcessorCount * 16, 128);
        dynamic wrapped = runner.Wrap(new Program());
        wrapped.Run(n, a, b);
        gpu.Check(gpu.DeviceSynchronize());
    }
}
```

On macOS, `gpu.*` uses Metal by default; `HYBRIDIZER_GPU_RUNTIME=metal` makes it explicit.

## What is different on Apple GPUs

### `double` is computed in software

Apple GPUs have no FP64 unit. `double` is implemented in software, **IEEE-754 binary64 to the bit** — results are identical to .NET, unlike CUDA and HIP where fused multiply-adds give a few ulps of difference. The price is speed: arithmetic-bound `double` kernels are much slower than with `float`. Memory-bound kernels barely notice. Use `float` (and `MathF.*`, which the Metal builtins translate) where single precision is acceptable.

### Launches are asynchronous, even on the null stream

On Metal, a launch returns before its kernel is done, on the null stream too (the CUDA wrappers wait there). Whatever reads the results waits for them: a copy back (`gpu.Memcpy`, `RefreshHost`), the managed arrays a wrapped call brings back before it returns, `gpu.DeviceSynchronize()`.

- A time measured around launches alone is the time to *launch* them. Synchronize before stopping the clock.
- `HYB_METAL_LAUNCH_BLOCKING=1` makes each launch wait for its kernel, as `CUDA_LAUNCH_BLOCKING=1` does.

### Unified memory, zero copy

Host memory from `gpu.HostAlloc`, or registered with `gpu.HostRegister` and `gpuHostRegisterMapped` (a pinned array), is read and written by kernels in place, through the pointer `gpu.HostGetDevicePointer` returns: no copy.

### Printing

`Console.Out.Write(format, args)` in a kernel goes through `os_log` (macOS 15 and later). `Console.WriteLine(format, args)` is not supported on any backend.

## Limitations

As of the last feature-matrix run (2026-11-25, Apple M5 Pro):

- No `char` parameters, no 64-bit thread indices (`threadIdxX64`…), no `StackArray<T>`, no `fixed` buffers.
- No 64-bit atomics: `Interlocked` on `long`, `atomicAdd` on `double`.
- No grid-wide synchronization (`grid.sync()`): Metal has no cooperative launch.
- No exceptions: `try`/`catch` needs `goto`, which MSL does not have.
- `clock64()` returns a constant: MSL has no cycle counter.
- Recursion: MSL has none. The compiler resolves a recursion it can bound; a deeper one may not compile.
- CUDA-only features are not available: tensor cores (WMMA), CUDA surfaces and OpenGL interop, CUB.

Of the basic samples, 28 of 29 run on the GPU and check their results against C#. CUDA only: WmmaGemm (tensor cores), Mandelbulb (surfaces, OpenGL), tiny-llama (CUB), the NBody window. Not ported yet: Malloc (allocation in a kernel) and SimpleMetadataDecorator (arrays of objects, strings).

On the other hand, Metal handles some constructs the CUDA and HIP builtins do not: `MathF.*`, `Math.Tan` / `Atan2` / `Log10`, `Interlocked.*` on `int`, delegates passed to device functions, `coalesced_group`.

See [Known Limitations](../reference/known-limitations) for the full matrix.

## Next Steps

- [HIP Backend](./hip) — AMD GPUs
- [Hybridizer Python on Metal](../python/backends#metal-and-precision) — the Python side
- [Known Limitations](../reference/known-limitations)
