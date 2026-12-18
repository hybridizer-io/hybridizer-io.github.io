---
id: overview
title: Platforms & Flavors Overview
description: Overview of all output backends (flavors) supported by Hybridizer.
keywords: [Hybridizer, flavors, CUDA, HIP, Metal, OMP, AVX, NEON, POWER, backend]
---

# Platforms & Flavors Overview

The numerous outputs of the Hybridizer are called **Flavors**. Flavors define the language or jargon in which the Hybridizer outputs code. This output is then compiled using the appropriate compiler to generate machine code for the target architecture.

![Hybridizer Flavors](../images/flavors.png)

## Available Flavors

| Flavor | Target | Compiler | Best For |
|--------|--------|----------|----------|
| **CUDA** | NVIDIA GPUs | nvcc / NVRTC | Massive parallel throughput |
| **HIP** *(early access)* | AMD GPUs (ROCm 7) | hipcc | AMD Radeon / Instinct GPUs |
| **METAL** *(early access)* | Apple Silicon GPUs (macOS 15+) | clang++ + Metal runtime | Macs with M1 or later |
| **OMP** | Multi-core CPUs | gcc/clang with OpenMP | Portability, debugging |
| **AVX** | Intel/AMD CPUs | gcc/clang | High-perf CPU SIMD |
| **AVX512** | Intel Xeon/HPC | gcc/clang | Wide vector operations |
| **NEON** | ARM processors | gcc/clang | Embedded, mobile |
| **POWER** | IBM POWER | xlc/gcc | HPC systems |

:::caution HIP and METAL are in early access
The HIP and METAL flavors of the C# toolchain are available in early access: they are not in the published
NuGet packages or in the `hybridizer` dotnet tool yet.
[Hybridizer Python](../python/overview) already ships CUDA, HIP and Metal in its published package.
:::

## Choosing a Flavor

```mermaid
flowchart TD
    A[Start] --> B{Which GPU?}
    B -->|NVIDIA| C[Use CUDA Flavor]
    B -->|AMD| J[Use HIP Flavor]
    B -->|Apple Silicon| K[Use METAL Flavor]
    B -->|None| D{Need portability?}
    D -->|Yes| E[Use OMP Flavor]
    D -->|No| F{Target CPU?}
    F -->|Intel/AMD| G[Use AVX/AVX512]
    F -->|ARM| H[Use NEON]
    F -->|IBM| I[Use POWER]
```

## Flavor Details

### CUDA Flavor
For NVIDIA GPUs. Generates `.cu` files with `__device__` and `__global__` attributes. Best for massive parallel throughput.

→ [CUDA Backend Details](./cuda)

### HIP Flavor (early access)
For AMD GPUs with ROCm 7 on Linux. Generates HIP C++ (`hybridizer.all.hip.cpp`) compiled by `hipcc`. Same programming model and intrinsics as CUDA; run with `HybRunner.HIP(...)`.

→ [HIP Backend Details](./hip)

### METAL Flavor (early access)
For Apple Silicon GPUs on macOS 15+. Generates Metal Shading Language kernels embedded in a `.dylib` satellite; the Metal runtime compiles them at first launch. `double` is computed in software, bit-exact with .NET. Run with `HybRunner.Metal(...)`.

→ [Metal Backend Details](./metal)

### One program, several GPUs
The runtime offers a GPU API common to CUDA, HIP and Metal (`gpu.Malloc`, `gpu.Memcpy`, `gpu.DeviceSynchronize`, streams, events…) and `HybRunner.Create(flavor)`. Code written against them runs on any GPU backend; `HYBRIDIZER_GPU_RUNTIME` (`cuda`, `hip`, `metal`) selects the default.

### OMP Flavor
Plain C/C++ with OpenMP support. Useful for:
- **Testing**: Disambiguating issues between input code and flavor source-code generation
- **Portability**: Sequential fallback if compiled without OpenMP
- **Performance**: Optimizing compilers may generate better machine code than the JIT

→ [OMP Backend Details](./omp-cuda)

### Vector Flavors (AVX/NEON/POWER)
C++ code using a micro-library for vectorization. The implementation is specific to each hardware architecture, but the interface is common.

→ [Vector Backends Details](./vector-avx-neon)

## Next Steps

- [CUDA Backend](./cuda) — Deep dive into GPU targeting
- [HIP Backend](./hip) — AMD GPUs
- [Metal Backend](./metal) — Apple GPUs
- [Known Limitations](../reference/known-limitations) — What each backend supports
- [OMP Backend](./omp-cuda) — CPU multi-threading
- [Vector Backends](./vector-avx-neon) — SIMD on CPU
