---
id: known-limitations
title: Known Limitations
description: What each Hybridizer backend supports today — C# on OMP, CUDA, HIP and Metal, and Hybridizer Python — with known bugs and gaps.
keywords: [Hybridizer, limitations, feature matrix, CUDA, HIP, Metal, OMP, Python, bugs]
---

# Known Limitations

This page lists what is known **not** to work today. It is updated from the automated feature matrix of the C# toolchain.

:::info Status of the backends
- **C# — CUDA, OMP, AVX**: released.
- **C# — HIP and Metal**: early access. Not yet in a published package.
- **Python — CUDA, HIP, Metal, python**: released on PyPI as [`hybridizer-python`](https://pypi.org/project/hybridizer-python/).
:::

These limitations apply only to the code that is transformed into device code. Host code has no such restrictions.

## C#: feature matrix

Each line is a probe: a kernel that runs on the backend and whose result is checked against the same C# on the CPU, so ✅ means a verified result, not only code that compiles. Probes are transcoded with `--use-function-pointers` and the builtins of their flavor.

| | Where | When |
|---|---|---|
| OMP | Linux x86_64, clang 18.1.3 | 2026-11-25 |
| CUDA | NVIDIA GeForce RTX 3060 Ti, CUDA 13.0 | 2026-11-25 |
| HIP | AMD Radeon (gfx1200), ROCm 7.2.4 | 2026-11-25 |
| Metal | Apple M5 Pro, macOS 27.2.1 | 2026-11-25 |

**Legend:** ✅ verified · ≈ correct within a few ulps (fused multiply-add) · ⚠️ runs, wrong result · ❌ generated code does not compile · 💥 fails or crashes at run time · — not applicable

### Language and types

| Feature | OMP | CUDA | HIP | Metal |
|---|---|---|---|---|
| Simple kernel, grid-stride loop | ✅ | ✅ | ✅ | ✅ |
| `double` arithmetic, bit for bit | ✅ | ≈ | ≈ | ✅ |
| Control flow (`switch`, `break`, `continue`, `while`) | ✅ | ✅ | ✅ | ✅ |
| Device functions, nested static classes | ✅ | ✅ | ✅ | ✅ |
| Instance kernel (fields of the object) | ✅ | ✅ | ✅ | ✅ |
| Recursion | ✅ | ✅ | ✅ | ✅ |
| Constant memory (`[HybridConstant]`) | ✅ | ✅ | ✅ | ✅ |
| `bool`, `enum`, `byte`, `short` parameters | ✅ | ✅ | ✅ | ✅ |
| `char` parameter | ❌ | ✅ | ✅ | ❌ |
| `string` parameter | ❌ | ❌ | ❌ | ❌ |
| `Console.Out.Write(format, args)` | ✅ | ✅ | ✅ | ✅ |
| `Console.WriteLine(format, args)` | ❌ | ❌ | ❌ | ❌ |
| 2D grid (`threadIdx.y`…) | — | ✅ | ✅ | ✅ |
| 64-bit indices (`threadIdxX64`…) | ✅ | ✅ | ✅ | ❌ |
| `clock64()` advances | ❌ | ✅ | ✅ | ⚠️ |
| `long`/`ulong` arithmetic | ✅ | ✅ | ✅ | ✅ |
| `ulong` division of a converted negative `long` | ⚠️ | ⚠️ | ⚠️ | ⚠️ |
| `Nullable<T>` | ❌ | ❌ | ❌ | ❌ |
| `DateTime` | ❌ | ❌ | ❌ | ❌ |

### Math

| Feature | OMP | CUDA | HIP | Metal |
|---|---|---|---|---|
| `MathF.*` (float) | ❌ | ❌ | ❌ | ✅ |
| `Math.*` double (sin, cos, exp, log, pow, atan, tanh, sinh) | ✅ | ✅ | ✅ | ✅ |
| `Math.Tan`, `Math.Atan2`, `Math.Log10` | ❌ | ❌ | ❌ | ✅ |
| `Math.Asinh`, `Acosh`, `Atanh`, `Cbrt`, `Log2` | ❌ | ❌ | ❌ | ❌ |
| `half2` | ❌ | ❌ | ❌ | ❌ |

### Arrays and memory

| Feature | OMP | CUDA | HIP | Metal |
|---|---|---|---|---|
| Arrays of arrays (`double[][]`) | ✅ | ✅ | ✅ | ✅ |
| 2D arrays (`double[,]`), without `--use-hybrid-arrays` | ❌ | ❌ | ❌ | ❌ |
| 2D arrays, with `--use-hybrid-arrays` | 💥 | ✅ | ✅ | ✅ |
| Array of 4-byte structs | 💥 | 💥 | 💥 | 💥 |
| Array of 8-byte structs | ✅ | ✅ | ✅ | ✅ |
| Array of 12-byte structs | ⚠️ | 💥 | ⚠️ | ⚠️ |
| Struct methods, struct passed by `ref` | ✅ | ✅ | ✅ | ✅ |
| `ref` to an array element | ✅ | ✅ | ✅ | ✅ |
| `fixed` buffer in a struct | ⚠️ | ✅ | ✅ | ❌ |
| `new T[n]` in device code (n constant or variable) | ❌ | ✅ | ❌ | ✅ |
| `StackArray<T>` | ✅ | ✅ | ✅ | ❌ |
| `float4`, `double2`, `int2` parameters and arithmetic | ❌ | ✅ | ✅ | ✅ |
| `ResidentArray` | ⚠️ | ✅ | 💥 | ✅ |

### Objects and delegates

| Feature | OMP | CUDA | HIP | Metal |
|---|---|---|---|---|
| Virtual and abstract methods | ✅ | ✅ | ✅ | ✅ |
| Inherited method, not overridden | ✅ | ✅ | ✅ | ✅ |
| Calls through an interface | ✅ | ✅ | ✅ | ✅ |
| Array of objects, `is` and `as` | ✅ | ✅ | ✅ | ✅ |
| `is` on a hierarchy without virtual methods | 💥 | ❌ | ❌ | ❌ |
| Generic method, generic class parameter | 💥 | 💥 | 💥 | 💥 |
| Generic method with an interface constraint | 💥 | 💥 | 💥 | 💥 |
| Delegate passed to a device function | ❌ | ❌ | ❌ | ✅ |
| Lambda capturing a variable, in a local `Func` | ⚠️ | ⚠️ | ⚠️ | ❌ |
| `Parallel.For` | ✅ | ✅ | ✅ | ✅ |

### Parallelism

| Feature | OMP | CUDA | HIP | Metal |
|---|---|---|---|---|
| Shared memory and `__syncthreads` | — | ✅ | ⚠️ | ✅ |
| `Interlocked.*` on `int` | ❌ | ❌ | ❌ | ✅ |
| `Interlocked.Add` on `long` | ❌ | ❌ | ❌ | ❌ |
| `atomicAdd` on `float` (user intrinsic) | ⚠️ | ✅ | ✅ | ✅ |
| `atomicAdd` on `double` (user intrinsic) | ⚠️ | ✅ | ✅ | ❌ |
| Cooperative groups: tiles, shuffles, ballot | — | ✅ | ❌ | ✅ |
| `__shfl_*_sync`, `__ballot_sync`, `__popc` | — | ✅ | ❌ | ✅ |
| Cooperative groups: `coalesced_group` | — | ❌ | ❌ | ✅ |
| Grid-wide synchronization (`grid.sync`) | — | ✅ | ❌ | ❌ |
| Streams | — | ✅ | ✅ | ✅ |

### Exceptions

| Feature | OMP | CUDA | HIP | Metal |
|---|---|---|---|---|
| `try`/`catch` | 💥 | ⚠️ | ❌ | ❌ |
| `throw` reported to the host | ❌ | ❌ | ❌ | ❌ |

**Totals:** OMP 22/61 verified (7 not applicable) · CUDA 39/61 · HIP 32/61 · Metal 37/61.

## C#: known bugs on every backend

1. **Structs whose size is not a multiple of 8 bytes.** The generated code pads every struct to a multiple of 8 bytes, while .NET lays out array elements at their natural size: the device reads and writes the wrong elements, and the copy back fails or crashes. 8-byte structs are fine. *Workaround:* pad your structs to a multiple of 8 bytes.
2. **`ulong` division of a converted negative `long`.** `(ulong)a / (ulong)b` with `a` negative gives the signed division.
3. **A lambda capturing a variable, stored in a local `Func`.** The captured value is lost (the lambda sees 0) on OMP, CUDA and HIP; on Metal the code does not compile. *Workaround:* pass the value as a parameter.
4. **Generic methods called from a kernel** are not generated (`EnrichMethodDependencyGraph failed`), and calling the kernel fails for want of an entry point. Generic *types* are supported.
5. **A delegate passed to a device function** does not compile on OMP, CUDA and HIP (it does on Metal).
6. **CUDA cooperative groups**: a `coalesced_group` created in a branch does not compile (`transfer of control bypasses initialization`). Tiles and grid synchronization work.

### Not supported anywhere

`string` parameters, `Console.WriteLine(format, args)` (use `Console.Out.Write(format, args)`), `Nullable<T>`, `DateTime`, `half2`, 2D arrays without `--use-hybrid-arrays`, `is` on a hierarchy without virtual methods (only classes with virtual methods get a type id), exceptions reported to the host, and `Math.Asinh` / `Acosh` / `Atanh` / `Cbrt` / `Log2`.

Also, in device code: allocating class instances, `lock` regions, and `foreach` (it relies on `try`/`finally` and heap operations).

### Missing builtins on OMP, CUDA and HIP

`MathF.*`, `System.Threading.Interlocked.*`, `Math.Tan`, `Math.Atan2` and `Math.Log10` are missing from `hybridizer.c.builtins` and `hybridizer.cuda.builtins`: a kernel calling them is not generated. The Metal builtins have them. *Workaround:* use the `Math` double equivalents, or declare your own intrinsic (e.g. `[IntrinsicFunction("tanf")]`, or `atomicAdd`).

## C#: per-backend gaps

### HIP

Early access. See also [HIP Backend](../platforms/hip).

- Cooperative groups (tiles, coalesced groups, grid synchronization) do not compile: the header is included for CUDA only.
- `__shfl_*_sync` and `__ballot_sync` take 64-bit masks on HIP: an intrinsic declared with a 32-bit mask, as for CUDA, does not compile.
- `new T[n]` in device code: `hybridizer::HeapAllocator` is missing from the HIP header.
- `ResidentArray` loads `libcudart` and fails.
- The shared-memory block sum probe returns 0.
- `try`/`catch` and `throw` do not compile; `half2` needs `cuda_fp16.h`.
- Device `printf` needs PCIe atomics with the default hostcall mechanism; compile with `-mprintf-kind=buffered` on a GPU behind a chipset port.
- No MSBuild integration yet: generate with `--flavors HIP` and compile with `hipcc`.

### Metal

Early access. See also [Metal Backend](../platforms/metal).

- No `char` parameter, no 64-bit thread indices, no `StackArray<T>`, no `fixed` buffers.
- `clock64()` returns a constant: MSL has no cycle counter.
- No 64-bit atomics (`Interlocked` on `long`, `atomicAdd` on `double`).
- No grid synchronization: Metal has no cooperative launch.
- No exceptions: `try`/`catch` needs `goto`, which MSL does not have.
- Recursion passes the probe because the compiler resolves a bounded recursion; MSL has no recursion, so a deeper one may not compile.
- `double` is emulated in software: exact, but much slower than `float`.
- Launches are asynchronous even on the null stream: synchronize before timing or reading device memory directly.
- Requires Apple Silicon (M1+), macOS 15+, and real hardware (no VM).
- CUDA-only features are unavailable: tensor cores, CUDA surfaces and OpenGL interop, CUB, the CUDA libraries (cuBLAS, cuFFT…).

### OMP

OMP has neither blocks nor warps: features that need the threads of a block to run together (2D grids, shared memory, cooperative groups, warp intrinsics, streams) are not applicable. Besides those, `new T[n]` does not compile, `atomicAdd` on `float` and `double` is not atomic, `fixed` buffers and `ResidentArray` read wrong values, and 2D hybrid arrays, `try`/`catch` and `is` on a hierarchy without virtual methods crash.

## Hybridizer Python

Hybridizer Python's limitations are listed with its documentation, which follows its releases: see [Known Limitations of Hybridizer Python](/python/limitations).
