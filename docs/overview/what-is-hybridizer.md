---
id: what-is-hybridizer
title: What is Hybridizer?
description: Overview of Hybridizer, how it operates, inputs, outputs, and supported platforms.
keywords: [Hybridizer, compiler, MSIL, CUDA, AVX, OMP, .NET]
---

# What is Hybridizer?

The aim of the Hybridizer is to let developers seamlessly use different hardware execution environments. It integrates in the compilation toolchain: from an intermediate language, it generates source code for different types of architectures. The Hybridizer abstracts the specific SDK and language features of processors, hence reducing the learning curve to many-core processor enablement.

## Hybridizer in Operation

The Hybridizer operates on **intermediate language** — code that has been compiled to be either executed by a virtual machine or compiled to machine code. The supported input intermediate languages are:

| Input Language | Description |
|----------------|-------------|
| **MSIL** | Microsoft Intermediate Language — the .NET platform |
| **LLVM-IR** | The intermediate representation of LLVM |
| **Python source** | Through [Hybridizer Python](../python/overview), which transcodes Python functions at run time |

Then, depending on the selected **Flavor** (see [Platforms & Flavors](/platforms/overview)), the Hybridizer generates source code with all the necessary annotations and code hints to make use of the specific features of each hardware architecture.

![Hybridizer Overview](../images/what-is-hybridizer.png)

From a single version of the source intermediate language, **several platforms may be targeted**.

## Key Concepts

- **Single-source**: Write idiomatic C#; Hybridizer compiles MSIL to native code.
- **Multiple backends**: CUDA kernels, HIP (AMD) and Metal (Apple) in early access, OpenMP, and vector backends (AVX/AVX512/NEON/POWER).
- **Performance**: Leverages backend-specific optimizations (e.g., SIMT on GPU, SIMD on CPU).
- **Interoperability**: Generated code is callable from your .NET host.

## Why Hybridizer?

| Benefit | Description |
|---------|-------------|
| **Speed** | GPU acceleration and vectorized CPU paths from one code base |
| **Productivity** | No need to manually rewrite kernels in C++/CUDA |
| **Portability** | Keep your .NET code; target diverse hardware |
| **Maintainability** | Fewer language boundaries; debug with line info support |
| **Trust** | Deterministic compilation pipeline, explicit attributes and annotations |

## Known Limitations

As of today, the following constructs are **not supported** within the code to be transformed:

- Allocating class instances (heap data)
- `string` type, `Nullable<T>`, `DateTime`
- Catching and throwing exceptions (only partially supported)
- `lock` regions
- `foreach` (as it uses `try/catch` and heap-related operations)
- Generic methods (generic types are supported)
- Arrays of structs whose size is not a multiple of 8 bytes
- Some combinations of generic types with vectorization (C++ targets such as AVX)

Support also varies by backend (recursion is not available on Metal, for instance). The full, verified matrix per backend is on the [Known Limitations](../reference/known-limitations) page.

:::note
These limitations only apply to the code that will be transformed to accelerator code. Your host code has no such restrictions.
:::

## Next Steps

- [Architecture Overview](./architecture) — Understand the end-to-end pipeline
- [Quickstart](../quickstart/install) — Get started in minutes
- [Programming Guide](../guide/concepts) — Learn core concepts
