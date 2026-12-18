---
id: index
title: Hybridizer Documentation
slug: /
---

# Hybridizer Documentation

**Hybridizer** is a compiler that transforms your C# code into high-performance GPU (CUDA) and CPU SIMD (AVX/NEON) code. Write once in C#, run everywhere — on GPU and CPU — with near-native performance.

## What's New

- **[Hybridizer Python](./python/overview)** — run ordinary Python functions as GPU kernels on numpy arrays, on NVIDIA (CUDA), AMD (HIP) and Apple (Metal) GPUs. `pip install hybridizer-python`, no GPU toolkit needed.
- **[HIP](./platforms/hip) and [Metal](./platforms/metal) backends for C#** *(early access)* — the same C# kernels on AMD GPUs with ROCm 7 and on Apple Silicon Macs.
- **[Known Limitations](./reference/known-limitations)** — a verified feature matrix of every backend.

## New to Hybridizer?

**In a hurry?** → [Install](./quickstart/install) then [Hello GPU](./quickstart/hello-gpu).

Or follow the full **Tutorials** path, from installation to advanced GPU patterns:

1. [**Setup & Installation**](./tutorials/setup) — Get your environment ready in 15 minutes
2. [**Your First Kernel**](./tutorials/first-kernel) — Write, build, and run a GPU kernel
3. [**Understanding the Result**](./tutorials/understanding-result) — Debug, verify, and optimize transfers
4. [**From CPU to GPU**](./tutorials/cpu-to-gpu) — Transform existing C# code for GPU
5. [**Working with Images**](./tutorials/working-with-images) — 2D kernels and stencil operations
6. [**Shared Memory & Reduction**](./tutorials/shared-memory-reduction) — The key GPU cooperative pattern

## Already Know the Basics?

- [**Concepts**](./overview/architecture) — Architecture, compilation pipeline, data marshalling
- [**Examples**](./examples/hello-world) — 9 complete working samples from the [GitHub repo](https://github.com/hybridizer-io/hybridizer-basic-samples)
- [**How-To Recipes**](./howto/port-existing-code) — Port code, optimize, manage memory
- [**Platforms**](./platforms/overview) — CUDA, HIP, Metal, OMP and vector backends
- [**Hybridizer Python**](./python/overview) — GPU kernels written in Python
- [**Reference**](./reference/attributes-and-annotations) — All attributes, CLI options, API index, [known limitations](./reference/known-limitations)
- [**Claude Plugin**](./claude-plugin/) — Migrate C# codebases to CUDA with AI assistance
