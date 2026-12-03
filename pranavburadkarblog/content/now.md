+++
title = "Now"
description = "What Pranav Buradkar is currently researching, building, and writing about."
date = "2026-12-03"
+++

A live snapshot of what I am currently researching, shipping, and writing in the lab—inspired by the [/now page movement](https://nownownow.com/about).

*Last updated: December 2026*

## Active Research

- **LLM Inference & Training Optimization**: Investigating memory-bandwidth bottlenecks across [post-training quantization formats (GGUF, GPTQ, AWQ)](/posts/beginners-guide-to-llm-quantization/), [KV caching and continuous batching](/posts/understanding-llm-optimization/), and numerical stability in [FP16/BF16 mixed-precision training](/posts/mixed-precision-training/).
- **From Classical NLP to Modern Transformers**: Documenting the conceptual evolution from text cleansing and sparse TF-IDF matrices through dense embeddings, recurrent networks, Self-Attention, Vision Transformers, and BERT.
- **Multi-Agent RL in 3D Simulations**: Designing modular OpenUSD training arenas and physics-accurate robotics loops bridging PyTorch agents with NVIDIA Omniverse and Isaac Sim.

## Currently Shipping

- **TheBulletin AI (`veritas_aggregator`)**: Expanding the `pgvector` semantic search window to link standalone news events into multi-month **macro-narratives**, surfacing how framing and factual corroboration shift over time. Read the [system architecture deep dive](/posts/thebulletin-ai/).
- **NVIDIA Omniverse Kit SDK & `@omniverselab`**: Developing custom Python UI extensions (`omni.ui`, `omni.usd`), reusable `.kit` application blueprints, and hands-on 3D engineering walkthroughs on the [Omniverse Lab YouTube channel](https://www.youtube.com/@omniverselab) and in the [Omniverse Guides series](/series/omniverse-guides/).
- **Tensor-Lab Publishing Engine**: Shipping this zero-framework Hugo blog engine with live terminal telemetry, native command-palette search, and theme-synced KaTeX and Mermaid rendering. See the full hardware & software setup on [/uses/](/uses/).

## Writing Queue

- Finalizing and publishing the **7-Level NLP Evolution Roadmap**—a visual, ground-up guide from raw text preprocessing to Transformers and BERT.
- Publishing practical **local LLM inference benchmarks** measuring tokens/sec, VRAM footprint, and output quality across quantized checkpoints on my local RTX 5090 workstation.
- Adding the next installment in the [Omniverse Guides](/series/omniverse-guides/) track covering automated OpenUSD scene pipelines and headless microservices.

---

Want to compare notes on any of these tracks? Check out my [shipped systems](/projects/) or reach out via [/contact/](/contact/).
