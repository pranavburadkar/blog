+++
title = "Uses — Lab Rig & Stack"
description = "Hardware, AI/ML frameworks, 3D simulation tools, and developer workflow powering Pranav's engineering lab."
date = "2026-12-03"
+++

Everything I rely on day-to-day to train models, build 3D simulation extensions, run local inference pipelines, and publish technical guides. My guiding rule is **zero-cost local iteration on bare-metal GPU compute**, graduating cleanly to lean serverless endpoints in production.

## Local AI Compute & Hardware

<div class="uses-grid">
  <div class="uses-card">
    <h3>Ubuntu Linux AI Workstation</h3>
    <p>Primary bare-metal development host running Ubuntu Linux with native NVIDIA CUDA toolkits, Docker containers, and local Redis/Postgres services for low-latency experimentation.</p>
  </div>
  <div class="uses-card">
    <h3>NVIDIA RTX 5090</h3>
    <p>Local GPU workhorse powering LoRA and QLoRA fine-tuning runs, <code>FP16</code>/<code>BF16</code> mixed-precision experiments, and real-time OpenUSD viewport rendering without cloud burn.</p>
  </div>
  <div class="uses-card">
    <h3>Ollama Local Inference</h3>
    <p>Zero-cost local model serving for development loops—running <code>phi3:mini</code> for structured JSON pipelines, <code>bge-m3</code> for 768-dim semantic embeddings, and quantized Llama 3.3 checkpoints.</p>
  </div>
</div>

## AI / ML & Data Stack

<div class="uses-grid">
  <div class="uses-card">
    <h3>PyTorch &amp; Hugging Face</h3>
    <p>Core training and research stack leveraging <code>torch.cuda.amp</code>, <code>transformers</code>, and <code>PEFT</code> for parameter-efficient fine-tuning of Llama 3 and vision architectures.</p>
  </div>
  <div class="uses-card">
    <h3>vLLM &amp; llama.cpp</h3>
    <p>High-throughput LLM inference engines supporting continuous batching, PagedAttention, and quantized weights (<code>GGUF</code>, <code>AWQ</code>, <code>GPTQ</code>), paired with OpenAI-compatible serverless APIs like Groq in production.</p>
  </div>
  <div class="uses-card">
    <h3>PostgreSQL + pgvector</h3>
    <p>Unified relational and vector storage engine powering cosine-similarity news clustering and coalesced human-in-the-loop audit overrides in <a href="/posts/thebulletin-ai/">TheBulletin AI</a>.</p>
  </div>
  <div class="uses-card">
    <h3>Redis Streams &amp; FastAPI</h3>
    <p>Decoupled producer-consumer event pipelines with UUID correlation tracing, schema-validated ingestion workers, and async Python API gateways backed by SQLAlchemy.</p>
  </div>
</div>

## Computer Vision, Robotics & Spatial 3D

<div class="uses-grid">
  <div class="uses-card">
    <h3>NVIDIA Omniverse Kit SDK &amp; OpenUSD</h3>
    <p>Modular <code>.kit</code> application architecture, custom Python extensions (<code>omni.ui</code>, <code>omni.usd</code>, <code>omni.kit.commands</code>), and photorealistic digital-twin scenes.</p>
  </div>
  <div class="uses-card">
    <h3>ROS, Gazebo &amp; Isaac Sim</h3>
    <p>Robotics middleware and physics-accurate simulation environments for path planning, sensor modeling, and multi-agent reinforcement learning.</p>
  </div>
  <div class="uses-card">
    <h3>C++, CUDA &amp; OpenCV</h3>
    <p>Performance-critical vision pipelines combining custom CUDA preprocessing kernels, TensorRT edge acceleration, and real-time YOLO multi-object tracking.</p>
  </div>
</div>

## Developer Environment & Publishing

<div class="uses-grid">
  <div class="uses-card">
    <h3>Linux Terminal Workflow</h3>
    <p>Keyboard-driven shell workflow centered around Git, isolated Python environments, structured JSON log inspection, and reproducible CLI automation.</p>
  </div>
  <div class="uses-card">
    <h3>Hugo &amp; Tensor-Lab Theme</h3>
    <p>Static site generation powered by Hugo and this bespoke <code>tensor-lab</code> theme—crafted with modern CSS cascade layers, native <code>light-dark()</code> tokens, and zero-framework ES modules.</p>
  </div>
  <div class="uses-card">
    <h3>GitHub Actions CI/CD</h3>
    <p>Automated static builds, asset pipelines, and continuous deployment to GitHub Pages on every push to <code>main</code>.</p>
  </div>
  <div class="uses-card">
    <h3>KaTeX &amp; Mermaid</h3>
    <p>Fast client-side LaTeX math typesetting for deep learning derivations and theme-synchronized Mermaid architecture diagrams authored directly in Markdown.</p>
  </div>
</div>

---

Curious what I am currently building with this rig? Check out [/now/](/now/) or explore the [shipped projects](/projects/).
