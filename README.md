# J-Lens Studio

A full-stack local **Jacobian Lens (J-Lens)** & **Global Workspace** workbench built with **Vanilla TypeScript + HTML5 Canvas** (zero React) and **Python FastAPI + PyTorch / `jlens`**.

## Highlights
- **Unified Global Workspace Flow Canvas**: Traces verbalizable concepts upward across layers and rightward across token positions via smooth flow ribbons and attention arcs, with a per-layer J-Space energy rail.
- **Lens Morph Slider (`Logit Lens` ↔ `J-Lens`)**: Smoothly scrub between raw Logit Lens and Jacobian-transported J-Lens to see mid-layer noise snap into coherent thoughts.
- **Surgical Intervention Pins (More Control Than Neuronpedia)**:
  - Operations: **Concept Swap**, **Boost**, **Suppress**, **Ablate (Project Out)**, and **Clamp**
  - Target any `(layer_start..layer_end, pos_start..pos_end)` span and subspace (`J-Space`, `Orthogonal`, `Full`)
  - Stack multiple pins, toggle individually, adjust strength $\alpha$, and view live **Causal Ripple $\Delta$** directly on the flow canvas and next-token output diff.
- **Local Model Discovery**: Scans Hugging Face cache, Unsloth Studio, ComfyUI, or custom folders, plus quick-load presets for tiny models with pre-fitted lenses on `neuronpedia/jacobian-lens`.

## Quick Start
```powershell
.\start.ps1
```
Then open `http://localhost:5173`.

## Enabling Live RTX 4090 GPU Inference (`torch` + `jlens`)
The workbench launches immediately in **Interactive Demo Mode**. To run live models on your NVIDIA GPU:
```powershell
backend\.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cu124
backend\.venv\Scripts\pip.exe install transformers accelerate safetensors
backend\.venv\Scripts\pip.exe install git+https://github.com/anthropics/jacobian-lens
```
Then open the **Models** tab in the right drawer to load `Qwen/Qwen2.5-0.5B-Instruct`, `google/gemma-2-2b`, or scan your local ComfyUI / Unsloth Studio model folders.
