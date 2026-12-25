# J-Lens Studio

A full-stack local **Jacobian Lens (J-Lens)** & **Global Workspace** workbench built with **Vanilla TypeScript + HTML5 Canvas** (zero React) and **Python FastAPI + PyTorch / `jlens`**.

![J-Lens Studio Mind Map](docs/screenshots/mind-map.png)

## Screenshots

| Mind Map (Causal Storyboard) | Bridge Why (Concept Radar & MLP Key-Value Neurons) |
| --- | --- |
| ![Mind Map](docs/screenshots/mind-map.png) | ![Bridge Why](docs/screenshots/bridge-why.png) |

| Rivers (Residual Stream Flow & Attention Routing) | Superposition (2D Constructive Interference Walk) |
| --- | --- |
| ![Rivers](docs/screenshots/rivers.png) | ![Superposition](docs/screenshots/superposition.png) |

## Highlights
- **10+ Interactive Interpretability Modes**:
  - **Mind Map & Cinema**: Plain-English causal storyboards with real GPU knockout verification (`✓ Verify Causality`), What-If Ghost Diff, Clue Rewriting, and Patchscopes.
  - **Bridge Why & Superposition**: Inspect individual MLP Key-Value neurons, non-sink attention heads, and 2D superposition vector walks explaining *how* intermediate concepts emerge.
  - **Tug-of-War, Lookahead & Manifold 3D**: Logit-diff competition between two tokens, multi-step lookahead planning arcs, and 3D PCA residual sweeps.
  - **Rivers, Grid & J-Space 2D**: Full residual-stream flow ribbons, `Shift+Drag` Surgical Lasso interventions, and 2D J-Space geometry.
  - **Chat X-Ray & Self-Reflection**: Multi-turn chat with per-word confidence heatmaps, runner-up forking, Section Mind Maps, and Blind vs. J-Space Mirror self-reflection.
- **Lens Morph Slider (`Logit Lens` ↔ `J-Lens`)**: Smoothly scrub between raw Logit Lens and Jacobian-transported J-Lens to see mid-layer noise snap into coherent thoughts.
- **Surgical Intervention Pins**:
  - Operations: **Concept Swap**, **Boost**, **Suppress**, **Ablate (Project Out)**, and **Clamp**
  - Target any `(layer_start..layer_end, pos_start..pos_end)` span and subspace (`J-Space`, `Orthogonal`, `Full`)
  - Stack multiple pins, toggle individually, adjust strength $\alpha$, and view live **Causal Ripple $\Delta$** directly on the canvas and next-token output diff.
- **Local Model Discovery**: Scans Hugging Face cache, LM Studio, Unsloth, ComfyUI, or custom folders, plus quick-load presets for small open models with pre-fitted lenses on `neuronpedia/jacobian-lens`.

## Quick Start
On Windows:
```powershell
.\start.ps1
```
Or manually on any OS:
```bash
# Backend (port 8765)
cd backend && python -m uvicorn main:app --host 127.0.0.1 --port 8765 --reload

# Frontend (port 5173)
cd frontend && npm install && npm run dev
```
Then open `http://localhost:5173`.

## Enabling Live Local GPU Inference (`torch` + `jlens`)
The workbench launches immediately in **Interactive Demo Mode** (no GPU required). To run live models on a local NVIDIA CUDA GPU (or CPU for tiny models like GPT-2):
```bash
# Install PyTorch (choose the CUDA wheel matching your GPU from https://pytorch.org)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install transformers accelerate safetensors
pip install git+https://github.com/anthropics/jacobian-lens
```
Then open the **Models** tab in the right drawer to load `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen3-4B`, `Qwen/Qwen3.5-0.8B`, `google/gemma-2-2b`, `openai-community/gpt2`, or scan your local model folders.
