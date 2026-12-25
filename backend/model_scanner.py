from __future__ import annotations

import os
from pathlib import Path
from typing import Any


# Curated tiny/small open models with verified pre-fitted lenses on neuronpedia/jacobian-lens
RECOMMENDED_MODELS: list[dict[str, Any]] = [
    {
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "label": "Qwen 2.5 1.5B — J++ Lens (Fastest starter, ~3.5 GB VRAM)",
        "vram_gb": 3.5,
        "lens_repo": "neuronpedia/jacobian-lens",
        "lens_filename": "qwen2.5-1.5b-it/jpp/Salesforce-wikitext/Qwen2.5-1.5B-Instruct_jpp_lens.pt",
        "lens_hint": "qwen2.5-1.5b-it-jpp",
    },
    {
        "model_id": "Qwen/Qwen3-4B",
        "label": "Qwen 3 4B — J++ Lens (Strongest reasoning, ~8.5 GB VRAM)",
        "vram_gb": 8.5,
        "lens_repo": "neuronpedia/jacobian-lens",
        "lens_filename": "qwen3-4b/jpp/Salesforce-wikitext/Qwen3-4B_jpp_lens.pt",
        "lens_hint": "qwen3-4b-jpp",
    },
    {
        "model_id": "Qwen/Qwen3.5-0.8B",
        "label": "Qwen 3.5 0.8B — J++ Lens (Ultra-fast, ~2 GB VRAM)",
        "vram_gb": 2.0,
        "lens_repo": "neuronpedia/jacobian-lens",
        "lens_filename": "qwen3.5-0.8b/jpp/Salesforce-wikitext/Qwen3.5-0.8B_jpp_lens.pt",
        "lens_hint": "qwen3.5-0.8b-jpp",
    },
    {
        "model_id": "google/gemma-2-2b",
        "label": "Gemma 2 2B — J-Lens (Classic benchmark, ~5.5 GB VRAM)",
        "vram_gb": 5.5,
        "lens_repo": "neuronpedia/jacobian-lens",
        "lens_filename": "gemma-2-2b/jlens/Salesforce-wikitext/gemma-2-2b_jacobian_lens.pt",
        "lens_hint": "gemma-2-2b",
    },
    {
        "model_id": "openai-community/gpt2",
        "label": "GPT-2 Small — J-Lens (124M, ~0.5 GB VRAM, float32)",
        "vram_gb": 0.5,
        "lens_repo": "neuronpedia/jacobian-lens",
        "lens_filename": "gpt2-small/jlens/Salesforce-wikitext/gpt2_jacobian_lens.pt",
        "lens_hint": "gpt2-small",
    },
]


def _default_search_roots() -> list[tuple[str, Path]]:
    home = Path.home()
    roots: list[tuple[str, Path]] = []

    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        roots.append(("HF_HOME", Path(hf_home) / "hub"))
    roots.append(("HuggingFace Cache", home / ".cache" / "huggingface" / "hub"))
    roots.append(("Unsloth Cache", home / ".cache" / "unsloth"))
    roots.append(("Unsloth Studio", home / "unsloth"))
    roots.append(("LM Studio", home / ".cache" / "lm-studio" / "models"))

    for drive in ["C:", "D:", "E:"]:
        for sub in [
            "ComfyUI/models/LLM",
            "ComfyUI/models/text_encoders",
            "ComfyUI_windows_portable/ComfyUI/models/LLM",
            "ComfyUI_windows_portable/ComfyUI/models/text_encoders",
            "Unsloth/models",
            "AI/models",
            "Models",
        ]:
            p = Path(f"{drive}/{sub}")
            roots.append((f"Local ({drive}/{sub})", p))
    return roots


def scan_local_models(extra_dirs: list[str] | None = None) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    roots = _default_search_roots()
    for d in extra_dirs or []:
        if d.strip():
            roots.insert(0, ("Custom", Path(d.strip())))

    for source_label, root in roots:
        try:
            if not root.exists() or not root.is_dir():
                continue
        except OSError:
            continue

        if root.name == "hub":
            try:
                for entry in root.iterdir():
                    if entry.is_dir() and entry.name.startswith("models--"):
                        parts = entry.name.split("--")[1:]
                        model_id = "/".join(parts)
                        snaps = entry / "snapshots"
                        if snaps.exists():
                            for snap in snaps.iterdir():
                                if (snap / "config.json").exists():
                                    key = str(snap.resolve())
                                    if key not in seen_paths:
                                        seen_paths.add(key)
                                        found.append({
                                            "model_id": model_id,
                                            "path": key,
                                            "source": source_label,
                                            "format": "hf-transformers",
                                        })
                                    break
            except OSError:
                continue
            continue

        try:
            for item in root.iterdir():
                if item.is_dir():
                    if (item / "config.json").exists():
                        key = str(item.resolve())
                        if key not in seen_paths:
                            seen_paths.add(key)
                            found.append({
                                "model_id": item.name,
                                "path": key,
                                "source": source_label,
                                "format": "hf-transformers",
                            })
                    else:
                        try:
                            for sub in item.iterdir():
                                if sub.is_dir() and (sub / "config.json").exists():
                                    key = str(sub.resolve())
                                    if key not in seen_paths:
                                        seen_paths.add(key)
                                        found.append({
                                            "model_id": f"{item.name}/{sub.name}",
                                            "path": key,
                                            "source": source_label,
                                            "format": "hf-transformers",
                                        })
                        except OSError:
                            pass
                elif item.is_file() and item.suffix.lower() in {".safetensors", ".gguf"}:
                    key = str(item.resolve())
                    if key not in seen_paths:
                        seen_paths.add(key)
                        found.append({
                            "model_id": item.stem,
                            "path": key,
                            "source": source_label,
                            "format": item.suffix.lower().lstrip("."),
                        })
        except OSError:
            continue

    return found
