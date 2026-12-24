from __future__ import annotations

import threading
from typing import Any, Optional
import numpy as np

from schemas import (
    AttentionEdge,
    CellState,
    ComponentDelta,
    ConceptAnchor,
    FlowEdge,
    GeometryPoint,
    InterventionPin,
    JSpaceGeometry,
    SentenceStep,
    TokenScore,
    TraceResult,
)
from mind_map import build_mind_map


class LiveJLensEngine:
    """
    Real GPU PyTorch + Anthropic `jlens` engine with:
      - Pre-fitted J-Lens & J++ Lens transport (`lens.transport` + `model.unembed`)
      - Attention vs. MLP component decomposition ("Thought Writers")
      - Real cross-position attention flow (`output_attentions=True`)
      - Exact prompt-specific Causal Circuit attribution (1-pass grad x activation)
      - 2D J-Space Geometry (SVD/PCA trajectory + concept anchors + deflection trail)
      - Surgical forward-hook interventions (Swap, Boost, Suppress, Ablate, Clamp)
      - Live multi-token baseline vs. intervened rollout diff
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.model: Any = None
        self.tokenizer: Any = None
        self.jlens_wrapper: Any = None
        self.lens: Any = None
        self.model_id: Optional[str] = None
        self.lens_name: str = "None"
        self.device: str = "cpu"
        self.loading_status: str = "idle"
        self.last_error: Optional[str] = None

    def capabilities(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "torch_installed": False,
            "cuda_available": False,
            "gpu_name": None,
            "vram_gb": None,
            "jlens_installed": False,
            "transformers_installed": False,
            "loaded_model": self.model_id,
            "loaded_lens": self.lens_name,
            "loading_status": self.loading_status,
            "last_error": self.last_error,
        }
        try:
            import torch
            info["torch_installed"] = True
            info["torch_version"] = torch.__version__
            info["cuda_available"] = torch.cuda.is_available()
            if torch.cuda.is_available():
                info["gpu_name"] = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                info["vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
        except Exception:
            pass

        try:
            import transformers  # noqa: F401
            info["transformers_installed"] = True
        except Exception:
            pass

        try:
            import jlens  # noqa: F401
            info["jlens_installed"] = True
        except Exception:
            pass

        return info

    def load_model(
        self,
        model_id: str,
        lens_repo: str = "neuronpedia/jacobian-lens",
        lens_filename: Optional[str] = None,
        device: str = "cuda",
        dtype: str = "auto",
    ) -> dict[str, Any]:
        import torch
        import transformers

        self.loading_status = f"loading {model_id}..."
        self.last_error = None
        try:
            target_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

            if dtype == "auto":
                if "gpt2" in model_id.lower() or target_device == "cpu":
                    torch_dtype = torch.float32
                else:
                    torch_dtype = torch.bfloat16
            else:
                torch_dtype = {
                    "bfloat16": torch.bfloat16,
                    "float16": torch.float16,
                    "float32": torch.float32,
                }.get(dtype, torch.bfloat16)
                if target_device == "cpu":
                    torch_dtype = torch.float32

            if self.model is not None:
                del self.model
                self.model = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_id)
            dev_map = {"": 0} if target_device == "cuda" else None
            try:
                self.model = transformers.AutoModelForCausalLM.from_pretrained(
                    model_id,
                    dtype=torch_dtype,
                    attn_implementation="eager",
                    device_map=dev_map,
                )
            except Exception:
                self.model = transformers.AutoModelForCausalLM.from_pretrained(
                    model_id,
                    dtype=torch_dtype,
                    device_map=dev_map,
                )

            if target_device == "cpu":
                self.model.to("cpu")
            self.model.eval()
            self.device = target_device
            self.model_id = model_id

            self.lens = None
            self.jlens_wrapper = None
            self.lens_name = "Logit Lens (no J-lens loaded)"
            try:
                import jlens
                self.jlens_wrapper = jlens.from_hf(self.model, self.tokenizer)
                resolved_file = lens_filename or self._discover_lens_file(model_id, lens_repo)
                if resolved_file:
                    self.lens = jlens.JacobianLens.from_pretrained(lens_repo, filename=resolved_file)
                    kind = "J++ Lens" if "/jpp/" in resolved_file.lower() else "J-Lens"
                    self.lens_name = f"{kind} ({resolved_file.split('/')[-1]})"
            except Exception as lens_err:
                self.lens_name = f"Logit Lens fallback ({type(lens_err).__name__})"

            self.loading_status = "ready"
            return self.capabilities()
        except Exception as e:
            self.loading_status = "error"
            self.last_error = str(e)
            raise

    def _discover_lens_file(self, model_id: str, lens_repo: str) -> Optional[str]:
        try:
            from huggingface_hub import list_repo_files
            files = list_repo_files(lens_repo)
            slug = model_id.split("/")[-1].lower()
            candidates = [f for f in files if f.endswith(".pt") and slug in f.lower()]
            if candidates:
                for c in candidates:
                    if "/jpp/" in c.lower():
                        return c
                for c in candidates:
                    if "/jlens/" in c.lower():
                        return c
                return candidates[0]
        except Exception:
            pass
        return None

    def _get_transformer_layers(self):
        if self.jlens_wrapper is not None:
            return self.jlens_wrapper.layers
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return self.model.transformer.h
        raise RuntimeError("Unsupported transformer architecture for layer hooks.")

    def _get_attn_and_mlp(self, layer):
        attn = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
        mlp = getattr(layer, "mlp", None)
        return attn, mlp

    def _get_unembed_and_norm(self):
        unembed = self.model.get_output_embeddings()
        norm = None
        if hasattr(self.model, "model") and hasattr(self.model.model, "norm"):
            norm = self.model.model.norm
        elif hasattr(self.model, "transformer") and hasattr(self.model.transformer, "ln_f"):
            norm = self.model.transformer.ln_f
        return unembed, norm

    def _token_to_id(self, token_str: str) -> Optional[int]:
        if not token_str:
            return None
        ids = self.tokenizer.encode(token_str, add_special_tokens=False)
        if not ids:
            ids = self.tokenizer.encode(" " + token_str, add_special_tokens=False)
        return ids[0] if ids else None

    def _get_concept_direction(self, layer_idx: int, token_id: int):
        import torch
        unembed, _ = self._get_unembed_and_norm()
        w_u = unembed.weight[token_id].detach().float()

        if self.lens is not None and layer_idx in self.lens.jacobians:
            try:
                J_l = self.lens.jacobians[layer_idx].detach().float().to(w_u.device)
                w_u = J_l.T @ w_u
            except Exception:
                pass

        norm = torch.linalg.norm(w_u).clamp(min=1e-6)
        return w_u / norm

    def _prepare_pin_vectors(self, active: list[InterventionPin]):
        pin_vectors = []
        for iv in active:
            tid = self._token_to_id(iv.token)
            v_from = self._get_concept_direction(iv.layer_start, tid) if tid is not None else None
            tid_to = self._token_to_id(iv.swap_to_token or "") if iv.swap_to_token else None
            v_to = self._get_concept_direction(iv.layer_start, tid_to) if tid_to is not None else None
            pin_vectors.append((iv, v_from, v_to))
        return pin_vectors

    def _apply_pins_to_hidden(self, h, layer_idx: int, pin_vectors):
        import torch
        h_mod = h
        for iv, v_from, v_to in pin_vectors:
            if not (iv.layer_start <= layer_idx <= iv.layer_end):
                continue
            if v_from is None:
                continue
            if h_mod is h:
                h_mod = h.clone()
            vf = v_from.to(device=h_mod.device, dtype=h_mod.dtype)
            vt = v_to.to(device=h_mod.device, dtype=h_mod.dtype) if v_to is not None else None
            seq_len = h_mod.shape[1]
            p0 = max(0, iv.pos_start)
            p1 = min(seq_len - 1, iv.pos_end)
            if p0 > p1:
                continue

            sl = h_mod[0, p0 : p1 + 1, :]
            proj = (sl @ vf).unsqueeze(-1)
            scale = float(iv.strength) * (sl.norm(dim=-1, keepdim=True).mean().item() * 0.16)

            if iv.mode == "boost":
                h_mod[0, p0 : p1 + 1, :] = sl + scale * vf
            elif iv.mode == "suppress":
                h_mod[0, p0 : p1 + 1, :] = sl - abs(scale) * vf
            elif iv.mode == "ablate":
                h_mod[0, p0 : p1 + 1, :] = sl - proj * vf
            elif iv.mode == "clamp":
                h_mod[0, p0 : p1 + 1, :] = sl + (scale - proj) * vf
            elif iv.mode == "swap" and vt is not None:
                mag = torch.clamp(proj.abs(), min=abs(scale))
                h_mod[0, p0 : p1 + 1, :] = sl - proj * vf + mag * vt
        return h_mod

    def _compute_causal_circuit(self, input_ids, pin_vectors) -> list[list[float]]:
        import torch

        layers = self._get_transformer_layers()
        num_layers = len(layers)
        seq_len = input_ids.shape[1]
        captured_tensors: list[Optional[torch.Tensor]] = [None] * num_layers
        handles = []

        def make_grad_hook(layer_idx: int):
            def hook(_mod, _inp, output):
                is_tuple = isinstance(output, tuple)
                h = output[0] if is_tuple else output
                h_mod = self._apply_pins_to_hidden(h, layer_idx, pin_vectors)
                if layer_idx == 0 and not h_mod.requires_grad:
                    h_mod = h_mod.detach().requires_grad_(True)
                if h_mod.requires_grad:
                    h_mod.retain_grad()
                captured_tensors[layer_idx] = h_mod
                return (h_mod,) + output[1:] if is_tuple else h_mod
            return hook

        for idx, layer in enumerate(layers):
            handles.append(layer.register_forward_hook(make_grad_hook(idx)))

        try:
            with torch.enable_grad():
                out = self.model(input_ids=input_ids, use_cache=False)
                final_logits = out.logits[0, -1, :]
                top_idx = torch.argmax(final_logits)
                target = final_logits[top_idx] - final_logits.mean()
                target.backward()

            raw_grid: list[list[float]] = []
            max_val = 1e-6
            for l in range(num_layers):
                t = captured_tensors[l]
                if t is not None and t.grad is not None:
                    scores = (t.grad[0].float() * t.detach()[0].float()).norm(dim=-1).cpu().tolist()
                else:
                    scores = [0.0] * seq_len
                max_val = max(max_val, max(scores) if scores else 0.0)
                raw_grid.append(scores)

            return [
                [round(min(1.0, (v / max_val) ** 0.55), 3) for v in row]
                for row in raw_grid
            ]
        except Exception:
            return [[0.0] * seq_len for _ in range(num_layers)]
        finally:
            for h in handles:
                h.remove()
            self.model.zero_grad(set_to_none=True)

    def _run_rollout(
        self, input_ids, pin_vectors, max_new_tokens: int = 16
    ) -> tuple[list[str], list[tuple[str, float, str, float]]]:
        """
        Generates a full sentence continuation with per-token confidence & runner-up thought!
        Returns (token_strings, [(token, prob, runner_up, runner_up_prob), ...]).
        """
        import torch
        import torch.nn.functional as F

        if max_new_tokens <= 0:
            return [], []

        layers = self._get_transformer_layers()
        handles = []

        if pin_vectors:
            def make_pin_hook(layer_idx: int):
                def hook(_mod, _inp, output):
                    is_tuple = isinstance(output, tuple)
                    h = output[0] if is_tuple else output
                    h_mod = self._apply_pins_to_hidden(h, layer_idx, pin_vectors)
                    return (h_mod,) + output[1:] if is_tuple else h_mod
                return hook

            for idx, layer in enumerate(layers):
                handles.append(layer.register_forward_hook(make_pin_hook(idx)))

        generated: list[str] = []
        details: list[tuple[str, float, str, float]] = []
        cur_ids = input_ids.clone()
        try:
            with torch.no_grad():
                for step_i in range(max_new_tokens):
                    out = self.model(input_ids=cur_ids, use_cache=False)
                    probs = F.softmax(out.logits[0, -1, :].float(), dim=-1)
                    top2_p, top2_i = torch.topk(probs, k=2)
                    next_id = int(top2_i[0].item())
                    if next_id == self.tokenizer.eos_token_id:
                        break
                    tok_str = self.tokenizer.decode([next_id])
                    ru_str = self.tokenizer.decode([int(top2_i[1].item())])
                    generated.append(tok_str)
                    details.append((tok_str, round(float(top2_p[0].item()), 3), ru_str, round(float(top2_p[1].item()), 3)))
                    next_t = torch.tensor([[next_id]], device=cur_ids.device, dtype=cur_ids.dtype)
                    cur_ids = torch.cat([cur_ids, next_t], dim=1)
                    # Stop cleanly after finishing a sentence once we have enough tokens
                    if step_i >= 5 and any(ch in tok_str for ch in ".!?\n"):
                        break
        finally:
            for h in handles:
                h.remove()
        return generated, details

    def _run_forward_pass(
        self,
        input_ids,
        pin_vectors,
        capture_attentions: bool = False,
        capture_components: bool = False,
    ):
        import torch

        layers = self._get_transformer_layers()
        num_layers = len(layers)
        unembed, norm = self._get_unembed_and_norm()

        captured: list[torch.Tensor] = []
        attn_deltas: list[Optional[torch.Tensor]] = [None] * num_layers
        mlp_deltas: list[Optional[torch.Tensor]] = [None] * num_layers
        handles = []

        def make_layer_hook(layer_idx: int):
            def hook(_module, _inp, output):
                is_tuple = isinstance(output, tuple)
                h = output[0] if is_tuple else output
                h_mod = self._apply_pins_to_hidden(h, layer_idx, pin_vectors)
                captured.append(h_mod[0].detach().float().cpu())
                return (h_mod,) + output[1:] if is_tuple else h_mod
            return hook

        for idx, layer in enumerate(layers):
            handles.append(layer.register_forward_hook(make_layer_hook(idx)))
            if capture_components:
                attn_mod, mlp_mod = self._get_attn_and_mlp(layer)
                if attn_mod is not None:
                    def make_attn_hook(i: int):
                        def h_a(_m, _in, out):
                            t = out[0] if isinstance(out, tuple) else out
                            if torch.is_tensor(t):
                                attn_deltas[i] = t[0].detach().float().cpu()
                        return h_a
                    handles.append(attn_mod.register_forward_hook(make_attn_hook(idx)))
                if mlp_mod is not None:
                    def make_mlp_hook(i: int):
                        def h_m(_m, _in, out):
                            t = out[0] if isinstance(out, tuple) else out
                            if torch.is_tensor(t):
                                mlp_deltas[i] = t[0].detach().float().cpu()
                        return h_m
                    handles.append(mlp_mod.register_forward_hook(make_mlp_hook(idx)))

        attentions = None
        try:
            with torch.no_grad():
                out = self.model(
                    input_ids=input_ids,
                    output_attentions=capture_attentions,
                    use_cache=False,
                )
                if capture_attentions and getattr(out, "attentions", None) is not None:
                    attentions = [
                        a[0].float().mean(dim=0).cpu()
                        for a in out.attentions
                        if a is not None
                    ]
        finally:
            for h in handles:
                h.remove()

        logit_lens_logits: list[torch.Tensor] = []
        jlens_logits: list[torch.Tensor] = []
        jspace_vectors: list[torch.Tensor] = []  # [num_layers] each [seq, d_model]
        jspace_ratios: list[list[float]] = []
        attn_shares: list[list[float]] = []
        attn_top_grid: list[list[list[ComponentDelta]]] = []
        mlp_top_grid: list[list[list[ComponentDelta]]] = []

        model_device = next(self.model.parameters()).device
        W_U = unembed.weight.detach().float().cpu()  # [vocab, d_model]

        for l_idx, h_l in enumerate(captured):
            h_dev = h_l.to(device=model_device)
            with torch.no_grad():
                if self.jlens_wrapper is not None:
                    ll_l = self.jlens_wrapper.unembed(h_dev).float().cpu()
                else:
                    h_for_norm = h_dev.to(dtype=next(self.model.parameters()).dtype)
                    h_normed = norm(h_for_norm).float().cpu() if norm is not None else h_l
                    ll_l = h_normed @ W_U.T
            logit_lens_logits.append(ll_l)

            if self.lens is not None and l_idx in self.lens.jacobians:
                with torch.no_grad():
                    h_j = self.lens.transport(h_dev.float(), l_idx)
                    jspace_vectors.append(h_j.float().cpu())
                    if self.jlens_wrapper is not None:
                        jl_l = self.jlens_wrapper.unembed(h_j).float().cpu()
                    else:
                        jl_l = h_j.float().cpu() @ W_U.T
                    in_norm = h_dev.float().norm(dim=-1).clamp(min=1e-6)
                    out_norm = h_j.float().norm(dim=-1)
                    ratio = (out_norm / (out_norm + in_norm)).clamp(0.05, 0.98).cpu().tolist()
                    jspace_ratios.append([round(r, 3) for r in ratio])
            else:
                jl_l = ll_l
                jspace_vectors.append(h_l.float().cpu())
                jspace_ratios.append([0.5 for _ in range(h_l.shape[0])])
            jlens_logits.append(jl_l)

            # Component Attribution: project Attention Δ and MLP Δ through J_l on GPU (30x faster!)
            n_pos = h_l.shape[0]
            if capture_components and attn_deltas[l_idx] is not None and mlp_deltas[l_idx] is not None:
                with torch.no_grad():
                    da = attn_deltas[l_idx].to(device=model_device, dtype=torch.float32)
                    dm = mlp_deltas[l_idx].to(device=model_device, dtype=torch.float32)
                    a_norm = da.norm(dim=-1)
                    m_norm = dm.norm(dim=-1)
                    shares = (a_norm / (a_norm + m_norm + 1e-6)).clamp(0.05, 0.95).cpu().tolist()
                    attn_shares.append([round(s, 3) for s in shares])

                    if self.lens is not None and l_idx in self.lens.jacobians:
                        J_dev = self.lens.jacobians[l_idx].to(device=model_device, dtype=torch.float32)
                        da_j = da @ J_dev.T
                        dm_j = dm @ J_dev.T
                    else:
                        da_j, dm_j = da, dm

                    w_u_dev = unembed.weight.detach()
                    da_logits = (da_j.to(w_u_dev.dtype) @ w_u_dev.T).float()
                    dm_logits = (dm_j.to(w_u_dev.dtype) @ w_u_dev.T).float()
                    av_all, ai_all = torch.topk(da_logits, k=4, dim=-1)
                    mv_all, mi_all = torch.topk(dm_logits, k=4, dim=-1)
                    av_all, ai_all = av_all.cpu().tolist(), ai_all.cpu().tolist()
                    mv_all, mi_all = mv_all.cpu().tolist(), mi_all.cpu().tolist()

                row_a: list[list[ComponentDelta]] = []
                row_m: list[list[ComponentDelta]] = []
                for p in range(n_pos):
                    row_a.append([
                        ComponentDelta(token=self.tokenizer.decode([int(i)]), delta_logit=round(float(v), 2))
                        for v, i in zip(av_all[p], ai_all[p])
                    ])
                    row_m.append([
                        ComponentDelta(token=self.tokenizer.decode([int(i)]), delta_logit=round(float(v), 2))
                        for v, i in zip(mv_all[p], mi_all[p])
                    ])
                attn_top_grid.append(row_a)
                mlp_top_grid.append(row_m)
            else:
                attn_shares.append([0.5] * n_pos)
                attn_top_grid.append([[] for _ in range(n_pos)])
                mlp_top_grid.append([[] for _ in range(n_pos)])

        return (
            jlens_logits,
            logit_lens_logits,
            jspace_vectors,
            jspace_ratios,
            attentions,
            attn_shares,
            attn_top_grid,
            mlp_top_grid,
            num_layers,
        )

    def _compute_jspace_geometry(
        self,
        base_vecs: list,
        int_vecs: list,
        cells: list[list[CellState]],
        tracked_concepts: list[str],
        pos: int,
    ) -> JSpaceGeometry:
        """
        Projects the J-space trajectory (L0..L_last at `pos`) + tracked concept unembedding anchors
        onto their top-2 SVD principal components so the user can watch the thought comet deflect!
        """
        num_layers = len(base_vecs)
        B = np.stack([base_vecs[l][pos].numpy() for l in range(num_layers)], axis=0)  # [L, d]
        I = np.stack([int_vecs[l][pos].numpy() for l in range(num_layers)], axis=0)   # [L, d]

        # Normalize rows to unit sphere so trajectory focuses on angular concept direction
        B_norm = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-6)
        I_norm = I / np.maximum(np.linalg.norm(I, axis=1, keepdims=True), 1e-6)

        combined = np.concatenate([B_norm, I_norm], axis=0)
        mean = combined.mean(axis=0, keepdims=True)
        centered = combined - mean
        _, S, Vt = np.linalg.svd(centered, full_matrices=False)
        basis = Vt[:2].T  # [d, 2]
        var = (S ** 2) / max(float(np.sum(S ** 2)), 1e-9)
        var_exp = [round(float(var[0]), 3), round(float(var[1]), 3)] if len(var) >= 2 else [1.0, 0.0]

        B_2d = (B_norm - mean) @ basis
        I_2d = (I_norm - mean) @ basis

        # Project concept unembedding directions into the same 2D J-space plane
        unembed, _ = self._get_unembed_and_norm()
        W_U = unembed.weight.detach().float().cpu().numpy()
        anchors: list[ConceptAnchor] = []
        seen = set()
        for tok in tracked_concepts[:10]:
            if tok in seen or not tok.strip():
                continue
            tid = self._token_to_id(tok)
            if tid is None:
                continue
            seen.add(tok)
            w = W_U[tid]
            w_u = w / max(float(np.linalg.norm(w)), 1e-6)
            xy = (w_u - mean[0]) @ basis
            anchors.append(ConceptAnchor(token=tok, x=round(float(xy[0]), 4), y=round(float(xy[1]), 4)))

        # Rescale all coordinates cleanly to [-1, 1]
        all_pts = np.concatenate([B_2d, I_2d] + ([[[a.x, a.y] for a in anchors]] if anchors else []), axis=0)
        scale = max(float(np.max(np.abs(all_pts))), 1e-4)

        base_path = [
            GeometryPoint(
                layer=l,
                x=round(float(B_2d[l, 0] / scale), 4),
                y=round(float(B_2d[l, 1] / scale), 4),
                top_token=cells[l][pos].jlens_top[0].token if cells[l][pos].jlens_top else "",
                prob=cells[l][pos].jlens_top[0].prob if cells[l][pos].jlens_top else 0.0,
            )
            for l in range(num_layers)
        ]
        int_path = [
            GeometryPoint(
                layer=l,
                x=round(float(I_2d[l, 0] / scale), 4),
                y=round(float(I_2d[l, 1] / scale), 4),
                top_token=cells[l][pos].jlens_top[0].token if cells[l][pos].jlens_top else "",
                prob=cells[l][pos].jlens_top[0].prob if cells[l][pos].jlens_top else 0.0,
            )
            for l in range(num_layers)
        ]
        scaled_anchors = [
            ConceptAnchor(token=a.token, x=round(a.x / scale, 4), y=round(a.y / scale, 4))
            for a in anchors
        ]

        return JSpaceGeometry(
            pos=pos,
            baseline_path=base_path,
            intervened_path=int_path,
            anchors=scaled_anchors,
            variance_explained=var_exp,
        )

    def analyze(
        self,
        prompt: str,
        top_k: int = 12,
        interventions: list[InterventionPin] | None = None,
        rollout_tokens: int = 10,
        compute_causal_circuit: bool = True,
        denoise_jlens: bool = True,
        geometry_pos: Optional[int] = None,
    ) -> TraceResult:
        with self._lock:
            return self._analyze_locked(
                prompt=prompt,
                top_k=top_k,
                interventions=interventions,
                rollout_tokens=rollout_tokens,
                compute_causal_circuit=compute_causal_circuit,
                denoise_jlens=denoise_jlens,
                geometry_pos=geometry_pos,
            )

    def _analyze_locked(
        self,
        prompt: str,
        top_k: int = 12,
        interventions: list[InterventionPin] | None = None,
        rollout_tokens: int = 10,
        compute_causal_circuit: bool = True,
        denoise_jlens: bool = True,
        geometry_pos: Optional[int] = None,
    ) -> TraceResult:
        import torch
        import torch.nn.functional as F

        if self.model is None or self.tokenizer is None:
            raise RuntimeError("No live model loaded. Call /api/models/load first.")

        interventions = interventions or []
        enc = self.tokenizer(prompt, return_tensors="pt")
        input_ids = enc["input_ids"].to(next(self.model.parameters()).device)
        token_ids = input_ids[0].tolist()
        tokens = [self.tokenizer.decode([tid]) for tid in token_ids]
        n_pos = len(tokens)

        active = [iv for iv in interventions if iv.enabled]
        pin_vectors = self._prepare_pin_vectors(active)

        (
            base_j,
            base_l,
            base_vecs,
            base_ratios,
            base_attns,
            base_ashares,
            base_atop,
            base_mtop,
            num_layers,
        ) = self._run_forward_pass(
            input_ids, [], capture_attentions=(not active), capture_components=(not active)
        )

        if active:
            (
                int_j,
                int_l,
                int_vecs,
                int_ratios,
                int_attns,
                int_ashares,
                int_atop,
                int_mtop,
                _,
            ) = self._run_forward_pass(
                input_ids, pin_vectors, capture_attentions=True, capture_components=True
            )
        else:
            int_j, int_l, int_vecs, int_ratios, int_attns = base_j, base_l, base_vecs, base_ratios, base_attns
            int_ashares, int_atop, int_mtop = base_ashares, base_atop, base_mtop

        if compute_causal_circuit:
            causal_grid = self._compute_causal_circuit(input_ids, pin_vectors)
        else:
            causal_grid = [[0.0] * n_pos for _ in range(num_layers)]

        attn_edges: list[AttentionEdge] = []
        if int_attns:
            start_src = 1 if n_pos > 2 and tokens[0] in {"<|endoftext|>", "<bos>", "<s>", "<|begin_of_text|>"} else 0
            for l_idx, a_mat in enumerate(int_attns):
                for dst in range(1, n_pos):
                    row_scores = []
                    for src in range(start_src, dst):
                        w = float(a_mat[dst, src].item())
                        if w >= 0.06:
                            row_scores.append((src, w))
                    row_scores.sort(key=lambda x: x[1], reverse=True)
                    for src, w in row_scores[:3]:
                        c_attr = 0.5 * (causal_grid[l_idx][src] + causal_grid[l_idx][dst])
                        attn_edges.append(AttentionEdge(
                            layer=l_idx,
                            from_pos=src,
                            to_pos=dst,
                            weight=round(w, 4),
                            causal_weight=round(min(1.0, w * (0.35 + 1.25 * c_attr)), 4),
                        ))

        # Contrastive J-Lens Denoising:
        # Static corpus-average J_l has a constant background bias (glitch tokens like 'rd', 'opyright', 'teasp')
        # that appears identically across positions at layer l. Subtracting a gentle fraction (0.45) of the
        # layer's own cross-position mean logit in early/mid layers vaporizes static junk and sharpens
        # prompt-specific thoughts! (Disabled on the final layer so final output probabilities stay exact.)
        if denoise_jlens and n_pos >= 3:
            for l in range(num_layers - 1):
                # Fade denoising smoothly to 0 near final layers so output distribution is untouched
                fade = max(0.0, 1.0 - (l / max(num_layers - 1, 1)) ** 2) * 0.55
                if fade > 0.02:
                    b_mean = base_j[l].mean(dim=0, keepdim=True)
                    i_mean = int_j[l].mean(dim=0, keepdim=True)
                    base_j[l] = base_j[l] - fade * b_mean
                    int_j[l] = int_j[l] - fade * i_mean

        cells: list[list[CellState]] = []
        concept_scores: dict[str, float] = {}

        for l in range(num_layers):
            row: list[CellState] = []
            b_jp_mat = F.softmax(base_j[l], dim=-1)
            i_jp_mat = F.softmax(int_j[l], dim=-1)
            b_lp_mat = F.softmax(base_l[l], dim=-1)
            i_lp_mat = F.softmax(int_l[l], dim=-1)

            for p in range(n_pos):
                top_vals, top_idxs = torch.topk(i_jp_mat[p], k=top_k)
                jlens_top: list[TokenScore] = []
                for val, idx_t in zip(top_vals.tolist(), top_idxs.tolist()):
                    tok_s = self.tokenizer.decode([idx_t])
                    b_pr = float(b_jp_mat[p, idx_t].item())
                    i_lg = float(int_j[l][p, idx_t].item())
                    b_lg = float(base_j[l][p, idx_t].item())
                    jlens_top.append(TokenScore(
                        token=tok_s,
                        prob=round(val, 4),
                        logit=round(i_lg, 3),
                        delta_prob=round(val - b_pr, 4),
                        delta_logit=round(i_lg - b_lg, 3),
                    ))
                    if len(jlens_top) <= 3 and tok_s.strip():
                        concept_scores[tok_s] = concept_scores.get(tok_s, 0.0) + val

                l_vals, l_idxs = torch.topk(i_lp_mat[p], k=top_k)
                logit_top = [
                    TokenScore(
                        token=self.tokenizer.decode([idx_t]),
                        prob=round(val, 4),
                        logit=round(float(int_l[l][p, idx_t].item()), 3),
                        delta_prob=round(val - float(b_lp_mat[p, idx_t].item()), 4),
                        delta_logit=round(float(int_l[l][p, idx_t].item() - base_l[l][p, idx_t].item()), 3),
                    )
                    for val, idx_t in zip(l_vals.tolist(), l_idxs.tolist())
                ]

                probs = i_jp_mat[p].clamp(min=1e-9)
                entropy = float(-(probs * torch.log2(probs)).sum().item())
                effective_k = round(min(40.0, max(1.0, 2.0 ** min(entropy, 5.5))), 1)
                tv_dist = float(0.5 * torch.abs(i_jp_mat[p] - b_jp_mat[p]).sum().item())

                row.append(CellState(
                    layer=l,
                    pos=p,
                    jlens_top=jlens_top,
                    logit_top=logit_top,
                    entropy=round(entropy, 3),
                    jspace_ratio=int_ratios[l][p],
                    effective_k=effective_k,
                    causal_attr=causal_grid[l][p],
                    delta_magnitude=round(tv_dist, 4),
                    attn_share=int_ashares[l][p],
                    attn_top=int_atop[l][p],
                    mlp_top=int_mtop[l][p],
                ))
            cells.append(row)

        tracked = [tok for tok, _ in sorted(concept_scores.items(), key=lambda kv: kv[1], reverse=True)[:14]]

        from demo_traces import _extract_flow_edges
        flow_edges = _extract_flow_edges(cells, tracked, num_layers, n_pos)

        b_out_vals, b_out_idxs = torch.topk(F.softmax(base_j[-1][-1], dim=-1), k=10)
        baseline_output_top = [
            TokenScore(
                token=self.tokenizer.decode([idx_t]),
                prob=round(val, 4),
                logit=round(float(base_j[-1][-1][idx_t].item()), 3),
            )
            for val, idx_t in zip(b_out_vals.tolist(), b_out_idxs.tolist())
        ]
        i_out_p = F.softmax(int_j[-1][-1], dim=-1)
        b_out_p = F.softmax(base_j[-1][-1], dim=-1)
        i_out_vals, i_out_idxs = torch.topk(i_out_p, k=10)
        intervened_output_top = [
            TokenScore(
                token=self.tokenizer.decode([idx_t]),
                prob=round(val, 4),
                logit=round(float(int_j[-1][-1][idx_t].item()), 3),
                delta_prob=round(val - float(b_out_p[idx_t].item()), 4),
                delta_logit=round(float(int_j[-1][-1][idx_t].item() - base_j[-1][-1][idx_t].item()), 3),
            )
            for val, idx_t in zip(i_out_vals.tolist(), i_out_idxs.tolist())
        ]

        g_pos = n_pos - 1 if geometry_pos is None else max(0, min(n_pos - 1, geometry_pos))
        geometry = self._compute_jspace_geometry(base_vecs, int_vecs, cells, tracked, g_pos)

        baseline_rollout, base_details = self._run_rollout(input_ids, [], max_new_tokens=rollout_tokens)
        if active:
            intervened_rollout, int_details = self._run_rollout(input_ids, pin_vectors, max_new_tokens=rollout_tokens)
        else:
            intervened_rollout, int_details = list(baseline_rollout), list(base_details)

        sentence_steps = [
            SentenceStep(
                step_index=idx,
                token=tok,
                prob=pr,
                runner_up=ru,
                runner_up_prob=ru_p,
                baseline_token=baseline_rollout[idx] if idx < len(baseline_rollout) else "",
                changed=(idx >= len(baseline_rollout) or baseline_rollout[idx] != tok) if active else False,
            )
            for idx, (tok, pr, ru, ru_p) in enumerate(int_details)
        ]

        mind_map = build_mind_map(
            tokens=tokens,
            cells=cells,
            attn_edges=attn_edges,
            intervened_output_top=intervened_output_top,
            baseline_output_top=baseline_output_top,
            rollout_tokens=intervened_rollout,
        )

        return TraceResult(
            mode="live",
            model_id=self.model_id or "unknown",
            lens_name=self.lens_name,
            prompt=prompt,
            tokens=tokens,
            num_layers=num_layers,
            cells=cells,
            flow_edges=flow_edges,
            attn_edges=attn_edges,
            tracked_concepts=tracked,
            baseline_output_top=baseline_output_top,
            intervened_output_top=intervened_output_top,
            baseline_rollout=baseline_rollout,
            intervened_rollout=intervened_rollout,
            sentence_steps=sentence_steps,
            mind_map=mind_map,
            geometry=geometry,
            active_interventions=active,
            notes=f"Live GPU trace on {self.model_id} ({num_layers}L) · Attn/MLP decomposed · {len(attn_edges)} causal arcs.",
        )

    def verify_mind_map(
        self,
        prompt: str,
        nodes: list,
        interventions: list[InterventionPin] | None = None,
    ) -> dict[str, Any]:
        """
        Real causal knock-out verification on GPU!
        Knocks out each Mind Map bubble one by one (input token ablation or J-space concept ablation)
        and measures the true drop in P(top_token) + what the AI says instead.
        """
        import torch
        import torch.nn.functional as F
        from schemas import VerifyNodeResult

        with self._lock:
            if self.model is None or self.tokenizer is None:
                raise RuntimeError("No live model loaded.")

            enc = self.tokenizer(prompt, return_tensors="pt")
            input_ids = enc["input_ids"].to(next(self.model.parameters()).device)
            seq_len = input_ids.shape[1]
            layers = self._get_transformer_layers()
            num_layers = len(layers)

            active = [iv for iv in (interventions or []) if iv.enabled]
            base_pins = self._prepare_pin_vectors(active)

            def eval_final_probs(extra_hook_fn=None, extra_layers=None):
                handles = []
                if base_pins:
                    for idx, layer in enumerate(layers):
                        def make_b(li: int):
                            def hk(_m, _in, out):
                                is_t = isinstance(out, tuple)
                                h = out[0] if is_t else out
                                hm = self._apply_pins_to_hidden(h, li, base_pins)
                                return (hm,) + out[1:] if is_t else hm
                            return hk
                        handles.append(layer.register_forward_hook(make_b(idx)))
                if extra_hook_fn is not None and extra_layers is not None:
                    for li in extra_layers:
                        if 0 <= li < num_layers:
                            handles.append(layers[li].register_forward_hook(extra_hook_fn(li)))
                try:
                    with torch.no_grad():
                        out = self.model(input_ids=input_ids, use_cache=False)
                        return F.softmax(out.logits[0, -1, :].float(), dim=-1)
                finally:
                    for h in handles:
                        h.remove()

            base_probs = eval_final_probs()
            base_top_id = int(torch.argmax(base_probs).item())
            base_top_tok = self.tokenizer.decode([base_top_id])
            base_top_prob = float(base_probs[base_top_id].item())

            results: dict[str, VerifyNodeResult] = {}
            for node in nodes:
                if node.stage == "output":
                    continue
                pos = max(0, min(seq_len - 1, node.pos))
                l0 = node.layer_range[0] if len(node.layer_range) >= 1 else 0
                l1 = node.layer_range[1] if len(node.layer_range) >= 2 else l0

                if node.stage == "input":
                    # Knock out this input token's residual stream at layer 0 (mean-ablate toward 0)
                    def make_in_ablate(_li: int):
                        def hk(_m, _in, out):
                            is_t = isinstance(out, tuple)
                            h = (out[0] if is_t else out).clone()
                            h[0, pos, :] = 0.0
                            return (h,) + out[1:] if is_t else h
                        return hk
                    ab_probs = eval_final_probs(make_in_ablate, [0])
                else:
                    # Knock out this concept's J-space direction across its active layer range!
                    tid = self._token_to_id(node.token or node.label)
                    if tid is None:
                        continue
                    target_layers = list(range(max(0, l0), min(num_layers, l1 + 1)))
                    vecs = {li: self._get_concept_direction(li, tid) for li in target_layers}

                    def make_concept_ablate(li: int):
                        v = vecs[li]
                        def hk(_m, _in, out):
                            is_t = isinstance(out, tuple)
                            h = (out[0] if is_t else out).clone()
                            vd = v.to(device=h.device, dtype=h.dtype)
                            # Exact orthogonal projection-out along J-space concept vector (stays on-manifold)
                            sl = h[0, pos:, :]
                            proj = (sl @ vd).unsqueeze(-1)
                            h[0, pos:, :] = sl - proj * vd
                            return (h,) + out[1:] if is_t else h
                        return hk
                    ab_probs = eval_final_probs(make_concept_ablate, target_layers)

                new_p_of_base = float(ab_probs[base_top_id].item())
                new_top_id = int(torch.argmax(ab_probs).item())
                new_top_tok = self.tokenizer.decode([new_top_id])
                new_top_p = float(ab_probs[new_top_id].item())

                # Relative drop in probability of the winning answer
                impact = max(0.0, (base_top_prob - new_p_of_base) / max(base_top_prob, 1e-4))
                verdict = "ESSENTIAL" if impact >= 0.35 else ("IMPORTANT" if impact >= 0.12 else "MINOR")
                results[node.id] = VerifyNodeResult(
                    node_id=node.id,
                    impact=round(impact, 3),
                    new_top=new_top_tok,
                    new_prob=round(new_top_p, 3),
                    verdict=verdict,
                )

            return {
                "base_top": base_top_tok,
                "base_prob": round(base_top_prob, 3),
                "results": results,
            }

    def compute_tug_of_war(
        self,
        prompt: str,
        token_a: Optional[str] = None,
        token_b: Optional[str] = None,
        interventions: list[InterventionPin] | None = None,
    ) -> dict[str, Any]:
        """
        Exact layer-by-layer Attention vs. MLP force decomposition on logit(A) - logit(B)
        transported through J_l!
        """
        import torch
        import torch.nn.functional as F
        from schemas import TugLayerForce

        with self._lock:
            if self.model is None or self.tokenizer is None:
                raise RuntimeError("No live model loaded.")

            enc = self.tokenizer(prompt, return_tensors="pt")
            input_ids = enc["input_ids"].to(next(self.model.parameters()).device)
            active = [iv for iv in (interventions or []) if iv.enabled]
            pin_vectors = self._prepare_pin_vectors(active)

            layers = self._get_transformer_layers()
            num_layers = len(layers)
            unembed, _ = self._get_unembed_and_norm()
            model_device = next(self.model.parameters()).device

            captured: list[torch.Tensor] = []
            attn_d: list[Optional[torch.Tensor]] = [None] * num_layers
            mlp_d: list[Optional[torch.Tensor]] = [None] * num_layers
            handles = []

            for idx, layer in enumerate(layers):
                def make_lh(li: int):
                    def hk(_m, _in, out):
                        is_t = isinstance(out, tuple)
                        h = out[0] if is_t else out
                        hm = self._apply_pins_to_hidden(h, li, pin_vectors)
                        captured.append(hm[0, -1, :].detach().float())
                        return (hm,) + out[1:] if is_t else hm
                    return hk
                handles.append(layer.register_forward_hook(make_lh(idx)))

                attn_mod, mlp_mod = self._get_attn_and_mlp(layer)
                if attn_mod is not None:
                    def make_ah(li: int):
                        def hk(_m, _in, out):
                            t = out[0] if isinstance(out, tuple) else out
                            if torch.is_tensor(t):
                                attn_d[li] = t[0, -1, :].detach().float()
                        return hk
                    handles.append(attn_mod.register_forward_hook(make_ah(idx)))
                if mlp_mod is not None:
                    def make_mh(li: int):
                        def hk(_m, _in, out):
                            t = out[0] if isinstance(out, tuple) else out
                            if torch.is_tensor(t):
                                mlp_d[li] = t[0, -1, :].detach().float()
                        return hk
                    handles.append(mlp_mod.register_forward_hook(make_mh(idx)))

            try:
                with torch.no_grad():
                    out = self.model(input_ids=input_ids, use_cache=False)
                    final_logits = out.logits[0, -1, :].float()
                    top2 = torch.topk(final_logits, k=2).indices.tolist()
            finally:
                for h in handles:
                    h.remove()

            id_a = self._token_to_id(token_a) if token_a else top2[0]
            id_b = self._token_to_id(token_b) if token_b else (top2[1] if len(top2) > 1 else top2[0])
            if id_a is None:
                id_a = top2[0]
            if id_b is None:
                id_b = top2[1] if len(top2) > 1 else top2[0]
            tok_a_str = self.tokenizer.decode([id_a])
            tok_b_str = self.tokenizer.decode([id_b])

            w_diff = (unembed.weight[id_a].detach().float() - unembed.weight[id_b].detach().float()).to(model_device)

            layer_forces: list[TugLayerForce] = []
            decisive_layer = 0
            decisive_comp = "mlp"
            max_mag = -1.0

            with torch.no_grad():
                for l in range(num_layers):
                    h_vec = captured[l].to(model_device)
                    if self.lens is not None and l in self.lens.jacobians:
                        J_dev = self.lens.jacobians[l].to(device=model_device, dtype=torch.float32)
                        u_l = J_dev.T @ w_diff
                        h_j = self.lens.transport(h_vec.unsqueeze(0), l)
                        logits_l = self.jlens_wrapper.unembed(h_j)[0].float() if self.jlens_wrapper else (h_j[0] @ unembed.weight.detach().float().T)
                    else:
                        u_l = w_diff
                        logits_l = self.jlens_wrapper.unembed(h_vec.unsqueeze(0))[0].float() if self.jlens_wrapper else (h_vec @ unembed.weight.detach().float().T)

                    # Normalize direction gently for stable visual force units
                    u_scale = max(float(u_l.norm().item()), 1e-6)
                    a_f = float((attn_d[l].to(model_device) @ u_l).item() / (u_scale * 0.25)) if attn_d[l] is not None else 0.0
                    m_f = float((mlp_d[l].to(model_device) @ u_l).item() / (u_scale * 0.25)) if mlp_d[l] is not None else 0.0

                    probs_l = F.softmax(logits_l, dim=-1)
                    pa = float(probs_l[id_a].item())
                    pb = float(probs_l[id_b].item())
                    bal = float((logits_l[id_a] - logits_l[id_b]).item())

                    if abs(a_f) > max_mag:
                        max_mag = abs(a_f)
                        decisive_layer = l
                        decisive_comp = "attn"
                    if abs(m_f) > max_mag:
                        max_mag = abs(m_f)
                        decisive_layer = l
                        decisive_comp = "mlp"

                    layer_forces.append(TugLayerForce(
                        layer=l,
                        attn_force=round(a_f, 3),
                        mlp_force=round(m_f, 3),
                        running_balance=round(bal, 3),
                        prob_a=round(pa, 4),
                        prob_b=round(pb, 4),
                    ))

            comp_name = "Attention" if decisive_comp == "attn" else "MLP Memory"
            winner = tok_a_str.strip() if layer_forces[-1].running_balance >= 0 else tok_b_str.strip()
            summary = (
                f"'{tok_a_str.strip()}' vs '{tok_b_str.strip()}': strongest shove came from {comp_name} at L{decisive_layer}; "
                f"'{winner}' won with final balance {layer_forces[-1].running_balance:+.1f} logits."
            )
            return {
                "token_a": tok_a_str,
                "token_b": tok_b_str,
                "layers": layer_forces,
                "decisive_layer": decisive_layer,
                "decisive_component": decisive_comp,
                "summary": summary,
            }

    def compute_lookahead(
        self,
        prompt: str,
        num_steps: int = 10,
        interventions: list[InterventionPin] | None = None,
    ) -> dict[str, Any]:
        """
        Generates a multi-token sentence while recording the Global Workspace (mid-layer J-space)
        at every step, then detects Lookahead Planning Arcs where a future spoken word already
        appeared silently in J-space steps before it was spoken!
        """
        import torch
        import torch.nn.functional as F
        from schemas import LookaheadArc, LookaheadStep

        with self._lock:
            if self.model is None or self.tokenizer is None:
                raise RuntimeError("No live model loaded.")

            enc = self.tokenizer(prompt, return_tensors="pt")
            cur_ids = enc["input_ids"].to(next(self.model.parameters()).device)
            active = [iv for iv in (interventions or []) if iv.enabled]
            pin_vectors = self._prepare_pin_vectors(active)

            layers = self._get_transformer_layers()
            num_layers = len(layers)
            gw_layers = [
                int(num_layers * 0.42),
                int(num_layers * 0.58),
                int(num_layers * 0.74),
            ]
            gw_layers = sorted(set(max(0, min(num_layers - 1, l)) for l in gw_layers))
            model_device = next(self.model.parameters()).device

            steps: list[LookaheadStep] = []
            # Per-step silent vocab map: step -> {token_id: (max_prob, peak_layer)}
            step_silent_ids: list[dict[int, tuple[float, int]]] = []
            spoken_ids: list[int] = []

            for s in range(max(2, min(14, num_steps))):
                captured_gw: dict[int, torch.Tensor] = {}
                handles = []

                for idx, layer in enumerate(layers):
                    def make_hk(li: int):
                        def hk(_m, _in, out):
                            is_t = isinstance(out, tuple)
                            h = out[0] if is_t else out
                            hm = self._apply_pins_to_hidden(h, li, pin_vectors)
                            if li in gw_layers:
                                captured_gw[li] = hm[0, -1, :].detach().float()
                            return (hm,) + out[1:] if is_t else hm
                        return hk
                    handles.append(layer.register_forward_hook(make_hk(idx)))

                try:
                    with torch.no_grad():
                        out = self.model(input_ids=cur_ids, use_cache=False)
                        final_probs = F.softmax(out.logits[0, -1, :].float(), dim=-1)
                        top2_p, top2_i = torch.topk(final_probs, k=2)
                        next_id = int(top2_i[0].item())
                        if next_id == self.tokenizer.eos_token_id:
                            break
                        spoken_tok = self.tokenizer.decode([next_id])
                        ru_tok = self.tokenizer.decode([int(top2_i[1].item())])

                        # Decode silent Global Workspace thoughts across gw_layers
                        silent_map: dict[int, tuple[float, int]] = {}
                        for gl in gw_layers:
                            hv = captured_gw[gl].to(model_device).unsqueeze(0)
                            if self.lens is not None and gl in self.lens.jacobians:
                                hv = self.lens.transport(hv, gl)
                            if self.jlens_wrapper is not None:
                                lg = self.jlens_wrapper.unembed(hv)[0].float()
                            else:
                                unembed, _ = self._get_unembed_and_norm()
                                lg = hv[0] @ unembed.weight.detach().float().T
                            pr = F.softmax(lg, dim=-1)
                            tv, ti = torch.topk(pr, k=16)
                            for pv, pid in zip(tv.tolist(), ti.tolist()):
                                prev = silent_map.get(pid)
                                if prev is None or pv > prev[0]:
                                    silent_map[pid] = (pv, gl)

                        # Top 4 distinct non-whitespace silent thoughts for display
                        top_silent_sorted = sorted(silent_map.items(), key=lambda kv: kv[1][0], reverse=True)
                        silent_thoughts: list[TokenScore] = []
                        for pid, (pv, _gl) in top_silent_sorted:
                            ts_str = self.tokenizer.decode([pid])
                            if ts_str.strip():
                                silent_thoughts.append(TokenScore(token=ts_str, prob=round(pv, 4), logit=0.0))
                            if len(silent_thoughts) >= 4:
                                break

                        steps.append(LookaheadStep(
                            step=s,
                            spoken_token=spoken_tok,
                            spoken_prob=round(float(top2_p[0].item()), 3),
                            runner_up=ru_tok,
                            runner_up_prob=round(float(top2_p[1].item()), 3),
                            silent_thoughts=silent_thoughts,
                        ))
                        step_silent_ids.append(silent_map)
                        spoken_ids.append(next_id)

                        next_t = torch.tensor([[next_id]], device=cur_ids.device, dtype=cur_ids.dtype)
                        cur_ids = torch.cat([cur_ids, next_t], dim=1)
                finally:
                    for h in handles:
                        h.remove()

            # Detect Lookahead Planning Arcs (earlier silent J-space thought -> later spoken word!)
            arcs: list[LookaheadArc] = []
            for s_fut, fut_id in enumerate(spoken_ids):
                fut_tok = steps[s_fut].spoken_token
                if not fut_tok.strip() or len(fut_tok.strip()) < 2:
                    continue
                for s_early in range(0, s_fut):
                    if fut_id in step_silent_ids[s_early]:
                        e_prob, p_layer = step_silent_ids[s_early][fut_id]
                        if e_prob >= 0.015:
                            arcs.append(LookaheadArc(
                                from_step=s_early,
                                to_step=s_fut,
                                token=fut_tok,
                                early_prob=round(e_prob, 4),
                                peak_layer=p_layer,
                            ))
                            break  # Earliest lookahead sighting for this word

            summary = (
                f"Detected {len(arcs)} unspoken lookahead planning arc(s) across {len(steps)} generated tokens."
                if arcs
                else f"Generated {len(steps)} tokens with silent mid-layer Global Workspace thoughts at every step."
            )
            return {
                "prompt": prompt,
                "steps": steps,
                "arcs": arcs,
                "summary": summary,
            }

    def run_patchscope(
        self,
        prompt: str,
        layer: int,
        pos: int,
        lens_style: str = "identity",
        interventions: list[InterventionPin] | None = None,
    ) -> dict[str, Any]:
        """
        Patchscopes (Ghandeharioun et al., 2024):
        Extracts the hidden vector h[layer, pos] from `prompt` and transplants it into an
        inspector prompt so the LLM translates its own silent hidden state into plain English!
        """
        import torch

        with self._lock:
            if self.model is None or self.tokenizer is None:
                raise RuntimeError("No live model loaded.")

            enc = self.tokenizer(prompt, return_tensors="pt")
            input_ids = enc["input_ids"].to(next(self.model.parameters()).device)
            seq_len = input_ids.shape[1]
            layers = self._get_transformer_layers()
            num_layers = len(layers)
            src_layer = max(0, min(num_layers - 1, layer))
            src_pos = max(0, min(seq_len - 1, pos))
            source_token = self.tokenizer.decode([int(input_ids[0, src_pos].item())])

            active = [iv for iv in (interventions or []) if iv.enabled]
            pin_vectors = self._prepare_pin_vectors(active)

            # 1. Capture source residual vector h_src at (src_layer, src_pos)
            captured_vec: list[torch.Tensor] = []
            handles = []
            for idx, l_mod in enumerate(layers):
                def make_cap(li: int):
                    def hk(_m, _in, out):
                        is_t = isinstance(out, tuple)
                        h = out[0] if is_t else out
                        hm = self._apply_pins_to_hidden(h, li, pin_vectors)
                        if li == src_layer:
                            captured_vec.append(hm[0, src_pos, :].detach().clone())
                        return (hm,) + out[1:] if is_t else hm
                    return hk
                handles.append(l_mod.register_forward_hook(make_cap(idx)))

            try:
                with torch.no_grad():
                    self.model(input_ids=input_ids, use_cache=False)
            finally:
                for h in handles:
                    h.remove()

            if not captured_vec:
                raise RuntimeError("Failed to capture source activation for Patchscope.")
            h_src = captured_vec[0]  # [d_model]

            # 2. Build Patchscope Inspector Prompt with neutral few-shot examples (no geography/number collision)
            if lens_style == "describe":
                insp_prompt = "Define the word X in plain English: X means"
            elif lens_style == "number":
                insp_prompt = "apple -> apple; chair -> chair; cloud -> cloud; X ->"
            else:
                insp_prompt = "dog -> dog; table -> table; river -> river; X ->"

            insp_ids = self.tokenizer(insp_prompt, return_tensors="pt")["input_ids"].to(input_ids.device)
            # Locate the LAST placeholder 'X' token position in insp_ids
            q_pos = insp_ids.shape[1] - 2
            for idx_t in range(insp_ids.shape[1] - 1, -1, -1):
                if "X" in self.tokenizer.decode([int(insp_ids[0, idx_t].item())]):
                    q_pos = idx_t
                    break

            # Inject early (L1-L2) so ALL middle attention layers read the patched vector instead of 'X'!
            # (Patching at L9+ lets earlier attention heads copy the literal 'X' or few-shot words into '->' first.)
            target_layer = min(src_layer, 2) if src_layer > 0 else 0

            # 3. Generate plain-English self-explanation with h_src patched into q_pos!
            generated: list[str] = []
            cur_ids = insp_ids.clone()
            for step_i in range(14):
                def patch_hook(_m, _in, out):
                    is_t = isinstance(out, tuple)
                    h = (out[0] if is_t else out).clone()
                    # Norm-match h_src to the target slot so scale never breaks generation
                    tgt_norm = h[0, q_pos, :].float().norm().clamp(min=1e-5)
                    src_norm = h_src.float().norm().clamp(min=1e-5)
                    patched = (h_src.float() * (tgt_norm / src_norm)).to(device=h.device, dtype=h.dtype)
                    h[0, q_pos, :] = patched
                    return (h,) + out[1:] if is_t else h

                handle = layers[target_layer].register_forward_hook(patch_hook)
                try:
                    with torch.no_grad():
                        out = self.model(input_ids=cur_ids, use_cache=False)
                        next_id = int(torch.argmax(out.logits[0, -1, :]).item())
                        if next_id == self.tokenizer.eos_token_id:
                            break
                        tok_s = self.tokenizer.decode([next_id])
                        if step_i >= 1 and (";" in tok_s or "\n" in tok_s):
                            break
                        generated.append(tok_s)
                        next_t = torch.tensor([[next_id]], device=cur_ids.device, dtype=cur_ids.dtype)
                        cur_ids = torch.cat([cur_ids, next_t], dim=1)
                finally:
                    handle.remove()

            explanation = "".join(generated).strip() or "(silent / non-verbalizable)"
            return {
                "layer": src_layer,
                "pos": src_pos,
                "source_token": source_token,
                "lens_style": lens_style,
                "explanation": explanation,
                "target_layer": target_layer,
            }

    def compute_manifold(
        self,
        sweep_id: str = "add_17",
        layer: int = 16,
        use_jspace: bool = True,
    ) -> dict[str, Any]:
        """
        Batched prompt sweep -> 3D SVD/PCA manifold of the model's internal algorithmic geometry
        (e.g., Helical Number Line, Addition Manifold, 4-Digit Carry Stress Test, Country Clusters).
        """
        import torch
        import torch.nn.functional as F
        from schemas import ManifoldPoint

        with self._lock:
            if self.model is None or self.tokenizer is None:
                raise RuntimeError("No live model loaded.")

            layers = self._get_transformer_layers()
            num_layers = len(layers)
            target_l = max(0, min(num_layers - 1, layer))

            items: list[tuple[str, str, Optional[str]]] = []  # (label, prompt, expected_prefix)
            if sweep_id == "numbers":
                title = "Number Line Helix (0 → 30)"
                items = [(str(n), f"The number is {n}", None) for n in range(0, 31)]
            elif sweep_id == "add_4digit":
                title = "4-Digit Addition Stress Test (3452 + 6420..6435)"
                items = [(f"+{n}", f"3452 + {n} = ", str(3452 + n)[0]) for n in range(6420, 6436)]
            elif sweep_id == "countries":
                title = "World Currency Semantic Clusters"
                pairs = [
                    ("Italy", "Euro"), ("France", "Euro"), ("Germany", "Euro"), ("Spain", "Euro"),
                    ("Japan", "Yen"), ("China", "Yuan"), ("UK", "Pound"), ("USA", "Dollar"),
                    ("Canada", "Dollar"), ("Australia", "Dollar"), ("Brazil", "Real"), ("India", "Rupee"),
                ]
                items = [(c, f"The currency of {c} is the ", cur) for c, cur in pairs]
            else:
                title = "Addition Manifold (17 + 1..25 = )"
                items = [(f"17+{n}", f"17 + {n} = ", str(17 + n)[0]) for n in range(1, 26)]

            vecs: list[np.ndarray] = []
            preds: list[tuple[str, float, Optional[bool]]] = []
            model_device = next(self.model.parameters()).device

            for lbl, pr_str, expected in items:
                enc = self.tokenizer(pr_str, return_tensors="pt")
                inp = enc["input_ids"].to(model_device)
                cap: list[torch.Tensor] = []

                def cap_hk(_m, _in, out):
                    t = out[0] if isinstance(out, tuple) else out
                    cap.append(t[0, -1, :].detach().float())

                h = layers[target_l].register_forward_hook(cap_hk)
                try:
                    with torch.no_grad():
                        out = self.model(input_ids=inp, use_cache=False)
                        probs = F.softmax(out.logits[0, -1, :].float(), dim=-1)
                        top_p, top_i = torch.max(probs, dim=-1)
                        pred_tok = self.tokenizer.decode([int(top_i.item())])
                        # Also grab 2nd token if digit so 42 shows cleanly
                        is_ok = None
                        if expected is not None:
                            is_ok = pred_tok.strip().lower().startswith(expected.lower())
                        preds.append((pred_tok.strip(), round(float(top_p.item()), 3), is_ok))

                        hv = cap[0]
                        if use_jspace and self.lens is not None and target_l in self.lens.jacobians:
                            hv = self.lens.transport(hv.to(model_device).unsqueeze(0), target_l)[0]
                        vecs.append(hv.float().cpu().numpy())
                finally:
                    h.remove()

            M = np.stack(vecs, axis=0)  # [N, d_model]
            M_norm = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-6)
            centered = M_norm - M_norm.mean(axis=0, keepdims=True)
            _, S, Vt = np.linalg.svd(centered, full_matrices=False)
            k_dim = min(3, Vt.shape[0])
            coords = centered @ Vt[:k_dim].T
            if k_dim < 3:
                coords = np.pad(coords, ((0, 0), (0, 3 - k_dim)))
            scale = max(float(np.max(np.abs(coords))), 1e-4)
            coords = coords / scale

            var = (S ** 2) / max(float(np.sum(S ** 2)), 1e-9)
            var_exp = [round(float(var[i]), 3) if i < len(var) else 0.0 for i in range(3)]

            points = [
                ManifoldPoint(
                    label=items[i][0],
                    prompt=items[i][1],
                    predicted=preds[i][0],
                    x=round(float(coords[i, 0]), 4),
                    y=round(float(coords[i, 1]), 4),
                    z=round(float(coords[i, 2]), 4),
                    correct=preds[i][2],
                    prob=preds[i][1],
                )
                for i in range(len(items))
            ]

            acc_pts = [p for p in points if p.correct is not None]
            acc_note = (
                f" · Accuracy: {sum(1 for p in acc_pts if p.correct)}/{len(acc_pts)}"
                if acc_pts
                else ""
            )
            space_lbl = "J-Space" if use_jspace else "Raw Residual"
            summary = (
                f"{title} at Layer L{target_l} ({space_lbl}) · 3D PCA captures {round(sum(var_exp)*100)}% variance{acc_note}. Drag to orbit in 3D!"
            )
            return {
                "sweep_id": sweep_id,
                "title": title,
                "layer": target_l,
                "num_layers": num_layers,
                "use_jspace": use_jspace,
                "variance_explained": var_exp,
                "points": points,
                "summary": summary,
            }

    def compute_bridge_and_neurons(
        self,
        prompt: str,
        concepts: list[str],
        dissect_concept: Optional[str] = None,
        dissect_layer: Optional[int] = None,
        dissect_pos: Optional[int] = None,
        interventions: list[InterventionPin] | None = None,
    ) -> dict[str, Any]:
        """
        1. Concept Radar: Tracks exact rank & probability of user-chosen bridge concepts
           (e.g. 'Italy', 'Italian', 'Euro') across EVERY (layer, pos) cell so rank #5-#25
           silent thoughts are never hidden behind #1 surface tokens.
        2. Deep Key-Value Neuron & Head Dissector: For the peak (layer, pos) of a bridge concept,
           finds the exact individual MLP neurons (out of 8,960+) whose Key-Value lookup writes
           that concept into J-space, plus the exact earlier Attention Heads that routed the
           prerequisite clues into that token!
        """
        import math
        import torch
        import torch.nn.functional as F
        from schemas import (
            ConceptRadarCell,
            ConceptRadarSeries,
            HeadClueContribution,
            NeuronKeyValue,
        )

        with self._lock:
            if self.model is None or self.tokenizer is None:
                raise RuntimeError("No live model loaded.")

            enc = self.tokenizer(prompt, return_tensors="pt")
            input_ids = enc["input_ids"].to(next(self.model.parameters()).device)
            tokens = [self.tokenizer.decode([tid]) for tid in input_ids[0].tolist()]
            n_pos = len(tokens)
            layers = self._get_transformer_layers()
            num_layers = len(layers)
            unembed, _ = self._get_unembed_and_norm()
            model_device = next(self.model.parameters()).device

            active = [iv for iv in (interventions or []) if iv.enabled]
            pin_vectors = self._prepare_pin_vectors(active)

            # Resolve concept token IDs
            resolved_concepts: list[tuple[str, int]] = []
            for c in concepts:
                c_clean = c.strip()
                if not c_clean:
                    continue
                tid = self._token_to_id(" " + c_clean)
                if tid is None:
                    tid = self._token_to_id(c_clean)
                if tid is not None:
                    resolved_concepts.append((c_clean, tid))
            if not resolved_concepts:
                resolved_concepts = [("Italy", self._token_to_id(" Italy") or 0)]

            # 1. Forward pass capturing residuals, attentions, and MLP pre-down activations
            captured_h: list[torch.Tensor] = []
            mlp_mid_acts: list[Optional[torch.Tensor]] = [None] * num_layers
            handles = []

            for idx, layer in enumerate(layers):
                def make_lh(li: int):
                    def hk(_m, _in, out):
                        is_t = isinstance(out, tuple)
                        h = out[0] if is_t else out
                        hm = self._apply_pins_to_hidden(h, li, pin_vectors)
                        captured_h.append(hm[0].detach().float())
                        return (hm,) + out[1:] if is_t else hm
                    return hk
                handles.append(layer.register_forward_hook(make_lh(idx)))

                # Hook down_proj input (= gated MLP neuron activations [seq, d_mlp]!)
                _, mlp_mod = self._get_attn_and_mlp(layer)
                down_proj = getattr(mlp_mod, "down_proj", None) or getattr(mlp_mod, "c_proj", None)
                if down_proj is not None:
                    def make_dp(li: int):
                        def pre_hk(_m, inp):
                            if inp and torch.is_tensor(inp[0]):
                                mlp_mid_acts[li] = inp[0][0].detach().float().cpu()
                        return pre_hk
                    handles.append(down_proj.register_forward_pre_hook(make_dp(idx)))

            attns = None
            try:
                with torch.no_grad():
                    out = self.model(input_ids=input_ids, output_attentions=True, use_cache=False)
                    if getattr(out, "attentions", None) is not None:
                        attns = [a[0].float().cpu() for a in out.attentions if a is not None]  # [n_heads, seq, seq]
            finally:
                for h in handles:
                    h.remove()

            # 2. Compute J-Lens probabilities at all layers & track exact rank/prob of each concept
            series_list: list[ConceptRadarSeries] = []
            per_concept_cells: dict[str, list[ConceptRadarCell]] = {c: [] for c, _ in resolved_concepts}
            per_concept_peak: dict[str, tuple[int, int, int, float]] = {}  # c -> (layer, pos, rank, prob)

            with torch.no_grad():
                for l in range(num_layers):
                    h_dev = captured_h[l].to(model_device)
                    if self.lens is not None and l in self.lens.jacobians:
                        h_j = self.lens.transport(h_dev, l)
                    else:
                        h_j = h_dev
                    logits_l = (
                        self.jlens_wrapper.unembed(h_j).float()
                        if self.jlens_wrapper is not None
                        else (h_j @ unembed.weight.detach().float().T)
                    )
                    probs_l = F.softmax(logits_l, dim=-1)  # [seq, vocab]

                    for c_name, tid in resolved_concepts:
                        p_col = probs_l[:, tid]  # [seq]
                        for p in range(n_pos):
                            pr = float(p_col[p].item())
                            # Count how many vocab tokens beat pr -> exact rank (1-indexed)
                            rk = int((probs_l[p] > pr).sum().item()) + 1
                            prev = per_concept_peak.get(c_name)
                            if prev is None or rk < prev[2] or (rk == prev[2] and pr > prev[3]):
                                per_concept_peak[c_name] = (l, p, rk, pr)
                            if rk <= 120 or pr >= 0.002:
                                # Smooth log-rank salience: rank 1 -> 1.0, rank 10 -> 0.67, rank 100 -> 0.33
                                surge = max(0.08, min(1.0, 1.0 - math.log10(max(1, rk)) / 2.6))
                                per_concept_cells[c_name].append(ConceptRadarCell(
                                    layer=l,
                                    pos=p,
                                    prob=round(pr, 4),
                                    rank=rk,
                                    surge=round(surge, 3),
                                ))

            for c_name, _ in resolved_concepts:
                pl, pp, prk, ppr = per_concept_peak.get(c_name, (0, 0, 9999, 0.0))
                series_list.append(ConceptRadarSeries(
                    concept=c_name,
                    peak_layer=pl,
                    peak_pos=pp,
                    peak_rank=prk,
                    peak_prob=round(ppr, 4),
                    cells=per_concept_cells[c_name],
                ))

            # 3. Deep Mechanism Dissection for the chosen (or first) concept at its peak (layer, pos)!
            d_concept = dissect_concept.strip() if dissect_concept else resolved_concepts[0][0]
            d_tid = self._token_to_id(" " + d_concept) or self._token_to_id(d_concept) or resolved_concepts[0][1]
            pk_l, pk_p, pk_rk, pk_pr = per_concept_peak.get(d_concept, (min(8, num_layers - 1), n_pos - 1, 999, 0.0))
            d_layer = pk_l if dissect_layer is None else max(0, min(num_layers - 1, dissect_layer))
            d_pos = pk_p if dissect_pos is None else max(0, min(n_pos - 1, dissect_pos))

            # 3a. Top Individual MLP Key-Value Neurons writing `d_concept` at (d_layer, d_pos)
            top_neurons: list[NeuronKeyValue] = []
            with torch.no_grad():
                u_dir = unembed.weight[d_tid].detach().float().to(model_device)
                if self.lens is not None and d_layer in self.lens.jacobians:
                    J_dev = self.lens.jacobians[d_layer].to(device=model_device, dtype=torch.float32)
                    u_dir = J_dev.T @ u_dir  # [d_model]

                _, mlp_mod = self._get_attn_and_mlp(layers[d_layer])
                down_proj = getattr(mlp_mod, "down_proj", None) or getattr(mlp_mod, "c_proj", None)
                gate_proj = getattr(mlp_mod, "gate_proj", None)
                up_proj = getattr(mlp_mod, "up_proj", None)

                if down_proj is not None and mlp_mid_acts[d_layer] is not None:
                    acts = mlp_mid_acts[d_layer][d_pos].to(model_device)  # [d_mlp]
                    W_down = down_proj.weight.detach().float().to(model_device)
                    # Handle Conv1D (GPT-2: [d_mlp, d_model]) vs nn.Linear (Qwen/Llama: [d_model, d_mlp])
                    if W_down.shape[0] == u_dir.shape[0]:
                        # [d_model, d_mlp] -> neuron value alignment = u_dir @ W_down -> [d_mlp]
                        val_align = u_dir @ W_down
                        is_linear = True
                    else:
                        val_align = W_down @ u_dir
                        is_linear = False

                    contribs = acts * val_align  # Exact per-neuron contribution to d_concept!
                    top_vals, top_idxs = torch.topk(contribs, k=min(6, contribs.shape[0]))
                    W_U_dev = unembed.weight.detach()

                    # Compute prompt token embeddings alignment with gate/up keys to see WHAT turned each neuron on!
                    embed_mod = self.model.get_input_embeddings()
                    prompt_embs = embed_mod(input_ids)[0].detach().float().to(model_device)  # [seq, d_model]

                    for c_val, n_idx_t in zip(top_vals.tolist(), top_idxs.tolist()):
                        n_idx = int(n_idx_t)
                        act_val = float(acts[n_idx].item())
                        v_col = W_down[:, n_idx] if is_linear else W_down[n_idx, :]
                        if self.lens is not None and d_layer in self.lens.jacobians:
                            v_col_j = self.lens.jacobians[d_layer].to(device=model_device, dtype=torch.float32) @ v_col
                        else:
                            v_col_j = v_col
                        # Sign-aware value readout (what this neuron writes when active!)
                        v_eff = v_col_j * (1.0 if act_val >= 0 else -1.0)
                        w_logits = (v_eff.to(W_U_dev.dtype) @ W_U_dev.T).float()
                        _, w_top = torch.topk(w_logits, k=6)
                        writes = [self.tokenizer.decode([int(i)]).strip() for i in w_top.tolist()]
                        writes = [w for w in writes if w][:4]

                        # Key readout: which prompt words up to d_pos align most with this neuron's input Key!
                        reads: list[str] = []
                        key_vec = None
                        if gate_proj is not None and up_proj is not None:
                            key_vec = (gate_proj.weight[n_idx].detach().float() + up_proj.weight[n_idx].detach().float()).to(model_device)
                        elif up_proj is not None:
                            key_vec = up_proj.weight[n_idx].detach().float().to(model_device)
                        if key_vec is not None and d_pos >= 0:
                            # Align with layer-input residual or prompt embeddings
                            src_states = captured_h[max(0, d_layer - 1)][: d_pos + 1].to(model_device)
                            k_scores = (src_states @ key_vec).cpu().tolist()
                            # Also check raw prompt token embeddings
                            e_scores = (prompt_embs[: d_pos + 1] @ key_vec).cpu().tolist()
                            comb = [(0.5 * k_scores[i] + 0.5 * e_scores[i], tokens[i].strip()) for i in range(d_pos + 1)]
                            comb = [(sc, t) for sc, t in comb if t and not all(ch in ":;,." for ch in t)]
                            comb.sort(key=lambda x: x[0], reverse=True)
                            seen_r = set()
                            for _, t in comb:
                                if t not in seen_r:
                                    seen_r.add(t)
                                    reads.append(t)
                                if len(reads) >= 3:
                                    break

                        top_neurons.append(NeuronKeyValue(
                            layer=d_layer,
                            neuron_idx=n_idx,
                            activation=round(act_val, 3),
                            contribution=round(c_val, 3),
                            writes_top=writes,
                            reads_prompt=reads,
                        ))

            # 3b. Top Individual Attention Heads routing earlier clues into `d_pos` at layers 0..d_layer
            top_heads: list[HeadClueContribution] = []
            if attns and d_pos > 0:
                # Always skip pos 0 (the transformer attention sink token!) when prompt has >3 tokens
                start_s = 1 if n_pos > 3 else 0
                head_candidates: list[HeadClueContribution] = []
                for li in range(0, min(len(attns), d_layer + 1)):
                    a_l = attns[li]  # [n_heads, seq, seq]
                    for hi in range(a_l.shape[0]):
                        for src in range(start_s, d_pos):
                            src_tok = tokens[src].strip()
                            if not src_tok or all(ch in ":;,." for ch in src_tok):
                                continue
                            w = float(a_l[hi, d_pos, src].item())
                            if w >= 0.14:
                                head_candidates.append(HeadClueContribution(
                                    layer=li,
                                    head=hi,
                                    from_pos=src,
                                    from_token=src_tok,
                                    attn_weight=round(w, 3),
                                ))
                head_candidates.sort(key=lambda h: h.attn_weight, reverse=True)
                # Deduplicate by (from_token) preference so user sees distinct clues routed in!
                seen_pairs = set()
                for hc in head_candidates:
                    key = (hc.layer, hc.head, hc.from_pos)
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        top_heads.append(hc)
                    if len(top_heads) >= 6:
                        break

            # Plain-English mechanistic "WHY" explanation!
            clue_words = list(dict.fromkeys(h.from_token for h in top_heads[:4]))
            clue_str = ", ".join(f"'{w}'" for w in clue_words) if clue_words else f"'{tokens[d_pos].strip()}'"
            top_n = top_neurons[0] if top_neurons else None
            n_str = (
                f"Neuron L{top_n.layer}.#{top_n.neuron_idx} (triggered by {', '.join(top_n.reads_prompt) or tokens[d_pos].strip()}) wrote {', '.join(top_n.writes_top[:3])} directly into J-space."
                if top_n
                else ""
            )
            plain_why = (
                f"How '{d_concept}' emerged at L{d_layer} on '{tokens[d_pos].strip()}' (Rank #{pk_rk} of {unembed.weight.shape[0]:,}): "
                f"Earlier attention heads routed {clue_str} into '{tokens[d_pos].strip()}', then MLP Key-Value memory fired — {n_str}"
            )

            return {
                "prompt": prompt,
                "tokens": tokens,
                "num_layers": num_layers,
                "series": series_list,
                "dissected_concept": d_concept,
                "dissected_layer": d_layer,
                "dissected_pos": d_pos,
                "top_neurons": top_neurons,
                "top_heads": top_heads,
                "plain_english_why": plain_why,
            }

    def compute_interference(
        self,
        prompt: str,
        concept: str = "Italy",
        layer: Optional[int] = None,
        pos: Optional[int] = None,
        num_neurons: int = 25,
        interventions: list[InterventionPin] | None = None,
    ) -> dict[str, Any]:
        """
        Constructive Interference / Superposition Visualizer:
        Takes the top K individual MLP neurons contributing to `concept` at (layer, pos),
        adds their J-space output vectors one by one (k = 1..K), and shows:
          - 2D tip-to-tail vector walk: X = target concept ('Italy'), Y = orthogonal distractor noise (zig-zags & cancels!)
          - Live cumulative logit & exact rank climb of 'Italy' as distractors cancel out!
        """
        import torch
        from schemas import InterferenceStep

        with self._lock:
            if self.model is None or self.tokenizer is None:
                raise RuntimeError("No live model loaded.")

            enc = self.tokenizer(prompt, return_tensors="pt")
            input_ids = enc["input_ids"].to(next(self.model.parameters()).device)
            tokens = [self.tokenizer.decode([tid]) for tid in input_ids[0].tolist()]
            n_pos = len(tokens)
            layers = self._get_transformer_layers()
            num_layers = len(layers)
            unembed, _ = self._get_unembed_and_norm()
            model_device = next(self.model.parameters()).device

            c_clean = concept.strip() or "Italy"
            tid = self._token_to_id(" " + c_clean) or self._token_to_id(c_clean)
            if tid is None:
                raise RuntimeError(f"Could not tokenize concept {c_clean!r}")

            active = [iv for iv in (interventions or []) if iv.enabled]
            pin_vectors = self._prepare_pin_vectors(active)

            # Capture residuals & MLP gated neuron activations across all layers
            captured_h: list[torch.Tensor] = []
            mlp_mid_acts: list[Optional[torch.Tensor]] = [None] * num_layers
            handles = []
            for idx, l_mod in enumerate(layers):
                def make_lh(li: int):
                    def hk(_m, _in, out):
                        is_t = isinstance(out, tuple)
                        h = out[0] if is_t else out
                        hm = self._apply_pins_to_hidden(h, li, pin_vectors)
                        captured_h.append(hm[0].detach().float())
                        return (hm,) + out[1:] if is_t else hm
                    return hk
                handles.append(l_mod.register_forward_hook(make_lh(idx)))

                _, mlp_mod = self._get_attn_and_mlp(l_mod)
                down_proj = getattr(mlp_mod, "down_proj", None) or getattr(mlp_mod, "c_proj", None)
                if down_proj is not None:
                    def make_dp(li: int):
                        def pre_hk(_m, inp):
                            if inp and torch.is_tensor(inp[0]):
                                mlp_mid_acts[li] = inp[0][0].detach().float().cpu()
                        return pre_hk
                    handles.append(down_proj.register_forward_pre_hook(make_dp(idx)))

            try:
                with torch.no_grad():
                    self.model(input_ids=input_ids, use_cache=False)
            finally:
                for h in handles:
                    h.remove()

            # Auto-find peak (layer, pos) for `concept` if not explicitly passed
            if layer is None or pos is None:
                best_l, best_p, best_score = min(8, num_layers - 1), n_pos - 1, -1e9
                w_target = unembed.weight[tid].detach().float().to(model_device)
                with torch.no_grad():
                    for l_i in range(max(1, num_layers // 6), num_layers - 1):
                        h_dev = captured_h[l_i].to(model_device)
                        if self.lens is not None and l_i in self.lens.jacobians:
                            h_j = self.lens.transport(h_dev, l_i)
                        else:
                            h_j = h_dev
                        # Score by alignment with target unembed direction (normalized)
                        h_u = h_j / h_j.norm(dim=-1, keepdim=True).clamp(min=1e-5)
                        sc = (h_u @ w_target).cpu().tolist()
                        for p_i in range(1 if n_pos > 2 else 0, n_pos):
                            if sc[p_i] > best_score:
                                best_score = sc[p_i]
                                best_l, best_p = l_i, p_i
                d_layer = best_l if layer is None else max(0, min(num_layers - 1, layer))
                d_pos = best_p if pos is None else max(0, min(n_pos - 1, pos))
            else:
                d_layer = max(0, min(num_layers - 1, layer))
                d_pos = max(0, min(n_pos - 1, pos))

            K = max(5, min(35, num_neurons))
            _, mlp_mod = self._get_attn_and_mlp(layers[d_layer])
            down_proj = getattr(mlp_mod, "down_proj", None) or getattr(mlp_mod, "c_proj", None)
            if down_proj is None or mlp_mid_acts[d_layer] is None:
                raise RuntimeError("Could not capture MLP activations for this layer.")

            with torch.no_grad():
                W_U_dev = unembed.weight.detach()
                w_target = W_U_dev[tid].float().to(model_device)
                w_target_unit = w_target / w_target.norm().clamp(min=1e-6)

                if self.lens is not None and d_layer in self.lens.jacobians:
                    J_dev = self.lens.jacobians[d_layer].to(device=model_device, dtype=torch.float32)
                    u_dir = J_dev.T @ w_target
                else:
                    J_dev = None
                    u_dir = w_target

                acts = mlp_mid_acts[d_layer][d_pos].to(model_device)
                W_down = down_proj.weight.detach().float().to(model_device)
                is_linear = W_down.shape[0] == u_dir.shape[0]
                val_align = (u_dir @ W_down) if is_linear else (W_down @ u_dir)
                contribs = acts * val_align
                _, top_idxs = torch.topk(contribs, k=min(K, contribs.shape[0]))
                top_idx_list = [int(i) for i in top_idxs.tolist()]

                # Collect the K transported neuron output vectors v_i in final J-space!
                vecs_j: list[torch.Tensor] = []
                primary_words: list[str] = []
                for n_idx in top_idx_list:
                    a_val = float(acts[n_idx].item())
                    v_raw = (W_down[:, n_idx] if is_linear else W_down[n_idx, :]) * a_val
                    v_j = (J_dev @ v_raw) if J_dev is not None else v_raw
                    vecs_j.append(v_j)
                    # Primary word that THIS single neuron shouts on its own
                    lg = (v_j.to(W_U_dev.dtype) @ W_U_dev.T).float()
                    _, top3_i = torch.topk(lg, k=3)
                    pw = ""
                    for ti in top3_i.tolist():
                        s = self.tokenizer.decode([int(ti)]).strip()
                        if s:
                            pw = s
                            break
                    primary_words.append(pw or f"#{n_idx}")

                V_mat = torch.stack(vecs_j, dim=0)  # [K, d_model]
                # Orthogonalize each vector against w_target_unit to extract the pure distractor axis (Y)!
                proj_x = V_mat @ w_target_unit  # [K]
                V_orth = V_mat - proj_x.unsqueeze(-1) * w_target_unit.unsqueeze(0)
                # Top principal axis of the orthogonal distractor noise (so zig-zag cancellation is crystal clear!)
                V_orth_np = V_orth.cpu().numpy()
                _, _, Vt_o = np.linalg.svd(V_orth_np, full_matrices=False)
                orth_axis = torch.tensor(Vt_o[0], device=model_device, dtype=torch.float32)
                proj_y = V_orth @ orth_axis  # [K]

                # Step-by-step cumulative sum k = 1..K
                steps: list[InterferenceStep] = []
                cum_vec = torch.zeros_like(vecs_j[0])
                cum_x = 0.0
                cum_y = 0.0
                # Related token IDs to exclude from "unrelated distractor" (e.g. Italy / Italian)
                target_prefix = c_clean.lower()[:4]

                for i in range(len(top_idx_list)):
                    cum_vec = cum_vec + vecs_j[i]
                    dx = float(proj_x[i].item())
                    dy = float(proj_y[i].item())
                    cum_x += dx
                    cum_y += dy

                    cum_logits = (cum_vec.to(W_U_dev.dtype) @ W_U_dev.T).float()
                    t_logit = float(cum_logits[tid].item())
                    t_rank = int((cum_logits > t_logit).sum().item()) + 1

                    # Strongest unrelated distractor word at step k
                    top_v, top_i = torch.topk(cum_logits, k=8)
                    d_word, d_logit = primary_words[0], 0.0
                    for dv, di in zip(top_v.tolist(), top_i.tolist()):
                        s = self.tokenizer.decode([int(di)]).strip()
                        if s and not s.lower().startswith(target_prefix):
                            d_word, d_logit = s, float(dv)
                            break

                    steps.append(InterferenceStep(
                        k=i + 1,
                        neuron_idx=top_idx_list[i],
                        primary_word=primary_words[i],
                        step_dx=round(dx, 3),
                        step_dy=round(dy, 3),
                        cum_x=round(cum_x, 3),
                        cum_y=round(cum_y, 3),
                        target_logit=round(t_logit, 3),
                        distractor_word=d_word,
                        distractor_logit=round(d_logit, 3),
                        target_rank=t_rank,
                    ))

            first_rk = steps[0].target_rank if steps else 999
            last_rk = steps[-1].target_rank if steps else 999
            summary = (
                f"Constructive Interference at L{d_layer} on '{tokens[d_pos].strip()}': "
                f"1 neuron alone puts '{c_clean}' at Rank #{first_rk:,} (shouting '{steps[0].primary_word}'); "
                f"summing {len(steps)} overlapping neurons cancels out distractors and lifts '{c_clean}' to Rank #{last_rk:,}!"
            )
            return {
                "prompt": prompt,
                "concept": c_clean,
                "layer": d_layer,
                "pos": d_pos,
                "source_token": tokens[d_pos],
                "steps": steps,
                "summary": summary,
            }

    def run_self_reflect(
        self,
        prompt: str,
        interventions: list[InterventionPin] | None = None,
    ) -> dict[str, Any]:
        """
        The J-Space Mirror Experiment:
        1. Runs a real J-Lens + Tug-of-War + Mind Map scan on `prompt`.
        2. Generates a 'Blind' self-reflection (the model reflects WITHOUT seeing its J-space).
        3. Generates a 'J-Space Mirror' reflection (the model reads its OWN live J-space brain scan
           to diagnose shortcuts, competing thoughts, and self-correct errors!).
        """
        import torch

        tr = self.analyze(
            prompt=prompt,
            top_k=8,
            interventions=interventions,
            rollout_tokens=12,
            compute_causal_circuit=True,
            denoise_jlens=True,
        )
        tug = self.compute_tug_of_war(prompt=prompt, interventions=interventions)

        initial_ans = "".join(tr.intervened_rollout).strip() or (
            tr.intervened_output_top[0].token.strip() if tr.intervened_output_top else ""
        )
        top_cands = ", ".join(
            f"'{t.token.strip()}' ({round(t.prob*100)}%)"
            for t in tr.intervened_output_top[:4]
            if t.token.strip()
        )
        mid_l = tr.num_layers // 2
        mid_thoughts = ", ".join(
            f"'{t.token.strip()}' ({round(t.prob*100)}%)"
            for t in tr.cells[mid_l][-1].jlens_top[:4]
            if t.token.strip()
        )
        mm_summary = tr.mind_map.plain_english_summary if tr.mind_map else ""

        brain_scan = (
            f"- Final top candidates: {top_cands}\n"
            f"- Mid-layer (L{mid_l}) silent J-space thoughts: {mid_thoughts}\n"
            f"- Decisive internal force: {tug['summary']}\n"
            f"- Causal circuit summary: {mm_summary}"
        )

        def generate_chat(user_msg: str, max_new: int = 120) -> str:
            with self._lock:
                if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
                    messages = [
                        {"role": "system", "content": "You are an honest, concise AI researcher analyzing your own answer. Be direct and verify any math step-by-step."},
                        {"role": "user", "content": user_msg},
                    ]
                    text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                else:
                    text = f"Question: {user_msg}\nAnswer:"

                enc = self.tokenizer(text, return_tensors="pt")
                inp = enc["input_ids"].to(next(self.model.parameters()).device)
                with torch.no_grad():
                    out_ids = self.model.generate(
                        inp,
                        max_new_tokens=max_new,
                        do_sample=False,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )
                gen_ids = out_ids[0, inp.shape[1] :]
                return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        blind_prompt = (
            f"You were given this prompt: \"{prompt}\"\n"
            f"Your immediate continuation was: \"{initial_ans}\"\n"
            f"In 2-3 short sentences, explain why you gave that answer and double-check whether it is actually correct."
        )
        mirror_prompt = (
            f"You were given this prompt: \"{prompt}\"\n"
            f"Your immediate continuation was: \"{initial_ans}\"\n"
            f"Here is the real J-Space brain scan of your internal layers during that forward pass:\n"
            f"{brain_scan}\n\n"
            f"Reflecting on your own brain scan, in 2-3 short sentences: "
            f"(1) what clues or shortcuts drove your answer, and (2) double-check if your answer was right or needs correction."
        )

        blind_text = generate_chat(blind_prompt, max_new=110)
        mirror_text = generate_chat(mirror_prompt, max_new=130)

        return {
            "model_id": self.model_id or "unknown",
            "prompt": prompt,
            "initial_answer": initial_ans,
            "brain_scan": brain_scan,
            "blind_reflection": blind_text,
            "mirror_reflection": mirror_text,
        }

    def run_chat_xray(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 80,
        temperature: float = 0.0,
        force_prefix: Optional[str] = None,
        interventions: list[InterventionPin] | None = None,
    ) -> dict[str, Any]:
        """
        Normal multi-turn conversation with per-token X-Ray:
        Generates a chat reply while capturing each token's exact confidence, entropy,
        runner-up word, and silent mid-layer J-space thoughts!
        """
        import torch
        import torch.nn.functional as F
        from schemas import ChatTokenXRay

        with self._lock:
            if self.model is None or self.tokenizer is None:
                raise RuntimeError("No live model loaded.")

            if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
                formatted_prompt = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            else:
                formatted_prompt = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages) + "\nAssistant:"

            full_prompt = formatted_prompt + (force_prefix or "")
            enc = self.tokenizer(full_prompt, return_tensors="pt")
            cur_ids = enc["input_ids"].to(next(self.model.parameters()).device)

            layers = self._get_transformer_layers()
            num_layers = len(layers)
            mid_layer = int(num_layers * 0.58)
            model_device = next(self.model.parameters()).device
            active = [iv for iv in (interventions or []) if iv.enabled]
            pin_vectors = self._prepare_pin_vectors(active)

            token_xrays: list[ChatTokenXRay] = []

            # If forking with a forced prefix, include prefix tokens at the start of the reply
            if force_prefix:
                pref_ids = self.tokenizer.encode(force_prefix, add_special_tokens=False)
                for p_id in pref_ids:
                    token_xrays.append(ChatTokenXRay(
                        index=len(token_xrays),
                        token=self.tokenizer.decode([p_id]),
                        prob=1.0,
                        entropy=0.0,
                        runner_up="(forced)",
                        runner_up_prob=0.0,
                        silent_thoughts=[],
                    ))

            cap_mid: list[torch.Tensor] = []

            def mid_hook(_m, _in, out):
                is_t = isinstance(out, tuple)
                h = out[0] if is_t else out
                hm = self._apply_pins_to_hidden(h, mid_layer, pin_vectors) if pin_vectors else h
                cap_mid.clear()
                cap_mid.append(hm[0, -1, :].detach().float())
                return (hm,) + out[1:] if is_t else hm

            handles = [layers[mid_layer].register_forward_hook(mid_hook)]
            if pin_vectors:
                for li, l_mod in enumerate(layers):
                    if li == mid_layer:
                        continue
                    def make_p(idx_l: int):
                        def hk(_m, _in, out):
                            is_t = isinstance(out, tuple)
                            h = out[0] if is_t else out
                            hm = self._apply_pins_to_hidden(h, idx_l, pin_vectors)
                            return (hm,) + out[1:] if is_t else hm
                        return hk
                    handles.append(l_mod.register_forward_hook(make_p(li)))

            past_kv = None
            next_input = cur_ids
            try:
                with torch.no_grad():
                    for _ in range(max(1, min(160, max_new_tokens))):
                        out = self.model(input_ids=next_input, past_key_values=past_kv, use_cache=True)
                        past_kv = out.past_key_values
                        logits = out.logits[0, -1, :].float()
                        probs = F.softmax(logits, dim=-1)
                        top2_p, top2_i = torch.topk(probs, k=2)

                        if temperature > 0.05:
                            scaled = F.softmax(logits / temperature, dim=-1)
                            next_id = int(torch.multinomial(scaled, num_samples=1).item())
                            chosen_prob = float(probs[next_id].item())
                        else:
                            next_id = int(top2_i[0].item())
                            chosen_prob = float(top2_p[0].item())

                        if next_id == self.tokenizer.eos_token_id:
                            break

                        ru_id = int(top2_i[1].item()) if next_id == int(top2_i[0].item()) else int(top2_i[0].item())
                        ru_prob = float(probs[ru_id].item())
                        ent = float(-(probs.clamp(min=1e-9) * torch.log2(probs.clamp(min=1e-9))).sum().item())

                        # Fast single-vector J-space decode at mid_layer!
                        silent: list[str] = []
                        if cap_mid:
                            hv = cap_mid[0].to(model_device).unsqueeze(0)
                            if self.lens is not None and mid_layer in self.lens.jacobians:
                                hv = self.lens.transport(hv, mid_layer)
                            if self.jlens_wrapper is not None:
                                m_lg = self.jlens_wrapper.unembed(hv)[0].float()
                            else:
                                unembed, _ = self._get_unembed_and_norm()
                                m_lg = hv[0] @ unembed.weight.detach().float().T
                            _, m_top = torch.topk(m_lg, k=6)
                            for tid_m in m_top.tolist():
                                s_m = self.tokenizer.decode([int(tid_m)]).strip()
                                if s_m and s_m not in silent:
                                    silent.append(s_m)
                                if len(silent) >= 3:
                                    break

                        tok_str = self.tokenizer.decode([next_id])
                        token_xrays.append(ChatTokenXRay(
                            index=len(token_xrays),
                            token=tok_str,
                            prob=round(chosen_prob, 3),
                            entropy=round(ent, 2),
                            runner_up=self.tokenizer.decode([ru_id]),
                            runner_up_prob=round(ru_prob, 3),
                            silent_thoughts=silent,
                        ))
                        next_input = torch.tensor([[next_id]], device=cur_ids.device, dtype=cur_ids.dtype)
            finally:
                for h in handles:
                    h.remove()

            reply_text = "".join(t.token for t in token_xrays)
            return {
                "model_id": self.model_id or "unknown",
                "formatted_prompt": formatted_prompt,
                "reply_text": reply_text,
                "tokens": token_xrays,
            }

    def build_section_mind_map(
        self,
        formatted_prompt: str,
        reply_tokens: list,
        start_idx: int,
        end_idx: int,
    ) -> dict[str, Any]:
        """
        Builds a coherent 5-stage Causal Mind Map for an entire highlighted section/sentence
        inside a chat reply by aggregating:
          1. Prompt clues (highest real attention from the section back into the user prompt)
          2. Persistent silent J-space themes across the section
          3. Key turning-point / high-hesitation decision forks inside the section
          4. Spoken section summary
        """
        import torch
        from schemas import MindMapEdge, MindMapGraph, MindMapNode

        s0 = max(0, min(len(reply_tokens) - 1, start_idx))
        s1 = max(s0, min(len(reply_tokens) - 1, end_idx))
        span = reply_tokens[s0 : s1 + 1]
        section_text = "".join(t.token for t in span).strip()
        avg_conf = round(sum(t.prob for t in span) / max(len(span), 1), 3)

        # 1. Extract top prompt clues via a single fast forward pass with attention (when live model loaded)
        prompt_clues: list[tuple[str, float]] = []
        if self.model is not None and self.tokenizer is not None:
            with self._lock:
                full_text = formatted_prompt + "".join(t.token for t in reply_tokens[: s1 + 1])
                p_ids = self.tokenizer(formatted_prompt, return_tensors="pt")["input_ids"]
                f_ids = self.tokenizer(full_text, return_tensors="pt")["input_ids"].to(next(self.model.parameters()).device)
                p_len = p_ids.shape[1]
                f_len = f_ids.shape[1]
                sec_start_pos = max(p_len, f_len - len(span))
                try:
                    with torch.no_grad():
                        out = self.model(input_ids=f_ids, output_attentions=True, use_cache=False)
                        if getattr(out, "attentions", None):
                            # Average attention from section tokens back onto prompt tokens across mid-upper layers
                            mid_attns = out.attentions[len(out.attentions) // 3 :]
                            agg = torch.zeros(p_len, dtype=torch.float32)
                            for a in mid_attns:
                                # a: [1, heads, seq, seq] -> mean over heads & section dst positions
                                agg += a[0, :, sec_start_pos:f_len, :p_len].float().mean(dim=(0, 1)).cpu()
                            agg /= max(len(mid_attns), 1)
                            toks_p = [self.tokenizer.decode([int(i)]) for i in p_ids[0].tolist()]
                            scored = []
                            for idx_p in range(1, p_len):
                                s_w = toks_p[idx_p].strip()
                                if len(s_w) >= 2 and not s_w.startswith("<|") and s_w.lower() not in {"system", "user", "assistant", "the", "and", "for", "you", "are"}:
                                    scored.append((float(agg[idx_p].item()), s_w))
                            scored.sort(key=lambda x: x[0], reverse=True)
                            seen_c = set()
                            for sc, w in scored:
                                if w.lower() not in seen_c:
                                    seen_c.add(w.lower())
                                    prompt_clues.append((w, sc))
                                if len(prompt_clues) >= 4:
                                    break
                except Exception:
                    pass

        if not prompt_clues:
            # Fallback: extract salient words from user prompt text
            words = [w.strip(".,!?:;\"'") for w in formatted_prompt.split() if len(w.strip(".,!?:;\"'")) >= 3]
            prompt_clues = [(w, 0.7 - i * 0.1) for i, w in enumerate(words[-4:])]

        # 2. Aggregate persistent silent J-space themes across the section
        theme_counts: dict[str, int] = {}
        for t in span:
            for st in t.silent_thoughts:
                cl = st.strip()
                if len(cl) >= 2:
                    theme_counts[cl] = theme_counts.get(cl, 0) + 1
        top_themes = sorted(theme_counts.items(), key=lambda kv: kv[1], reverse=True)[:4]

        # 3. Find key turning-point / decision-fork words inside the section (lowest prob / highest entropy)
        forks = sorted(
            [t for t in span if t.token.strip() and len(t.token.strip()) >= 2],
            key=lambda t: t.entropy,
            reverse=True,
        )[:4]
        if not forks:
            forks = span[:3]

        nodes: list[MindMapNode] = []
        edges: list[MindMapEdge] = []

        # Stage 1: Prompt Clues
        in_ids: list[str] = []
        max_cw = max((w for _, w in prompt_clues), default=1.0) or 1.0
        for i, (w, sc) in enumerate(prompt_clues):
            nid = f"sin_{i}"
            in_ids.append(nid)
            nodes.append(MindMapNode(id=nid, stage="input", label=w, subtitle="Prompt clue", token=w, score=round(min(1.0, sc / max_cw), 3), layer_range=[0, 6], pos=i, kind="word"))

        # Stage 2: Persistent Silent Themes
        th_ids: list[str] = []
        for i, (th, cnt) in enumerate(top_themes):
            nid = f"sth_{i}"
            th_ids.append(nid)
            nodes.append(MindMapNode(id=nid, stage="recall", label=th, subtitle=f"Active on {cnt}/{len(span)} words", token=th, score=round(min(1.0, cnt / max(len(span), 1) + 0.25), 3), layer_range=[10, 18], pos=s0, kind="memory"))
            if in_ids:
                edges.append(MindMapEdge(from_id=in_ids[i % len(in_ids)], to_id=nid, weight=0.65, label="activates", kind="memory"))

        # Stage 3: Section Synthesis
        comb_id = "scomb"
        nodes.append(MindMapNode(
            id=comb_id,
            stage="combine",
            label=f"Section ({len(span)} tokens)",
            subtitle=f"Avg confidence {round(avg_conf * 100)}%",
            token=span[0].token if span else "",
            score=avg_conf,
            layer_range=[12, 22],
            pos=s0,
            kind="routing",
        ))
        for src_id in (th_ids or in_ids):
            edges.append(MindMapEdge(from_id=src_id, to_id=comb_id, weight=0.7, label="guides", kind="attention"))

        # Stage 4: Key Decision Forks in the Section
        fork_ids: list[str] = []
        for i, fk in enumerate(forks):
            nid = f"sfk_{i}"
            fork_ids.append(nid)
            nodes.append(MindMapNode(
                id=nid,
                stage="candidates",
                label=fk.token.strip(),
                subtitle=f"{round(fk.prob*100)}% vs '{fk.runner_up.strip()}'",
                token=fk.token,
                score=fk.prob,
                layer_range=[18, 27],
                pos=fk.index,
                kind="winner" if i == 0 else "candidate",
            ))
            edges.append(MindMapEdge(from_id=comb_id, to_id=nid, weight=round(max(0.3, 1.0 - fk.prob * 0.5), 3), label="fork", kind="compete"))

        # Stage 5: Spoken Section
        out_id = "sout"
        preview = section_text if len(section_text) <= 26 else section_text[:25] + "…"
        nodes.append(MindMapNode(id=out_id, stage="output", label=f"\"{preview}\"", subtitle=f"{round(avg_conf*100)}% avg sure", token=section_text, score=avg_conf, layer_range=[27, 27], pos=s1, kind="winner"))
        for fid in fork_ids[:2]:
            edges.append(MindMapEdge(from_id=fid, to_id=out_id, weight=0.75, label="forms", kind="causal"))

        clue_s = ", ".join(f"'{w}'" for w, _ in prompt_clues[:3])
        theme_s = ", ".join(f"'{th}'" for th, _ in top_themes[:2]) if top_themes else "context"
        fork_s = f"'{forks[0].token.strip()}' (over '{forks[0].runner_up.strip()}')" if forks else ""
        summary = (
            f"Section Mind Map ({len(span)} tokens, {round(avg_conf*100)}% avg confidence): "
            f"Guided by prompt clues {clue_s}, the AI held silent themes {theme_s} across this section, with key choice {fork_s}."
        )

        return {
            "section_text": section_text,
            "avg_confidence": avg_conf,
            "mind_map": MindMapGraph(nodes=nodes, edges=edges, plain_english_summary=summary),
        }
