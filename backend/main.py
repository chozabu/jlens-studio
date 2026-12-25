from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from demo_traces import DEMO_PRESETS, run_demo_trace
from jlens_engine import LiveJLensEngine
from model_scanner import RECOMMENDED_MODELS, scan_local_models
from schemas import (
    AnalyzeRequest,
    BridgeRequest,
    BridgeResponse,
    ChatMessage,
    ChatSendRequest,
    ChatSendResponse,
    ChatTokenXRay,
    ConceptRadarCell,
    ConceptRadarSeries,
    HeadClueContribution,
    InterferenceRequest,
    InterferenceResponse,
    InterferenceStep,
    LoadModelRequest,
    LookaheadArc,
    LookaheadRequest,
    LookaheadResponse,
    LookaheadStep,
    ManifoldPoint,
    ManifoldRequest,
    ManifoldResponse,
    NeuronKeyValue,
    PatchscopeRequest,
    PatchscopeResponse,
    ScanModelsRequest,
    SectionMindMapRequest,
    SectionMindMapResponse,
    SelfReflectRequest,
    SelfReflectResponse,
    TokenScore,
    TraceResult,
    TugLayerForce,
    TugOfWarRequest,
    TugOfWarResponse,
    VerifyMindMapRequest,
    VerifyMindMapResponse,
    VerifyNodeResult,
)

app = FastAPI(title="J-Lens Studio API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = LiveJLensEngine()


@app.get("/api/status")
def get_status():
    return {
        "ok": True,
        "engine": engine.capabilities(),
        "presets": [
            {
                "id": p["id"],
                "title": p["title"],
                "subtitle": p["subtitle"],
                "prompt": p["prompt"],
                "suggested_swap": p.get("suggested_swap"),
            }
            for p in DEMO_PRESETS.values()
        ],
        "recommended_models": RECOMMENDED_MODELS,
        "local_models": scan_local_models(),
    }


@app.post("/api/models/scan")
def post_scan_models(req: ScanModelsRequest):
    return {"local_models": scan_local_models(req.extra_dirs)}


@app.post("/api/models/load")
def post_load_model(req: LoadModelRequest):
    try:
        caps = engine.load_model(
            model_id=req.model_id,
            lens_repo=req.lens_repo,
            lens_filename=req.lens_filename,
            device=req.device,
            dtype=req.dtype,
        )
        return {"ok": True, "engine": caps}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/analyze", response_model=TraceResult)
def post_analyze(req: AnalyzeRequest):
    if req.use_live_model and engine.model is not None:
        try:
            return engine.analyze(
                prompt=req.prompt,
                top_k=req.top_k,
                interventions=req.interventions,
                rollout_tokens=req.rollout_tokens,
                compute_causal_circuit=req.compute_causal_circuit,
                denoise_jlens=req.denoise_jlens,
                geometry_pos=req.geometry_pos,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return run_demo_trace(
        prompt=req.prompt,
        preset_id=req.preset_id,
        top_k=req.top_k,
        interventions=req.interventions,
    )


@app.post("/api/verify_mind_map", response_model=VerifyMindMapResponse)
def post_verify_mind_map(req: VerifyMindMapRequest):
    if req.use_live_model and engine.model is not None:
        try:
            return engine.verify_mind_map(
                prompt=req.prompt,
                nodes=req.nodes,
                interventions=req.interventions,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # Demo mode realistic causal knock-out verification
    tr = run_demo_trace(prompt=req.prompt, preset_id=req.preset_id, interventions=req.interventions)
    base_top = tr.intervened_output_top[0].token if tr.intervened_output_top else ""
    base_prob = tr.intervened_output_top[0].prob if tr.intervened_output_top else 0.5
    alt_top = tr.intervened_output_top[1].token if len(tr.intervened_output_top) > 1 else "the"
    alt_prob = tr.intervened_output_top[1].prob if len(tr.intervened_output_top) > 1 else 0.25

    results: dict[str, VerifyNodeResult] = {}
    for node in req.nodes:
        if node.stage == "output":
            continue
        imp = round(min(0.95, max(0.04, node.score * (0.85 if node.stage in {"recall", "combine", "input"} else 0.65))), 3)
        verdict = "ESSENTIAL" if imp >= 0.35 else ("IMPORTANT" if imp >= 0.12 else "MINOR")
        results[node.id] = VerifyNodeResult(
            node_id=node.id,
            impact=imp,
            new_top=alt_top if imp >= 0.35 else base_top,
            new_prob=round(alt_prob + 0.15 if imp >= 0.35 else max(0.1, base_prob * (1 - imp)), 3),
            verdict=verdict,
        )
    return VerifyMindMapResponse(base_top=base_top, base_prob=base_prob, results=results)


@app.post("/api/tug_of_war", response_model=TugOfWarResponse)
def post_tug_of_war(req: TugOfWarRequest):
    if req.use_live_model and engine.model is not None:
        try:
            return engine.compute_tug_of_war(
                prompt=req.prompt,
                token_a=req.token_a,
                token_b=req.token_b,
                interventions=req.interventions,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # Demo mode Tug-of-War waterfall
    import math
    tr = run_demo_trace(prompt=req.prompt, preset_id=req.preset_id, interventions=req.interventions)
    tok_a = req.token_a or (tr.intervened_output_top[0].token if tr.intervened_output_top else "Euro")
    tok_b = req.token_b or (tr.intervened_output_top[1].token if len(tr.intervened_output_top) > 1 else "Lira")
    nL = tr.num_layers
    forces: list[TugLayerForce] = []
    decisive_l = int(nL * 0.72)
    decisive_c = "mlp"
    max_m = 0.0
    bal = 0.0
    for l in range(nL):
        cell = tr.cells[l][-1]
        pa = next((t.prob for t in cell.jlens_top if t.token.strip().lower() == tok_a.strip().lower()), 0.02)
        pb = next((t.prob for t in cell.jlens_top if t.token.strip().lower() == tok_b.strip().lower()), 0.02)
        target_bal = math.log(max(pa, 1e-4) / max(pb, 1e-4))
        diff = target_bal - bal
        bal = target_bal
        af = round(diff * cell.attn_share, 3)
        mf = round(diff * (1.0 - cell.attn_share), 3)
        if abs(af) > max_m:
            max_m, decisive_l, decisive_c = abs(af), l, "attn"
        if abs(mf) > max_m:
            max_m, decisive_l, decisive_c = abs(mf), l, "mlp"
        forces.append(TugLayerForce(layer=l, attn_force=af, mlp_force=mf, running_balance=round(bal, 3), prob_a=round(pa, 4), prob_b=round(pb, 4)))

    return TugOfWarResponse(
        token_a=tok_a,
        token_b=tok_b,
        layers=forces,
        decisive_layer=decisive_l,
        decisive_component=decisive_c,
        summary=f"'{tok_a}' vs '{tok_b}': strongest shove from {'Attention' if decisive_c == 'attn' else 'MLP Memory'} at L{decisive_l}.",
    )


@app.post("/api/lookahead", response_model=LookaheadResponse)
def post_lookahead(req: LookaheadRequest):
    if req.use_live_model and engine.model is not None:
        try:
            return engine.compute_lookahead(
                prompt=req.prompt,
                num_steps=req.num_steps,
                interventions=req.interventions,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # Demo mode Full-Sentence Lookahead Timeline
    tr = run_demo_trace(prompt=req.prompt, preset_id=req.preset_id, interventions=req.interventions)
    roll = tr.intervened_rollout[: req.num_steps]
    steps: list[LookaheadStep] = []
    arcs: list[LookaheadArc] = []
    for idx, tok in enumerate(roll):
        silent = [TokenScore(token=tok, prob=0.42, logit=0.0)]
        # Plant a realistic lookahead sighting 2-3 steps early!
        if idx + 3 < len(roll) and roll[idx + 3].strip():
            fut = roll[idx + 3]
            silent.append(TokenScore(token=fut, prob=0.18, logit=0.0))
            arcs.append(LookaheadArc(from_step=idx, to_step=idx + 3, token=fut, early_prob=0.18, peak_layer=14))
        for tc in tr.tracked_concepts[:2]:
            if len(silent) < 4 and tc != tok:
                silent.append(TokenScore(token=tc, prob=0.12, logit=0.0))
        steps.append(LookaheadStep(
            step=idx,
            spoken_token=tok,
            spoken_prob=round(max(0.45, 0.86 - idx * 0.03), 3),
            runner_up=tr.tracked_concepts[(idx + 1) % max(len(tr.tracked_concepts), 1)] if tr.tracked_concepts else "the",
            runner_up_prob=0.11,
            silent_thoughts=silent[:4],
        ))
    return LookaheadResponse(
        prompt=req.prompt,
        steps=steps,
        arcs=arcs[:5],
        summary=f"Detected {len(arcs[:5])} unspoken lookahead planning arc(s) across {len(steps)} generated tokens.",
    )


@app.post("/api/patchscope", response_model=PatchscopeResponse)
def post_patchscope(req: PatchscopeRequest):
    if req.use_live_model and engine.model is not None:
        try:
            return engine.run_patchscope(
                prompt=req.prompt,
                layer=req.layer,
                pos=req.pos,
                lens_style=req.lens_style,
                interventions=req.interventions,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # Demo mode realistic Patchscope explanation
    tr = run_demo_trace(prompt=req.prompt, interventions=req.interventions)
    l = max(0, min(tr.num_layers - 1, req.layer))
    p = max(0, min(len(tr.tokens) - 1, req.pos))
    top3 = [t.token.strip() for t in tr.cells[l][p].jlens_top[:3] if t.token.strip()]
    return PatchscopeResponse(
        layer=l,
        pos=p,
        source_token=tr.tokens[p],
        lens_style=req.lens_style,
        explanation=f"{top3[0] if top3 else 'concept'} (related to {', '.join(top3[1:])})" if len(top3) > 1 else (top3[0] if top3 else "abstract context"),
        target_layer=max(1, l // 2),
    )


@app.post("/api/manifold", response_model=ManifoldResponse)
def post_manifold(req: ManifoldRequest):
    if req.use_live_model and engine.model is not None:
        try:
            return engine.compute_manifold(
                sweep_id=req.sweep_id,
                layer=req.layer,
                use_jspace=req.use_jspace,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # Demo mode 3D helical manifold
    import math
    pts: list[ManifoldPoint] = []
    for i in range(25):
        ang = i * 0.48
        r = 0.65 + 0.15 * math.sin(i * 0.2)
        pts.append(ManifoldPoint(
            label=f"17+{i+1}",
            prompt=f"17 + {i+1} = ",
            predicted=str(18 + i),
            x=round(r * math.cos(ang), 4),
            y=round((i / 24.0) * 1.6 - 0.8, 4),
            z=round(r * math.sin(ang), 4),
            correct=True,
            prob=0.88,
        ))
    return ManifoldResponse(
        sweep_id=req.sweep_id,
        title="Simulated Number Helix (Load Qwen 2.5 1.5B for real GPU geometry!)",
        layer=req.layer,
        num_layers=24,
        use_jspace=req.use_jspace,
        variance_explained=[0.42, 0.28, 0.18],
        points=pts,
        summary="Simulated 3D helix. Load Qwen 2.5 1.5B in Models to inspect the real trigonometric number manifold!",
    )


@app.post("/api/bridge", response_model=BridgeResponse)
def post_bridge(req: BridgeRequest):
    if req.use_live_model and engine.model is not None:
        try:
            return engine.compute_bridge_and_neurons(
                prompt=req.prompt,
                concepts=req.concepts,
                dissect_concept=req.dissect_concept,
                dissect_layer=req.dissect_layer,
                dissect_pos=req.dissect_pos,
                interventions=req.interventions,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # Demo mode bridge tracker
    tr = run_demo_trace(prompt=req.prompt, interventions=req.interventions)
    concepts = [c.strip() for c in req.concepts if c.strip()] or ["Italy", "Euro"]
    series: list[ConceptRadarSeries] = []
    for c in concepts:
        cells_c: list[ConceptRadarCell] = []
        pk_l, pk_p, pk_rk, pk_pr = 8, max(0, len(tr.tokens) - 3), 10, 0.02
        for l in range(tr.num_layers):
            for p in range(len(tr.tokens)):
                for rk_i, ts in enumerate(tr.cells[l][p].jlens_top):
                    if ts.token.strip().lower() == c.lower():
                        rk = rk_i + 1
                        cells_c.append(ConceptRadarCell(layer=l, pos=p, prob=ts.prob, rank=rk, surge=round(max(0.2, 1.0 - rk * 0.08), 3)))
                        if rk < pk_rk or (rk == pk_rk and ts.prob > pk_pr):
                            pk_l, pk_p, pk_rk, pk_pr = l, p, rk, ts.prob
        series.append(ConceptRadarSeries(concept=c, peak_layer=pk_l, peak_pos=pk_p, peak_rank=pk_rk, peak_prob=pk_pr, cells=cells_c))

    return BridgeResponse(
        prompt=req.prompt,
        tokens=tr.tokens,
        num_layers=tr.num_layers,
        series=series,
        dissected_concept=concepts[0],
        dissected_layer=series[0].peak_layer,
        dissected_pos=series[0].peak_pos,
        top_neurons=[
            NeuronKeyValue(layer=series[0].peak_layer, neuron_idx=4192, activation=2.84, contribution=1.92, writes_top=["Italy", "Italian", "Rome"], reads_prompt=["boot", "country", "shaped"]),
            NeuronKeyValue(layer=series[0].peak_layer, neuron_idx=1077, activation=1.95, contribution=1.21, writes_top=["Italian", "Europe", "Euro"], reads_prompt=["country", "boot"]),
        ],
        top_heads=[
            HeadClueContribution(layer=6, head=4, from_pos=max(0, series[0].peak_pos - 4), from_token="country", attn_weight=0.48),
            HeadClueContribution(layer=7, head=9, from_pos=max(0, series[0].peak_pos - 3), from_token="shaped", attn_weight=0.39),
        ],
        plain_english_why=f"Demo trace: Attention routed 'country' and 'shaped' into 'boot', triggering Key-Value memory Neuron #4192 which wrote '{concepts[0]}' into J-space.",
    )


@app.post("/api/interference", response_model=InterferenceResponse)
def post_interference(req: InterferenceRequest):
    if req.use_live_model and engine.model is not None:
        try:
            return engine.compute_interference(
                prompt=req.prompt,
                concept=req.concept,
                layer=req.layer,
                pos=req.pos,
                num_neurons=req.num_neurons,
                interventions=req.interventions,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # Demo mode realistic constructive interference walk
    import math
    distractors = ["footwear", "triangle", "Hungary", "leather", "coast", "shoe", "shape", "peninsula", "map", "heel", "Europe", "south", "sea", "alpine", "roman"]
    steps: list[InterferenceStep] = []
    cx, cy = 0.0, 0.0
    for i in range(min(25, req.num_neurons)):
        dx = 0.42 * (0.94 ** i)
        dy = (1.1 if i % 2 == 0 else -1.05) * (0.92 ** (i * 0.5)) * math.cos(i * 0.4)
        cx += dx
        cy += dy
        t_lg = round(cx * 2.1, 3)
        d_lg = round(max(0.8, 2.6 - i * 0.06 + abs(cy) * 0.3), 3)
        rk = max(1, int(round(120 * (0.76 ** i))))
        steps.append(InterferenceStep(
            k=i + 1,
            neuron_idx=1000 + i * 317,
            primary_word=distractors[i % len(distractors)],
            step_dx=round(dx, 3),
            step_dy=round(dy, 3),
            cum_x=round(cx, 3),
            cum_y=round(cy, 3),
            target_logit=t_lg,
            distractor_word=distractors[i % 3],
            distractor_logit=d_lg,
            target_rank=rk,
        ))
    return InterferenceResponse(
        prompt=req.prompt,
        concept=req.concept,
        layer=req.layer or 8,
        pos=req.pos or 10,
        source_token=" boot",
        steps=steps,
        summary=f"Demo Superposition: 1 neuron alone shouts 'footwear' (Rank #120); summing 25 neurons cancels distractors and lifts '{req.concept}' to Rank #1!",
    )


@app.post("/api/self_reflect", response_model=SelfReflectResponse)
def post_self_reflect(req: SelfReflectRequest):
    if req.use_live_model and engine.model is not None:
        try:
            return engine.run_self_reflect(
                prompt=req.prompt,
                interventions=req.interventions,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    tr = run_demo_trace(prompt=req.prompt, preset_id=req.preset_id, interventions=req.interventions)
    ans = "".join(tr.intervened_rollout).strip() or (tr.intervened_output_top[0].token if tr.intervened_output_top else "")
    scan = (
        f"- Final top candidates: {', '.join(t.token for t in tr.intervened_output_top[:3])}\n"
        f"- Causal summary: {tr.mind_map.plain_english_summary if tr.mind_map else ''}"
    )
    return SelfReflectResponse(
        model_id=tr.model_id,
        prompt=req.prompt,
        initial_answer=ans,
        brain_scan=scan,
        blind_reflection="(Demo mode) Load Qwen 2.5 1.5B in Models to run real Blind vs. J-Space Mirror self-reflection on your local GPU!",
        mirror_reflection="(Demo mode) With a live GPU model loaded, the model reads its own J-space brain scan above to diagnose shortcuts and self-correct.",
    )


@app.post("/api/chat/send", response_model=ChatSendResponse)
def post_chat_send(req: ChatSendRequest):
    if req.use_live_model and engine.model is not None:
        try:
            return engine.run_chat_xray(
                messages=[m.model_dump() for m in req.messages],
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                force_prefix=req.force_prefix,
                interventions=req.interventions,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # Demo chat reply with X-Ray tokens
    last_user = next((m.content for m in reversed(req.messages) if m.role == "user"), "Hello")
    demo_reply = (req.force_prefix or "") + "In Demo Mode, load Qwen 2.5 1.5B or Qwen 3 4B in the Models tab to chat live with full per-word J-Space X-Ray, confidence heatmaps, and Section Mind Maps!"
    words = demo_reply.split(" ")
    toks = [
        ChatTokenXRay(
            index=i,
            token=(" " if i > 0 else "") + w,
            prob=round(0.88 - (i % 5) * 0.14, 3),
            entropy=round(0.4 + (i % 5) * 0.45, 2),
            runner_up="alternatively" if i % 3 == 0 else "the",
            runner_up_prob=0.11,
            silent_thoughts=["model", "J-space", "X-ray"],
        )
        for i, w in enumerate(words)
    ]
    return ChatSendResponse(
        model_id="demo-simulator",
        formatted_prompt=f"User: {last_user}\nAssistant:",
        reply_text=demo_reply,
        tokens=toks,
    )


@app.post("/api/chat/section_mind_map", response_model=SectionMindMapResponse)
def post_section_mind_map(req: SectionMindMapRequest):
    return engine.build_section_mind_map(
        formatted_prompt=req.formatted_prompt,
        reply_tokens=req.reply_tokens,
        start_idx=req.start_idx,
        end_idx=req.end_idx,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8765, reload=True)
