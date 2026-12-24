from __future__ import annotations

from schemas import (
    AttentionEdge,
    CellState,
    MindMapEdge,
    MindMapGraph,
    MindMapNode,
    TokenScore,
)


def _clean(tok: str) -> str:
    s = tok.replace("\n", "↵").replace("\r", "").replace("\t", "⇥").strip()
    return s if s else "␣"


def _is_meaningful(tok: str) -> bool:
    s = tok.strip()
    if not s:
        return False
    if s in {"<|endoftext|>", "<bos>", "<s>", "<|begin_of_text|>", "<|im_start|>", "<|im_end|>"}:
        return False
    # Skip bare punctuation unless it is a math operator
    if all(ch in ":;,.\"'?!()[]{}" for ch in s):
        return False
    return True


def build_mind_map(
    tokens: list[str],
    cells: list[list[CellState]],
    attn_edges: list[AttentionEdge],
    intervened_output_top: list[TokenScore],
    baseline_output_top: list[TokenScore],
    rollout_tokens: list[str],
) -> MindMapGraph:
    """
    Distills a dense (num_layers x seq_len) J-Lens + Attention + Causal Circuit trace
    into a clean, jargon-free 5-stage Causal Mind Map that anyone can understand.
    """
    num_layers = len(cells)
    n_pos = len(tokens)
    nodes: list[MindMapNode] = []
    edges: list[MindMapEdge] = []

    if num_layers == 0 or n_pos == 0:
        return MindMapGraph(nodes=[], edges=[], plain_english_summary="")

    # ------------------------------------------------------------------
    # Stage 1: INPUT CLUES — Top 4-5 most causally important input words
    # ------------------------------------------------------------------
    pos_scores: list[tuple[int, float]] = []
    for p in range(n_pos):
        if not _is_meaningful(tokens[p]):
            continue
        # Average causal_attr across all layers (weighted toward mid-upper layers)
        score = sum(cells[l][p].causal_attr * (0.5 + l / max(num_layers, 1)) for l in range(num_layers)) / max(num_layers, 1)
        # Always boost last token slightly so it's included as the decision site
        if p == n_pos - 1:
            score += 0.25
        pos_scores.append((p, score))

    pos_scores.sort(key=lambda x: x[1], reverse=True)
    # Keep up to 5 key input tokens, ordered left-to-right
    key_positions = sorted([p for p, _ in pos_scores[:5]])
    if n_pos - 1 not in key_positions and _is_meaningful(tokens[-1]):
        key_positions.append(n_pos - 1)
    max_ps = max((s for _, s in pos_scores), default=1.0) or 1.0
    pos_score_map = dict(pos_scores)

    input_node_ids: dict[int, str] = {}
    for p in key_positions:
        nid = f"in_{p}"
        input_node_ids[p] = nid
        norm_s = min(1.0, pos_score_map.get(p, 0.4) / max_ps)
        nodes.append(MindMapNode(
            id=nid,
            stage="input",
            label=_clean(tokens[p]),
            subtitle=f"Word #{p + 1}",
            token=tokens[p],
            score=round(norm_s, 3),
            layer_range=[0, max(1, num_layers // 5)],
            pos=p,
            kind="word",
        ))

    # ------------------------------------------------------------------
    # Stage 2: SILENT MEMORY RECALL (Early-to-mid J-space concepts)
    # ------------------------------------------------------------------
    mid_l0 = max(1, int(num_layers * 0.22))
    mid_l1 = max(mid_l0 + 1, int(num_layers * 0.68))

    recall_candidates: list[tuple[float, int, int, str, float, str]] = []
    seen_recall_labels: set[str] = set()
    input_clean_set = {_clean(tokens[p]).lower() for p in key_positions}

    for p in key_positions:
        best_for_pos: list[tuple[float, int, str, float, str]] = []
        for l in range(mid_l0, min(num_layers, mid_l1 + 1)):
            cell = cells[l][p]
            # Prefer J-space concepts that are genuinely new associations (not echoing input verbatim)
            for ts in cell.jlens_top[:3]:
                cl = _clean(ts.token)
                if not _is_meaningful(ts.token) or len(cl) < 1:
                    continue
                is_echo = cl.lower() in input_clean_set and p != n_pos - 1
                novelty = 0.45 if is_echo else 1.0
                weight = ts.prob * (0.4 + 0.6 * cell.causal_attr) * novelty
                writer = "Memory (MLP)" if cell.attn_share < 0.5 else "Context (Attn)"
                best_for_pos.append((weight, l, ts.token, ts.prob, writer))
        best_for_pos.sort(key=lambda x: x[0], reverse=True)
        for w, l, tok, pr, writer in best_for_pos[:2]:
            key_lbl = _clean(tok).lower()
            if key_lbl not in seen_recall_labels:
                seen_recall_labels.add(key_lbl)
                recall_candidates.append((w, p, l, tok, pr, writer))
                break

    recall_candidates.sort(key=lambda x: x[0], reverse=True)
    recall_nodes_by_pos: dict[int, str] = {}
    recall_labels: list[str] = []
    for idx, (w, p, l, tok, pr, writer) in enumerate(recall_candidates[:4]):
        nid = f"rec_{idx}"
        recall_nodes_by_pos[p] = nid
        recall_labels.append(_clean(tok))
        nodes.append(MindMapNode(
            id=nid,
            stage="recall",
            label=_clean(tok),
            subtitle=f"{writer} · L{l}",
            token=tok,
            score=round(min(1.0, pr * 1.4), 3),
            layer_range=[max(0, l - 2), min(num_layers - 1, l + 2)],
            pos=p,
            kind="memory",
            delta=round(cells[l][p].delta_magnitude, 3),
        ))
        if p in input_node_ids:
            edges.append(MindMapEdge(
                from_id=input_node_ids[p],
                to_id=nid,
                weight=round(min(1.0, 0.35 + pr), 3),
                label="recalls",
                kind="memory",
            ))

    # ------------------------------------------------------------------
    # Stage 3: CONNECTING THE DOTS (Cross-position attention synthesis)
    # ------------------------------------------------------------------
    # Find strongest attention edges flowing from earlier key positions into the final token
    final_pos = n_pos - 1
    src_flow: dict[int, tuple[float, int]] = {}  # src_pos -> (max_weight, best_layer)
    for ae in attn_edges:
        if ae.to_pos == final_pos and ae.from_pos in input_node_ids and ae.from_pos != final_pos:
            prev = src_flow.get(ae.from_pos)
            if prev is None or ae.causal_weight > prev[0]:
                src_flow[ae.from_pos] = (ae.causal_weight, ae.layer)

    top_sources = sorted(src_flow.items(), key=lambda kv: kv[1][0], reverse=True)[:3]
    combine_id = "comb_main"
    if top_sources:
        src_words = " + ".join(f"'{_clean(tokens[sp])}'" for sp, _ in top_sources)
        avg_l = int(sum(ly for _, (_, ly) in top_sources) / len(top_sources))
        # Find top J-space thought at the synthesis layer on the final token
        syn_cell = cells[min(num_layers - 1, max(mid_l0, avg_l + 2))][final_pos]
        syn_tok = syn_cell.jlens_top[0].token if syn_cell.jlens_top else tokens[final_pos]
        nodes.append(MindMapNode(
            id=combine_id,
            stage="combine",
            label=f"Merges {src_words}",
            subtitle=f"Forms '{_clean(syn_tok)}' · L{avg_l}–L{min(num_layers-1, avg_l+4)}",
            token=syn_tok,
            score=round(min(1.0, max(w for _, (w, _) in top_sources) * 1.4), 3),
            layer_range=[max(0, avg_l - 1), min(num_layers - 1, avg_l + 4)],
            pos=final_pos,
            kind="routing",
            delta=round(syn_cell.delta_magnitude, 3),
        ))
        for sp, (w, _ly) in top_sources:
            from_id = recall_nodes_by_pos.get(sp, input_node_ids[sp])
            edges.append(MindMapEdge(
                from_id=from_id,
                to_id=combine_id,
                weight=round(min(1.0, 0.3 + w * 1.2), 3),
                label="flows into",
                kind="attention",
            ))
        # Also connect any recall node on the final token
        if final_pos in recall_nodes_by_pos:
            edges.append(MindMapEdge(
                from_id=recall_nodes_by_pos[final_pos],
                to_id=combine_id,
                weight=0.65,
                label="refines",
                kind="causal",
            ))
    else:
        # Fallback combine node if short prompt
        upper_l = int(num_layers * 0.72)
        syn_cell = cells[upper_l][final_pos]
        syn_tok = syn_cell.jlens_top[0].token if syn_cell.jlens_top else ""
        nodes.append(MindMapNode(
            id=combine_id,
            stage="combine",
            label=f"Synthesizes '{_clean(syn_tok)}'",
            subtitle=f"Upper layers · L{upper_l}",
            token=syn_tok,
            score=0.7,
            layer_range=[max(0, upper_l - 2), min(num_layers - 1, upper_l + 2)],
            pos=final_pos,
            kind="routing",
        ))
        for nid in list(recall_nodes_by_pos.values())[:3] or list(input_node_ids.values())[:3]:
            edges.append(MindMapEdge(from_id=nid, to_id=combine_id, weight=0.6, label="feeds", kind="causal"))

    # ------------------------------------------------------------------
    # Stage 4: COMPETING CANDIDATES (The Mental Tug-of-War)
    # ------------------------------------------------------------------
    # Keep top-1 even if whitespace, plus top meaningful runner-ups
    top_cands: list[TokenScore] = []
    if intervened_output_top:
        top_cands.append(intervened_output_top[0])
        for t in intervened_output_top[1:]:
            if _is_meaningful(t.token) and len(top_cands) < 4:
                top_cands.append(t)

    cand_ids: list[str] = []
    for idx, ts in enumerate(top_cands):
        cid = f"cand_{idx}"
        cand_ids.append(cid)
        pct = round(ts.prob * 100, 1)
        d_pct = round(ts.delta_prob * 100, 1)
        sub = f"{pct}%" + (f" ({'+' if d_pct >= 0 else ''}{d_pct}%)" if abs(d_pct) >= 0.5 else "")
        nodes.append(MindMapNode(
            id=cid,
            stage="candidates",
            label=_clean(ts.token),
            subtitle=sub,
            token=ts.token,
            score=round(min(1.0, max(0.12, ts.prob)), 3),
            layer_range=[max(0, num_layers - 5), num_layers - 1],
            pos=final_pos,
            kind="winner" if idx == 0 else "candidate",
            delta=round(ts.delta_prob, 4),
        ))
        edges.append(MindMapEdge(
            from_id=combine_id,
            to_id=cid,
            weight=round(min(1.0, 0.2 + ts.prob * 1.1), 3),
            label="wins" if idx == 0 else "",
            kind="compete",
        ))

    # ------------------------------------------------------------------
    # Stage 5: SPOKEN OUTPUT (Winning Word + Continuation)
    # ------------------------------------------------------------------
    winner = top_cands[0] if top_cands else None
    base_winner = baseline_output_top[0] if baseline_output_top else None
    out_id = "out_final"
    preview_sentence = "".join(rollout_tokens[:6]).strip() if rollout_tokens else (winner.token.strip() if winner else "")
    if winner:
        shifted = base_winner is not None and base_winner.token != winner.token
        nodes.append(MindMapNode(
            id=out_id,
            stage="output",
            label=f"\"{preview_sentence or _clean(winner.token)}\"",
            subtitle=f"Chosen ({round(winner.prob * 100)}%)" + (f" · flipped from '{_clean(base_winner.token)}'" if shifted and base_winner else ""),
            token=winner.token,
            score=round(winner.prob, 3),
            layer_range=[num_layers - 1, num_layers - 1],
            pos=final_pos,
            kind="winner",
            delta=round(winner.delta_prob, 4),
        ))
        if cand_ids:
            edges.append(MindMapEdge(
                from_id=cand_ids[0],
                to_id=out_id,
                weight=round(min(1.0, 0.4 + winner.prob), 3),
                label="speaks",
                kind="causal",
            ))

    # Plain-English 1-sentence narration
    clue_str = ", ".join(f"'{_clean(tokens[p])}'" for p in key_positions[:3])
    rec_str = ", ".join(f"'{r}'" for r in recall_labels[:2]) if recall_labels else "related concepts"
    win_str = f"'{_clean(winner.token)}' ({round(winner.prob * 100)}%)" if winner else "its next word"
    runner_str = f" over '{_clean(top_cands[1].token)}' ({round(top_cands[1].prob * 100)}%)" if len(top_cands) > 1 else ""
    summary = (
        f"The AI focused on {clue_str}, silently recalled {rec_str} in its middle layers, "
        f"connected those clues together, and chose {win_str}{runner_str}."
    )

    return MindMapGraph(nodes=nodes, edges=edges, plain_english_summary=summary)
