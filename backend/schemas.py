from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class InterventionPin(BaseModel):
    id: str
    enabled: bool = True
    mode: Literal["boost", "suppress", "ablate", "swap", "clamp"] = "boost"
    layer_start: int
    layer_end: int
    pos_start: int
    pos_end: int
    token: str
    swap_to_token: Optional[str] = None
    strength: float = 2.0
    subspace: Literal["jspace", "orthogonal", "full"] = "jspace"


class TokenScore(BaseModel):
    token: str
    prob: float
    logit: float
    delta_prob: float = 0.0
    delta_logit: float = 0.0


class ComponentDelta(BaseModel):
    token: str
    delta_logit: float


class CellState(BaseModel):
    layer: int
    pos: int
    jlens_top: list[TokenScore]
    logit_top: list[TokenScore]
    entropy: float
    jspace_ratio: float       # Fraction of residual norm inside J-space (0..1)
    effective_k: float        # Effective active concept count in Global Workspace
    causal_attr: float = 0.0  # Exact prompt-specific gradient×activation causal importance (0..1)
    delta_magnitude: float = 0.0
    attn_share: float = 0.5   # Relative norm share of Attention vs MLP update at this cell (0..1)
    attn_top: list[ComponentDelta] = Field(default_factory=list)
    mlp_top: list[ComponentDelta] = Field(default_factory=list)


class FlowEdge(BaseModel):
    token: str
    from_layer: int
    from_pos: int
    to_layer: int
    to_pos: int
    weight: float
    delta_weight: float = 0.0
    kind: Literal["vertical", "attention", "handoff"] = "vertical"
    to_token: Optional[str] = None


class AttentionEdge(BaseModel):
    layer: int
    from_pos: int
    to_pos: int
    weight: float         # Head-averaged attention weight (0..1)
    causal_weight: float  # Attention weighted by causal attribution (0..1)


class GeometryPoint(BaseModel):
    layer: int
    x: float
    y: float
    top_token: str
    prob: float


class ConceptAnchor(BaseModel):
    token: str
    x: float
    y: float


class JSpaceGeometry(BaseModel):
    pos: int
    baseline_path: list[GeometryPoint]
    intervened_path: list[GeometryPoint]
    anchors: list[ConceptAnchor]
    variance_explained: list[float] = Field(default_factory=list)


class MindMapNode(BaseModel):
    id: str
    stage: Literal["input", "recall", "combine", "candidates", "output"]
    label: str
    subtitle: str = ""
    token: str = ""
    score: float = 0.5
    layer_range: list[int] = Field(default_factory=lambda: [0, 0])
    pos: int = 0
    kind: Literal["word", "memory", "routing", "candidate", "winner"] = "word"
    delta: float = 0.0


class MindMapEdge(BaseModel):
    from_id: str
    to_id: str
    weight: float = 0.5
    label: str = ""
    kind: Literal["causal", "memory", "attention", "compete"] = "causal"


class MindMapGraph(BaseModel):
    nodes: list[MindMapNode]
    edges: list[MindMapEdge]
    plain_english_summary: str = ""


class SentenceStep(BaseModel):
    step_index: int
    token: str
    prob: float
    runner_up: str = ""
    runner_up_prob: float = 0.0
    baseline_token: str = ""
    changed: bool = False


class TraceResult(BaseModel):
    mode: Literal["demo", "live"]
    model_id: str
    lens_name: str
    prompt: str
    tokens: list[str]
    num_layers: int
    cells: list[list[CellState]]  # [layer][pos]
    flow_edges: list[FlowEdge]
    attn_edges: list[AttentionEdge] = Field(default_factory=list)
    tracked_concepts: list[str]
    baseline_output_top: list[TokenScore]
    intervened_output_top: list[TokenScore]
    baseline_rollout: list[str] = Field(default_factory=list)
    intervened_rollout: list[str] = Field(default_factory=list)
    sentence_steps: list[SentenceStep] = Field(default_factory=list)
    mind_map: Optional[MindMapGraph] = None
    geometry: Optional[JSpaceGeometry] = None
    active_interventions: list[InterventionPin] = Field(default_factory=list)
    notes: str = ""


class AnalyzeRequest(BaseModel):
    prompt: str
    preset_id: Optional[str] = None
    top_k: int = 12
    interventions: list[InterventionPin] = Field(default_factory=list)
    use_live_model: bool = False
    rollout_tokens: int = 16
    compute_causal_circuit: bool = True
    denoise_jlens: bool = True
    geometry_pos: Optional[int] = None


class LoadModelRequest(BaseModel):
    model_id: str
    lens_repo: str = "neuronpedia/jacobian-lens"
    lens_filename: Optional[str] = None
    device: str = "cuda"
    dtype: Literal["auto", "bfloat16", "float16", "float32"] = "auto"


class ScanModelsRequest(BaseModel):
    extra_dirs: list[str] = Field(default_factory=list)


class VerifyNodeResult(BaseModel):
    node_id: str
    impact: float            # Drop in P(top_token) when this bubble is knocked out (-1..1)
    new_top: str             # What the AI says instead when this bubble is erased
    new_prob: float
    verdict: Literal["ESSENTIAL", "IMPORTANT", "MINOR"]


class VerifyMindMapRequest(BaseModel):
    prompt: str
    preset_id: Optional[str] = None
    interventions: list[InterventionPin] = Field(default_factory=list)
    use_live_model: bool = False
    nodes: list[MindMapNode] = Field(default_factory=list)


class VerifyMindMapResponse(BaseModel):
    base_top: str
    base_prob: float
    results: dict[str, VerifyNodeResult]


class TugLayerForce(BaseModel):
    layer: int
    attn_force: float       # Positive -> pushes toward token_a; negative -> toward token_b
    mlp_force: float
    running_balance: float  # J-lens logit(A) - logit(B) at this layer
    prob_a: float
    prob_b: float


class TugOfWarRequest(BaseModel):
    prompt: str
    preset_id: Optional[str] = None
    token_a: Optional[str] = None
    token_b: Optional[str] = None
    interventions: list[InterventionPin] = Field(default_factory=list)
    use_live_model: bool = False


class TugOfWarResponse(BaseModel):
    token_a: str
    token_b: str
    layers: list[TugLayerForce]
    decisive_layer: int
    decisive_component: Literal["attn", "mlp"]
    summary: str


class LookaheadStep(BaseModel):
    step: int
    spoken_token: str
    spoken_prob: float
    runner_up: str
    runner_up_prob: float
    silent_thoughts: list[TokenScore]


class LookaheadArc(BaseModel):
    from_step: int
    to_step: int
    token: str
    early_prob: float
    peak_layer: int


class LookaheadRequest(BaseModel):
    prompt: str
    preset_id: Optional[str] = None
    num_steps: int = 10
    interventions: list[InterventionPin] = Field(default_factory=list)
    use_live_model: bool = False


class LookaheadResponse(BaseModel):
    prompt: str
    steps: list[LookaheadStep]
    arcs: list[LookaheadArc]
    summary: str


class PatchscopeRequest(BaseModel):
    prompt: str
    layer: int
    pos: int
    lens_style: Literal["identity", "describe", "number"] = "identity"
    interventions: list[InterventionPin] = Field(default_factory=list)
    use_live_model: bool = False


class PatchscopeResponse(BaseModel):
    layer: int
    pos: int
    source_token: str
    lens_style: str
    explanation: str
    target_layer: int


class ManifoldPoint(BaseModel):
    label: str
    prompt: str
    predicted: str
    x: float
    y: float
    z: float
    correct: Optional[bool] = None
    prob: float = 0.0


class ManifoldRequest(BaseModel):
    sweep_id: Literal["numbers", "add_17", "add_4digit", "countries"] = "add_17"
    layer: int = 16
    use_jspace: bool = True
    use_live_model: bool = False


class ManifoldResponse(BaseModel):
    sweep_id: str
    title: str
    layer: int
    num_layers: int
    use_jspace: bool
    variance_explained: list[float]
    points: list[ManifoldPoint]
    summary: str


class ConceptRadarCell(BaseModel):
    layer: int
    pos: int
    prob: float
    rank: int
    surge: float  # 0..1 normalized log-rank salience (1.0 = rank #1)


class ConceptRadarSeries(BaseModel):
    concept: str
    peak_layer: int
    peak_pos: int
    peak_rank: int
    peak_prob: float
    cells: list[ConceptRadarCell]  # Only cells where rank <= 100 or prob >= 0.002


class NeuronKeyValue(BaseModel):
    layer: int
    neuron_idx: int
    activation: float
    contribution: float      # Exact contribution to target concept logit through J_l
    writes_top: list[str]    # Top vocabulary words written by W_down[:, j] through J_l
    reads_prompt: list[str]  # Which prompt words most aligned with this neuron's input gate/up key


class HeadClueContribution(BaseModel):
    layer: int
    head: int
    from_pos: int
    from_token: str
    attn_weight: float


class BridgeRequest(BaseModel):
    prompt: str
    concepts: list[str] = Field(default_factory=lambda: [" Italy", " Italian", " Euro"])
    dissect_concept: Optional[str] = None
    dissect_layer: Optional[int] = None
    dissect_pos: Optional[int] = None
    interventions: list[InterventionPin] = Field(default_factory=list)
    use_live_model: bool = False


class BridgeResponse(BaseModel):
    prompt: str
    tokens: list[str]
    num_layers: int
    series: list[ConceptRadarSeries]
    dissected_concept: str
    dissected_layer: int
    dissected_pos: int
    top_neurons: list[NeuronKeyValue]
    top_heads: list[HeadClueContribution]
    plain_english_why: str


class InterferenceStep(BaseModel):
    k: int
    neuron_idx: int
    primary_word: str          # What this neuron shouts on its own (e.g. 'footwear', 'triangle')
    step_dx: float             # Component along target concept (+X)
    step_dy: float             # Component along orthogonal distractor axis (Y, cancels out!)
    cum_x: float
    cum_y: float
    target_logit: float        # Cumulative logit of target concept ('Italy')
    distractor_word: str       # Strongest unrelated distractor word at step k
    distractor_logit: float    # Cumulative logit of strongest distractor
    target_rank: int           # Exact rank of target concept in the k-neuron sum!


class InterferenceRequest(BaseModel):
    prompt: str
    concept: str = "Italy"
    layer: Optional[int] = None
    pos: Optional[int] = None
    num_neurons: int = 25
    interventions: list[InterventionPin] = Field(default_factory=list)
    use_live_model: bool = False


class InterferenceResponse(BaseModel):
    prompt: str
    concept: str
    layer: int
    pos: int
    source_token: str
    steps: list[InterferenceStep]
    summary: str


class SelfReflectRequest(BaseModel):
    prompt: str
    preset_id: Optional[str] = None
    interventions: list[InterventionPin] = Field(default_factory=list)
    use_live_model: bool = False


class SelfReflectResponse(BaseModel):
    model_id: str
    prompt: str
    initial_answer: str
    brain_scan: str
    blind_reflection: str
    mirror_reflection: str


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatTokenXRay(BaseModel):
    index: int
    token: str
    prob: float
    entropy: float
    runner_up: str
    runner_up_prob: float
    silent_thoughts: list[str] = Field(default_factory=list)


class ChatSendRequest(BaseModel):
    messages: list[ChatMessage]
    max_new_tokens: int = 80
    temperature: float = 0.0
    force_prefix: Optional[str] = None   # Used when forking from a runner-up word!
    interventions: list[InterventionPin] = Field(default_factory=list)
    use_live_model: bool = False


class ChatSendResponse(BaseModel):
    model_id: str
    formatted_prompt: str
    reply_text: str
    tokens: list[ChatTokenXRay]


class SectionMindMapRequest(BaseModel):
    formatted_prompt: str
    reply_tokens: list[ChatTokenXRay]
    start_idx: int
    end_idx: int
    use_live_model: bool = False


class SectionMindMapResponse(BaseModel):
    section_text: str
    avg_confidence: float
    mind_map: MindMapGraph

