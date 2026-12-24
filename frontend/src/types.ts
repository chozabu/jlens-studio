export type InterventionMode = 'boost' | 'suppress' | 'ablate' | 'swap' | 'clamp';
export type SubspaceMode = 'jspace' | 'orthogonal' | 'full';
export type ViewMode = 'cinema' | 'mindmap' | 'bridge' | 'interference' | 'tugofwar' | 'lookahead' | 'manifold' | 'rivers' | 'grid' | 'geometry';

export interface InterventionPin {
  id: string;
  enabled: boolean;
  mode: InterventionMode;
  layer_start: number;
  layer_end: number;
  pos_start: number;
  pos_end: number;
  token: string;
  swap_to_token?: string | null;
  strength: number;
  subspace: SubspaceMode;
}

export interface TokenScore {
  token: string;
  prob: number;
  logit: number;
  delta_prob: number;
  delta_logit: number;
}

export interface ComponentDelta {
  token: string;
  delta_logit: number;
}

export interface CellState {
  layer: number;
  pos: number;
  jlens_top: TokenScore[];
  logit_top: TokenScore[];
  entropy: number;
  jspace_ratio: number;
  effective_k: number;
  causal_attr: number;
  delta_magnitude: number;
  attn_share: number;
  attn_top: ComponentDelta[];
  mlp_top: ComponentDelta[];
}

export interface FlowEdge {
  token: string;
  from_layer: number;
  from_pos: number;
  to_layer: number;
  to_pos: number;
  weight: number;
  delta_weight: number;
  kind: 'vertical' | 'attention' | 'handoff';
  to_token?: string | null;
}

export interface AttentionEdge {
  layer: number;
  from_pos: number;
  to_pos: number;
  weight: number;
  causal_weight: number;
}

export interface GeometryPoint {
  layer: number;
  x: number;
  y: number;
  top_token: string;
  prob: number;
}

export interface ConceptAnchor {
  token: string;
  x: number;
  y: number;
}

export interface JSpaceGeometry {
  pos: number;
  baseline_path: GeometryPoint[];
  intervened_path: GeometryPoint[];
  anchors: ConceptAnchor[];
  variance_explained: number[];
}

export interface MindMapNode {
  id: string;
  stage: 'input' | 'recall' | 'combine' | 'candidates' | 'output';
  label: string;
  subtitle: string;
  token: string;
  score: number;
  layer_range: number[];
  pos: number;
  kind: 'word' | 'memory' | 'routing' | 'candidate' | 'winner';
  delta: number;
}

export interface MindMapEdge {
  from_id: string;
  to_id: string;
  weight: number;
  label: string;
  kind: 'causal' | 'memory' | 'attention' | 'compete';
}

export interface MindMapGraph {
  nodes: MindMapNode[];
  edges: MindMapEdge[];
  plain_english_summary: string;
}

export interface SentenceStep {
  step_index: number;
  token: string;
  prob: number;
  runner_up: string;
  runner_up_prob: number;
  baseline_token: string;
  changed: boolean;
}

export interface TraceResult {
  mode: 'demo' | 'live';
  model_id: string;
  lens_name: string;
  prompt: string;
  tokens: string[];
  num_layers: number;
  cells: CellState[][];
  flow_edges: FlowEdge[];
  attn_edges: AttentionEdge[];
  tracked_concepts: string[];
  baseline_output_top: TokenScore[];
  intervened_output_top: TokenScore[];
  baseline_rollout: string[];
  intervened_rollout: string[];
  sentence_steps?: SentenceStep[];
  mind_map?: MindMapGraph | null;
  geometry?: JSpaceGeometry | null;
  active_interventions: InterventionPin[];
  notes: string;
}

export interface PresetInfo {
  id: string;
  title: string;
  subtitle: string;
  prompt: string;
  suggested_swap?: {
    from: string;
    to: string;
    layer_start: number;
    layer_end: number;
    pos_start: number;
    pos_end: number;
  };
}

export interface EngineCapabilities {
  torch_installed: boolean;
  torch_version?: string;
  cuda_available: boolean;
  gpu_name: string | null;
  vram_gb: number | null;
  jlens_installed: boolean;
  transformers_installed: boolean;
  loaded_model: string | null;
  loaded_lens: string;
  loading_status: string;
  last_error: string | null;
}

export interface LocalModelEntry {
  model_id: string;
  path: string;
  source: string;
  format: string;
}

export interface RecommendedModel {
  model_id: string;
  label: string;
  vram_gb: number;
  lens_repo: string;
  lens_filename?: string;
  lens_hint: string;
}

export interface StatusResponse {
  ok: boolean;
  engine: EngineCapabilities;
  presets: PresetInfo[];
  recommended_models: RecommendedModel[];
  local_models: LocalModelEntry[];
}

export interface VerifyNodeResult {
  node_id: string;
  impact: number;
  new_top: string;
  new_prob: number;
  verdict: 'ESSENTIAL' | 'IMPORTANT' | 'MINOR';
}

export interface VerifyMindMapResponse {
  base_top: string;
  base_prob: number;
  results: Record<string, VerifyNodeResult>;
}

export interface TugLayerForce {
  layer: number;
  attn_force: number;
  mlp_force: number;
  running_balance: number;
  prob_a: number;
  prob_b: number;
}

export interface TugOfWarResponse {
  token_a: string;
  token_b: string;
  layers: TugLayerForce[];
  decisive_layer: number;
  decisive_component: 'attn' | 'mlp';
  summary: string;
}

export interface LookaheadStep {
  step: number;
  spoken_token: string;
  spoken_prob: number;
  runner_up: string;
  runner_up_prob: number;
  silent_thoughts: TokenScore[];
}

export interface LookaheadArc {
  from_step: number;
  to_step: number;
  token: string;
  early_prob: number;
  peak_layer: number;
}

export interface LookaheadResponse {
  prompt: string;
  steps: LookaheadStep[];
  arcs: LookaheadArc[];
  summary: string;
}

export interface PatchscopeResponse {
  layer: number;
  pos: number;
  source_token: string;
  lens_style: 'identity' | 'describe' | 'number';
  explanation: string;
  target_layer: number;
}

export interface ManifoldPoint {
  label: string;
  prompt: string;
  predicted: string;
  x: number;
  y: number;
  z: number;
  correct: boolean | null;
  prob: number;
}

export interface ManifoldResponse {
  sweep_id: string;
  title: string;
  layer: number;
  num_layers: number;
  use_jspace: boolean;
  variance_explained: number[];
  points: ManifoldPoint[];
  summary: string;
}

export interface ConceptRadarCell {
  layer: number;
  pos: number;
  prob: number;
  rank: number;
  surge: number;
}

export interface ConceptRadarSeries {
  concept: string;
  peak_layer: number;
  peak_pos: number;
  peak_rank: number;
  peak_prob: number;
  cells: ConceptRadarCell[];
}

export interface NeuronKeyValue {
  layer: number;
  neuron_idx: number;
  activation: number;
  contribution: number;
  writes_top: string[];
  reads_prompt: string[];
}

export interface HeadClueContribution {
  layer: number;
  head: number;
  from_pos: number;
  from_token: string;
  attn_weight: number;
}

export interface BridgeResponse {
  prompt: string;
  tokens: string[];
  num_layers: number;
  series: ConceptRadarSeries[];
  dissected_concept: string;
  dissected_layer: number;
  dissected_pos: number;
  top_neurons: NeuronKeyValue[];
  top_heads: HeadClueContribution[];
  plain_english_why: string;
}

export interface InterferenceStep {
  k: number;
  neuron_idx: number;
  primary_word: string;
  step_dx: number;
  step_dy: number;
  cum_x: number;
  cum_y: number;
  target_logit: number;
  distractor_word: string;
  distractor_logit: number;
  target_rank: number;
}

export interface InterferenceResponse {
  prompt: string;
  concept: string;
  layer: number;
  pos: number;
  source_token: string;
  steps: InterferenceStep[];
  summary: string;
}

export interface SelfReflectResponse {
  model_id: string;
  prompt: string;
  initial_answer: string;
  brain_scan: string;
  blind_reflection: string;
  mirror_reflection: string;
}

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface ChatTokenXRay {
  index: number;
  token: string;
  prob: number;
  entropy: number;
  runner_up: string;
  runner_up_prob: number;
  silent_thoughts: string[];
}

export interface ChatSendResponse {
  model_id: string;
  formatted_prompt: string;
  reply_text: string;
  tokens: ChatTokenXRay[];
}

export interface SectionMindMapResponse {
  section_text: string;
  avg_confidence: number;
  mind_map: MindMapGraph;
}
