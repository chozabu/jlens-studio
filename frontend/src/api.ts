import type {
  BridgeResponse,
  ChatMessage,
  ChatSendResponse,
  ChatTokenXRay,
  InterferenceResponse,
  InterventionPin,
  LocalModelEntry,
  LookaheadResponse,
  ManifoldResponse,
  MindMapNode,
  PatchscopeResponse,
  SectionMindMapResponse,
  SelfReflectResponse,
  StatusResponse,
  TraceResult,
  TugOfWarResponse,
  VerifyMindMapResponse,
} from './types';

export async function fetchStatus(): Promise<StatusResponse> {
  const res = await fetch('/api/status');
  if (!res.ok) throw new Error(`Status failed: ${res.status}`);
  return res.json();
}

export async function analyzePrompt(params: {
  prompt: string;
  preset_id?: string | null;
  top_k?: number;
  interventions: InterventionPin[];
  use_live_model: boolean;
  denoise_jlens?: boolean;
}): Promise<TraceResult> {
  const res = await fetch('/api/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      prompt: params.prompt,
      preset_id: params.preset_id ?? null,
      top_k: params.top_k ?? 12,
      interventions: params.interventions,
      use_live_model: params.use_live_model,
      denoise_jlens: params.denoise_jlens ?? true,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Analyze failed');
  }
  return res.json();
}

export async function scanLocalModels(extraDirs: string[]): Promise<LocalModelEntry[]> {
  const res = await fetch('/api/models/scan', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ extra_dirs: extraDirs }),
  });
  if (!res.ok) throw new Error(`Scan failed: ${res.status}`);
  const data = await res.json();
  return data.local_models;
}

export async function loadLiveModel(params: {
  model_id: string;
  lens_repo?: string;
  lens_filename?: string | null;
  device?: string;
  dtype?: 'auto' | 'bfloat16' | 'float16' | 'float32';
}) {
  const res = await fetch('/api/models/load', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model_id: params.model_id,
      lens_repo: params.lens_repo ?? 'neuronpedia/jacobian-lens',
      lens_filename: params.lens_filename ?? null,
      device: params.device ?? 'cuda',
      dtype: params.dtype ?? 'auto',
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Model load failed');
  }
  return res.json();
}

export async function verifyMindMap(params: {
  prompt: string;
  preset_id?: string | null;
  interventions: InterventionPin[];
  use_live_model: boolean;
  nodes: MindMapNode[];
}): Promise<VerifyMindMapResponse> {
  const res = await fetch('/api/verify_mind_map', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      prompt: params.prompt,
      preset_id: params.preset_id ?? null,
      interventions: params.interventions,
      use_live_model: params.use_live_model,
      nodes: params.nodes,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Verify failed');
  }
  return res.json();
}

export async function fetchTugOfWar(params: {
  prompt: string;
  preset_id?: string | null;
  token_a?: string | null;
  token_b?: string | null;
  interventions: InterventionPin[];
  use_live_model: boolean;
}): Promise<TugOfWarResponse> {
  const res = await fetch('/api/tug_of_war', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      prompt: params.prompt,
      preset_id: params.preset_id ?? null,
      token_a: params.token_a || null,
      token_b: params.token_b || null,
      interventions: params.interventions,
      use_live_model: params.use_live_model,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Tug-of-War failed');
  }
  return res.json();
}

export async function fetchLookahead(params: {
  prompt: string;
  preset_id?: string | null;
  num_steps?: number;
  interventions: InterventionPin[];
  use_live_model: boolean;
}): Promise<LookaheadResponse> {
  const res = await fetch('/api/lookahead', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      prompt: params.prompt,
      preset_id: params.preset_id ?? null,
      num_steps: params.num_steps ?? 10,
      interventions: params.interventions,
      use_live_model: params.use_live_model,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Lookahead failed');
  }
  return res.json();
}

export async function fetchPatchscope(params: {
  prompt: string;
  layer: number;
  pos: number;
  lens_style: 'identity' | 'describe' | 'number';
  interventions: InterventionPin[];
  use_live_model: boolean;
}): Promise<PatchscopeResponse> {
  const res = await fetch('/api/patchscope', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Patchscope failed');
  }
  return res.json();
}

export async function fetchManifold(params: {
  sweep_id: 'numbers' | 'add_17' | 'add_4digit' | 'countries';
  layer: number;
  use_jspace: boolean;
  use_live_model: boolean;
}): Promise<ManifoldResponse> {
  const res = await fetch('/api/manifold', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Manifold failed');
  }
  return res.json();
}

export async function fetchBridge(params: {
  prompt: string;
  concepts: string[];
  dissect_concept?: string | null;
  dissect_layer?: number | null;
  dissect_pos?: number | null;
  interventions: InterventionPin[];
  use_live_model: boolean;
}): Promise<BridgeResponse> {
  const res = await fetch('/api/bridge', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Bridge dissection failed');
  }
  return res.json();
}

export async function fetchInterference(params: {
  prompt: string;
  concept: string;
  layer?: number | null;
  pos?: number | null;
  num_neurons?: number;
  interventions: InterventionPin[];
  use_live_model: boolean;
}): Promise<InterferenceResponse> {
  const res = await fetch('/api/interference', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Interference failed');
  }
  return res.json();
}

export async function fetchSelfReflect(params: {
  prompt: string;
  preset_id?: string | null;
  interventions: InterventionPin[];
  use_live_model: boolean;
}): Promise<SelfReflectResponse> {
  const res = await fetch('/api/self_reflect', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Self-reflect failed');
  }
  return res.json();
}

export async function sendChatXRay(params: {
  messages: ChatMessage[];
  max_new_tokens?: number;
  temperature?: number;
  force_prefix?: string | null;
  interventions: InterventionPin[];
  use_live_model: boolean;
}): Promise<ChatSendResponse> {
  const res = await fetch('/api/chat/send', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Chat send failed');
  }
  return res.json();
}

export async function fetchSectionMindMap(params: {
  formatted_prompt: string;
  reply_tokens: ChatTokenXRay[];
  start_idx: number;
  end_idx: number;
  use_live_model: boolean;
}): Promise<SectionMindMapResponse> {
  const res = await fetch('/api/chat/section_mind_map', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Section Mind Map failed');
  }
  return res.json();
}
