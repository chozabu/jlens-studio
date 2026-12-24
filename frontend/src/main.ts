import './styles.css';
import { analyzePrompt, fetchBridge, fetchInterference, fetchLookahead, fetchManifold, fetchPatchscope, fetchSelfReflect, fetchStatus, fetchTugOfWar, loadLiveModel, scanLocalModels, verifyMindMap } from './api';
import { formatToken, getConceptColor, pinModeColor, resetConceptColors } from './colors';
import { FlowCanvas } from './flowCanvas';
import { ChatXRayView } from './chatView';
import { TrajectoryOscilloscope } from './oscilloscope';
import type {
  BridgeResponse,
  CellState,
  InterferenceResponse,
  InterventionMode,
  InterventionPin,
  LookaheadResponse,
  ManifoldResponse,
  MindMapGraph,
  MindMapNode,
  PatchscopeResponse,
  SelfReflectResponse,
  StatusResponse,
  SubspaceMode,
  TraceResult,
  TugOfWarResponse,
  VerifyNodeResult,
  ViewMode,
} from './types';

type DrawerTab = 'inspect' | 'intervene' | 'reflect' | 'diff' | 'models';

interface AppState {
  status: StatusResponse | null;
  trace: TraceResult | null;
  presetId: string;
  prompt: string;
  useLiveModel: boolean;
  viewMode: ViewMode;
  lensMorph: number;
  showRibbons: boolean;
  showAttentionArcs: boolean;
  showCausalCircuit: boolean;
  showLabels: boolean;
  showDiff: boolean;
  showWorkspaceRail: boolean;
  showOscilloscope: boolean;
  denoiseJlens: boolean;
  cinemaPlaying: boolean;
  cinemaLayer: number;
  isolatedConcept: string | null;
  selectedCell: { layer: number; pos: number } | null;
  scanLayer: number | null;
  lassoDraft: { l0: number; l1: number; p0: number; p1: number } | null;
  interventions: InterventionPin[];
  activeTab: DrawerTab;
  busy: boolean;
  verifying: boolean;
  verifiedMap: Record<string, VerifyNodeResult> | null;
  baselineMindMap: MindMapGraph | null;
  tugData: TugOfWarResponse | null;
  tugTokenA: string;
  tugTokenB: string;
  lookaheadData: LookaheadResponse | null;
  manifoldData: ManifoldResponse | null;
  manifoldSweep: 'numbers' | 'add_17' | 'add_4digit' | 'countries';
  manifoldLayer: number;
  manifoldJSpace: boolean;
  bridgeData: BridgeResponse | null;
  bridgeConceptsText: string;
  interferenceData: InterferenceResponse | null;
  interferenceConcept: string;
  interferenceK: number;
  interferencePlaying: boolean;
  lastPatchscope: PatchscopeResponse | null;
  patchscopeStyle: 'identity' | 'describe' | 'number';
  patchscopeBusy: boolean;
  reflectData: SelfReflectResponse | null;
  reflectBusy: boolean;
  loadingModelMsg: string;
  customScanDir: string;
}

const state: AppState = {
  status: null,
  trace: null,
  presetId: 'multihop-boot',
  prompt: 'Fact: The currency used in the country shaped like a boot is the',
  useLiveModel: false,
  viewMode: 'mindmap',
  lensMorph: 1.0,
  showRibbons: true,
  showAttentionArcs: true,
  showCausalCircuit: true,
  showLabels: true,
  showDiff: true,
  showWorkspaceRail: true,
  showOscilloscope: true,
  denoiseJlens: true,
  cinemaPlaying: true,
  cinemaLayer: 0,
  isolatedConcept: null,
  selectedCell: { layer: 16, pos: 12 },
  scanLayer: null,
  lassoDraft: null,
  interventions: [],
  activeTab: 'inspect',
  busy: false,
  verifying: false,
  verifiedMap: null,
  baselineMindMap: null,
  tugData: null,
  tugTokenA: '',
  tugTokenB: '',
  lookaheadData: null,
  manifoldData: null,
  manifoldSweep: 'add_17',
  manifoldLayer: 16,
  manifoldJSpace: true,
  bridgeData: null,
  bridgeConceptsText: 'Italy, Italian, Euro',
  interferenceData: null,
  interferenceConcept: 'Italy',
  interferenceK: 25,
  interferencePlaying: true,
  lastPatchscope: null,
  patchscopeStyle: 'identity',
  patchscopeBusy: false,
  reflectData: null,
  reflectBusy: false,
  loadingModelMsg: '',
  customScanDir: '',
};

let flowCanvas: FlowCanvas | null = null;
let chatView: ChatXRayView | null = null;
let oscilloscope: TrajectoryOscilloscope | null = null;
let hoverCardEl: HTMLElement | null = null;
let mindPopoverEl: HTMLElement | null = null;
let alphaDebounceTimer: number | null = null;
let basePromptSnapshot = '';

function uid(): string {
  return 'pin_' + Math.random().toString(36).slice(2, 8);
}

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function mountShell(): void {
  const root = document.getElementById('app')!;
  root.innerHTML = `
    <div class="shell">
      <header class="topbar">
        <div class="brand">
          <span class="brand-dot"></span>
          <span>J-Lens Studio</span>
        </div>

        <button class="btn btn-primary" id="chat-toggle-btn" title="Switch between Normal Conversation X-Ray and Lab Inspector">
          💬 Chat X-Ray
        </button>

        <select id="preset-select" class="preset-select" title="Load preset prompt"></select>

        <form id="prompt-form" class="prompt-form">
          <input id="prompt-input" class="prompt-input" type="text" placeholder="Enter a prompt to trace through J-space..." />
          <button type="submit" class="btn btn-primary" id="run-btn">Trace</button>
        </form>

        <button class="btn" id="verify-btn" title="Run real GPU knock-out ablations on every Mind Map bubble to prove which thoughts actually mattered">
          ✓ Verify Causality
        </button>

        <button class="btn btn-amber" id="try-swap-btn" title="Drop a surgical concept swap">
          ⇄ Concept Swap
        </button>

        <button class="status-pill" id="mode-pill" title="Click to open Models & GPU settings">
          <span class="dot"></span>
          <span id="mode-pill-text">Demo Simulator</span>
        </button>
      </header>

      <main class="workspace">
        <section class="canvas-stage">
          <div class="canvas-viewport">
            <canvas id="flow-canvas"></canvas>
            <div id="concept-bar" class="concept-bar"></div>
            <div id="rollout-strip" class="rollout-strip" style="display:none"></div>
            <div id="tug-bar" class="rollout-strip" style="display:none;flex-direction:row;align-items:center;justify-content:center;gap:8px">
              <span class="rollout-tag" style="color:#fb7185">Rival B (Left)</span>
              <input id="tug-b-inp" class="prompt-input" style="max-width:120px;padding:4px 8px" placeholder="e.g. Lira" />
              <span style="color:var(--text-2);font-weight:700">vs</span>
              <span class="rollout-tag int">Target A (Right)</span>
              <input id="tug-a-inp" class="prompt-input" style="max-width:120px;padding:4px 8px" placeholder="e.g. Euro" />
              <button class="btn btn-sm btn-primary" id="tug-go-btn">Compare</button>
            </div>
            <div id="cinema-bar" class="rollout-strip" style="display:none;flex-direction:row;align-items:center;justify-content:center;gap:10px">
              <button class="btn btn-sm btn-primary" id="cinema-play-btn">⏸ Pause</button>
              <span class="rollout-tag">Brain Depth</span>
              <input id="cinema-slider" class="range-slider" style="width:240px" type="range" min="0" max="27" step="0.1" value="0" />
              <span id="cinema-depth-lbl" style="font-size:11px;color:#38bdf8">Auto-Playing L0 → L27</span>
            </div>
            <div id="manifold-bar" class="rollout-strip" style="display:none;flex-direction:row;align-items:center;justify-content:center;gap:8px">
              <span class="rollout-tag">Sweep</span>
              <select id="manifold-sweep-sel" class="preset-select" style="padding:4px 8px">
                <option value="add_17">Addition Helix (17 + 1..25)</option>
                <option value="numbers">Number Line Helix (0..30)</option>
                <option value="add_4digit">4-Digit Stress Test (3452 + 6420..6435)</option>
                <option value="countries">World Currency Clusters</option>
              </select>
              <span class="rollout-tag">Layer <span id="manifold-l-lbl">L16</span></span>
              <input id="manifold-l-slider" class="range-slider" style="width:120px" type="range" min="0" max="27" step="1" value="16" />
              <button class="toggle-chip on" id="manifold-space-btn">J-Space</button>
            </div>
            <div id="bridge-bar" class="rollout-strip" style="display:none;flex-direction:row;align-items:center;justify-content:center;gap:8px">
              <span class="rollout-tag" style="color:#fbbf24">Track Hidden Bridges</span>
              <input id="bridge-concepts-inp" class="prompt-input" style="max-width:260px;padding:4px 8px" value="Italy, Italian, Euro" placeholder="e.g. Italy, Italian, Euro" />
              <button class="btn btn-sm btn-primary" id="bridge-go-btn">Dissect Why</button>
            </div>
            <div id="interf-bar" class="rollout-strip" style="display:none;flex-direction:row;align-items:center;justify-content:center;gap:8px">
              <button class="btn btn-sm btn-primary" id="interf-play-btn">⏸ Pause</button>
              <span class="rollout-tag int">Target Concept</span>
              <input id="interf-concept-inp" class="prompt-input" style="max-width:110px;padding:4px 8px" value="Italy" placeholder="e.g. Italy" />
              <button class="btn btn-sm" id="interf-go-btn">Sum</button>
              <span class="rollout-tag">Neurons k=<span id="interf-k-lbl">Auto</span></span>
              <input id="interf-k-slider" class="range-slider" style="width:130px" type="range" min="1" max="25" step="1" value="25" />
            </div>
            <div id="stage-banner" style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);z-index:25;display:none;padding:12px 18px;border-radius:10px;background:rgba(10,14,24,0.94);border:1px solid rgba(56,189,248,0.4);color:#e2e8f0;font-family:var(--font-mono);font-size:12px;box-shadow:0 12px 32px rgba(0,0,0,0.6);"></div>
            <div id="chat-overlay" class="chat-overlay"></div>
            <div id="mind-popover" class="mind-popover"></div>
            <div id="hover-card" class="hover-card"></div>

            <div class="canvas-hud">
              <div class="hud-card">
                <div class="seg-group" id="mode-seg">
                  <button class="seg-btn" data-mode="cinema">Cinema ▶</button>
                  <button class="seg-btn active" data-mode="mindmap">Mind Map</button>
                  <button class="seg-btn" data-mode="bridge">Bridge Why</button>
                  <button class="seg-btn" data-mode="interference">Superposition</button>
                  <button class="seg-btn" data-mode="tugofwar">Tug-of-War</button>
                  <button class="seg-btn" data-mode="lookahead">Lookahead</button>
                  <button class="seg-btn" data-mode="manifold">Manifold 3D</button>
                  <button class="seg-btn" data-mode="rivers">Rivers</button>
                  <button class="seg-btn" data-mode="grid">Grid</button>
                  <button class="seg-btn" data-mode="geometry">J-Space 2D</button>
                </div>
                <div class="morph-group">
                  <span class="morph-label" id="label-logit">Logit</span>
                  <input id="morph-slider" class="range-slider" style="width:90px" type="range" min="0" max="1" step="0.02" value="1" />
                  <span class="morph-label active" id="label-jlens">J-Lens</span>
                </div>
              </div>

              <div class="hud-card">
                <button class="toggle-chip diff-on" id="tog-denoise" title="Contrastive J-Lens Denoising: subtracts static corpus/glitch bias to sharpen real thoughts">Clean J-Lens</button>
                <button class="toggle-chip circuit-on" id="tog-circuit" title="Exact grad×act causal circuit X-ray">Circuit</button>
                <button class="toggle-chip on" id="tog-attn" title="Cross-position causal attention rivers">Attn</button>
                <button class="toggle-chip on" id="tog-labels">Labels</button>
                <button class="toggle-chip on" id="tog-osc" title="Toggle Layer Trajectory Oscilloscope">Scope</button>
                <button class="btn btn-sm" id="fit-btn" title="Reset pan & zoom">Fit</button>
                <button class="btn btn-sm" id="export-btn" title="Download high-res PNG snapshot">PNG</button>
              </div>
            </div>
          </div>

          <div class="osc-dock" id="osc-dock">
            <canvas id="osc-canvas"></canvas>
          </div>
        </section>

        <aside class="drawer">
          <nav class="drawer-tabs">
            <button class="drawer-tab active" data-tab="inspect">Inspect</button>
            <button class="drawer-tab" data-tab="intervene" id="tab-intervene">Pins (0)</button>
            <button class="drawer-tab" data-tab="reflect">🪞 Reflect</button>
            <button class="drawer-tab" data-tab="diff">Output Δ</button>
            <button class="drawer-tab" data-tab="models">Models</button>
          </nav>
          <div id="drawer-body" class="drawer-body"></div>
        </aside>
      </main>
    </div>
  `;

  hoverCardEl = document.getElementById('hover-card');
  mindPopoverEl = document.getElementById('mind-popover');

  const canvasEl = document.getElementById('flow-canvas') as HTMLCanvasElement;
  flowCanvas = new FlowCanvas(
    canvasEl,
    {
      viewMode: state.viewMode,
      lensMorph: state.lensMorph,
      showRibbons: state.showRibbons,
      showAttentionArcs: state.showAttentionArcs,
      showCausalCircuit: state.showCausalCircuit,
      showLabels: state.showLabels,
      showDiff: state.showDiff,
      showWorkspaceRail: state.showWorkspaceRail,
      isolatedConcept: state.isolatedConcept,
      selectedCell: state.selectedCell,
      scanLayer: state.scanLayer,
      interventions: state.interventions,
    },
    {
      onHoverCell: handleHoverCell,
      onSelectCell: (layer, pos) => {
        state.selectedCell = { layer, pos };
        syncCanvasOpts();
        syncOscilloscope();
        renderDrawer();
      },
      onSelectPin: () => {
        state.activeTab = 'intervene';
        syncTabs();
        renderDrawer();
      },
      onLassoRegion: (l0, l1, p0, p1) => {
        state.lassoDraft = { l0, l1, p0, p1 };
        state.selectedCell = { layer: Math.floor((l0 + l1) * 0.5), pos: p0 };
        state.activeTab = 'intervene';
        syncTabs();
        syncCanvasOpts();
        renderDrawer();
      },
      onClickMindNode: (node, sx, sy) => {
        showMindPopover(node, sx, sy);
      },
    }
  );

  const oscEl = document.getElementById('osc-canvas') as HTMLCanvasElement;
  oscilloscope = new TrajectoryOscilloscope(oscEl, {
    onHoverLayer: (layer) => {
      state.scanLayer = layer;
      syncCanvasOpts();
    },
    onSelectLayer: (layer) => {
      const pos = state.selectedCell?.pos ?? ((state.trace?.tokens.length ?? 1) - 1);
      state.selectedCell = { layer, pos };
      syncCanvasOpts();
      renderDrawer();
    },
  });

  const chatEl = document.getElementById('chat-overlay')!;
  const chatBtn = document.getElementById('chat-toggle-btn')!;
  chatView = new ChatXRayView(chatEl, {
    getUseLiveModel: () => state.useLiveModel,
    getInterventions: () => state.interventions,
    onInspectWordInLab: (promptUpToWord) => {
      chatView?.setVisible(false);
      chatBtn.textContent = '💬 Chat X-Ray';
      state.prompt = promptUpToWord;
      basePromptSnapshot = promptUpToWord;
      (document.getElementById('prompt-input') as HTMLInputElement).value = promptUpToWord;
      state.viewMode = 'mindmap';
      document
        .querySelectorAll('#mode-seg .seg-btn')
        .forEach((b) => b.classList.toggle('active', (b as HTMLElement).dataset.mode === 'mindmap'));
      syncModeBars();
      runAnalysis(true);
    },
    onShowSectionMindMap: (mindMap) => {
      chatView?.setVisible(false);
      chatBtn.textContent = '← Back to Chat';
      if (state.trace) {
        state.trace = { ...state.trace, mind_map: mindMap };
        flowCanvas?.setTrace(state.trace, false);
      }
      state.viewMode = 'mindmap';
      document
        .querySelectorAll('#mode-seg .seg-btn')
        .forEach((b) => b.classList.toggle('active', (b as HTMLElement).dataset.mode === 'mindmap'));
      syncModeBars();
      syncCanvasOpts();
    },
  });

  chatBtn.addEventListener('click', () => {
    const next = !chatView?.isVisible();
    chatView?.setVisible(next);
    chatBtn.textContent = next ? '🔬 Back to Lab' : '💬 Chat X-Ray';
  });

  // Topbar events
  const presetSelect = document.getElementById('preset-select') as HTMLSelectElement;
  presetSelect.addEventListener('change', () => {
    const pid = presetSelect.value;
    const p = state.status?.presets.find((x) => x.id === pid);
    if (p) {
      state.presetId = p.id;
      state.prompt = p.prompt;
      basePromptSnapshot = p.prompt;
      state.interventions = [];
      state.verifiedMap = null;
      state.baselineMindMap = null;
      const vBtn = document.getElementById('verify-btn');
      if (vBtn) { vBtn.textContent = '✓ Verify Causality'; vBtn.classList.remove('btn-primary'); }
      state.isolatedConcept = null;
      (document.getElementById('prompt-input') as HTMLInputElement).value = p.prompt;
      syncTabs();
      runAnalysis(true);
    }
  });

  document.getElementById('prompt-form')!.addEventListener('submit', (e) => {
    e.preventDefault();
    const inp = document.getElementById('prompt-input') as HTMLInputElement;
    state.prompt = inp.value.trim();
    basePromptSnapshot = state.prompt;
    if (!state.prompt) return;
    runAnalysis(true);
  });

  document.getElementById('verify-btn')!.addEventListener('click', async () => {
    if (!state.trace?.mind_map || state.verifying) return;
    state.verifying = true;
    const vBtn = document.getElementById('verify-btn')!;
    vBtn.textContent = 'Verifying…';
    try {
      const res = await verifyMindMap({
        prompt: state.prompt,
        preset_id: state.presetId,
        interventions: state.interventions,
        use_live_model: state.useLiveModel,
        nodes: state.trace.mind_map.nodes,
      });
      state.verifiedMap = res.results;
      vBtn.textContent = '✓ Verified!';
      vBtn.classList.add('btn-primary');
      syncCanvasOpts();
    } catch (err) {
      console.error(err);
      vBtn.textContent = '✓ Verify Causality';
    } finally {
      state.verifying = false;
    }
  });

  document.getElementById('try-swap-btn')!.addEventListener('click', () => {
    if (state.trace?.mind_map && !state.baselineMindMap) {
      state.baselineMindMap = state.trace.mind_map;
    }
    const preset = state.status?.presets.find((p) => p.id === state.presetId);
    if (preset?.suggested_swap && !state.useLiveModel) {
      const s = preset.suggested_swap;
      state.interventions = [
        {
          id: uid(),
          enabled: true,
          mode: 'swap',
          layer_start: s.layer_start,
          layer_end: s.layer_end,
          pos_start: s.pos_start,
          pos_end: s.pos_end,
          token: s.from,
          swap_to_token: s.to,
          strength: 2.6,
          subspace: 'jspace',
        },
      ];
    } else if (state.trace) {
      const nL = state.trace.num_layers;
      const nP = state.trace.tokens.length;
      const topTok = state.trace.baseline_output_top[0]?.token ?? ' Euro';
      const altTok =
        topTok.trim().toLowerCase() === 'euro'
          ? ' Yen'
          : topTok.trim() === '3'
          ? ' 7'
          : ' Tokyo';
      state.interventions = [
        {
          id: uid(),
          enabled: true,
          mode: 'swap',
          layer_start: Math.floor(nL * 0.48),
          layer_end: Math.floor(nL * 0.85),
          pos_start: Math.max(0, nP - 2),
          pos_end: nP - 1,
          token: topTok,
          swap_to_token: altTok,
          strength: 2.5,
          subspace: 'jspace',
        },
      ];
    }
    state.activeTab = 'intervene';
    syncTabs();
    runAnalysis(false);
  });

  document.getElementById('mode-pill')!.addEventListener('click', () => {
    state.activeTab = 'models';
    syncTabs();
    renderDrawer();
  });

  // View mode switcher (auto-loads Tug-of-War or Lookahead data on demand!)
  document.querySelectorAll<HTMLButtonElement>('#mode-seg .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.viewMode = btn.dataset.mode as ViewMode;
      document
        .querySelectorAll('#mode-seg .seg-btn')
        .forEach((b) => b.classList.toggle('active', b === btn));
      syncModeBars();
      syncCanvasOpts();
      if (state.viewMode === 'tugofwar' && !state.tugData) {
        loadTugOfWarData();
      } else if (state.viewMode === 'lookahead' && !state.lookaheadData) {
        loadLookaheadData();
      } else if (state.viewMode === 'manifold' && !state.manifoldData) {
        loadManifoldData();
      } else if (state.viewMode === 'bridge' && !state.bridgeData) {
        loadBridgeData();
      } else if (state.viewMode === 'interference' && !state.interferenceData) {
        loadInterferenceData();
      }
    });
  });

  document.getElementById('bridge-go-btn')!.addEventListener('click', () => {
    state.bridgeConceptsText = (document.getElementById('bridge-concepts-inp') as HTMLInputElement).value;
    loadBridgeData();
  });

  const iPlayBtn = document.getElementById('interf-play-btn')!;
  const iKSlider = document.getElementById('interf-k-slider') as HTMLInputElement;
  const iKLbl = document.getElementById('interf-k-lbl')!;
  iPlayBtn.addEventListener('click', () => {
    state.interferencePlaying = !state.interferencePlaying;
    iPlayBtn.textContent = state.interferencePlaying ? '⏸ Pause' : '▶ Play';
    if (!state.interferencePlaying && flowCanvas) {
      state.interferenceK = Math.min(25, Math.max(1, Math.round(flowCanvas.getInterferenceK())));
      iKSlider.value = String(state.interferenceK);
      iKLbl.textContent = String(state.interferenceK);
    } else {
      iKLbl.textContent = 'Auto';
    }
    syncCanvasOpts();
  });
  iKSlider.addEventListener('input', () => {
    state.interferencePlaying = false;
    iPlayBtn.textContent = '▶ Play';
    state.interferenceK = parseInt(iKSlider.value, 10);
    flowCanvas?.setInterferenceK(state.interferenceK);
    iKLbl.textContent = String(state.interferenceK);
    syncCanvasOpts();
  });
  document.getElementById('interf-go-btn')!.addEventListener('click', () => {
    state.interferenceConcept = (document.getElementById('interf-concept-inp') as HTMLInputElement).value.trim() || 'Italy';
    loadInterferenceData();
  });

  const mSweepSel = document.getElementById('manifold-sweep-sel') as HTMLSelectElement;
  const mLayerSlider = document.getElementById('manifold-l-slider') as HTMLInputElement;
  const mLayerLbl = document.getElementById('manifold-l-lbl')!;
  const mSpaceBtn = document.getElementById('manifold-space-btn')!;
  mSweepSel.addEventListener('change', () => {
    state.manifoldSweep = mSweepSel.value as AppState['manifoldSweep'];
    loadManifoldData();
  });
  mLayerSlider.addEventListener('change', () => {
    state.manifoldLayer = parseInt(mLayerSlider.value, 10);
    mLayerLbl.textContent = `L${state.manifoldLayer}`;
    loadManifoldData();
  });
  mLayerSlider.addEventListener('input', () => {
    mLayerLbl.textContent = `L${mLayerSlider.value}`;
  });
  mSpaceBtn.addEventListener('click', () => {
    state.manifoldJSpace = !state.manifoldJSpace;
    mSpaceBtn.textContent = state.manifoldJSpace ? 'J-Space' : 'Raw Residual';
    mSpaceBtn.classList.toggle('on', state.manifoldJSpace);
    loadManifoldData();
  });

  document.getElementById('tug-go-btn')!.addEventListener('click', () => {
    state.tugTokenA = (document.getElementById('tug-a-inp') as HTMLInputElement).value.trim();
    state.tugTokenB = (document.getElementById('tug-b-inp') as HTMLInputElement).value.trim();
    loadTugOfWarData();
  });

  const cinemaPlayBtn = document.getElementById('cinema-play-btn')!;
  const cinemaSlider = document.getElementById('cinema-slider') as HTMLInputElement;
  const cinemaLbl = document.getElementById('cinema-depth-lbl')!;
  cinemaPlayBtn.addEventListener('click', () => {
    state.cinemaPlaying = !state.cinemaPlaying;
    cinemaPlayBtn.textContent = state.cinemaPlaying ? '⏸ Pause' : '▶ Play';
    if (!state.cinemaPlaying && flowCanvas) {
      state.cinemaLayer = Math.min((state.trace?.num_layers ?? 24) - 1, flowCanvas.getCinemaLayer());
      cinemaSlider.value = String(state.cinemaLayer);
      cinemaLbl.textContent = `Paused at L${Math.round(state.cinemaLayer)}`;
    } else {
      cinemaLbl.textContent = `Auto-Playing L0 → L${(state.trace?.num_layers ?? 24) - 1}`;
    }
    syncCanvasOpts();
  });
  cinemaSlider.addEventListener('input', () => {
    state.cinemaPlaying = false;
    cinemaPlayBtn.textContent = '▶ Play';
    state.cinemaLayer = parseFloat(cinemaSlider.value);
    flowCanvas?.setCinemaLayer(state.cinemaLayer);
    cinemaLbl.textContent = `Layer L${Math.round(state.cinemaLayer)} / ${(state.trace?.num_layers ?? 24) - 1}`;
    syncCanvasOpts();
  });

  const denoiseBtn = document.getElementById('tog-denoise')!;
  denoiseBtn.addEventListener('click', () => {
    state.denoiseJlens = !state.denoiseJlens;
    denoiseBtn.classList.toggle('diff-on', state.denoiseJlens);
    runAnalysis(false);
  });

  const morphSlider = document.getElementById('morph-slider') as HTMLInputElement;
  morphSlider.addEventListener('input', () => {
    state.lensMorph = parseFloat(morphSlider.value);
    const pct = Math.round(state.lensMorph * 100);
    document.getElementById('label-logit')!.classList.toggle('active', pct < 50);
    document.getElementById('label-jlens')!.classList.toggle('active', pct >= 50);
    syncCanvasOpts();
    syncOscilloscope();
  });

  const bindToggle = (
    id: string,
    key: 'showCausalCircuit' | 'showAttentionArcs' | 'showLabels' | 'showDiff',
    cls = 'on'
  ) => {
    const el = document.getElementById(id)!;
    el.addEventListener('click', () => {
      state[key] = !state[key];
      el.classList.toggle(cls, state[key]);
      syncCanvasOpts();
    });
  };
  bindToggle('tog-circuit', 'showCausalCircuit', 'circuit-on');
  bindToggle('tog-attn', 'showAttentionArcs');
  bindToggle('tog-labels', 'showLabels');

  const oscBtn = document.getElementById('tog-osc')!;
  oscBtn.addEventListener('click', () => {
    state.showOscilloscope = !state.showOscilloscope;
    oscBtn.classList.toggle('on', state.showOscilloscope);
    document.getElementById('osc-dock')!.classList.toggle('collapsed', !state.showOscilloscope);
    setTimeout(() => {
      flowCanvas?.resize();
      syncOscilloscope();
    }, 200);
  });

  document.getElementById('fit-btn')!.addEventListener('click', () => {
    flowCanvas?.fitToView();
  });

  document.getElementById('export-btn')!.addEventListener('click', () => {
    if (!flowCanvas) return;
    const link = document.createElement('a');
    link.download = `jlens-studio-${state.viewMode}-${Date.now()}.png`;
    link.href = flowCanvas.exportPNG();
    link.click();
  });

  document.querySelectorAll<HTMLButtonElement>('.drawer-tab').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.activeTab = btn.dataset.tab as DrawerTab;
      syncTabs();
      renderDrawer();
    });
  });
}

function syncTabs(): void {
  document.querySelectorAll<HTMLButtonElement>('.drawer-tab').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.tab === state.activeTab);
  });
  const pinTab = document.getElementById('tab-intervene');
  if (pinTab) {
    const activeCount = state.interventions.filter((i) => i.enabled).length;
    pinTab.textContent = `Pins (${activeCount})`;
  }
}

function syncCanvasOpts(): void {
  flowCanvas?.updateOptions({
    viewMode: state.viewMode,
    lensMorph: state.lensMorph,
    showRibbons: state.showRibbons,
    showAttentionArcs: state.showAttentionArcs,
    showCausalCircuit: state.showCausalCircuit,
    showLabels: state.showLabels,
    showDiff: state.showDiff,
    showWorkspaceRail: state.showWorkspaceRail,
    isolatedConcept: state.isolatedConcept,
    selectedCell: state.selectedCell,
    scanLayer: state.scanLayer,
    interventions: state.interventions,
    verifiedMap: state.verifiedMap,
    baselineMindMap: state.baselineMindMap,
    tugData: state.tugData,
    lookaheadData: state.lookaheadData,
    manifoldData: state.manifoldData,
    bridgeData: state.bridgeData,
    interferenceData: state.interferenceData,
    interferenceK: state.interferenceK,
    interferencePlaying: state.interferencePlaying,
    cinemaLayer: state.cinemaLayer,
    cinemaPlaying: state.cinemaPlaying,
  });
}

function syncModeBars(): void {
  const tugBar = document.getElementById('tug-bar');
  const cinBar = document.getElementById('cinema-bar');
  const manBar = document.getElementById('manifold-bar');
  const brBar = document.getElementById('bridge-bar');
  const inBar = document.getElementById('interf-bar');
  const rollBar = document.getElementById('rollout-strip');
  if (tugBar) tugBar.style.display = state.viewMode === 'tugofwar' ? 'flex' : 'none';
  if (cinBar) cinBar.style.display = state.viewMode === 'cinema' ? 'flex' : 'none';
  if (manBar) manBar.style.display = state.viewMode === 'manifold' ? 'flex' : 'none';
  if (brBar) brBar.style.display = state.viewMode === 'bridge' ? 'flex' : 'none';
  if (inBar) inBar.style.display = state.viewMode === 'interference' ? 'flex' : 'none';
  if (
    rollBar &&
    (state.viewMode === 'tugofwar' ||
      state.viewMode === 'lookahead' ||
      state.viewMode === 'cinema' ||
      state.viewMode === 'manifold' ||
      state.viewMode === 'bridge' ||
      state.viewMode === 'interference')
  ) {
    rollBar.style.display = 'none';
  } else {
    renderRolloutStrip();
  }
}

async function loadInterferenceData(): Promise<void> {
  try {
    state.interferenceData = null;
    syncCanvasOpts();
    const res = await fetchInterference({
      prompt: state.prompt,
      concept: state.interferenceConcept || 'Italy',
      num_neurons: 25,
      interventions: state.interventions,
      use_live_model: state.useLiveModel,
    });
    state.interferenceData = res;
    flowCanvas?.setInterferenceK(1);
    syncCanvasOpts();
  } catch (err) {
    console.error(err);
  }
}

async function loadBridgeData(): Promise<void> {
  try {
    state.bridgeData = null;
    syncCanvasOpts();
    const concepts = state.bridgeConceptsText
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    state.bridgeData = await fetchBridge({
      prompt: state.prompt,
      concepts: concepts.length ? concepts : ['Italy', 'Italian', 'Euro'],
      interventions: state.interventions,
      use_live_model: state.useLiveModel,
    });
    syncCanvasOpts();
  } catch (err) {
    console.error(err);
  }
}

async function loadManifoldData(): Promise<void> {
  try {
    state.manifoldData = null;
    syncCanvasOpts();
    const res = await fetchManifold({
      sweep_id: state.manifoldSweep,
      layer: state.manifoldLayer,
      use_jspace: state.manifoldJSpace,
      use_live_model: state.useLiveModel,
    });
    state.manifoldData = res;
    const mSlider = document.getElementById('manifold-l-slider') as HTMLInputElement | null;
    if (mSlider) mSlider.max = String(Math.max(1, res.num_layers - 1));
    syncCanvasOpts();
  } catch (err) {
    console.error(err);
  }
}

async function loadTugOfWarData(): Promise<void> {
  try {
    state.tugData = null;
    syncCanvasOpts();
    const res = await fetchTugOfWar({
      prompt: state.prompt,
      preset_id: state.presetId,
      token_a: state.tugTokenA || null,
      token_b: state.tugTokenB || null,
      interventions: state.interventions,
      use_live_model: state.useLiveModel,
    });
    state.tugData = res;
    const aInp = document.getElementById('tug-a-inp') as HTMLInputElement | null;
    const bInp = document.getElementById('tug-b-inp') as HTMLInputElement | null;
    if (aInp && !state.tugTokenA) aInp.value = res.token_a.trim();
    if (bInp && !state.tugTokenB) bInp.value = res.token_b.trim();
    syncCanvasOpts();
  } catch (err) {
    console.error(err);
  }
}

async function loadLookaheadData(): Promise<void> {
  try {
    state.lookaheadData = null;
    syncCanvasOpts();
    state.lookaheadData = await fetchLookahead({
      prompt: state.prompt,
      preset_id: state.presetId,
      num_steps: 10,
      interventions: state.interventions,
      use_live_model: state.useLiveModel,
    });
    syncCanvasOpts();
  } catch (err) {
    console.error(err);
  }
}

function syncOscilloscope(): void {
  if (!state.trace || !oscilloscope) return;
  const pos = Math.min(
    state.selectedCell?.pos ?? state.trace.tokens.length - 1,
    state.trace.tokens.length - 1
  );
  const layer = Math.min(
    state.selectedCell?.layer ?? state.trace.num_layers - 1,
    state.trace.num_layers - 1
  );
  oscilloscope.update(state.trace, pos, layer, state.lensMorph);
}

function handleHoverCell(cell: CellState | null, cx: number, cy: number): void {
  if (!hoverCardEl || !state.trace) return;
  if (!cell) {
    hoverCardEl.classList.remove('visible');
    return;
  }

  const list = state.lensMorph >= 0.5 ? cell.jlens_top.slice(0, 4) : cell.logit_top.slice(0, 4);
  const tokStr = formatToken(state.trace.tokens[cell.pos] ?? '', 12);
  hoverCardEl.innerHTML = `
    <div class="hover-header">
      <span>L${cell.layer} · pos ${cell.pos} ("${escapeHtml(tokStr)}")</span>
      <span>Attn ${Math.round(cell.attn_share * 100)}% / MLP ${Math.round((1 - cell.attn_share) * 100)}%</span>
    </div>
    ${list
      .map((t) => {
        const dStr =
          Math.abs(t.delta_prob) > 0.005
            ? `<span class="${t.delta_prob >= 0 ? 'delta-pos' : 'delta-neg'}">${t.delta_prob >= 0 ? '+' : ''}${(t.delta_prob * 100).toFixed(1)}%</span>`
            : '';
        return `
          <div class="hover-row">
            <span style="color:${getConceptColor(t.token)}">${escapeHtml(formatToken(t.token, 14))}</span>
            <span>${(t.prob * 100).toFixed(1)}% ${dStr}</span>
          </div>
        `;
      })
      .join('')}
  `;

  hoverCardEl.style.left = `${Math.min(cx + 18, (hoverCardEl.parentElement?.clientWidth ?? 800) - 245)}px`;
  hoverCardEl.style.top = `${Math.max(88, cy - 20)}px`;
  hoverCardEl.classList.add('visible');
}

function renderConceptBar(): void {
  const bar = document.getElementById('concept-bar');
  if (!bar || !state.trace) return;

  const concepts = state.trace.tracked_concepts;
  bar.innerHTML = `
    <button class="concept-pill ${state.isolatedConcept === null ? 'active' : ''}" data-concept="">
      All
    </button>
    ${concepts
      .map((c) => {
        const isAct = state.isolatedConcept === c;
        const isDim = state.isolatedConcept !== null && !isAct;
        return `
          <button class="concept-pill ${isAct ? 'active' : ''} ${isDim ? 'dimmed' : ''}" data-concept="${escapeHtml(c)}">
            <span class="concept-swatch" style="background:${getConceptColor(c)}"></span>
            ${escapeHtml(formatToken(c, 12))}
          </button>
        `;
      })
      .join('')}
    <span class="concept-pill" style="opacity:0.65;cursor:default" title="Hold Shift and drag across cells on the canvas to lasso a surgical pin">Shift+Drag = Lasso Pin</span>
  `;

  bar.querySelectorAll<HTMLButtonElement>('[data-concept]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const c = btn.dataset.concept || null;
      state.isolatedConcept = state.isolatedConcept === c ? null : c;
      renderConceptBar();
      syncCanvasOpts();
    });
  });
}

function showMindPopover(node: MindMapNode, sx: number, sy: number): void {
  if (!mindPopoverEl) return;
  const l0 = node.layer_range[0] ?? 0;
  const l1 = node.layer_range[1] ?? l0;
  const midL = Math.min(Math.floor((l0 + l1) * 0.5), (state.trace?.num_layers ?? 1) - 1);
  const cell = state.trace?.cells[midL]?.[node.pos];
  const vInfo = state.verifiedMap?.[node.id];

  const attnPct = cell ? Math.round(cell.attn_share * 100) : 50;
  const mlpPct = 100 - attnPct;
  const topAttn = cell?.attn_top?.slice(0, 2).map((x) => formatToken(x.token, 8)).join(', ') || '—';
  const topMlp = cell?.mlp_top?.slice(0, 2).map((x) => formatToken(x.token, 8)).join(', ') || '—';

  const verifyHtml = vInfo
    ? `<div class="note-box" style="padding:6px 8px;font-size:11px">
         <strong>${vInfo.verdict}</strong>: Erasing drops answer by <strong>−${Math.round(vInfo.impact * 100)}%</strong>
         ${vInfo.new_top.trim() ? `→ AI says <strong>"${escapeHtml(formatToken(vInfo.new_top, 10))}"</strong> instead` : ''}
       </div>`
    : '';

  const rewriteHtml =
    node.stage === 'input'
      ? `<form id="pop-rewrite-form" style="display:flex;gap:4px">
           <input id="pop-rewrite-inp" class="prompt-input" style="padding:4px 7px;font-size:11px" placeholder="Rewrite clue word..." value="${escapeHtml(node.label)}" />
           <button type="submit" class="btn btn-sm btn-primary">Rewrite</button>
         </form>`
      : '';

  mindPopoverEl.innerHTML = `
    <div class="mind-popover-title">
      <span>${node.stage === 'input' ? 'Clue' : 'Thought'}: "${escapeHtml(node.label)}"</span>
      <button class="btn btn-sm" id="close-pop-btn">✕</button>
    </div>
    <div class="mind-popover-sub">${escapeHtml(node.subtitle)} · L${l0}–L${l1} · Attn ${attnPct}% / MLP ${mlpPct}%</div>
    <div class="mind-popover-sub" style="font-family:var(--font-mono);font-size:10px">
      <span style="color:#38bdf8">Attn:</span> ${escapeHtml(topAttn)} &nbsp;|&nbsp; <span style="color:#a78bfa">MLP:</span> ${escapeHtml(topMlp)}
    </div>
    ${verifyHtml}
    <div id="pop-ps-out"></div>
    ${rewriteHtml}
    <div class="mind-popover-actions">
      <button class="btn btn-sm btn-primary" id="pop-explain">💬 Explain</button>
      <button class="btn btn-sm" id="pop-boost">+ Boost</button>
      <button class="btn btn-sm btn-danger" id="pop-ablate">✕ Block</button>
      <button class="btn btn-sm btn-amber" id="pop-swap">⇄ Swap…</button>
      <button class="btn btn-sm" id="pop-inspect">Inspect</button>
    </div>
  `;
  const parentW = mindPopoverEl.parentElement?.clientWidth ?? 800;
  mindPopoverEl.style.left = `${Math.min(sx + 12, parentW - 275)}px`;
  mindPopoverEl.style.top = `${Math.max(88, sy - 24)}px`;
  mindPopoverEl.classList.add('visible');

  const hide = () => mindPopoverEl?.classList.remove('visible');
  mindPopoverEl.querySelector('#close-pop-btn')?.addEventListener('click', hide);
  mindPopoverEl.querySelector('#pop-explain')?.addEventListener('click', async () => {
    const outEl = mindPopoverEl?.querySelector('#pop-ps-out');
    if (!outEl) return;
    outEl.innerHTML = `<div class="note-box" style="padding:6px 8px;font-size:11px">Asking the model to explain this vector…</div>`;
    try {
      const ps = await fetchPatchscope({
        prompt: state.prompt,
        layer: midL,
        pos: node.pos,
        lens_style: 'identity',
        interventions: state.interventions,
        use_live_model: state.useLiveModel,
      });
      state.lastPatchscope = ps;
      outEl.innerHTML = `<div class="note-box" style="padding:6px 8px;font-size:11px;border-color:rgba(52,211,153,0.45)"><strong>Patchscope (L${ps.layer}):</strong> "${escapeHtml(ps.explanation)}"</div>`;
    } catch (err: any) {
      outEl.innerHTML = `<div class="note-box" style="padding:6px 8px;font-size:11px">Error: ${escapeHtml(err.message)}</div>`;
    }
  });
  mindPopoverEl.querySelector('#pop-rewrite-form')?.addEventListener('submit', (e) => {
    e.preventDefault();
    const val = (mindPopoverEl?.querySelector('#pop-rewrite-inp') as HTMLInputElement)?.value;
    if (!val || !state.trace) return;
    hide();
    // Save current Mind Map as baseline for live What-If Ghost Diff!
    if (state.trace.mind_map) state.baselineMindMap = state.trace.mind_map;
    const oldTok = node.token || node.label;
    const idx = state.prompt.indexOf(oldTok);
    if (idx >= 0) {
      const replacement = oldTok.startsWith(' ') && !val.startsWith(' ') ? ' ' + val : val;
      state.prompt = state.prompt.slice(0, idx) + replacement + state.prompt.slice(idx + oldTok.length);
    } else {
      state.prompt = state.prompt.replace(node.label, val);
    }
    (document.getElementById('prompt-input') as HTMLInputElement).value = state.prompt;
    state.verifiedMap = null;
    runAnalysis(true);
  });
  mindPopoverEl.querySelector('#pop-boost')?.addEventListener('click', () => {
    hide();
    if (state.trace?.mind_map && !state.baselineMindMap) state.baselineMindMap = state.trace.mind_map;
    addQuickPin('boost', node.token || node.label, midL, node.pos);
  });
  mindPopoverEl.querySelector('#pop-ablate')?.addEventListener('click', () => {
    hide();
    if (state.trace?.mind_map && !state.baselineMindMap) state.baselineMindMap = state.trace.mind_map;
    addQuickPin('ablate', node.token || node.label, midL, node.pos);
  });
  mindPopoverEl.querySelector('#pop-swap')?.addEventListener('click', () => {
    hide();
    if (state.trace?.mind_map && !state.baselineMindMap) state.baselineMindMap = state.trace.mind_map;
    addQuickPin('swap', node.token || node.label, midL, node.pos);
  });
  mindPopoverEl.querySelector('#pop-inspect')?.addEventListener('click', () => {
    hide();
    state.selectedCell = { layer: midL, pos: node.pos };
    state.activeTab = 'inspect';
    syncTabs();
    syncCanvasOpts();
    syncOscilloscope();
    renderDrawer();
  });
}

function renderRolloutStrip(): void {
  const el = document.getElementById('rollout-strip');
  if (!el || !state.trace) return;
  const steps = state.trace.sentence_steps ?? [];
  const base = state.trace.baseline_rollout || [];
  if (steps.length === 0 && base.length === 0) {
    el.style.display = 'none';
    return;
  }

  const hasPins = state.interventions.some((i) => i.enabled);
  const canStep = steps.length > 0;
  const isStepped = basePromptSnapshot && state.prompt !== basePromptSnapshot && state.prompt.startsWith(basePromptSnapshot);

  el.style.display = 'flex';
  el.innerHTML = `
    <div class="rollout-row" style="justify-content:space-between">
      <div style="display:flex;align-items:center;gap:6px;overflow-x:auto">
        <span class="rollout-tag ${hasPins ? 'int' : ''}">${hasPins ? 'Intervened Sentence' : 'AI Full Sentence'}</span>
        <span>
          ${steps
            .map((st, idx) => {
              const confCls = st.changed ? 'changed' : st.prob >= 0.72 ? 'high-conf' : st.prob < 0.4 ? 'low-conf' : '';
              const tip = `Said "${formatToken(st.token, 14)}" (${Math.round(st.prob * 100)}%) · Almost said "${formatToken(st.runner_up, 14)}" (${Math.round(st.runner_up_prob * 100)}%) — Click to step here`;
              return `<span class="sentence-word ${confCls}" data-step-idx="${idx}" title="${escapeHtml(tip)}">${escapeHtml(formatToken(st.token, 16))}</span>`;
            })
            .join('')}
        </span>
      </div>
      <div style="display:flex;gap:4px;flex-shrink:0">
        ${canStep ? `<button class="btn btn-sm btn-primary" id="step-next-btn" title="Advance one word and see how the Mind Map updates">▶ Step Word</button>` : ''}
        ${isStepped ? `<button class="btn btn-sm" id="step-reset-btn" title="Return to original prompt">↺ Reset</button>` : ''}
      </div>
    </div>
    ${
      hasPins && base.length
        ? `<div class="rollout-row">
            <span class="rollout-tag">Original Baseline</span>
            <span style="color:var(--text-1)">${base.map((t) => `<span class="rollout-tok">${escapeHtml(formatToken(t, 14))}</span>`).join(' ')}</span>
          </div>`
        : ''
    }
  `;

  el.querySelectorAll<HTMLElement>('[data-step-idx]').forEach((sp) => {
    sp.addEventListener('click', () => {
      const idx = Number(sp.dataset.stepIdx);
      if (!basePromptSnapshot) basePromptSnapshot = state.prompt;
      const addition = steps.slice(0, idx + 1).map((s) => s.token).join('');
      state.prompt = state.prompt + addition;
      (document.getElementById('prompt-input') as HTMLInputElement).value = state.prompt;
      runAnalysis(true);
    });
  });

  el.querySelector('#step-next-btn')?.addEventListener('click', () => {
    if (!steps[0]) return;
    if (!basePromptSnapshot) basePromptSnapshot = state.prompt;
    state.prompt = state.prompt + steps[0].token;
    (document.getElementById('prompt-input') as HTMLInputElement).value = state.prompt;
    runAnalysis(true);
  });

  el.querySelector('#step-reset-btn')?.addEventListener('click', () => {
    if (!basePromptSnapshot) return;
    state.prompt = basePromptSnapshot;
    (document.getElementById('prompt-input') as HTMLInputElement).value = state.prompt;
    runAnalysis(true);
  });
}

function addQuickPin(mode: InterventionMode, token: string, layer: number, pos: number): void {
  if (!state.trace) return;
  const maxL = state.trace.num_layers - 1;
  const maxP = state.trace.tokens.length - 1;
  let swapTo: string | null = null;
  if (mode === 'swap') {
    const entered = window.prompt(`Swap "${token.trim()}" into what target concept token?`, ' Yen');
    if (!entered) return;
    swapTo = entered;
  }
  state.interventions.push({
    id: uid(),
    enabled: true,
    mode,
    layer_start: Math.max(0, layer - 1),
    layer_end: Math.min(maxL, layer + 3),
    pos_start: pos,
    pos_end: Math.min(maxP, pos + 1),
    token,
    swap_to_token: swapTo,
    strength: mode === 'suppress' ? -2.5 : 2.5,
    subspace: 'jspace',
  });
  state.activeTab = 'intervene';
  syncTabs();
  runAnalysis(false);
}

function renderDrawer(): void {
  const body = document.getElementById('drawer-body');
  if (!body) return;

  if (state.activeTab === 'inspect') {
    renderInspectTab(body);
  } else if (state.activeTab === 'intervene') {
    renderInterveneTab(body);
  } else if (state.activeTab === 'reflect') {
    renderReflectTab(body);
  } else if (state.activeTab === 'diff') {
    renderDiffTab(body);
  } else {
    renderModelsTab(body);
  }
}

function renderReflectTab(body: HTMLElement): void {
  const rd = state.reflectData;
  body.innerHTML = `
    <div class="section-card">
      <div class="section-title">
        <span>🪞 J-Space Mirror (Self-Reflection)</span>
      </div>
      <div class="model-sub">
        Compares the model's <strong>Blind</strong> self-explanation against its <strong>J-Space Mirror</strong> reflection after seeing its own live brain scan.
      </div>
      <button class="btn btn-primary" id="run-reflect-btn" style="width:100%">
        ${state.reflectBusy ? 'Running Blind vs. J-Space Mirror…' : '🪞 Run Self-Reflection Experiment'}
      </button>
    </div>

    ${
      rd
        ? `
      <div class="section-card">
        <div class="section-title"><span>1. J-Space Brain Scan Given to Model</span></div>
        <div class="note-box" style="white-space:pre-line;font-family:var(--font-mono);font-size:10.5px">${escapeHtml(rd.brain_scan)}</div>
      </div>

      <div class="section-card">
        <div class="section-title"><span style="color:#fbbf24">2. Blind Reflection (No Brain Scan)</span></div>
        <div class="note-box" style="border-color:rgba(251,191,36,0.35)">${escapeHtml(rd.blind_reflection)}</div>
      </div>

      <div class="section-card">
        <div class="section-title"><span style="color:#34d399">3. J-Space Mirror Reflection (With Brain Scan)</span></div>
        <div class="note-box" style="border-color:rgba(52,211,153,0.45)">${escapeHtml(rd.mirror_reflection)}</div>
      </div>
    `
        : ''
    }
  `;

  body.querySelector('#run-reflect-btn')?.addEventListener('click', async () => {
    if (state.reflectBusy) return;
    state.reflectBusy = true;
    renderDrawer();
    try {
      state.reflectData = await fetchSelfReflect({
        prompt: state.prompt,
        preset_id: state.presetId,
        interventions: state.interventions,
        use_live_model: state.useLiveModel,
      });
    } catch (err) {
      console.error(err);
    } finally {
      state.reflectBusy = false;
      renderDrawer();
    }
  });
}

function renderInspectTab(body: HTMLElement): void {
  if (!state.trace) {
    body.innerHTML = `<div class="note-box">Loading trace...</div>`;
    return;
  }

  const sel = state.selectedCell ?? { layer: state.trace.num_layers - 1, pos: state.trace.tokens.length - 1 };
  const layer = Math.min(sel.layer, state.trace.num_layers - 1);
  const pos = Math.min(sel.pos, state.trace.tokens.length - 1);
  const cell = state.trace.cells[layer][pos];
  const tokStr = formatToken(state.trace.tokens[pos], 14);
  const attnPct = Math.round(cell.attn_share * 100);
  const mlpPct = 100 - attnPct;

  body.innerHTML = `
    <div class="note-box">${escapeHtml(state.trace.notes)}</div>

    <div class="section-card">
      <div class="section-title">
        <span>Cell L${layer} × Pos ${pos} ("${escapeHtml(tokStr)}")</span>
        <button class="btn btn-sm btn-primary" id="pin-here-btn">+ Pin</button>
      </div>

      <div class="metric-grid">
        <div class="metric-box">
          <div class="metric-label">J-Space</div>
          <div class="metric-val">${Math.round(cell.jspace_ratio * 100)}%</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Circuit Attr</div>
          <div class="metric-val" style="color:#f472b6">${Math.round(cell.causal_attr * 100)}%</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">Causal Δ</div>
          <div class="metric-val ${cell.delta_magnitude > 0.03 ? 'delta-pos' : ''}">
            ${(cell.delta_magnitude * 100).toFixed(1)}%
          </div>
        </div>
      </div>
    </div>

    <div class="section-card">
      <div class="section-title">
        <span>Patchscope (Self-Explaining Vector)</span>
      </div>
      <div style="display:flex;gap:6px">
        <select id="ps-style-sel" class="preset-select" style="flex:1">
          <option value="identity" ${state.patchscopeStyle === 'identity' ? 'selected' : ''}>Identity (X → concept)</option>
          <option value="describe" ${state.patchscopeStyle === 'describe' ? 'selected' : ''}>Plain English (X means…)</option>
          <option value="number" ${state.patchscopeStyle === 'number' ? 'selected' : ''}>Number Probe (X → value)</option>
        </select>
        <button class="btn btn-sm btn-primary" id="run-ps-btn">${state.patchscopeBusy ? '…' : '💬 Explain'}</button>
      </div>
      ${
        state.lastPatchscope && state.lastPatchscope.layer === layer && state.lastPatchscope.pos === pos
          ? `<div class="note-box" style="border-color:rgba(52,211,153,0.45)">
               <strong>AI decodes L${state.lastPatchscope.layer} ("${escapeHtml(formatToken(state.lastPatchscope.source_token, 10))}") as:</strong><br/>
               "${escapeHtml(state.lastPatchscope.explanation)}"
             </div>`
          : `<div class="model-sub">Transplants this cell's hidden vector into an inspector prompt so the LLM explains it in plain English.</div>`
      }
    </div>

    <div class="section-card">
      <div class="section-title">
        <span>Thought Writers: Attn (${attnPct}%) vs MLP (${mlpPct}%)</span>
      </div>
      <div class="split-bar">
        <div class="split-attn" style="width:${attnPct}%"></div>
        <div class="split-mlp" style="width:${mlpPct}%"></div>
      </div>
      <div class="comp-grid">
        <div class="comp-col">
          <span class="comp-title" style="color:#38bdf8">Attn Δ (Routing)</span>
          ${
            cell.attn_top.length
              ? cell.attn_top
                  .slice(0, 3)
                  .map(
                    (c) => `<div class="comp-row"><span>${escapeHtml(formatToken(c.token, 9))}</span><span class="delta-pos">+${c.delta_logit.toFixed(1)}</span></div>`
                  )
                  .join('')
              : `<div class="model-sub">—</div>`
          }
        </div>
        <div class="comp-col">
          <span class="comp-title" style="color:#a78bfa">MLP Δ (Memory)</span>
          ${
            cell.mlp_top.length
              ? cell.mlp_top
                  .slice(0, 3)
                  .map(
                    (c) => `<div class="comp-row"><span>${escapeHtml(formatToken(c.token, 9))}</span><span class="delta-pos">+${c.delta_logit.toFixed(1)}</span></div>`
                  )
                  .join('')
              : `<div class="model-sub">—</div>`
          }
        </div>
      </div>
    </div>

    <div class="section-card">
      <div class="section-title">
        <span>J-Lens Top Concepts (1-Click Edit)</span>
        <span>H=${cell.entropy.toFixed(2)}</span>
      </div>
      <div class="bar-list">
        ${cell.jlens_top
          .slice(0, 8)
          .map((t) => {
            const pct = Math.min(100, t.prob * 100);
            const col = getConceptColor(t.token);
            const disp = formatToken(t.token, 11);
            return `
              <div class="bar-row-rich">
                <span class="bar-token" data-isolate="${escapeHtml(t.token)}" style="cursor:pointer" title="Click to isolate">${escapeHtml(disp)}</span>
                <div class="bar-track" data-isolate="${escapeHtml(t.token)}" style="cursor:pointer">
                  <div class="bar-fill" style="width:${pct}%; background:${col}"></div>
                </div>
                <span class="bar-pct">${pct.toFixed(1)}%</span>
                <span class="quick-ops">
                  <button class="qbtn boost" data-qmode="boost" data-qtok="${escapeHtml(t.token)}" title="Boost">+</button>
                  <button class="qbtn ablate" data-qmode="ablate" data-qtok="${escapeHtml(t.token)}" title="Ablate">✕</button>
                  <button class="qbtn swap" data-qmode="swap" data-qtok="${escapeHtml(t.token)}" title="Swap">⇄</button>
                </span>
              </div>
            `;
          })
          .join('')}
      </div>
    </div>

    <div class="section-card">
      <div class="section-title"><span>Raw Logit Lens (No Jacobian)</span></div>
      <div class="bar-list">
        ${cell.logit_top
          .slice(0, 4)
          .map((t) => {
            const pct = Math.min(100, t.prob * 100);
            return `
              <div class="bar-row">
                <span class="bar-token" style="color:var(--text-1)">${escapeHtml(formatToken(t.token, 11))}</span>
                <div class="bar-track">
                  <div class="bar-fill" style="width:${pct}%; background:#475569"></div>
                </div>
                <span class="bar-pct">${pct.toFixed(1)}%</span>
              </div>
            `;
          })
          .join('')}
      </div>
    </div>
  `;

  body.querySelector('#pin-here-btn')?.addEventListener('click', () => {
    const topTok = cell.jlens_top[0]?.token ?? '';
    addQuickPin('boost', topTok, layer, pos);
  });

  const psSel = body.querySelector('#ps-style-sel') as HTMLSelectElement | null;
  psSel?.addEventListener('change', () => {
    state.patchscopeStyle = psSel.value as AppState['patchscopeStyle'];
  });

  body.querySelector('#run-ps-btn')?.addEventListener('click', async () => {
    if (state.patchscopeBusy) return;
    state.patchscopeBusy = true;
    renderDrawer();
    try {
      state.lastPatchscope = await fetchPatchscope({
        prompt: state.prompt,
        layer,
        pos,
        lens_style: state.patchscopeStyle,
        interventions: state.interventions,
        use_live_model: state.useLiveModel,
      });
    } catch (err) {
      console.error(err);
    } finally {
      state.patchscopeBusy = false;
      renderDrawer();
    }
  });

  body.querySelectorAll<HTMLElement>('[data-isolate]').forEach((el) => {
    el.addEventListener('click', () => {
      const tok = el.dataset.isolate || null;
      state.isolatedConcept = state.isolatedConcept === tok ? null : tok;
      renderConceptBar();
      syncCanvasOpts();
    });
  });

  body.querySelectorAll<HTMLButtonElement>('[data-qmode]').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      addQuickPin(btn.dataset.qmode as InterventionMode, btn.dataset.qtok!, layer, pos);
    });
  });
}

function renderInterveneTab(body: HTMLElement): void {
  const maxL = (state.trace?.num_layers ?? 24) - 1;
  const maxP = (state.trace?.tokens.length ?? 12) - 1;
  const draft = state.lassoDraft;
  const l0 = draft ? draft.l0 : Math.max(0, (state.selectedCell?.layer ?? Math.floor(maxL * 0.5)) - 2);
  const l1 = draft ? draft.l1 : Math.min(maxL, (state.selectedCell?.layer ?? Math.floor(maxL * 0.5)) + 3);
  const p0 = draft ? draft.p0 : (state.selectedCell?.pos ?? maxP);
  const p1 = draft ? draft.p1 : maxP;
  const defaultTok = state.trace?.cells[l0]?.[p0]?.jlens_top[0]?.token ?? ' Euro';

  body.innerHTML = `
    <div class="section-card">
      <div class="section-title">
        <span>New Surgical Pin ${draft ? '(From Lasso!)' : ''}</span>
      </div>
      <form id="new-pin-form" class="form-grid">
        <div class="field">
          <label>Operation</label>
          <select name="mode" id="pin-mode">
            <option value="swap">⇄ Concept Swap</option>
            <option value="boost">+ Boost Vector</option>
            <option value="suppress">− Suppress Vector</option>
            <option value="ablate">✕ Ablate (Project Out)</option>
            <option value="clamp">= Clamp Magnitude</option>
          </select>
        </div>
        <div class="field">
          <label>Subspace</label>
          <select name="subspace">
            <option value="jspace">J-Space (Verbalizable)</option>
            <option value="orthogonal">Orthogonal Residual</option>
            <option value="full">Full Residual</option>
          </select>
        </div>
        <div class="field">
          <label>Concept Token</label>
          <input name="token" value="${escapeHtml(defaultTok)}" required />
        </div>
        <div class="field" id="swap-to-wrap">
          <label>Swap To Token</label>
          <input name="swap_to_token" placeholder="e.g. Yen, Japan" value=" Yen" />
        </div>
        <div class="field">
          <label>Layers (Start – End)</label>
          <div style="display:flex;gap:4px">
            <input name="layer_start" type="number" min="0" max="${maxL}" value="${l0}" style="width:50%" />
            <input name="layer_end" type="number" min="0" max="${maxL}" value="${l1}" style="width:50%" />
          </div>
        </div>
        <div class="field">
          <label>Positions (Start – End)</label>
          <div style="display:flex;gap:4px">
            <input name="pos_start" type="number" min="0" max="${maxP}" value="${p0}" style="width:50%" />
            <input name="pos_end" type="number" min="0" max="${maxP}" value="${p1}" style="width:50%" />
          </div>
        </div>
        <div class="field full">
          <label>Strength α (<span id="alpha-readout">2.5</span>)</label>
          <input name="strength" id="alpha-input" type="range" min="-5" max="5" step="0.1" value="2.5" />
        </div>
        <div class="field full">
          <button type="submit" class="btn btn-primary" style="width:100%">+ Add Pin &amp; Run Causal Diff</button>
        </div>
      </form>
    </div>

    <div class="section-card">
      <div class="section-title">
        <span>Active Intervention Stack (${state.interventions.length})</span>
        ${state.interventions.length ? `<button class="btn btn-sm btn-danger" id="clear-pins-btn">Clear All</button>` : ''}
      </div>
      ${
        state.interventions.length === 0
          ? `<div class="note-box">Tip: Hold <strong>Shift + Drag</strong> directly on the Flow Canvas to lasso any (layer × token) patch, or click <strong>⇄ Concept Swap</strong> above!</div>`
          : state.interventions
              .map(
                (pin) => `
            <div class="pin-card ${pin.enabled ? '' : 'disabled'}" style="border-left-color:${pinModeColor(pin.mode)}">
              <div class="pin-header">
                <span class="pin-badge" style="color:${pinModeColor(pin.mode)}">
                  ${pin.mode.toUpperCase()} · ${pin.subspace}
                </span>
                <div style="display:flex;gap:4px">
                  <button class="btn btn-sm" data-toggle-pin="${pin.id}">${pin.enabled ? 'On' : 'Off'}</button>
                  <button class="btn btn-sm btn-danger" data-del-pin="${pin.id}">✕</button>
                </div>
              </div>
              <div class="pin-meta">
                <strong>${escapeHtml(formatToken(pin.token, 14))}</strong>
                ${pin.mode === 'swap' ? ` → <strong>${escapeHtml(formatToken(pin.swap_to_token || '', 14))}</strong>` : ''}
                &nbsp;|&nbsp; L${pin.layer_start}–L${pin.layer_end}, t=${pin.pos_start}–${pin.pos_end}
              </div>
              <div style="display:flex;align-items:center;gap:8px">
                <span class="pin-meta" id="alpha-lbl-${pin.id}">α=${pin.strength.toFixed(1)}</span>
                <input type="range" min="-5" max="5" step="0.1" value="${pin.strength}" data-alpha-pin="${pin.id}" style="flex:1;accent-color:${pinModeColor(pin.mode)}" />
              </div>
            </div>
          `
              )
              .join('')
      }
    </div>
  `;

  const modeSel = body.querySelector('#pin-mode') as HTMLSelectElement;
  const swapWrap = body.querySelector('#swap-to-wrap') as HTMLElement;
  modeSel.addEventListener('change', () => {
    swapWrap.style.opacity = modeSel.value === 'swap' ? '1' : '0.35';
  });

  const alphaInp = body.querySelector('#alpha-input') as HTMLInputElement;
  const alphaRead = body.querySelector('#alpha-readout')!;
  alphaInp.addEventListener('input', () => {
    alphaRead.textContent = alphaInp.value;
  });

  body.querySelector('#new-pin-form')!.addEventListener('submit', (e) => {
    e.preventDefault();
    const fd = new FormData(e.target as HTMLFormElement);
    const fl0 = Number(fd.get('layer_start'));
    const fl1 = Math.max(fl0, Number(fd.get('layer_end')));
    const fp0 = Number(fd.get('pos_start'));
    const fp1 = Math.max(fp0, Number(fd.get('pos_end')));
    state.lassoDraft = null;
    state.interventions.push({
      id: uid(),
      enabled: true,
      mode: fd.get('mode') as InterventionMode,
      subspace: fd.get('subspace') as SubspaceMode,
      token: String(fd.get('token') || ''),
      swap_to_token: String(fd.get('swap_to_token') || '') || null,
      layer_start: fl0,
      layer_end: fl1,
      pos_start: fp0,
      pos_end: fp1,
      strength: Number(fd.get('strength')),
    });
    syncTabs();
    runAnalysis(false);
  });

  body.querySelector('#clear-pins-btn')?.addEventListener('click', () => {
    state.interventions = [];
    syncTabs();
    runAnalysis(false);
  });

  body.querySelectorAll<HTMLButtonElement>('[data-toggle-pin]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const pin = state.interventions.find((p) => p.id === btn.dataset.togglePin);
      if (pin) {
        pin.enabled = !pin.enabled;
        syncTabs();
        runAnalysis(false);
      }
    });
  });

  body.querySelectorAll<HTMLButtonElement>('[data-del-pin]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.interventions = state.interventions.filter((p) => p.id !== btn.dataset.delPin);
      syncTabs();
      runAnalysis(false);
    });
  });

  // Live debounced α-scrubbing!
  body.querySelectorAll<HTMLInputElement>('[data-alpha-pin]').forEach((inp) => {
    inp.addEventListener('input', () => {
      const pin = state.interventions.find((p) => p.id === inp.dataset.alphaPin);
      if (!pin) return;
      pin.strength = parseFloat(inp.value);
      const lbl = document.getElementById(`alpha-lbl-${pin.id}`);
      if (lbl) lbl.textContent = `α=${pin.strength.toFixed(1)}`;
      if (alphaDebounceTimer !== null) window.clearTimeout(alphaDebounceTimer);
      alphaDebounceTimer = window.setTimeout(() => runAnalysis(false), 180);
    });
  });
}

function renderDiffTab(body: HTMLElement): void {
  if (!state.trace) return;

  body.innerHTML = `
    <div class="section-card">
      <div class="section-title">
        <span>Intervened Next-Token Output</span>
        <span>${state.interventions.filter((i) => i.enabled).length} Active Pins</span>
      </div>
      <div class="bar-list">
        ${state.trace.intervened_output_top
          .map((t) => {
            const pct = Math.min(100, t.prob * 100);
            const d = t.delta_prob * 100;
            const dStr =
              Math.abs(d) > 0.2
                ? `<span class="${d >= 0 ? 'delta-pos' : 'delta-neg'}">${d >= 0 ? '+' : ''}${d.toFixed(1)}%</span>`
                : '';
            return `
              <div class="bar-row">
                <span class="bar-token">${escapeHtml(formatToken(t.token, 11))}</span>
                <div class="bar-track">
                  <div class="bar-fill" style="width:${pct}%; background:${getConceptColor(t.token)}"></div>
                </div>
                <span class="bar-pct">${pct.toFixed(1)}% ${dStr}</span>
              </div>
            `;
          })
          .join('')}
      </div>
    </div>

    <div class="section-card">
      <div class="section-title"><span>Baseline Output (No Interventions)</span></div>
      <div class="bar-list">
        ${state.trace.baseline_output_top
          .slice(0, 6)
          .map((t) => {
            const pct = Math.min(100, t.prob * 100);
            return `
              <div class="bar-row">
                <span class="bar-token" style="color:var(--text-1)">${escapeHtml(formatToken(t.token, 11))}</span>
                <div class="bar-track">
                  <div class="bar-fill" style="width:${pct}%; background:#64748b"></div>
                </div>
                <span class="bar-pct">${pct.toFixed(1)}%</span>
              </div>
            `;
          })
          .join('')}
      </div>
    </div>
  `;
}

function renderModelsTab(body: HTMLElement): void {
  const eng = state.status?.engine;
  const recs = state.status?.recommended_models ?? [];
  const locals = state.status?.local_models ?? [];

  body.innerHTML = `
    <div class="section-card">
      <div class="section-title">
        <span>Local GPU &amp; Runtime</span>
        <span>${eng?.cuda_available ? 'CUDA Ready' : 'Demo Ready'}</span>
      </div>
      <div class="metric-grid">
        <div class="metric-box">
          <div class="metric-label">GPU</div>
          <div class="metric-val" style="font-size:11px">${escapeHtml(eng?.gpu_name ?? 'Not bound')}</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">PyTorch</div>
          <div class="metric-val" style="font-size:11px">${eng?.torch_installed ? eng.torch_version ?? 'Yes' : 'Not installed'}</div>
        </div>
        <div class="metric-box">
          <div class="metric-label">jlens</div>
          <div class="metric-val" style="font-size:11px">${eng?.jlens_installed ? 'Installed' : 'Optional'}</div>
        </div>
      </div>
      ${
        eng?.loaded_model
          ? `<div class="note-box">Loaded: <strong>${escapeHtml(eng.loaded_model)}</strong><br/>Lens: ${escapeHtml(eng.loaded_lens)}</div>
             <button class="btn ${state.useLiveModel ? 'btn-primary' : ''}" id="toggle-live-btn">
               ${state.useLiveModel ? '● Using Live GPU Model (Click for Demo)' : 'Switch to Live GPU Model'}
             </button>`
          : `<div class="note-box">Currently running in <strong>Interactive Demo Mode</strong>. Load <strong>Qwen 2.5 1.5B (J++ Lens)</strong> below to trace real activations on your RTX 4090!</div>`
      }
      ${state.loadingModelMsg ? `<div class="note-box">${escapeHtml(state.loadingModelMsg)}</div>` : ''}
    </div>

    <div class="section-card">
      <div class="section-title"><span>Starter Models (Neuronpedia J++ &amp; J-Lens)</span></div>
      ${recs
        .map(
          (m) => `
          <div class="model-item">
            <div class="model-item-top">
              <span class="model-name">${escapeHtml(m.model_id)}</span>
              <button class="btn btn-sm btn-primary" data-load-model="${escapeHtml(m.model_id)}" data-lens-file="${escapeHtml(m.lens_filename ?? '')}">Load</button>
            </div>
            <span class="model-sub">${escapeHtml(m.label)}</span>
          </div>
        `
        )
        .join('')}
    </div>

    <div class="section-card">
      <div class="section-title"><span>Local Models (Unsloth / ComfyUI / HF Cache)</span></div>
      <div style="display:flex;gap:6px">
        <input id="scan-dir-input" class="prompt-input" placeholder="Extra folder path (e.g. D:\\ComfyUI\\models\\LLM)" value="${escapeHtml(state.customScanDir)}" />
        <button class="btn btn-sm" id="scan-btn">Scan</button>
      </div>
      ${
        locals.length === 0
          ? `<div class="model-sub">No local HF/ComfyUI/Unsloth models detected yet. Paste a folder path above and click Scan.</div>`
          : locals
              .slice(0, 12)
              .map(
                (lm) => `
              <div class="model-item">
                <div class="model-item-top">
                  <span class="model-name">${escapeHtml(lm.model_id)}</span>
                  ${
                    lm.format === 'hf-transformers'
                      ? `<button class="btn btn-sm" data-load-model="${escapeHtml(lm.path)}">Load</button>`
                      : `<span class="model-sub">${lm.format}</span>`
                  }
                </div>
                <span class="model-sub">${escapeHtml(lm.source)} · ${escapeHtml(lm.path)}</span>
              </div>
            `
              )
              .join('')
      }
    </div>
  `;

  body.querySelector('#toggle-live-btn')?.addEventListener('click', () => {
    state.useLiveModel = !state.useLiveModel;
    updateModePill();
    runAnalysis(true);
  });

  body.querySelector('#scan-btn')?.addEventListener('click', async () => {
    const inp = body.querySelector('#scan-dir-input') as HTMLInputElement;
    state.customScanDir = inp.value.trim();
    const found = await scanLocalModels(state.customScanDir ? [state.customScanDir] : []);
    if (state.status) state.status.local_models = found;
    renderDrawer();
  });

  body.querySelectorAll<HTMLButtonElement>('[data-load-model]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const mid = btn.dataset.loadModel!;
      const lensFile = btn.dataset.lensFile || null;
      state.loadingModelMsg = `Loading ${mid} onto GPU...`;
      renderDrawer();
      try {
        const res = await loadLiveModel({ model_id: mid, lens_filename: lensFile, dtype: 'auto' });
        if (state.status) state.status.engine = res.engine;
        state.useLiveModel = true;
        state.loadingModelMsg = `Ready: ${mid} (${res.engine.loaded_lens})`;
        updateModePill();
        await runAnalysis(true);
      } catch (err: any) {
        state.loadingModelMsg = `Load error: ${err.message}`;
        renderDrawer();
      }
    });
  });
}

function updateModePill(): void {
  const pill = document.getElementById('mode-pill');
  const txt = document.getElementById('mode-pill-text');
  if (!pill || !txt) return;
  if (state.useLiveModel && state.status?.engine.loaded_model) {
    pill.classList.add('live');
    txt.textContent = `LIVE: ${state.status.engine.loaded_model.split('/').pop()}`;
  } else {
    pill.classList.remove('live');
    txt.textContent = 'Demo Simulator';
  }
}

async function runAnalysis(autoFit: boolean): Promise<void> {
  if (state.busy) return;
  state.busy = true;
  const runBtn = document.getElementById('run-btn') as HTMLButtonElement | null;
  const banner = document.getElementById('stage-banner');
  if (runBtn) runBtn.textContent = '...';
  if (banner && !state.trace) {
    banner.style.display = 'block';
    banner.textContent = state.useLiveModel
      ? `Tracing on ${state.status?.engine.loaded_model ?? 'GPU'}...`
      : 'Computing J-Lens trace...';
  }

  try {
    const trace = await analyzePrompt({
      prompt: state.prompt,
      preset_id: state.presetId,
      interventions: state.interventions,
      use_live_model: state.useLiveModel,
      denoise_jlens: state.denoiseJlens,
    });
    if (banner) banner.style.display = 'none';
    state.trace = trace;
    const cinSlider = document.getElementById('cinema-slider') as HTMLInputElement | null;
    if (cinSlider) cinSlider.max = String(Math.max(1, trace.num_layers - 1));
    state.tugData = null;
    state.lookaheadData = null;
    state.bridgeData = null;
    state.interferenceData = null;
    resetConceptColors(trace.tracked_concepts);
    flowCanvas?.setTrace(trace, autoFit);
    syncModeBars();
    syncCanvasOpts();
    syncOscilloscope();
    renderConceptBar();
    renderDrawer();
    if (state.viewMode === 'tugofwar') loadTugOfWarData();
    else if (state.viewMode === 'lookahead') loadLookaheadData();
    else if (state.viewMode === 'bridge') loadBridgeData();
    else if (state.viewMode === 'interference') loadInterferenceData();
  } catch (err: any) {
    console.error(err);
    if (banner) {
      banner.style.display = 'block';
      banner.textContent = `Trace error: ${err?.message ?? err}`;
    }
  } finally {
    state.busy = false;
    if (runBtn) runBtn.textContent = 'Trace';
  }
}

async function init(): Promise<void> {
  mountShell();
  try {
    state.status = await fetchStatus();
    const sel = document.getElementById('preset-select') as HTMLSelectElement;
    sel.innerHTML = state.status.presets
      .map((p) => `<option value="${escapeHtml(p.id)}">${escapeHtml(p.title)}</option>`)
      .join('');
    sel.value = state.presetId;

    const first = state.status.presets[0];
    if (first) {
      state.presetId = first.id;
      state.prompt = first.prompt;
      (document.getElementById('prompt-input') as HTMLInputElement).value = first.prompt;
    }
    if (state.status.engine.loaded_model) {
      state.useLiveModel = true;
    }
    updateModePill();
    await runAnalysis(true);
  } catch (err) {
    const body = document.getElementById('drawer-body');
    if (body) {
      body.innerHTML = `<div class="note-box">Backend API not reachable at <code>/api/status</code>. Start the FastAPI server on port 8765.</div>`;
    }
  }
}

init();
