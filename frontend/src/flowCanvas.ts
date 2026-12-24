import { deltaColor, formatToken, getConceptColor, hexToRgba, pinModeColor } from './colors';
import type {
  BridgeResponse,
  CellState,
  InterferenceResponse,
  InterventionPin,
  LookaheadResponse,
  ManifoldResponse,
  MindMapGraph,
  MindMapNode,
  TokenScore,
  TraceResult,
  TugOfWarResponse,
  VerifyNodeResult,
  ViewMode,
} from './types';

export interface CanvasRenderOptions {
  viewMode: ViewMode;
  lensMorph: number; // 0 = Logit Lens, 1 = J-Lens / J++
  showRibbons: boolean;
  showAttentionArcs: boolean;
  showCausalCircuit: boolean;
  showLabels: boolean;
  showDiff: boolean;
  showWorkspaceRail: boolean;
  isolatedConcept: string | null;
  selectedCell: { layer: number; pos: number } | null;
  scanLayer: number | null;
  interventions: InterventionPin[];
  verifiedMap?: Record<string, VerifyNodeResult> | null;
  baselineMindMap?: MindMapGraph | null;
  tugData?: TugOfWarResponse | null;
  lookaheadData?: LookaheadResponse | null;
  manifoldData?: ManifoldResponse | null;
  bridgeData?: BridgeResponse | null;
  interferenceData?: InterferenceResponse | null;
  interferenceK?: number;
  interferencePlaying?: boolean;
  cinemaLayer?: number;
  cinemaPlaying?: boolean;
}

export interface CanvasCallbacks {
  onHoverCell: (cell: CellState | null, clientX: number, clientY: number) => void;
  onSelectCell: (layer: number, pos: number) => void;
  onSelectPin: (pinId: string) => void;
  onLassoRegion: (layerStart: number, layerEnd: number, posStart: number, posEnd: number) => void;
  onClickMindNode?: (node: MindMapNode, clientX: number, clientY: number) => void;
}

export class FlowCanvas {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private trace: TraceResult | null = null;
  private opts: CanvasRenderOptions;
  private callbacks: CanvasCallbacks;

  private zoom = 1;
  private panX = 0;
  private panY = 0;
  private isDragging = false;
  private isLassoing = false;
  private dragMoved = false;
  private lastMouseX = 0;
  private lastMouseY = 0;
  private lassoStart: { layer: number; pos: number } | null = null;
  private lassoEnd: { layer: number; pos: number } | null = null;

  private readonly cellW = 114;
  private readonly cellH = 32;
  private readonly padLeft = 112;
  private readonly padTop = 116;
  private readonly padBottom = 88;

  private hoveredCell: { layer: number; pos: number } | null = null;
  private hoveredMindNodeId: string | null = null;
  private mindNodeRects: Array<{ node: MindMapNode; x: number; y: number; w: number; h: number }> = [];
  private cinemaOrbHits: Array<{ token: string; prob: number; layer: number; x: number; y: number; r: number }> = [];
  private cinemaProgress = 0;
  private interfProgress = 1;
  private orbitYaw = 0.55;
  private orbitPitch = 0.28;
  private animPhase = 0;
  private rafId = 0;

  constructor(
    canvas: HTMLCanvasElement,
    initialOpts: CanvasRenderOptions,
    callbacks: CanvasCallbacks
  ) {
    this.canvas = canvas;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Could not initialize 2D canvas context');
    this.ctx = ctx;
    this.opts = initialOpts;
    this.callbacks = callbacks;

    this.bindEvents();
    this.resize();
    if (typeof ResizeObserver !== 'undefined' && this.canvas.parentElement) {
      const ro = new ResizeObserver(() => {
        const hadZero = this.canvas.width <= 2 || this.canvas.height <= 2;
        this.resize();
        if (hadZero && this.trace) this.fitToView();
      });
      ro.observe(this.canvas.parentElement);
    }
    this.startLoop();
  }

  public setTrace(trace: TraceResult, autoFit = false): void {
    this.trace = trace;
    this.resize();
    if (autoFit) {
      this.fitToView();
    }
  }

  public updateOptions(partial: Partial<CanvasRenderOptions>): void {
    this.opts = { ...this.opts, ...partial };
  }

  public exportPNG(): string {
    return this.canvas.toDataURL('image/png');
  }

  public fitToView(): void {
    if (!this.trace) return;
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;

    const worldW = this.padLeft + this.trace.tokens.length * this.cellW + 48;
    const worldH = this.padTop + this.trace.num_layers * this.cellH + this.padBottom;

    const scaleX = (rect.width - 28) / worldW;
    const scaleY = (rect.height - 64) / worldH;
    this.zoom = Math.max(0.4, Math.min(1.22, Math.min(scaleX, scaleY)));
    this.panX = (rect.width - worldW * this.zoom) * 0.5;
    this.panY = (rect.height - worldH * this.zoom) * 0.5 + 8;
  }

  public resize(): void {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.max(1, Math.floor(rect.width * dpr));
    this.canvas.height = Math.max(1, Math.floor(rect.height * dpr));
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  private bindEvents(): void {
    window.addEventListener('resize', () => this.resize());

    this.canvas.addEventListener('wheel', (e) => {
      if (this.opts.viewMode !== 'rivers' && this.opts.viewMode !== 'grid') return;
      e.preventDefault();
      const rect = this.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const factor = e.deltaY < 0 ? 1.1 : 0.91;
      const nextZoom = Math.max(0.32, Math.min(2.6, this.zoom * factor));
      const ratio = nextZoom / this.zoom;
      this.panX = mx - (mx - this.panX) * ratio;
      this.panY = my - (my - this.panY) * ratio;
      this.zoom = nextZoom;
    }, { passive: false });

    this.canvas.addEventListener('mousedown', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;

      // Shift+Drag enters Surgical Lasso mode!
      if (e.shiftKey && (this.opts.viewMode === 'rivers' || this.opts.viewMode === 'grid')) {
        const hit = this.hitTestCell(sx, sy);
        if (hit) {
          this.isLassoing = true;
          this.lassoStart = hit;
          this.lassoEnd = hit;
          return;
        }
      }

      this.isDragging = true;
      this.dragMoved = false;
      this.lastMouseX = e.clientX;
      this.lastMouseY = e.clientY;
    });

    window.addEventListener('mousemove', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;

      if (this.isLassoing) {
        const hit = this.hitTestCell(sx, sy);
        if (hit) this.lassoEnd = hit;
        return;
      }

      if (this.isDragging) {
        const dx = e.clientX - this.lastMouseX;
        const dy = e.clientY - this.lastMouseY;
        if (Math.abs(dx) > 2 || Math.abs(dy) > 2) this.dragMoved = true;
        if (this.opts.viewMode === 'manifold') {
          this.orbitYaw += dx * 0.008;
          this.orbitPitch = Math.max(-1.3, Math.min(1.3, this.orbitPitch + dy * 0.008));
        } else if (this.opts.viewMode === 'rivers' || this.opts.viewMode === 'grid') {
          this.panX += dx;
          this.panY += dy;
        }
        this.lastMouseX = e.clientX;
        this.lastMouseY = e.clientY;
        return;
      }

      if (
        this.opts.viewMode === 'mindmap' &&
        e.clientX >= rect.left &&
        e.clientX <= rect.right &&
        e.clientY >= rect.top &&
        e.clientY <= rect.bottom
      ) {
        const hit = this.hitTestMindNode(sx, sy);
        this.hoveredMindNodeId = hit ? hit.id : null;
        this.canvas.style.cursor = hit ? 'pointer' : 'default';
        return;
      }

      if (
        (this.opts.viewMode === 'rivers' || this.opts.viewMode === 'grid') &&
        e.clientX >= rect.left &&
        e.clientX <= rect.right &&
        e.clientY >= rect.top &&
        e.clientY <= rect.bottom
      ) {
        const hit = this.hitTestCell(sx, sy);
        this.hoveredCell = hit;
        if (hit && this.trace) {
          this.callbacks.onHoverCell(this.trace.cells[hit.layer][hit.pos], sx, sy);
        } else {
          this.callbacks.onHoverCell(null, 0, 0);
        }
      }
    });

    window.addEventListener('mouseup', (e) => {
      if (this.isLassoing) {
        this.isLassoing = false;
        if (this.lassoStart && this.lassoEnd) {
          const l0 = Math.min(this.lassoStart.layer, this.lassoEnd.layer);
          const l1 = Math.max(this.lassoStart.layer, this.lassoEnd.layer);
          const p0 = Math.min(this.lassoStart.pos, this.lassoEnd.pos);
          const p1 = Math.max(this.lassoStart.pos, this.lassoEnd.pos);
          this.callbacks.onLassoRegion(l0, l1, p0, p1);
        }
        this.lassoStart = null;
        this.lassoEnd = null;
        return;
      }

      if (!this.isDragging) return;
      this.isDragging = false;
      if (!this.dragMoved) {
        const rect = this.canvas.getBoundingClientRect();
        const sx = e.clientX - rect.left;
        const sy = e.clientY - rect.top;
        if (sx >= 0 && sx <= rect.width && sy >= 0 && sy <= rect.height) {
          if (this.opts.viewMode === 'mindmap') {
            const hit = this.hitTestMindNode(sx, sy);
            if (hit && this.callbacks.onClickMindNode) {
              this.callbacks.onClickMindNode(hit, sx, sy);
            }
            return;
          }
          if (this.opts.viewMode === 'cinema') {
            for (const orb of this.cinemaOrbHits) {
              if (Math.hypot(sx - orb.x, sy - orb.y) <= orb.r + 4) {
                if (this.callbacks.onClickMindNode && this.trace) {
                  this.callbacks.onClickMindNode(
                    {
                      id: `orb_${orb.token}`,
                      stage: 'candidates',
                      label: formatToken(orb.token, 14),
                      subtitle: `${Math.round(orb.prob * 100)}% at Layer ${orb.layer}`,
                      token: orb.token,
                      score: orb.prob,
                      layer_range: [Math.max(0, orb.layer - 2), Math.min(this.trace.num_layers - 1, orb.layer + 2)],
                      pos: this.trace.tokens.length - 1,
                      kind: 'candidate',
                      delta: 0,
                    },
                    sx,
                    sy
                  );
                }
                return;
              }
            }
            return;
          }
          if (this.opts.viewMode === 'rivers' || this.opts.viewMode === 'grid') {
            const pinHit = this.hitTestPin(sx, sy);
            if (pinHit) {
              this.callbacks.onSelectPin(pinHit);
              return;
            }
            const cellHit = this.hitTestCell(sx, sy);
            if (cellHit) {
              this.callbacks.onSelectCell(cellHit.layer, cellHit.pos);
            }
          }
        }
      }
    });

    this.canvas.addEventListener('mouseleave', () => {
      this.hoveredCell = null;
      this.callbacks.onHoverCell(null, 0, 0);
    });
  }

  private layerToY(layer: number): number {
    if (!this.trace) return 0;
    const inv = this.trace.num_layers - 1 - layer;
    return this.padTop + inv * this.cellH + this.cellH * 0.5;
  }

  private posToX(pos: number): number {
    return this.padLeft + pos * this.cellW + this.cellW * 0.5;
  }

  private screenToWorld(sx: number, sy: number): { wx: number; wy: number } {
    return {
      wx: (sx - this.panX) / this.zoom,
      wy: (sy - this.panY) / this.zoom,
    };
  }

  private hitTestCell(sx: number, sy: number): { layer: number; pos: number } | null {
    if (!this.trace) return null;
    const { wx, wy } = this.screenToWorld(sx, sy);
    const pos = Math.floor((wx - this.padLeft) / this.cellW);
    const invLayer = Math.floor((wy - this.padTop) / this.cellH);
    const layer = this.trace.num_layers - 1 - invLayer;
    if (
      pos >= 0 &&
      pos < this.trace.tokens.length &&
      layer >= 0 &&
      layer < this.trace.num_layers
    ) {
      return { layer, pos };
    }
    return null;
  }

  private hitTestPin(sx: number, sy: number): string | null {
    if (!this.trace) return null;
    const { wx, wy } = this.screenToWorld(sx, sy);
    for (const pin of this.opts.interventions) {
      const x0 = this.padLeft + pin.pos_start * this.cellW + 2;
      const y0 = this.padTop + (this.trace.num_layers - 1 - pin.layer_end) * this.cellH - 18;
      if (wx >= x0 && wx <= x0 + 135 && wy >= y0 && wy <= y0 + 18) {
        return pin.id;
      }
    }
    return null;
  }

  private getBlendedDistribution(cell: CellState, topN = 4): TokenScore[] {
    const m = this.opts.lensMorph;
    if (m >= 0.98) return cell.jlens_top.slice(0, topN);
    if (m <= 0.02) return cell.logit_top.slice(0, topN);

    const map = new Map<string, TokenScore>();
    for (const t of cell.logit_top.slice(0, 6)) {
      map.set(t.token, {
        ...t,
        prob: t.prob * (1 - m),
        delta_prob: t.delta_prob * (1 - m),
      });
    }
    for (const t of cell.jlens_top.slice(0, 6)) {
      const prev = map.get(t.token);
      if (prev) {
        prev.prob += t.prob * m;
        prev.delta_prob += t.delta_prob * m;
      } else {
        map.set(t.token, {
          ...t,
          prob: t.prob * m,
          delta_prob: t.delta_prob * m,
        });
      }
    }
    return Array.from(map.values())
      .sort((a, b) => b.prob - a.prob)
      .slice(0, topN);
  }

  private startLoop(): void {
    const tick = () => {
      this.animPhase = (this.animPhase + 0.015) % 1;
      if (this.opts.viewMode === 'cinema' && this.opts.cinemaPlaying && this.trace) {
        const maxL = Math.max(1, this.trace.num_layers - 1);
        this.cinemaProgress = (this.cinemaProgress + 0.055) % (maxL + 2.5);
      }
      if (this.opts.viewMode === 'manifold' && !this.isDragging) {
        this.orbitYaw += 0.004;
      }
      if (this.opts.viewMode === 'interference' && this.opts.interferencePlaying && this.opts.interferenceData) {
        const maxK = Math.max(1, this.opts.interferenceData.steps.length);
        this.interfProgress += 0.09;
        if (this.interfProgress > maxK + 6) this.interfProgress = 1;
      }
      this.render();
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  public setInterferenceK(k: number): void {
    this.interfProgress = k;
  }

  public getInterferenceK(): number {
    return this.interfProgress;
  }

  public setCinemaLayer(layer: number): void {
    this.cinemaProgress = layer;
  }

  public getCinemaLayer(): number {
    return this.cinemaProgress;
  }

  public destroy(): void {
    cancelAnimationFrame(this.rafId);
  }

  private hitTestMindNode(sx: number, sy: number): MindMapNode | null {
    for (const r of this.mindNodeRects) {
      if (sx >= r.x && sx <= r.x + r.w && sy >= r.y && sy <= r.y + r.h) {
        return r.node;
      }
    }
    return null;
  }

  private render(): void {
    const ctx = this.ctx;
    const rect = this.canvas.getBoundingClientRect();
    ctx.clearRect(0, 0, rect.width, rect.height);

    if (!this.trace) return;

    if (this.opts.viewMode === 'cinema') {
      this.renderCinema(ctx, rect.width, rect.height);
      return;
    }

    if (this.opts.viewMode === 'mindmap') {
      this.renderMindMap(ctx, rect.width, rect.height);
      return;
    }

    if (this.opts.viewMode === 'bridge') {
      this.renderBridge(ctx, rect.width, rect.height);
      return;
    }

    if (this.opts.viewMode === 'interference') {
      this.renderInterference(ctx, rect.width, rect.height);
      return;
    }

    if (this.opts.viewMode === 'tugofwar') {
      this.renderTugOfWar(ctx, rect.width, rect.height);
      return;
    }

    if (this.opts.viewMode === 'lookahead') {
      this.renderLookahead(ctx, rect.width, rect.height);
      return;
    }

    if (this.opts.viewMode === 'manifold') {
      this.renderManifold(ctx, rect.width, rect.height);
      return;
    }

    if (this.opts.viewMode === 'geometry') {
      this.renderJSpaceGeometry(ctx, rect.width, rect.height);
      return;
    }

    ctx.save();
    ctx.translate(this.panX, this.panY);
    ctx.scale(this.zoom, this.zoom);

    const nL = this.trace.num_layers;
    const nP = this.trace.tokens.length;
    const gridW = nP * this.cellW;
    const gridH = nL * this.cellH;
    const hasInterventions = this.opts.interventions.some((i) => i.enabled);
    const focusCell = this.hoveredCell ?? this.opts.selectedCell;

    // 1. Global Workspace Band backdrop
    const gwStartL = Math.floor(nL * 0.28);
    const gwEndL = Math.floor(nL * 0.85);
    const gwY0 = this.padTop + (nL - 1 - gwEndL) * this.cellH;
    const gwH = (gwEndL - gwStartL + 1) * this.cellH;
    const grad = ctx.createLinearGradient(0, gwY0, 0, gwY0 + gwH);
    grad.addColorStop(0, 'rgba(56, 189, 248, 0.015)');
    grad.addColorStop(0.5, 'rgba(139, 92, 246, 0.05)');
    grad.addColorStop(1, 'rgba(56, 189, 248, 0.01)');
    ctx.fillStyle = grad;
    ctx.fillRect(this.padLeft, gwY0, gridW, gwH);

    // 2. Grid lines
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.055)';
    ctx.lineWidth = 1;
    for (let p = 0; p <= nP; p++) {
      const x = this.padLeft + p * this.cellW;
      ctx.beginPath();
      ctx.moveTo(x, this.padTop);
      ctx.lineTo(x, this.padTop + gridH);
      ctx.stroke();
    }
    for (let l = 0; l <= nL; l++) {
      const y = this.padTop + l * this.cellH;
      ctx.beginPath();
      ctx.moveTo(this.padLeft, y);
      ctx.lineTo(this.padLeft + gridW, y);
      ctx.stroke();
    }

    // 3. Left Rail: Layer labels + J-space energy bar
    ctx.font = '500 10px "JetBrains Mono", monospace';
    ctx.textBaseline = 'middle';
    for (let l = 0; l < nL; l++) {
      const cy = this.layerToY(l);
      ctx.fillStyle = l % 4 === 0 || l === nL - 1 ? '#94a3b8' : '#475569';
      ctx.textAlign = 'right';
      ctx.fillText(`L${l}`, this.padLeft - 48, cy);

      if (this.opts.showWorkspaceRail) {
        let avgRatio = 0;
        for (let p = 0; p < nP; p++) avgRatio += this.trace.cells[l][p].jspace_ratio;
        avgRatio /= Math.max(nP, 1);
        const barW = Math.max(2, avgRatio * 36);
        ctx.fillStyle = 'rgba(148, 163, 184, 0.08)';
        ctx.fillRect(this.padLeft - 42, cy - 4, 36, 8);
        ctx.fillStyle = `rgba(167, 139, 250, ${0.32 + avgRatio * 0.6})`;
        ctx.fillRect(this.padLeft - 42, cy - 4, barW, 8);
      }
    }

    if (this.opts.showWorkspaceRail) {
      ctx.fillStyle = '#64748b';
      ctx.textAlign = 'center';
      ctx.font = '600 9px "Inter", sans-serif';
      ctx.fillText('J-SPACE', this.padLeft - 24, this.padTop - 14);
    }

    // 4. Causal Circuit X-Ray, Diff Heatmap, & Attn/MLP micro-bar
    for (let l = 0; l < nL; l++) {
      for (let p = 0; p < nP; p++) {
        const cell = this.trace.cells[l][p];
        const x = this.padLeft + p * this.cellW;
        const y = this.padTop + (nL - 1 - l) * this.cellH;

        if (this.opts.showCausalCircuit && cell.causal_attr > 0.12) {
          const a = Math.min(0.42, (cell.causal_attr - 0.1) * 0.45);
          ctx.fillStyle = `rgba(244, 114, 182, ${a})`;
          ctx.fillRect(x + 1, y + 1, this.cellW - 2, this.cellH - 2);
          if (cell.causal_attr > 0.45) {
            // Tiny Attn (cyan) vs MLP (violet) micro-bar at bottom edge of high-circuit cells!
            const barW = this.cellW - 8;
            const aW = barW * cell.attn_share;
            ctx.fillStyle = 'rgba(56, 189, 248, 0.8)';
            ctx.fillRect(x + 4, y + this.cellH - 3.5, aW, 2.2);
            ctx.fillStyle = 'rgba(167, 139, 250, 0.8)';
            ctx.fillRect(x + 4 + aW, y + this.cellH - 3.5, barW - aW, 2.2);
          }
        }

        if (this.opts.showDiff && hasInterventions && cell.delta_magnitude > 0.025) {
          const intensity = Math.min(0.45, cell.delta_magnitude * 0.72);
          ctx.fillStyle = `rgba(52, 211, 153, ${intensity * 0.55})`;
          ctx.fillRect(x + 1, y + 1, this.cellW - 2, this.cellH - 2);
          ctx.strokeStyle = `rgba(52, 211, 153, ${Math.min(0.7, intensity)})`;
          ctx.lineWidth = 1;
          ctx.strokeRect(x + 1.5, y + 1.5, this.cellW - 3, this.cellH - 3);
        }

        const isSel =
          this.opts.selectedCell &&
          this.opts.selectedCell.layer === l &&
          this.opts.selectedCell.pos === p;
        const isHov =
          this.hoveredCell &&
          this.hoveredCell.layer === l &&
          this.hoveredCell.pos === p;

        if (isSel) {
          ctx.fillStyle = 'rgba(56, 189, 248, 0.13)';
          ctx.fillRect(x + 1, y + 1, this.cellW - 2, this.cellH - 2);
          ctx.strokeStyle = '#38bdf8';
          ctx.lineWidth = 1.6;
          ctx.strokeRect(x + 1, y + 1, this.cellW - 2, this.cellH - 2);
        } else if (isHov) {
          ctx.fillStyle = 'rgba(255, 255, 255, 0.06)';
          ctx.fillRect(x + 1, y + 1, this.cellW - 2, this.cellH - 2);
        }
      }
    }

    // 5. Concept Flow
    if (this.opts.showRibbons) {
      if (this.opts.viewMode === 'rivers') {
        this.renderStreamgraphRivers(ctx, nL, nP, hasInterventions);
      } else {
        this.renderVerticalRibbons(ctx, hasInterventions);
      }
    }

    // 6. Real Diagonal Causal Attention Rivers
    if (this.opts.showAttentionArcs && this.trace.attn_edges.length > 0) {
      this.renderAttentionRivers(ctx, focusCell);
    }

    // 7. Labels
    if (this.opts.showLabels) {
      this.renderCellLabels(ctx, nL, nP);
    }

    // 8. Synchronized Oscilloscope Laser Scanline
    if (this.opts.scanLayer !== null && this.opts.scanLayer >= 0 && this.opts.scanLayer < nL) {
      const sy = this.layerToY(this.opts.scanLayer);
      ctx.save();
      ctx.strokeStyle = 'rgba(244, 114, 182, 0.85)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(this.padLeft - 44, sy);
      ctx.lineTo(this.padLeft + gridW + 10, sy);
      ctx.stroke();
      ctx.restore();
    }

    // 9. Surgical Intervention Pins
    for (const pin of this.opts.interventions) {
      const x0 = this.padLeft + pin.pos_start * this.cellW + 2;
      const x1 = this.padLeft + (pin.pos_end + 1) * this.cellW - 2;
      const y0 = this.padTop + (nL - 1 - pin.layer_end) * this.cellH + 2;
      const y1 = this.padTop + (nL - pin.layer_start) * this.cellH - 2;
      const color = pinModeColor(pin.mode);

      ctx.save();
      ctx.globalAlpha = pin.enabled ? 1 : 0.35;
      ctx.fillStyle = hexToRgba(color, 0.13);
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);

      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.setLineDash(pin.enabled ? [] : [4, 4]);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.setLineDash([]);

      const tagText =
        pin.mode === 'swap'
          ? `⇄ ${formatToken(pin.token, 7)}→${formatToken(pin.swap_to_token || '?', 7)}`
          : `${pin.mode.toUpperCase()} ${formatToken(pin.token, 8)} (${pin.strength > 0 ? '+' : ''}${pin.strength})`;
      ctx.font = '700 10px "JetBrains Mono", monospace';
      const tagW = Math.max(80, ctx.measureText(tagText).width + 14);
      ctx.fillStyle = color;
      this.roundRect(ctx, x0, y0 - 18, tagW, 17, 4);
      ctx.fill();

      ctx.fillStyle = '#060910';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(tagText, x0 + 6, y0 - 9.5);
      ctx.restore();
    }

    // 10. Active Shift+Drag Surgical Lasso Box
    if (this.isLassoing && this.lassoStart && this.lassoEnd) {
      const l0 = Math.min(this.lassoStart.layer, this.lassoEnd.layer);
      const l1 = Math.max(this.lassoStart.layer, this.lassoEnd.layer);
      const p0 = Math.min(this.lassoStart.pos, this.lassoEnd.pos);
      const p1 = Math.max(this.lassoStart.pos, this.lassoEnd.pos);
      const x0 = this.padLeft + p0 * this.cellW + 2;
      const x1 = this.padLeft + (p1 + 1) * this.cellW - 2;
      const y0 = this.padTop + (nL - 1 - l1) * this.cellH + 2;
      const y1 = this.padTop + (nL - l0) * this.cellH - 2;

      ctx.save();
      ctx.fillStyle = 'rgba(56, 189, 248, 0.18)';
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      ctx.fillStyle = '#38bdf8';
      ctx.font = '700 10px "JetBrains Mono", monospace';
      ctx.textAlign = 'left';
      ctx.fillText(`PIN L${l0}–L${l1} · t=${p0}–${p1}`, x0 + 4, y0 - 8);
      ctx.restore();
    }

    // 11. Bottom Token Strip
    const bottomY = this.padTop + gridH + 14;
    for (let p = 0; p < nP; p++) {
      const cx = this.posToX(p);
      const tok = this.trace.tokens[p];
      const boxW = this.cellW - 8;

      ctx.fillStyle = p === nP - 1 ? 'rgba(56, 189, 248, 0.16)' : 'rgba(18, 25, 41, 0.92)';
      this.roundRect(ctx, cx - boxW * 0.5, bottomY, boxW, 28, 6);
      ctx.fill();
      ctx.strokeStyle = p === nP - 1 ? 'rgba(56, 189, 248, 0.55)' : 'rgba(148, 163, 184, 0.18)';
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.font = '600 11px "JetBrains Mono", monospace';
      ctx.fillStyle = p === nP - 1 ? '#38bdf8' : '#e2e8f0';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(formatToken(tok, 11), cx, bottomY + 14);

      ctx.font = '500 9px "JetBrains Mono", monospace';
      ctx.fillStyle = '#64748b';
      ctx.fillText(`t=${p}`, cx, bottomY + 38);
    }

    // 12. Top Output Prediction Header
    const outX = this.posToX(nP - 1);
    const outY = this.padTop - 26;
    const outTop = this.trace.intervened_output_top[0];
    const baseTop = this.trace.baseline_output_top[0];
    if (outTop) {
      const shifted = hasInterventions && baseTop && baseTop.token !== outTop.token;
      const badgeText = `NEXT → "${formatToken(outTop.token, 10)}" ${(outTop.prob * 100).toFixed(0)}%`;
      ctx.font = '700 11px "JetBrains Mono", monospace';
      const bw = Math.max(126, ctx.measureText(badgeText).width + 22);
      ctx.fillStyle = shifted ? 'rgba(52, 211, 153, 0.20)' : 'rgba(56, 189, 248, 0.18)';
      this.roundRect(ctx, outX - bw * 0.5, outY - 13, bw, 26, 7);
      ctx.fill();
      ctx.strokeStyle = shifted ? '#34d399' : '#38bdf8';
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.fillStyle = shifted ? '#34d399' : '#e0f2fe';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(badgeText, outX, outY);
    }

    ctx.restore();
  }

  /**
   * Clean, Jargon-Free Causal Mind Map ("How the AI Thinks"):
   * 5 left-to-right animated stages: Clues -> Memory Recall -> Connects Dots -> Competing Ideas -> Says.
   * Clicking any thought bubble opens a 1-click editor (Boost / Block / Swap)!
   */
  private renderMindMap(ctx: CanvasRenderingContext2D, W: number, H: number): void {
    this.mindNodeRects = [];
    const graph = this.trace?.mind_map;
    if (!graph || graph.nodes.length === 0) return;

    const stages: Array<{ key: MindMapNode['stage']; title: string; color: string }> = [
      { key: 'input', title: '1. READS CLUES', color: '#38bdf8' },
      { key: 'recall', title: '2. MEMORY RECALL', color: '#a78bfa' },
      { key: 'combine', title: '3. CONNECTS DOTS', color: '#2dd4bf' },
      { key: 'candidates', title: '4. COMPETING IDEAS', color: '#fbbf24' },
      { key: 'output', title: '5. SAYS', color: '#34d399' },
    ];

    const topY = 128;
    const botY = H - 72;
    const usableH = Math.max(160, botY - topY);
    const padX = 36;
    const usableW = Math.max(300, W - padX * 2);
    const colW = usableW / stages.length;
    const cardW = Math.min(168, Math.max(108, colW - 28));
    const cardH = 54;

    // Plain-English narration banner
    if (graph.plain_english_summary) {
      ctx.save();
      ctx.font = '500 12px "Inter", sans-serif';
      ctx.fillStyle = '#cbd5e1';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(graph.plain_english_summary, W * 0.5, topY - 22, W - 80);
      ctx.restore();
    }

    const verified = this.opts.verifiedMap ?? null;
    const baseGraph = this.opts.baselineMindMap ?? null;
    const baseLabelSet = new Set<string>(
      (baseGraph?.nodes ?? []).map((n) => `${n.stage}:${n.label.toLowerCase()}`)
    );
    const curLabelSet = new Set<string>(
      graph.nodes.map((n) => `${n.stage}:${n.label.toLowerCase()}`)
    );

    // Layout node coordinates per stage column (including vanished ghost cards if What-If Diff active!)
    const posMap = new Map<string, { x: number; y: number; w: number; h: number; node: MindMapNode; colColor: string; isGhost?: boolean; isNew?: boolean }>();

    stages.forEach((st, sIdx) => {
      const colCenterX = padX + colW * sIdx + colW * 0.5;

      ctx.font = '700 10px "Inter", sans-serif';
      ctx.fillStyle = st.color;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(st.title, colCenterX, topY + 6);

      const stageNodes = graph.nodes.filter((n) => n.stage === st.key);
      // Add up to 1 vanished ghost card per stage (recall/candidates/output) when What-If Diff is active
      const ghostNodes: MindMapNode[] = [];
      if (baseGraph && this.opts.showDiff && (st.key === 'recall' || st.key === 'candidates' || st.key === 'output')) {
        for (const bn of baseGraph.nodes) {
          if (bn.stage === st.key && !curLabelSet.has(`${st.key}:${bn.label.toLowerCase()}`)) {
            ghostNodes.push(bn);
            if (ghostNodes.length >= 1) break;
          }
        }
      }

      const combined: Array<{ node: MindMapNode; isGhost: boolean }> = [
        ...stageNodes.map((n) => ({ node: n, isGhost: false })),
        ...ghostNodes.map((n) => ({ node: n, isGhost: true })),
      ];
      const count = combined.length;
      if (count === 0) return;

      const totalStackH = count * cardH + (count - 1) * 18;
      const startY = topY + 26 + Math.max(0, (usableH - 26 - totalStackH) * 0.5);

      combined.forEach(({ node, isGhost }, nIdx) => {
        const w = st.key === 'output' || st.key === 'combine' ? Math.min(194, cardW + 20) : cardW;
        const x = colCenterX - w * 0.5;
        const y = startY + nIdx * (cardH + 18);
        const keyId = isGhost ? `ghost_${node.id}` : node.id;
        const isNew = !isGhost && baseGraph !== null && this.opts.showDiff && !baseLabelSet.has(`${st.key}:${node.label.toLowerCase()}`);
        posMap.set(keyId, { x, y, w, h: cardH, node, colColor: st.color, isGhost, isNew });
        if (!isGhost) {
          this.mindNodeRects.push({ node, x, y, w, h: cardH });
        }
      });
    });

    // Draw smooth animated causal edges
    const hovId = this.hoveredMindNodeId;
    for (const edge of graph.edges) {
      const from = posMap.get(edge.from_id);
      const to = posMap.get(edge.to_id);
      if (!from || !to) continue;

      const isFocus = !hovId || hovId === edge.from_id || hovId === edge.to_id;
      const vFrom = verified?.[edge.from_id];
      const isEssentialEdge = vFrom?.verdict === 'ESSENTIAL';
      const isMinorEdge = vFrom?.verdict === 'MINOR';

      const x1 = from.x + from.w;
      const y1 = from.y + from.h * 0.5;
      const x2 = to.x;
      const y2 = to.y + to.h * 0.5;
      const cx1 = x1 + (x2 - x1) * 0.45;
      const cx2 = x2 - (x2 - x1) * 0.45;

      const edgeColor = isEssentialEdge
        ? '#fbbf24'
        : edge.kind === 'memory'
        ? '#a78bfa'
        : edge.kind === 'attention'
        ? '#38bdf8'
        : edge.kind === 'compete'
        ? '#fbbf24'
        : '#34d399';

      const alpha = !isFocus
        ? 0.08
        : isEssentialEdge
        ? 0.92
        : isMinorEdge
        ? 0.14
        : Math.min(0.85, 0.25 + edge.weight * 0.65);

      ctx.save();
      ctx.strokeStyle = hexToRgba(edgeColor, alpha);
      ctx.lineWidth = isEssentialEdge ? 4.2 : Math.max(1.4, edge.weight * 4.2);
      if (isMinorEdge) ctx.setLineDash([3, 4]);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.bezierCurveTo(cx1, y1, cx2, y2, x2, y2);
      ctx.stroke();
      ctx.setLineDash([]);

      if (isFocus && !isMinorEdge && (edge.weight >= 0.25 || isEssentialEdge)) {
        const t = this.animPhase;
        const mt = 1 - t;
        const px = mt * mt * mt * x1 + 3 * mt * mt * t * cx1 + 3 * mt * t * t * cx2 + t * t * t * x2;
        const py = mt * mt * mt * y1 + 3 * mt * mt * t * y1 + 3 * mt * t * t * y2 + t * t * t * y2;
        ctx.fillStyle = '#ffffff';
        ctx.shadowColor = edgeColor;
        ctx.shadowBlur = 10;
        ctx.beginPath();
        ctx.arc(px, py, isEssentialEdge ? 3.8 : 2.8, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // Draw thought bubble cards (with Causal Verification Badges + What-If Ghost/New styling!)
    for (const item of posMap.values()) {
      const { x, y, w, h, node, colColor, isGhost, isNew } = item;
      const isHov = !isGhost && hovId === node.id;
      const vInfo = !isGhost ? verified?.[node.id] : undefined;
      const isEssential = vInfo?.verdict === 'ESSENTIAL';
      const isMinor = vInfo?.verdict === 'MINOR';

      const accent = isGhost
        ? '#fb7185'
        : isEssential
        ? '#fbbf24'
        : isNew || node.kind === 'winner'
        ? '#34d399'
        : colColor;

      ctx.save();
      if (isGhost) ctx.globalAlpha = 0.52;
      else if (isMinor && !isHov) ctx.globalAlpha = 0.48;

      ctx.fillStyle = isHov ? 'rgba(22, 32, 52, 0.96)' : 'rgba(12, 18, 32, 0.92)';
      this.roundRect(ctx, x, y, w, h, 10);
      ctx.fill();

      ctx.strokeStyle = isHov ? '#ffffff' : hexToRgba(accent, isEssential || node.kind === 'winner' ? 0.95 : 0.55);
      ctx.lineWidth = isHov || isEssential || node.kind === 'winner' ? 2 : 1.2;
      if (isGhost) ctx.setLineDash([4, 3]);
      if (isHov || isEssential || isNew || node.kind === 'winner') {
        ctx.shadowColor = accent;
        ctx.shadowBlur = 14;
      }
      ctx.stroke();
      ctx.shadowBlur = 0;
      ctx.setLineDash([]);

      // Confidence/score fill bar along bottom of card
      const barW = Math.max(4, (w - 16) * Math.min(1, Math.max(0.08, node.score)));
      ctx.fillStyle = hexToRgba(accent, 0.2);
      ctx.fillRect(x + 8, y + h - 7, w - 16, 3.5);
      ctx.fillStyle = accent;
      ctx.fillRect(x + 8, y + h - 7, barW, 3.5);

      // Main label
      ctx.font = '700 12px "JetBrains Mono", monospace';
      ctx.fillStyle = isGhost ? '#fda4af' : '#f8fafc';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      const lbl = node.label.length > 20 ? node.label.slice(0, 19) + '…' : node.label;
      ctx.fillText(lbl, x + w * 0.5, y + 19);

      if (isGhost) {
        const tw = Math.min(w - 20, ctx.measureText(lbl).width + 8);
        ctx.strokeStyle = '#fb7185';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(x + w * 0.5 - tw * 0.5, y + 19);
        ctx.lineTo(x + w * 0.5 + tw * 0.5, y + 19);
        ctx.stroke();
      }

      // Subtitle
      ctx.font = '500 10px "Inter", sans-serif';
      ctx.fillStyle = isGhost
        ? '#fb7185'
        : node.delta > 0.03
        ? '#34d399'
        : node.delta < -0.03
        ? '#fb7185'
        : '#94a3b8';
      const subText = isGhost ? 'Vanished thought' : node.subtitle;
      const sub = subText.length > 26 ? subText.slice(0, 25) + '…' : subText;
      ctx.fillText(sub, x + w * 0.5, y + 36);

      // Floating Top-Right Pill Badge: Verified Causal Impact OR "NEW"
      if (vInfo) {
        const pct = Math.round(vInfo.impact * 100);
        const badgeTxt = vInfo.verdict === 'ESSENTIAL' ? `★ −${pct}%` : `−${pct}%`;
        ctx.font = '700 9.5px "JetBrains Mono", monospace';
        const bw = ctx.measureText(badgeTxt).width + 10;
        ctx.fillStyle = isEssential ? '#fbbf24' : vInfo.verdict === 'IMPORTANT' ? '#38bdf8' : '#334155';
        this.roundRect(ctx, x + w - bw - 4, y - 9, bw, 15, 4);
        ctx.fill();
        ctx.fillStyle = isEssential || vInfo.verdict === 'IMPORTANT' ? '#060910' : '#cbd5e1';
        ctx.textAlign = 'center';
        ctx.fillText(badgeTxt, x + w - bw * 0.5 - 4, y - 1.5);
      } else if (isNew) {
        ctx.font = '700 9px "JetBrains Mono", monospace';
        ctx.fillStyle = '#34d399';
        this.roundRect(ctx, x + w - 34, y - 9, 30, 14, 4);
        ctx.fill();
        ctx.fillStyle = '#060910';
        ctx.textAlign = 'center';
        ctx.fillText('NEW', x + w - 19, y - 2);
      }

      ctx.restore();
    }

    // Subtle interactive hint
    ctx.fillStyle = '#64748b';
    ctx.font = '500 10.5px "Inter", sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(
      'Click any clue to rewrite it live · Click any thought bubble for X-Ray & Boost/Block/Swap · Click ✓ Verify Causality for real knock-out proof',
      W * 0.5,
      H - 56
    );
  }

  /**
   * Constructive Interference / Superposition Visualizer:
   * Left: 2D tip-to-tail vector addition walk showing how orthogonal distractors (footwear, triangle, Hungary)
   *       zig-zag UP/DOWN and cancel out while the shared '+Italy' component marches steadily RIGHT!
   * Right: Live Rank-Climb counter + Target vs Distractor cumulative logit race!
   */
  private renderInterference(ctx: CanvasRenderingContext2D, W: number, H: number): void {
    const data = this.opts.interferenceData;
    if (!data || data.steps.length === 0) {
      ctx.fillStyle = '#94a3b8';
      ctx.font = '500 13px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.fillText('Summing overlapping polysemantic MLP neurons on GPU…', W * 0.5, H * 0.5);
      return;
    }

    const totalK = data.steps.length;
    const rawK = this.opts.interferencePlaying
      ? Math.min(totalK, Math.max(1, Math.floor(this.interfProgress)))
      : Math.min(totalK, Math.max(1, Math.round(this.opts.interferenceK ?? totalK)));
    const activeSteps = data.steps.slice(0, rawK);
    const cur = activeSteps[activeSteps.length - 1];

    ctx.save();
    // Summary banner
    ctx.font = '500 11.5px "Inter", sans-serif';
    ctx.fillStyle = '#e2e8f0';
    ctx.textAlign = 'center';
    ctx.fillText(data.summary, W * 0.5, 112, W - 64);

    const topY = 138;
    const botY = H - 72;
    const panelH = Math.max(180, botY - topY);
    const splitX = Math.max(380, W * 0.56);

    // ---------------------------------------------------------
    // 1. LEFT PANEL: 2D Constructive Interference Vector Walk
    // ---------------------------------------------------------
    const lx = 36;
    const lw = splitX - lx - 24;
    const originX = lx + 46;
    const originY = topY + panelH * 0.54;

    ctx.font = '700 10px "Inter", sans-serif';
    ctx.fillStyle = '#34d399';
    ctx.textAlign = 'left';
    ctx.fillText(
      `2D CONSTRUCTIVE INTERFERENCE WALK (${rawK} / ${totalK} NEURONS AT L${data.layer} ON "${formatToken(data.source_token, 8)}")`,
      lx,
      topY - 4
    );

    const maxX = Math.max(0.5, ...data.steps.map((s) => Math.abs(s.cum_x)));
    const maxY = Math.max(0.5, ...data.steps.map((s) => Math.abs(s.cum_y)));
    const scaleX = (lw - 84) / maxX;
    const scaleY = (panelH * 0.38) / maxY;

    const toPt = (x: number, y: number) => ({
      px: originX + x * scaleX,
      py: originY - y * scaleY,
    });

    // Subtle target zone glow on right
    const gTgt = ctx.createLinearGradient(originX + lw * 0.45, 0, originX + lw - 46, 0);
    gTgt.addColorStop(0, 'rgba(52, 211, 153, 0.0)');
    gTgt.addColorStop(1, 'rgba(52, 211, 153, 0.12)');
    ctx.fillStyle = gTgt;
    ctx.fillRect(originX, topY + 10, lw - 46, panelH - 18);

    // Axes: X = Target Concept (+Right), Y = Unrelated Distractor Noise (Up/Down)
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(originX, originY);
    ctx.lineTo(originX + lw - 46, originY);
    ctx.moveTo(originX, topY + 14);
    ctx.lineTo(originX, botY - 8);
    ctx.stroke();

    ctx.font = '700 10.5px "JetBrains Mono", monospace';
    ctx.fillStyle = '#34d399';
    ctx.textAlign = 'right';
    ctx.fillText(`+ "${data.concept}" SIGNAL →`, originX + lw - 50, originY - 10);

    ctx.fillStyle = '#fb7185';
    ctx.textAlign = 'left';
    ctx.fillText('↑ Unrelated Noise (cancels out)', originX + 8, topY + 22);
    ctx.fillText('↓ Unrelated Noise (cancels out)', originX + 8, botY - 14);

    // Draw tip-to-tail individual neuron arrows!
    let prevX = 0;
    let prevY = 0;
    activeSteps.forEach((st, idx) => {
      const p0 = toPt(prevX, prevY);
      const p1 = toPt(st.cum_x, st.cum_y);
      const isLast = idx === activeSteps.length - 1;

      ctx.save();
      ctx.strokeStyle = isLast ? '#fbbf24' : 'rgba(167, 139, 250, 0.72)';
      ctx.lineWidth = isLast ? 2.6 : 1.7;
      ctx.beginPath();
      ctx.moveTo(p0.px, p0.py);
      ctx.lineTo(p1.px, p1.py);
      ctx.stroke();

      ctx.fillStyle = isLast ? '#fbbf24' : '#c4b5fd';
      ctx.beginPath();
      ctx.arc(p1.px, p1.py, isLast ? 4.5 : 2.5, 0, Math.PI * 2);
      ctx.fill();

      // Label first 4 and current neuron with what it shouts on its own!
      if (idx < 4 || isLast) {
        ctx.font = `${isLast ? '700' : '500'} 9.5px "JetBrains Mono", monospace`;
        ctx.fillStyle = isLast ? '#fde68a' : '#94a3b8';
        ctx.textAlign = 'left';
        ctx.fillText(
          `#${st.k} ${formatToken(st.primary_word, 9)}`,
          p1.px + 6,
          p1.py + (st.step_dy >= 0 ? -8 : 10)
        );
      }
      ctx.restore();

      prevX = st.cum_x;
      prevY = st.cum_y;
    });

    // Bold glowing emerald RESULTANT SUM VECTOR from (0,0) -> (cur.cum_x, cur.cum_y)!
    const tip = toPt(cur.cum_x, cur.cum_y);
    ctx.save();
    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 3.2;
    ctx.shadowColor = '#34d399';
    ctx.shadowBlur = 14;
    ctx.beginPath();
    ctx.moveTo(originX, originY);
    ctx.lineTo(tip.px, tip.py);
    ctx.stroke();
    ctx.fillStyle = '#34d399';
    ctx.beginPath();
    ctx.arc(tip.px, tip.py, 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // ---------------------------------------------------------
    // 2. RIGHT PANEL: Live Rank Counter + Target vs Distractor Chart
    // ---------------------------------------------------------
    const rx = splitX + 6;
    const rw = Math.max(240, W - rx - 24);
    let ry = topY;

    // Big Rank Badge Card
    ctx.fillStyle = 'rgba(12, 18, 32, 0.94)';
    this.roundRect(ctx, rx, ry, rw, 74, 10);
    ctx.fill();
    ctx.strokeStyle = cur.target_rank <= 10 ? '#34d399' : 'rgba(56, 189, 248, 0.45)';
    ctx.lineWidth = 1.6;
    ctx.stroke();

    ctx.font = '700 10px "Inter", sans-serif';
    ctx.fillStyle = '#94a3b8';
    ctx.textAlign = 'left';
    ctx.fillText(`RANK OF "${data.concept.toUpperCase()}" AFTER SUMMING ${rawK} NEURONS`, rx + 12, ry + 18);

    ctx.font = '700 26px "JetBrains Mono", monospace';
    ctx.fillStyle = cur.target_rank <= 10 ? '#34d399' : '#38bdf8';
    ctx.fillText(`#${cur.target_rank.toLocaleString()}`, rx + 12, ry + 50);

    ctx.font = '500 10.5px "JetBrains Mono", monospace';
    ctx.fillStyle = '#cbd5e1';
    ctx.textAlign = 'right';
    ctx.fillText(`started at #${data.steps[0].target_rank.toLocaleString()}`, rx + rw - 12, ry + 42);
    ctx.fillStyle = '#94a3b8';
    ctx.fillText(`top distractor: "${formatToken(cur.distractor_word, 9)}"`, rx + rw - 12, ry + 58);

    ry += 88;

    // Dual-line cumulative logit chart (Target emerald vs Strongest Distractor rose)
    const chartH = Math.max(110, botY - ry - 76);
    ctx.fillStyle = 'rgba(10, 15, 27, 0.88)';
    this.roundRect(ctx, rx, ry, rw, chartH, 9);
    ctx.fill();
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
    ctx.lineWidth = 1;
    ctx.stroke();

    const cPadL = 36;
    const cPadR = 14;
    const cPadT = 22;
    const cPadB = 20;
    const cw = rw - cPadL - cPadR;
    const ch = chartH - cPadT - cPadB;

    const allVals = data.steps.flatMap((s) => [s.target_logit, s.distractor_logit]);
    const minV = Math.min(0, ...allVals);
    const maxV = Math.max(1, ...allVals);
    const cxOf = (kIdx: number) => rx + cPadL + (kIdx / Math.max(1, totalK - 1)) * cw;
    const cyOf = (v: number) => ry + cPadT + ch - ((v - minV) / Math.max(1e-4, maxV - minV)) * ch;

    ctx.font = '700 9.5px "Inter", sans-serif';
    ctx.fillStyle = '#34d399';
    ctx.textAlign = 'left';
    ctx.fillText(`— "${data.concept}" logit`, rx + 12, ry + 12);
    ctx.fillStyle = '#fb7185';
    ctx.fillText('— Strongest Distractor', rx + 128, ry + 12);

    // Distractor curve
    ctx.strokeStyle = '#fb7185';
    ctx.lineWidth = 2;
    ctx.beginPath();
    activeSteps.forEach((st, i) => {
      const x = cxOf(i);
      const y = cyOf(st.distractor_logit);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Target curve
    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    activeSteps.forEach((st, i) => {
      const x = cxOf(i);
      const y = cyOf(st.target_logit);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ry += chartH + 12;

    // Current Neuron Added Card
    ctx.fillStyle = 'rgba(14, 21, 37, 0.94)';
    this.roundRect(ctx, rx, ry, rw, 60, 8);
    ctx.fill();
    ctx.strokeStyle = 'rgba(251, 191, 36, 0.5)';
    ctx.lineWidth = 1.2;
    ctx.stroke();

    ctx.font = '700 11px "JetBrains Mono", monospace';
    ctx.fillStyle = '#fbbf24';
    ctx.textAlign = 'left';
    ctx.fillText(`Step ${cur.k}: Added Neuron L${data.layer}.#${cur.neuron_idx}`, rx + 12, ry + 20);
    ctx.font = '500 10.5px "Inter", sans-serif';
    ctx.fillStyle = '#e2e8f0';
    ctx.fillText(
      `Shouts "${formatToken(cur.primary_word, 12)}" on its own, yet nudges ${cur.step_dx >= 0 ? '+' : ''}${cur.step_dx.toFixed(2)} toward "${data.concept}"!`,
      rx + 12,
      ry + 42,
      rw - 24
    );

    ctx.restore();
  }

  /**
   * Bridge Radar + Deep Key-Value Neuron & Head Dissector:
   * Left 58%: Clean Concept Radar showing exact rank (#10 Italy @ L8 'boot' -> #8 Euro @ L14 'is' -> #1 Euro)
   * Right 42%: WHY it fired — exact Attention Heads bringing clues + individual MLP Key-Value Neurons!
   */
  private renderBridge(ctx: CanvasRenderingContext2D, W: number, H: number): void {
    const data = this.opts.bridgeData;
    if (!data || data.series.length === 0) {
      ctx.fillStyle = '#94a3b8';
      ctx.font = '500 13px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.fillText('Scanning hidden concept bridges & dissecting MLP Key-Value neurons…', W * 0.5, H * 0.5);
      return;
    }

    ctx.save();
    // Top plain-English mechanistic explanation
    ctx.font = '500 11.5px "Inter", sans-serif';
    ctx.fillStyle = '#e2e8f0';
    ctx.textAlign = 'center';
    ctx.fillText(data.plain_english_why, W * 0.5, 112, W - 60);

    const topY = 136;
    const botY = H - 72;
    const panelH = Math.max(180, botY - topY);
    const leftX = 48;
    const splitX = Math.max(380, W * 0.57);
    const gridW = splitX - leftX - 24;
    const nL = data.num_layers;
    const nP = data.tokens.length;
    const cw = gridW / Math.max(1, nP);
    const ch = (panelH - 28) / Math.max(1, nL);

    // 1. Left Panel: Concept Radar Grid
    ctx.font = '700 10px "Inter", sans-serif';
    ctx.fillStyle = '#38bdf8';
    ctx.textAlign = 'left';
    ctx.fillText('CONCEPT BRIDGE RADAR (EXACT RANK OUT OF 152K WORDS)', leftX, topY - 4);

    // Gridlines
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.07)';
    ctx.lineWidth = 1;
    for (let p = 0; p <= nP; p++) {
      const x = leftX + p * cw;
      ctx.beginPath();
      ctx.moveTo(x, topY + 6);
      ctx.lineTo(x, topY + 6 + nL * ch);
      ctx.stroke();
    }
    for (let l = 0; l <= nL; l += 4) {
      const y = topY + 6 + (nL - l) * ch;
      ctx.beginPath();
      ctx.moveTo(leftX, y);
      ctx.lineTo(leftX + gridW, y);
      ctx.stroke();
      ctx.font = '500 9px "JetBrains Mono", monospace';
      ctx.fillStyle = '#64748b';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(`L${l}`, leftX - 6, y);
    }

    const palette = ['#fbbf24', '#38bdf8', '#34d399', '#f472b6', '#a78bfa'];
    const peakPts: Array<{ x: number; y: number; color: string; label: string }> = [];

    // Draw each tracked concept's rank-surge cells!
    data.series.forEach((ser, sIdx) => {
      const col = palette[sIdx % palette.length];
      for (const c of ser.cells) {
        const x = leftX + c.pos * cw;
        const y = topY + 6 + (nL - 1 - c.layer) * ch;
        ctx.fillStyle = hexToRgba(col, Math.min(0.85, 0.14 + c.surge * 0.72));
        ctx.fillRect(x + 1, y + 1, Math.max(2, cw - 2), Math.max(2, ch - 2));
      }

      // Highlight Peak cell for this concept
      const px = leftX + (ser.peak_pos + 0.5) * cw;
      const py = topY + 6 + (nL - 1 - ser.peak_layer + 0.5) * ch;
      peakPts.push({ x: px, y: py, color: col, label: `${ser.concept} #${ser.peak_rank}` });

      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = 2;
      ctx.shadowColor = col;
      ctx.shadowBlur = 12;
      ctx.beginPath();
      ctx.arc(px, py, 7, 0, Math.PI * 2);
      ctx.stroke();
      ctx.shadowBlur = 0;

      const tag = `${ser.concept} #${ser.peak_rank} (L${ser.peak_layer})`;
      ctx.font = '700 9.5px "JetBrains Mono", monospace';
      const tw = ctx.measureText(tag).width + 10;
      ctx.fillStyle = 'rgba(8, 12, 22, 0.94)';
      this.roundRect(ctx, px - tw * 0.5, py - 24, tw, 16, 4);
      ctx.fill();
      ctx.strokeStyle = col;
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = col;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(tag, px, py - 16);
      ctx.restore();
    });

    // Draw animated Bridge Handoff Arrows connecting consecutive concept peaks!
    for (let i = 0; i < peakPts.length - 1; i++) {
      const a = peakPts[i];
      const b = peakPts[i + 1];
      if (Math.hypot(b.x - a.x, b.y - a.y) < 12) continue;
      ctx.save();
      ctx.strokeStyle = 'rgba(248, 250, 252, 0.7)';
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);
      ctx.lineDashOffset = -this.animPhase * 36;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.quadraticCurveTo((a.x + b.x) * 0.5, Math.min(a.y, b.y) - 24, b.x, b.y);
      ctx.stroke();
      ctx.restore();
    }

    // Token labels along bottom of Radar grid
    for (let p = 0; p < nP; p++) {
      const cx = leftX + (p + 0.5) * cw;
      const ty = topY + 14 + nL * ch;
      const isPeakP = p === data.dissected_pos;
      ctx.font = `${isPeakP ? '700' : '500'} 9.5px "JetBrains Mono", monospace`;
      ctx.fillStyle = isPeakP ? '#fbbf24' : '#94a3b8';
      ctx.textAlign = 'center';
      ctx.fillText(formatToken(data.tokens[p], 6), cx, ty);
    }

    // 2. Right Panel: WHY IT FIRED — Attention Clues + Individual MLP Key-Value Neurons!
    const rx = splitX + 6;
    const rw = Math.max(240, W - rx - 22);
    let ry = topY - 4;

    ctx.font = '700 10px "Inter", sans-serif';
    ctx.fillStyle = '#fbbf24';
    ctx.textAlign = 'left';
    ctx.fillText(
      `WHY "${data.dissected_concept.toUpperCase()}" FIRED AT L${data.dissected_layer} ON "${formatToken(data.tokens[data.dissected_pos] ?? '', 8)}"`,
      rx,
      ry
    );
    ry += 16;

    // Step A: Attention Heads routing earlier clues into this word
    ctx.fillStyle = 'rgba(12, 18, 32, 0.9)';
    const headBoxH = Math.min(92, 28 + Math.min(3, data.top_heads.length) * 20);
    this.roundRect(ctx, rx, ry, rw, headBoxH, 8);
    ctx.fill();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.35)';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.font = '700 9.5px "Inter", sans-serif';
    ctx.fillStyle = '#38bdf8';
    ctx.fillText('STEP 1 · ATTENTION HEADS ROUTED THESE CLUES IN:', rx + 10, ry + 14);
    data.top_heads.slice(0, 3).forEach((hd, i) => {
      const hy = ry + 32 + i * 19;
      ctx.font = '600 10.5px "JetBrains Mono", monospace';
      ctx.fillStyle = '#e2e8f0';
      ctx.fillText(
        `L${hd.layer}.H${hd.head}  copied  "${formatToken(hd.from_token, 10)}"  (${Math.round(hd.attn_weight * 100)}%)`,
        rx + 12,
        hy
      );
    });
    ry += headBoxH + 12;

    // Step B: Individual MLP Key-Value Neurons writing the concept!
    ctx.font = '700 9.5px "Inter", sans-serif';
    ctx.fillStyle = '#a78bfa';
    ctx.fillText(`STEP 2 · INDIVIDUAL MLP KEY-VALUE MEMORY NEURONS (L${data.dissected_layer}):`, rx, ry + 4);
    ry += 14;

    const cardH = 54;
    const maxNeurons = Math.min(data.top_neurons.length, Math.max(2, Math.floor((botY - ry) / (cardH + 8))));
    data.top_neurons.slice(0, maxNeurons).forEach((nr, idx) => {
      const ny = ry + idx * (cardH + 8);
      ctx.fillStyle = 'rgba(14, 20, 36, 0.94)';
      this.roundRect(ctx, rx, ny, rw, cardH, 8);
      ctx.fill();
      ctx.strokeStyle = idx === 0 ? 'rgba(251, 191, 36, 0.7)' : 'rgba(167, 139, 250, 0.35)';
      ctx.lineWidth = idx === 0 ? 1.6 : 1;
      ctx.stroke();

      ctx.font = '700 11px "JetBrains Mono", monospace';
      ctx.fillStyle = idx === 0 ? '#fbbf24' : '#e2e8f0';
      ctx.textAlign = 'left';
      ctx.fillText(`Neuron L${nr.layer}.#${nr.neuron_idx}`, rx + 10, ny + 15);

      ctx.fillStyle = '#34d399';
      ctx.textAlign = 'right';
      ctx.fillText(`+${nr.contribution.toFixed(2)} push`, rx + rw - 10, ny + 15);

      ctx.textAlign = 'left';
      ctx.font = '500 10px "JetBrains Mono", monospace';
      ctx.fillStyle = '#38bdf8';
      ctx.fillText(`KEY (on for):  ${nr.reads_prompt.join(', ') || 'context'}`, rx + 10, ny + 32);

      ctx.fillStyle = '#c4b5fd';
      ctx.fillText(`VAL (writes):  ${nr.writes_top.join(', ') || data.dissected_concept}`, rx + 10, ny + 46);
    });

    ctx.restore();
  }

  /**
   * Thought Replay Cinema ("3Blue1Brown-style Animated Brain"):
   * Plays smoothly from Layer 0 -> Final Layer, showing:
   *  - Left: Live Prompt Attention Spotlight (which words the AI is currently reading)
   *  - Center: Luminous floating Thought Orbs growing, orbiting, and battling in real time
   *  - Bottom: Live Plain-English 3-Act Subtitles
   */
  private renderCinema(ctx: CanvasRenderingContext2D, W: number, H: number): void {
    this.cinemaOrbHits = [];
    if (!this.trace || this.trace.num_layers === 0) return;

    const nL = this.trace.num_layers;
    const nP = this.trace.tokens.length;
    const finalPos = nP - 1;
    const rawL = this.opts.cinemaPlaying
      ? Math.min(nL - 1, this.cinemaProgress)
      : Math.min(nL - 1, Math.max(0, this.opts.cinemaLayer ?? nL - 1));
    const l0 = Math.floor(rawL);
    const l1 = Math.min(nL - 1, l0 + 1);
    const frac = rawL - l0;
    const depthPct = Math.round((rawL / Math.max(1, nL - 1)) * 100);

    const dist0 = this.getBlendedDistribution(this.trace.cells[l0][finalPos], 7);
    const dist1 = this.getBlendedDistribution(this.trace.cells[l1][finalPos], 7);
    const merged = new Map<string, { prob: number; delta: number }>();
    for (const t of dist0) {
      merged.set(t.token, { prob: t.prob * (1 - frac), delta: t.delta_prob * (1 - frac) });
    }
    for (const t of dist1) {
      const prev = merged.get(t.token);
      if (prev) {
        prev.prob += t.prob * frac;
        prev.delta += t.delta_prob * frac;
      } else {
        merged.set(t.token, { prob: t.prob * frac, delta: t.delta_prob * frac });
      }
    }
    const thoughts = Array.from(merged.entries())
      .filter(([tok]) => tok.trim().length > 0)
      .sort((a, b) => b[1].prob - a[1].prob)
      .slice(0, 7);

    const leftW = Math.min(250, W * 0.28);
    const arenaCX = leftW + (W - leftW) * 0.5;
    const arenaCY = H * 0.5;
    const arenaR = Math.min((W - leftW) * 0.36, H * 0.3);

    const attnMap = new Map<number, number>();
    for (const ae of this.trace.attn_edges) {
      if ((ae.layer === l0 || ae.layer === l1) && ae.to_pos === finalPos) {
        attnMap.set(ae.from_pos, Math.max(attnMap.get(ae.from_pos) ?? 0, ae.weight));
      }
    }

    ctx.save();
    ctx.font = '700 10px "Inter", sans-serif';
    ctx.fillStyle = '#38bdf8';
    ctx.textAlign = 'left';
    ctx.fillText('AI ATTENTION SPOTLIGHT', 24, 118);

    let curX = 24;
    let curY = 144;
    const maxLineX = leftW - 14;
    ctx.font = '600 12px "JetBrains Mono", monospace';
    for (let p = 0; p < nP; p++) {
      const rawTok = this.trace.tokens[p];
      if (!rawTok.trim()) continue;
      const disp = formatToken(rawTok, 12);
      const tw = ctx.measureText(disp).width + 14;
      if (curX + tw > maxLineX && curX > 24) {
        curX = 24;
        curY += 30;
      }
      const wAttn = p === finalPos ? 0.65 : (attnMap.get(p) ?? 0.08);
      const glow = Math.min(1, wAttn * 2.2);

      if (glow > 0.32) {
        ctx.strokeStyle = `rgba(56, 189, 248, ${glow * 0.25})`;
        ctx.lineWidth = 1 + glow * 2;
        ctx.beginPath();
        ctx.moveTo(curX + tw, curY);
        ctx.quadraticCurveTo((curX + tw + arenaCX) * 0.5, curY - 12, arenaCX - arenaR * 0.45, arenaCY);
        ctx.stroke();
      }

      ctx.fillStyle = glow > 0.3 ? `rgba(56, 189, 248, ${0.12 + glow * 0.28})` : 'rgba(15, 23, 42, 0.7)';
      this.roundRect(ctx, curX, curY - 11, tw, 22, 6);
      ctx.fill();
      ctx.strokeStyle = glow > 0.3 ? `rgba(56, 189, 248, ${0.4 + glow * 0.6})` : 'rgba(148, 163, 184, 0.14)';
      ctx.lineWidth = glow > 0.5 ? 1.5 : 1;
      ctx.stroke();

      ctx.fillStyle = glow > 0.3 ? '#f8fafc' : '#64748b';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(disp, curX + tw * 0.5, curY);

      curX += tw + 6;
    }

    for (const rf of [0.45, 0.8, 1.12]) {
      ctx.strokeStyle = 'rgba(167, 139, 250, 0.09)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(arenaCX, arenaCY, arenaR * rf, 0, Math.PI * 2);
      ctx.stroke();
    }

    const goldenAngle = 2.39996;
    thoughts.forEach(([tok, info], idx) => {
      const col = getConceptColor(tok);
      const r = Math.max(22, Math.min(68, 22 + Math.sqrt(info.prob) * 58));

      let ox = arenaCX;
      let oy = arenaCY;
      if (idx > 0) {
        const ang = idx * goldenAngle + this.animPhase * 0.35;
        const dist = Math.min(arenaR * 0.96, 62 + idx * 24);
        ox = arenaCX + Math.cos(ang) * dist;
        oy = arenaCY + Math.sin(ang) * dist * 0.78;
      }

      this.cinemaOrbHits.push({ token: tok, prob: info.prob, layer: l0, x: ox, y: oy, r });

      const og = ctx.createRadialGradient(ox - r * 0.25, oy - r * 0.25, r * 0.1, ox, oy, r);
      og.addColorStop(0, hexToRgba(col, idx === 0 ? 0.55 : 0.38));
      og.addColorStop(1, hexToRgba(col, 0.08));

      ctx.save();
      ctx.fillStyle = og;
      ctx.shadowColor = col;
      ctx.shadowBlur = idx === 0 ? 24 : 12;
      ctx.beginPath();
      ctx.arc(ox, oy, r, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = hexToRgba(col, idx === 0 ? 0.95 : 0.6);
      ctx.lineWidth = idx === 0 ? 2.2 : 1.3;
      ctx.stroke();
      ctx.shadowBlur = 0;

      ctx.font = `700 ${idx === 0 ? 15 : 11.5}px "JetBrains Mono", monospace`;
      ctx.fillStyle = '#f8fafc';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(formatToken(tok, 10), ox, oy - 5);

      ctx.font = '600 10px "JetBrains Mono", monospace';
      ctx.fillStyle = info.delta > 0.03 ? '#34d399' : '#cbd5e1';
      ctx.fillText(`${Math.round(info.prob * 100)}%`, ox, oy + 12);
      ctx.restore();
    });

    const top1 = thoughts[0]?.[0] ?? '';
    const top1p = Math.round((thoughts[0]?.[1].prob ?? 0) * 100);
    const top2 = thoughts[1]?.[0] ?? '';
    let actTitle = 'ACT I · READING YOUR WORDS';
    let subtitle = `Layer ${l0}/${nL - 1} (${depthPct}% deep) — Gathering clues from the prompt…`;
    if (depthPct >= 28 && depthPct < 76) {
      actTitle = 'ACT II · SILENT THINKING & MEMORY';
      subtitle = `Layer ${l0}/${nL - 1} (${depthPct}% deep) — Inside its mind, "${formatToken(top1, 10)}" (${top1p}%) and "${formatToken(top2, 10)}" are competing…`;
    } else if (depthPct >= 76) {
      actTitle = 'ACT III · LOCKING IN THE ANSWER';
      subtitle = `Layer ${l0}/${nL - 1} (${depthPct}% deep) — Decision locked: the AI prepares to say "${formatToken(top1, 10)}" (${top1p}%)!`;
    }

    ctx.font = '700 10px "Inter", sans-serif';
    ctx.fillStyle = depthPct >= 76 ? '#34d399' : depthPct >= 28 ? '#a78bfa' : '#38bdf8';
    ctx.textAlign = 'center';
    ctx.fillText(actTitle, arenaCX, H - 82);

    ctx.font = '500 12.5px "Inter", sans-serif';
    ctx.fillStyle = '#e2e8f0';
    ctx.fillText(subtitle, arenaCX, H - 62, W - leftW - 40);

    ctx.restore();
  }

  /**
   * Tug-of-War Force Diagram (A vs B Layer-by-Layer Waterfall):
   * Visualizes Attention (cyan) and MLP (violet) forces pushing left toward B or right toward A,
   * with a glowing running balance curve showing the exact internal argument!
   */
  private renderTugOfWar(ctx: CanvasRenderingContext2D, W: number, H: number): void {
    const data = this.opts.tugData;
    if (!data || data.layers.length === 0) {
      ctx.fillStyle = '#94a3b8';
      ctx.font = '500 13px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.fillText('Computing Tug-of-War forces…', W * 0.5, H * 0.5);
      return;
    }

    const nL = data.layers.length;
    const topY = 148;
    const botY = H - 72;
    const plotH = Math.max(180, botY - topY);
    const centerX = W * 0.5;
    const halfW = Math.min(340, W * 0.36);
    const rowH = plotH / nL;

    // Summary line
    ctx.save();
    ctx.font = '500 12px "Inter", sans-serif';
    ctx.fillStyle = '#cbd5e1';
    ctx.textAlign = 'center';
    ctx.fillText(data.summary, centerX, topY - 32, W - 80);

    // Side headers: Left = B (rose), Right = A (emerald)
    ctx.font = '700 13px "JetBrains Mono", monospace';
    ctx.fillStyle = '#fb7185';
    ctx.textAlign = 'right';
    ctx.fillText(`← "${formatToken(data.token_b, 12)}" (${Math.round((data.layers[nL - 1].prob_b ?? 0) * 100)}%)`, centerX - 24, topY - 12);
    ctx.fillStyle = '#34d399';
    ctx.textAlign = 'left';
    ctx.fillText(`"${formatToken(data.token_a, 12)}" (${Math.round((data.layers[nL - 1].prob_a ?? 0) * 100)}%) →`, centerX + 24, topY - 12);

    // Subtle tinted backdrops
    const gLeft = ctx.createLinearGradient(centerX - halfW, 0, centerX, 0);
    gLeft.addColorStop(0, 'rgba(251, 113, 133, 0.08)');
    gLeft.addColorStop(1, 'rgba(251, 113, 133, 0.0)');
    ctx.fillStyle = gLeft;
    ctx.fillRect(centerX - halfW, topY, halfW, plotH);

    const gRight = ctx.createLinearGradient(centerX, 0, centerX + halfW, 0);
    gRight.addColorStop(0, 'rgba(52, 211, 153, 0.0)');
    gRight.addColorStop(1, 'rgba(52, 211, 153, 0.08)');
    ctx.fillStyle = gRight;
    ctx.fillRect(centerX, topY, halfW, plotH);

    // Center balance spine
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(centerX, topY);
    ctx.lineTo(centerX, topY + plotH);
    ctx.stroke();

    const maxForce = Math.max(
      1.0,
      ...data.layers.flatMap((l) => [Math.abs(l.attn_force), Math.abs(l.mlp_force)])
    );
    const maxBal = Math.max(
      2.0,
      ...data.layers.map((l) => Math.abs(l.running_balance))
    );

    const yOf = (layerIdx: number) => topY + (nL - 1 - layerIdx + 0.5) * rowH;

    // Draw horizontal Attn (cyan) & MLP (violet) force bars per layer
    const barH = Math.max(3, Math.min(7, rowH * 0.36));
    for (const lf of data.layers) {
      const cy = yOf(lf.layer);
      const isDecisive = lf.layer === data.decisive_layer;

      if (isDecisive) {
        ctx.fillStyle = 'rgba(251, 191, 36, 0.10)';
        ctx.fillRect(centerX - halfW, cy - rowH * 0.5, halfW * 2, rowH);
      }

      // Layer label on left margin
      if (lf.layer % 2 === 0 || lf.layer === nL - 1 || isDecisive) {
        ctx.font = '500 9.5px "JetBrains Mono", monospace';
        ctx.fillStyle = isDecisive ? '#fbbf24' : '#64748b';
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText(`L${lf.layer}`, centerX - halfW - 10, cy);
      }

      // Attn force bar (upper half of row)
      const aW = (lf.attn_force / maxForce) * (halfW * 0.86);
      ctx.fillStyle = lf.attn_force >= 0 ? 'rgba(56, 189, 248, 0.85)' : 'rgba(56, 189, 248, 0.55)';
      ctx.fillRect(aW >= 0 ? centerX : centerX + aW, cy - barH - 0.5, Math.abs(aW), barH);

      // MLP force bar (lower half of row)
      const mW = (lf.mlp_force / maxForce) * (halfW * 0.86);
      ctx.fillStyle = lf.mlp_force >= 0 ? 'rgba(167, 139, 250, 0.88)' : 'rgba(167, 139, 250, 0.58)';
      ctx.fillRect(mW >= 0 ? centerX : centerX + mW, cy + 0.5, Math.abs(mW), barH);

      if (isDecisive) {
        ctx.font = '700 10px "JetBrains Mono", monospace';
        ctx.fillStyle = '#fbbf24';
        ctx.textAlign = 'left';
        ctx.fillText(
          `★ DECISIVE ${data.decisive_component.toUpperCase()} (L${lf.layer})`,
          centerX + halfW + 10,
          cy
        );
      }
    }

    // Glowing Running Balance Curve from L0 -> L_last!
    ctx.save();
    ctx.strokeStyle = '#f8fafc';
    ctx.lineWidth = 2.6;
    ctx.shadowColor = '#38bdf8';
    ctx.shadowBlur = 10;
    ctx.beginPath();
    data.layers.forEach((lf, idx) => {
      const bx = centerX + (lf.running_balance / maxBal) * (halfW * 0.9);
      const by = yOf(lf.layer);
      if (idx === 0) ctx.moveTo(bx, by);
      else ctx.lineTo(bx, by);
    });
    ctx.stroke();

    // Animated pulse bead climbing the balance curve
    const fIdx = this.animPhase * (nL - 1);
    const i0 = Math.floor(fIdx);
    const i1 = Math.min(nL - 1, i0 + 1);
    const t = fIdx - i0;
    const x0 = centerX + (data.layers[i0].running_balance / maxBal) * (halfW * 0.9);
    const x1 = centerX + (data.layers[i1].running_balance / maxBal) * (halfW * 0.9);
    const py0 = yOf(data.layers[i0].layer);
    const py1 = yOf(data.layers[i1].layer);
    ctx.fillStyle = '#fbbf24';
    ctx.shadowColor = '#fbbf24';
    ctx.shadowBlur = 14;
    ctx.beginPath();
    ctx.arc(x0 + (x1 - x0) * t, py0 + (py1 - py0) * t, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // Legend at bottom
    ctx.font = '500 10.5px "Inter", sans-serif';
    ctx.fillStyle = '#94a3b8';
    ctx.textAlign = 'center';
    ctx.fillText(
      'Cyan bars = Attention push   ·   Violet bars = MLP Memory push   ·   White curve = Running Balance (logit A − logit B)',
      centerX,
      H - 54
    );
    ctx.restore();
  }

  /**
   * Full-Sentence Lookahead Timeline ("Musical Score of Thought"):
   * Displays each generated word with its silent mid-layer J-space thoughts underneath
   * and glowing overhead arcs showing where future words appeared silently BEFORE being spoken!
   */
  private renderLookahead(ctx: CanvasRenderingContext2D, W: number, H: number): void {
    const data = this.opts.lookaheadData;
    if (!data || data.steps.length === 0) {
      ctx.fillStyle = '#94a3b8';
      ctx.font = '500 13px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.fillText('Tracing full-sentence lookahead planning…', W * 0.5, H * 0.5);
      return;
    }

    const nS = data.steps.length;
    const padX = 36;
    const usableW = Math.max(300, W - padX * 2);
    const colW = usableW / nS;
    const cardW = Math.min(118, Math.max(66, colW - 10));
    const spokenY = H * 0.48;

    ctx.save();
    // Summary banner
    ctx.font = '500 12px "Inter", sans-serif';
    ctx.fillStyle = '#cbd5e1';
    ctx.textAlign = 'center';
    ctx.fillText(data.summary, W * 0.5, 114, W - 80);

    // Index lookahead tokens per step so we can highlight them in gold underneath!
    const lookaheadTargets = new Set<string>(data.arcs.map((a) => `${a.from_step}:${a.token}`));
    const colCenterX = (s: number) => padX + colW * s + colW * 0.5;

    // 1. Overhead Lookahead Planning Arcs (earlier silent thought -> later spoken word!)
    data.arcs.forEach((arc, aIdx) => {
      const x1 = colCenterX(arc.from_step);
      const x2 = colCenterX(arc.to_step);
      const span = Math.max(1, arc.to_step - arc.from_step);
      const archH = Math.min(155, 42 + span * 22 + (aIdx % 3) * 18);
      const yBase = spokenY - 26;
      const yPeak = yBase - archH;

      const col = aIdx % 2 === 0 ? '#34d399' : '#fbbf24';
      ctx.save();
      ctx.strokeStyle = hexToRgba(col, 0.82);
      ctx.lineWidth = 2.2;
      ctx.shadowColor = col;
      ctx.shadowBlur = 10;
      ctx.beginPath();
      ctx.moveTo(x1, yBase);
      ctx.bezierCurveTo(x1, yPeak, x2, yPeak, x2, yBase);
      ctx.stroke();

      // Animated pulse gliding along the lookahead planning arc!
      const t = (this.animPhase + aIdx * 0.17) % 1;
      const mt = 1 - t;
      const px = mt * mt * mt * x1 + 3 * mt * mt * t * x1 + 3 * mt * t * t * x2 + t * t * t * x2;
      const py = mt * mt * mt * yBase + 3 * mt * mt * t * yPeak + 3 * mt * t * t * yPeak + t * t * t * yBase;
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(px, py, 3.5, 0, Math.PI * 2);
      ctx.fill();

      // Pill label at arc apex
      const midX = (x1 + x2) * 0.5;
      const apexY = yBase - archH * 0.75;
      const tag = `"${formatToken(arc.token, 9)}" +${span} early (L${arc.peak_layer})`;
      ctx.shadowBlur = 0;
      ctx.font = '700 9.5px "JetBrains Mono", monospace';
      const tw = ctx.measureText(tag).width + 12;
      ctx.fillStyle = 'rgba(8, 12, 22, 0.92)';
      this.roundRect(ctx, midX - tw * 0.5, apexY - 9, tw, 18, 5);
      ctx.fill();
      ctx.strokeStyle = col;
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = col;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(tag, midX, apexY);
      ctx.restore();
    });

    // 2. Horizontal Timeline Spine
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.18)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(padX, spokenY);
    ctx.lineTo(W - padX, spokenY);
    ctx.stroke();

    // 3. Spoken Word Cards + Silent Inner Monologue Columns Underneath
    for (const st of data.steps) {
      const cx = colCenterX(st.step);
      const x = cx - cardW * 0.5;
      const y = spokenY - 24;
      const h = 48;

      const confCol = st.spoken_prob >= 0.7 ? '#34d399' : st.spoken_prob < 0.4 ? '#fbbf24' : '#38bdf8';
      ctx.fillStyle = 'rgba(14, 21, 37, 0.96)';
      this.roundRect(ctx, x, y, cardW, h, 8);
      ctx.fill();
      ctx.strokeStyle = confCol;
      ctx.lineWidth = 1.6;
      ctx.stroke();

      // Spoken word
      ctx.font = '700 12px "JetBrains Mono", monospace';
      ctx.fillStyle = '#f8fafc';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(formatToken(st.spoken_token, 10), cx, y + 17);

      // Confidence + runner-up
      ctx.font = '500 9.5px "JetBrains Mono", monospace';
      ctx.fillStyle = '#94a3b8';
      ctx.fillText(`${Math.round(st.spoken_prob * 100)}% · ~${formatToken(st.runner_up, 6)}`, cx, y + 34);

      // Silent mid-layer Global Workspace thoughts stacked below
      ctx.font = '600 8.5px "Inter", sans-serif';
      ctx.fillStyle = '#64748b';
      ctx.fillText('SILENT J-SPACE', cx, y + h + 14);

      st.silent_thoughts.slice(0, 4).forEach((th, idx) => {
        const ty = y + h + 26 + idx * 24;
        const isLookahead = lookaheadTargets.has(`${st.step}:${th.token}`);
        const tCol = isLookahead ? '#fbbf24' : getConceptColor(th.token);
        ctx.fillStyle = isLookahead ? 'rgba(251, 191, 36, 0.16)' : 'rgba(12, 18, 32, 0.85)';
        this.roundRect(ctx, x + 2, ty, cardW - 4, 20, 5);
        ctx.fill();
        ctx.strokeStyle = hexToRgba(tCol, isLookahead ? 0.9 : 0.35);
        ctx.lineWidth = isLookahead ? 1.4 : 1;
        ctx.stroke();

        ctx.font = '500 9.5px "JetBrains Mono", monospace';
        ctx.fillStyle = isLookahead ? '#fde68a' : '#cbd5e1';
        ctx.textAlign = 'center';
        ctx.fillText(`${formatToken(th.token, 8)} ${Math.round(th.prob * 100)}%`, cx, ty + 10.5);
      });
    }

    ctx.font = '500 10.5px "Inter", sans-serif';
    ctx.fillStyle = '#64748b';
    ctx.textAlign = 'center';
    ctx.fillText(
      'Overhead arcs reveal words the AI was already holding silently in J-Space BEFORE speaking them',
      W * 0.5,
      H - 54
    );
    ctx.restore();
  }

  /**
   * Interactive 3D Orbitable Algorithmic Manifold ("Helical Number Line & Semantic Geometry"):
   * Drag anywhere to orbit in 3D! Connects sequential number/addition points into a luminous 3D spline
   * colored by accuracy (emerald = correct, crimson = rounding/hallucination).
   */
  private renderManifold(ctx: CanvasRenderingContext2D, W: number, H: number): void {
    const data = this.opts.manifoldData;
    if (!data || data.points.length === 0) {
      ctx.fillStyle = '#94a3b8';
      ctx.font = '500 13px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.fillText('Computing 3D Algorithmic Manifold on GPU…', W * 0.5, H * 0.5);
      return;
    }

    const cx = W * 0.5;
    const cy = H * 0.53;
    const scale = Math.min(W, H) * 0.31;
    const cosY = Math.cos(this.orbitYaw);
    const sinY = Math.sin(this.orbitYaw);
    const cosP = Math.cos(this.orbitPitch);
    const sinP = Math.sin(this.orbitPitch);

    const project = (x: number, y: number, z: number) => {
      // Rotate around Y (yaw), then X (pitch)
      const x1 = x * cosY - z * sinY;
      const z1 = x * sinY + z * cosY;
      const y2 = y * cosP - z1 * sinP;
      const z2 = y * sinP + z1 * cosP;
      const persp = 2.8 / (2.8 - z2 * 0.75);
      return {
        sx: cx + x1 * scale * persp,
        sy: cy - y2 * scale * persp,
        depth: z2,
        persp,
      };
    };

    ctx.save();
    // Summary header
    ctx.font = '500 12px "Inter", sans-serif';
    ctx.fillStyle = '#cbd5e1';
    ctx.textAlign = 'center';
    ctx.fillText(data.summary, cx, 114, W - 80);

    // Subtle 3D coordinate axes
    const origin = project(0, 0, 0);
    const axes: Array<[number, number, number, string, string]> = [
      [1.15, 0, 0, 'PC1', 'rgba(56, 189, 248, 0.35)'],
      [0, 1.15, 0, 'PC2', 'rgba(167, 139, 250, 0.35)'],
      [0, 0, 1.15, 'PC3', 'rgba(52, 211, 153, 0.35)'],
    ];
    for (const [ax, ay, az, lbl, col] of axes) {
      const end = project(ax, ay, az);
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(origin.sx, origin.sy);
      ctx.lineTo(end.sx, end.sy);
      ctx.stroke();
      ctx.font = '600 9.5px "JetBrains Mono", monospace';
      ctx.fillStyle = col;
      ctx.fillText(lbl, end.sx + 6, end.sy);
    }

    const projected = data.points.map((pt, idx) => ({
      pt,
      idx,
      ...project(pt.x, pt.y, pt.z),
    }));

    // Draw connecting 3D spline ribbon for ordered numeric/addition sweeps!
    if (data.sweep_id !== 'countries' && projected.length > 1) {
      ctx.save();
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.55)';
      ctx.lineWidth = 2.4;
      ctx.shadowColor = '#38bdf8';
      ctx.shadowBlur = 10;
      ctx.beginPath();
      projected.forEach((p, i) => {
        if (i === 0) ctx.moveTo(p.sx, p.sy);
        else ctx.lineTo(p.sx, p.sy);
      });
      ctx.stroke();
      ctx.restore();
    }

    // Painter's algorithm: draw back-to-front by depth
    const sorted = [...projected].sort((a, b) => a.depth - b.depth);
    for (const item of sorted) {
      const { pt, sx, sy, persp, idx } = item;
      const col =
        pt.correct === true
          ? '#34d399'
          : pt.correct === false
          ? '#fb7185'
          : getConceptColor(pt.predicted || pt.label);

      const r = Math.max(4, Math.min(10, 6.2 * persp));
      ctx.save();
      ctx.fillStyle = col;
      ctx.shadowColor = col;
      ctx.shadowBlur = 10;
      ctx.beginPath();
      ctx.arc(sx, sy, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;

      // Label every point cleanly (skip slight crowding only if >24 points)
      if (data.points.length <= 20 || idx % 2 === 0 || pt.correct === false) {
        const tag =
          data.sweep_id === 'numbers'
            ? pt.label
            : `${pt.label}→${formatToken(pt.predicted, 6)}`;
        ctx.font = '600 10px "JetBrains Mono", monospace';
        ctx.fillStyle = pt.correct === false ? '#fda4af' : '#e2e8f0';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(tag, sx + r + 5, sy);
      }
      ctx.restore();
    }

    ctx.font = '500 10.5px "Inter", sans-serif';
    ctx.fillStyle = '#64748b';
    ctx.textAlign = 'center';
    ctx.fillText(
      'Drag anywhere to orbit in 3D · Emerald = Correct Answer · Crimson = Hallucination / Rounding Error',
      cx,
      H - 54
    );
    ctx.restore();
  }

  /**
   * 2D J-Space Global Workspace Constellation:
   * Visualizes the residual vector trajectory (L0 -> L_last) moving through the top-2 SVD plane
   * of J-space alongside projected concept anchors, showing physical deflection under interventions!
   */
  private renderJSpaceGeometry(ctx: CanvasRenderingContext2D, W: number, H: number): void {
    if (!this.trace?.geometry) return;
    const geom = this.trace.geometry;
    const cx = W * 0.5;
    const cy = H * 0.52;
    const radius = Math.min(W, H) * 0.34;
    const toScreen = (x: number, y: number) => ({ sx: cx + x * radius, sy: cy - y * radius });

    // 1. Concentric polar radar rings & axes
    ctx.save();
    for (const rFrac of [0.33, 0.66, 1.0]) {
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.09)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(cx, cy, radius * rFrac, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
    ctx.beginPath();
    ctx.moveTo(cx - radius * 1.12, cy);
    ctx.lineTo(cx + radius * 1.12, cy);
    ctx.moveTo(cx, cy - radius * 1.12);
    ctx.lineTo(cx, cy + radius * 1.12);
    ctx.stroke();

    // Title & variance explained
    const v0 = Math.round((geom.variance_explained[0] ?? 0) * 100);
    const v1 = Math.round((geom.variance_explained[1] ?? 0) * 100);
    ctx.fillStyle = '#94a3b8';
    ctx.font = '600 11px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.fillText(
      `J-SPACE 2D CONSTELLATION · pos t=${geom.pos} ("${formatToken(this.trace.tokens[geom.pos] ?? '', 10)}") · PC1 ${v0}% / PC2 ${v1}%`,
      cx,
      cy - radius - 26
    );

    // 2. Projected Concept Anchors (vocabulary cone directions)
    for (const a of geom.anchors) {
      const { sx, sy } = toScreen(a.x, a.y);
      const col = getConceptColor(a.token);

      // Subtle ray from origin to concept cone
      ctx.strokeStyle = hexToRgba(col, 0.16);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(sx, sy);
      ctx.stroke();

      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(sx, sy, 4.5, 0, Math.PI * 2);
      ctx.fill();

      ctx.font = '600 11px "JetBrains Mono", monospace';
      ctx.fillStyle = '#e2e8f0';
      ctx.textAlign = sx >= cx ? 'left' : 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(formatToken(a.token, 12), sx + (sx >= cx ? 9 : -9), sy);
    }

    const hasInt = this.opts.interventions.some((i) => i.enabled);

    // 3. Baseline trajectory (ghosted dashed curve when intervened, primary when baseline)
    if (geom.baseline_path.length > 1) {
      ctx.save();
      ctx.strokeStyle = hasInt ? 'rgba(148, 163, 184, 0.45)' : '#38bdf8';
      ctx.lineWidth = hasInt ? 2 : 3;
      if (hasInt) ctx.setLineDash([5, 4]);
      ctx.beginPath();
      geom.baseline_path.forEach((pt, idx) => {
        const { sx, sy } = toScreen(pt.x, pt.y);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();
      ctx.restore();
    }

    // 4. Active / Intervened trajectory comet
    const path = hasInt ? geom.intervened_path : geom.baseline_path;
    if (path.length > 1) {
      ctx.save();
      ctx.strokeStyle = hasInt ? '#34d399' : '#38bdf8';
      ctx.lineWidth = 3;
      ctx.shadowColor = hasInt ? '#34d399' : '#38bdf8';
      ctx.shadowBlur = 12;
      ctx.beginPath();
      path.forEach((pt, idx) => {
        const { sx, sy } = toScreen(pt.x, pt.y);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();
      ctx.restore();

      // Layer milestone dots + deflection connectors
      const activeL = this.opts.scanLayer ?? this.opts.selectedCell?.layer ?? path.length - 1;
      path.forEach((pt, idx) => {
        const { sx, sy } = toScreen(pt.x, pt.y);
        if (hasInt && geom.baseline_path[idx]) {
          const bp = toScreen(geom.baseline_path[idx].x, geom.baseline_path[idx].y);
          const dist = Math.hypot(sx - bp.sx, sy - bp.sy);
          if (dist > 6) {
            ctx.strokeStyle = 'rgba(52, 211, 153, 0.3)';
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(bp.sx, bp.sy);
            ctx.lineTo(sx, sy);
            ctx.stroke();
          }
        }

        const isSel = pt.layer === activeL;
        const isEnd = idx === path.length - 1;
        const r = isSel ? 7 : isEnd ? 6 : idx % 4 === 0 ? 3.5 : 2;
        ctx.fillStyle = isSel ? '#f472b6' : isEnd ? (hasInt ? '#34d399' : '#38bdf8') : '#e2e8f0';
        ctx.beginPath();
        ctx.arc(sx, sy, r, 0, Math.PI * 2);
        ctx.fill();

        if (isSel || isEnd || idx === 0) {
          ctx.font = '700 10px "JetBrains Mono", monospace';
          ctx.fillStyle = isSel ? '#f9a8d4' : '#f1f5f9';
          ctx.textAlign = 'left';
          ctx.fillText(
            `L${pt.layer} (${formatToken(pt.top_token, 8)})`,
            sx + 10,
            sy - 4
          );
        }
      });

      // Animated pulse traveling along the thought trajectory from L0 -> L_last
      const fIdx = this.animPhase * (path.length - 1);
      const i0 = Math.floor(fIdx);
      const i1 = Math.min(path.length - 1, i0 + 1);
      const t = fIdx - i0;
      const p0 = toScreen(path[i0].x, path[i0].y);
      const p1 = toScreen(path[i1].x, path[i1].y);
      const px = p0.sx + (p1.sx - p0.sx) * t;
      const py = p0.sy + (p1.sy - p0.sy) * t;
      ctx.fillStyle = '#fff';
      ctx.shadowColor = hasInt ? '#34d399' : '#38bdf8';
      ctx.shadowBlur = 14;
      ctx.beginPath();
      ctx.arc(px, py, 4.5, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.restore();
  }

  private renderStreamgraphRivers(
    ctx: CanvasRenderingContext2D,
    nL: number,
    nP: number,
    hasInterventions: boolean
  ): void {
    if (!this.trace) return;
    const maxBandW = this.cellW - 22;
    const isolated = this.opts.isolatedConcept;

    for (let p = 0; p < nP; p++) {
      const cx = this.posToX(p);
      const layerStacks: Array<Map<string, { x0: number; x1: number; score: TokenScore }>> = [];

      for (let l = 0; l < nL; l++) {
        const dist = this.getBlendedDistribution(this.trace.cells[l][p], 4);
        const totalProb = dist.reduce((s, d) => s + d.prob, 0);
        const rowWidth = Math.min(maxBandW, Math.max(10, totalProb * maxBandW * 1.15));
        let cursor = cx - rowWidth * 0.5;
        const m = new Map<string, { x0: number; x1: number; score: TokenScore }>();

        for (const item of dist) {
          const share = totalProb > 1e-5 ? item.prob / totalProb : 0;
          const w = rowWidth * share;
          if (w >= 1.2) {
            m.set(item.token, { x0: cursor, x1: cursor + w, score: item });
            cursor += w;
          }
        }
        layerStacks.push(m);
      }

      for (let l = 0; l < nL - 1; l++) {
        const y1 = this.layerToY(l);
        const y2 = this.layerToY(l + 1);
        const midY = (y1 + y2) * 0.5;
        const curMap = layerStacks[l];
        const nxtMap = layerStacks[l + 1];

        const tokens = new Set<string>([...curMap.keys(), ...nxtMap.keys()]);
        for (const tok of tokens) {
          const a = curMap.get(tok);
          const b = nxtMap.get(tok);
          if (!a && !b) continue;

          const isFocus = !isolated || isolated === tok;
          const baseCol = getConceptColor(tok);
          const dp = ((a?.score.delta_prob ?? 0) + (b?.score.delta_prob ?? 0)) * 0.5;
          const probAvg = ((a?.score.prob ?? 0) + (b?.score.prob ?? 0)) * 0.5;
          const alpha = isFocus ? Math.min(0.62, 0.16 + probAvg * 0.72) : 0.04;

          let fillStyle = hexToRgba(baseCol, alpha);
          if (this.opts.showDiff && hasInterventions && Math.abs(dp) > 0.03) {
            fillStyle = deltaColor(dp, Math.min(0.72, alpha + 0.2));
          }

          const ax0 = a ? a.x0 : (b!.x0 + b!.x1) * 0.5;
          const ax1 = a ? a.x1 : (b!.x0 + b!.x1) * 0.5;
          const bx0 = b ? b.x0 : (a!.x0 + a!.x1) * 0.5;
          const bx1 = b ? b.x1 : (a!.x0 + a!.x1) * 0.5;

          ctx.fillStyle = fillStyle;
          ctx.beginPath();
          ctx.moveTo(ax0, y1);
          ctx.bezierCurveTo(ax0, midY, bx0, midY, bx0, y2);
          ctx.lineTo(bx1, y2);
          ctx.bezierCurveTo(bx1, midY, ax1, midY, ax1, y1);
          ctx.closePath();
          ctx.fill();

          if (isFocus && probAvg > 0.18) {
            ctx.strokeStyle = hexToRgba(baseCol, Math.min(0.75, alpha + 0.25));
            ctx.lineWidth = 0.8;
            ctx.stroke();
          }
        }
      }
    }
  }

  private renderVerticalRibbons(ctx: CanvasRenderingContext2D, hasInterventions: boolean): void {
    if (!this.trace) return;
    const morphStrength = 0.25 + 0.75 * this.opts.lensMorph;
    const conceptOffsets = new Map<string, number>();
    this.trace.tracked_concepts.forEach((c, idx) => {
      conceptOffsets.set(c, ((idx % 5) - 2) * 12);
    });

    for (const edge of this.trace.flow_edges) {
      if (edge.kind !== 'vertical') continue;
      const isolated = this.opts.isolatedConcept;
      const isFocus = !isolated || isolated === edge.token;
      const offset = conceptOffsets.get(edge.token) ?? 0;

      const x1 = this.posToX(edge.from_pos) + offset;
      const y1 = this.layerToY(edge.from_layer);
      const x2 = this.posToX(edge.to_pos) + offset;
      const y2 = this.layerToY(edge.to_layer);

      const baseColor = getConceptColor(edge.token);
      const alphaBase = Math.min(0.85, Math.max(0.14, edge.weight * 1.45)) * morphStrength;
      const alpha = isFocus ? alphaBase : alphaBase * 0.08;
      const lineW = Math.max(1.3, Math.min(9, edge.weight * 13)) * (isFocus ? 1 : 0.6);

      let strokeColor = hexToRgba(baseColor, alpha);
      if (this.opts.showDiff && hasInterventions && Math.abs(edge.delta_weight) > 0.035) {
        strokeColor = deltaColor(edge.delta_weight, Math.min(0.92, alpha + 0.25));
      }

      ctx.save();
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = lineW;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      const midY = (y1 + y2) * 0.5;
      ctx.bezierCurveTo(x1, midY, x2, midY, x2, y2);
      ctx.stroke();
      ctx.restore();
    }
  }

  private renderAttentionRivers(
    ctx: CanvasRenderingContext2D,
    focusCell: { layer: number; pos: number } | null
  ): void {
    if (!this.trace) return;
    const nL = this.trace.num_layers;

    for (const edge of this.trace.attn_edges) {
      if (edge.layer >= nL - 1) continue;
      const isIncoming =
        focusCell !== null &&
        edge.to_pos === focusCell.pos &&
        (edge.layer === focusCell.layer || edge.layer + 1 === focusCell.layer);
      const isOutgoing =
        focusCell !== null &&
        edge.from_pos === focusCell.pos &&
        edge.layer === focusCell.layer;

      if (!isIncoming && !isOutgoing && edge.causal_weight < 0.18) continue;

      const x1 = this.posToX(edge.from_pos);
      const y1 = this.layerToY(edge.layer);
      const x2 = this.posToX(edge.to_pos);
      const y2 = this.layerToY(edge.layer + 1);

      let color: string;
      let lw: number;
      if (isIncoming) {
        color = `rgba(56, 189, 248, ${Math.min(0.95, 0.45 + edge.weight * 0.9)})`;
        lw = Math.max(1.8, Math.min(5.5, edge.weight * 8));
      } else if (isOutgoing) {
        color = `rgba(251, 191, 36, ${Math.min(0.95, 0.45 + edge.weight * 0.9)})`;
        lw = Math.max(1.8, Math.min(5.5, edge.weight * 8));
      } else {
        const dim = focusCell ? 0.14 : 0.34;
        color = `rgba(125, 211, 252, ${Math.min(dim, edge.causal_weight * dim * 1.4)})`;
        lw = Math.max(1.0, Math.min(3.5, edge.causal_weight * 4.5));
      }

      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.lineCap = 'round';
      if (isIncoming || isOutgoing) {
        ctx.shadowColor = isIncoming ? '#38bdf8' : '#fbbf24';
        ctx.shadowBlur = 10;
        ctx.setLineDash([6, 4]);
        ctx.lineDashOffset = -this.animPhase * 42;
      }

      const dx = x2 - x1;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.bezierCurveTo(x1 + dx * 0.48, y1 - 8, x2 - dx * 0.25, y2 + 12, x2, y2);
      ctx.stroke();
      ctx.restore();
    }
  }

  private renderCellLabels(ctx: CanvasRenderingContext2D, nL: number, nP: number): void {
    if (!this.trace) return;
    ctx.font = '500 10px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    const isolated = this.opts.isolatedConcept;
    for (let l = 0; l < nL; l++) {
      for (let p = 0; p < nP; p++) {
        const cell = this.trace.cells[l][p];
        const dist = this.getBlendedDistribution(cell, 4);
        let displayTok = dist[0];
        if (!displayTok) continue;

        if (isolated) {
          const match = cell.jlens_top.find((t) => t.token === isolated);
          if (!match || match.prob < 0.035) continue;
          displayTok = match;
        }

        const minProb = this.opts.viewMode === 'rivers' ? 0.06 : 0.04;
        if (displayTok.prob < minProb && l !== nL - 1) continue;

        const cx = this.posToX(p);
        const cy = this.layerToY(l);
        const color = getConceptColor(displayTok.token);
        const label = formatToken(displayTok.token, 9);

        const pillW = Math.min(this.cellW - 14, Math.max(34, label.length * 6.5 + 14));
        const pillH = 16;
        ctx.fillStyle = 'rgba(7, 10, 18, 0.82)';
        this.roundRect(ctx, cx - pillW * 0.5, cy - pillH * 0.5, pillW, pillH, 4);
        ctx.fill();

        ctx.strokeStyle = hexToRgba(color, Math.min(0.88, 0.28 + displayTok.prob * 0.9));
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.fillStyle = '#f1f5f9';
        ctx.fillText(label, cx, cy + 0.5);
      }
    }
  }

  private roundRect(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    w: number,
    h: number,
    r: number
  ): void {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }
}
