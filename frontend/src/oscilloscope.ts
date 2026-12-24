import { formatToken, getConceptColor, hexToRgba } from './colors';
import type { TraceResult } from './types';

export interface OscilloscopeCallbacks {
  onHoverLayer: (layer: number | null) => void;
  onSelectLayer: (layer: number) => void;
}

/**
 * Interactive Concept Trajectory Oscilloscope:
 * Plots smooth layer-by-layer probability curves (L0..L_last) for the top 5 competing
 * concepts at the selected token position, synchronized with the main Flow Canvas!
 */
export class TrajectoryOscilloscope {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private trace: TraceResult | null = null;
  private pos = 0;
  private selectedLayer = 0;
  private hoveredLayer: number | null = null;
  private lensMorph = 1.0;
  private callbacks: OscilloscopeCallbacks;

  private readonly padL = 44;
  private readonly padR = 128;
  private readonly padT = 18;
  private readonly padB = 22;

  constructor(canvas: HTMLCanvasElement, callbacks: OscilloscopeCallbacks) {
    this.canvas = canvas;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Oscilloscope 2D context failed');
    this.ctx = ctx;
    this.callbacks = callbacks;

    window.addEventListener('resize', () => {
      this.resize();
      this.render();
    });

    this.canvas.addEventListener('mousemove', (e) => {
      const layer = this.hitLayer(e.clientX);
      if (layer !== this.hoveredLayer) {
        this.hoveredLayer = layer;
        this.callbacks.onHoverLayer(layer);
        this.render();
      }
    });

    this.canvas.addEventListener('mouseleave', () => {
      if (this.hoveredLayer !== null) {
        this.hoveredLayer = null;
        this.callbacks.onHoverLayer(null);
        this.render();
      }
    });

    this.canvas.addEventListener('click', (e) => {
      const layer = this.hitLayer(e.clientX);
      if (layer !== null) {
        this.selectedLayer = layer;
        this.callbacks.onSelectLayer(layer);
        this.render();
      }
    });

    this.resize();
  }

  public resize(): void {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.max(1, Math.floor(rect.width * dpr));
    this.canvas.height = Math.max(1, Math.floor(rect.height * dpr));
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  public update(trace: TraceResult | null, pos: number, selectedLayer: number, lensMorph: number): void {
    this.trace = trace;
    this.pos = pos;
    this.selectedLayer = selectedLayer;
    this.lensMorph = lensMorph;
    this.resize();
    this.render();
  }

  private hitLayer(clientX: number): number | null {
    if (!this.trace) return null;
    const rect = this.canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const plotW = Math.max(1, rect.width - this.padL - this.padR);
    if (x < this.padL || x > this.padL + plotW) return null;
    const frac = (x - this.padL) / plotW;
    return Math.max(0, Math.min(this.trace.num_layers - 1, Math.round(frac * (this.trace.num_layers - 1))));
  }

  public render(): void {
    const ctx = this.ctx;
    const rect = this.canvas.getBoundingClientRect();
    const W = rect.width;
    const H = rect.height;
    ctx.clearRect(0, 0, W, H);
    if (!this.trace || W < 40 || H < 40) return;

    const nL = this.trace.num_layers;
    const pos = Math.max(0, Math.min(this.trace.tokens.length - 1, this.pos));
    const plotW = Math.max(10, W - this.padL - this.padR);
    const plotH = Math.max(10, H - this.padT - this.padB);

    // Pick top 5 concepts across all layers at `pos`
    const scoreMap = new Map<string, number>();
    for (let l = 0; l < nL; l++) {
      const cell = this.trace.cells[l][pos];
      const list = this.lensMorph >= 0.5 ? cell.jlens_top : cell.logit_top;
      for (const t of list.slice(0, 4)) {
        if (!t.token.trim()) continue;
        scoreMap.set(t.token, (scoreMap.get(t.token) ?? 0) + t.prob * (0.5 + l / nL));
      }
    }
    const topConcepts = Array.from(scoreMap.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 5)
      .map(([tok]) => tok);

    // Compute per-layer probabilities & max Y scale
    const series = topConcepts.map((tok) => {
      const vals: number[] = [];
      const baseVals: number[] = [];
      for (let l = 0; l < nL; l++) {
        const cell = this.trace!.cells[l][pos];
        const list = this.lensMorph >= 0.5 ? cell.jlens_top : cell.logit_top;
        const found = list.find((t) => t.token === tok);
        const p = found ? found.prob : 0;
        const bp = found ? Math.max(0, found.prob - found.delta_prob) : 0;
        vals.push(p);
        baseVals.push(bp);
      }
      return { token: tok, vals, baseVals };
    });

    const maxProb = Math.max(
      0.25,
      ...series.flatMap((s) => [...s.vals, ...s.baseVals])
    );

    const xOf = (l: number) => this.padL + (l / Math.max(1, nL - 1)) * plotW;
    const yOf = (p: number) => this.padT + plotH - (p / maxProb) * plotH;

    // Horizontal gridlines
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.1)';
    ctx.lineWidth = 1;
    ctx.font = '500 9.5px "JetBrains Mono", monospace';
    ctx.fillStyle = '#64748b';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const frac of [0, 0.5, 1]) {
      const y = this.padT + plotH * (1 - frac);
      ctx.beginPath();
      ctx.moveTo(this.padL, y);
      ctx.lineTo(this.padL + plotW, y);
      ctx.stroke();
      ctx.fillText(`${Math.round(maxProb * frac * 100)}%`, this.padL - 6, y);
    }

    // X-axis layer ticks
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const step = Math.max(1, Math.floor(nL / 8));
    for (let l = 0; l < nL; l += step) {
      ctx.fillText(`L${l}`, xOf(l), this.padT + plotH + 5);
    }
    ctx.fillText(`L${nL - 1}`, xOf(nL - 1), this.padT + plotH + 5);

    // Draw curves (baseline dashed if interventions active, solid intervened)
    const hasInt = this.trace.active_interventions.length > 0;
    for (const s of series) {
      const col = getConceptColor(s.token);

      if (hasInt) {
        ctx.save();
        ctx.strokeStyle = hexToRgba(col, 0.35);
        ctx.lineWidth = 1.2;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        s.baseVals.forEach((v, l) => {
          const x = xOf(l);
          const y = yOf(v);
          if (l === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.restore();
      }

      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = 2;
      ctx.beginPath();
      s.vals.forEach((v, l) => {
        const x = xOf(l);
        const y = yOf(v);
        if (l === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    }

    // Selected layer & hovered scanline
    const drawVLine = (l: number, color: string, dashed: boolean) => {
      const x = xOf(l);
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.4;
      if (dashed) ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(x, this.padT);
      ctx.lineTo(x, this.padT + plotH);
      ctx.stroke();
      ctx.restore();
    };
    drawVLine(this.selectedLayer, 'rgba(56, 189, 248, 0.7)', false);
    if (this.hoveredLayer !== null) {
      drawVLine(this.hoveredLayer, 'rgba(244, 114, 182, 0.85)', true);
    }

    // Right-side live legend at active layer
    const activeL = this.hoveredLayer ?? this.selectedLayer;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    const legX = this.padL + plotW + 12;
    ctx.fillStyle = '#94a3b8';
    ctx.font = '600 9.5px "JetBrains Mono", monospace';
    ctx.fillText(`t=${pos} "${formatToken(this.trace.tokens[pos], 7)}" · L${activeL}`, legX, this.padT + 4);

    series.forEach((s, idx) => {
      const y = this.padT + 22 + idx * 17;
      const col = getConceptColor(s.token);
      ctx.fillStyle = col;
      ctx.fillRect(legX, y - 3.5, 7, 7);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '500 10px "JetBrains Mono", monospace';
      const val = Math.round((s.vals[activeL] ?? 0) * 100);
      ctx.fillText(`${formatToken(s.token, 8)} ${val}%`, legX + 11, y);
    });
  }
}
