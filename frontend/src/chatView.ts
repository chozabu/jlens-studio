import { fetchSectionMindMap, sendChatXRay } from './api';
import { formatToken } from './colors';
import type { ChatMessage, ChatTokenXRay, InterventionPin, MindMapGraph } from './types';

export interface ChatTurn {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  formattedPrompt?: string;
  tokens?: ChatTokenXRay[];
  selectedIdx?: number | null;
  sectionStart?: number | null;
  sectionEnd?: number | null;
}

export interface ChatViewCallbacks {
  getUseLiveModel: () => boolean;
  getInterventions: () => InterventionPin[];
  onInspectWordInLab: (promptUpToWord: string, targetToken: string) => void;
  onShowSectionMindMap: (mindMap: MindMapGraph, sectionText: string) => void;
}

function esc(s: string): string {
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export class ChatXRayView {
  private root: HTMLElement;
  private cb: ChatViewCallbacks;
  private turns: ChatTurn[] = [];
  private showHeatmap = true;
  private busy = false;
  private sectionBusy = false;

  constructor(root: HTMLElement, cb: ChatViewCallbacks) {
    this.root = root;
    this.cb = cb;
    this.render();
  }

  public setVisible(visible: boolean): void {
    this.root.classList.toggle('visible', visible);
    if (visible) this.render();
  }

  public isVisible(): boolean {
    return this.root.classList.contains('visible');
  }

  private getHistoryMessages(upToTurnIndex?: number): ChatMessage[] {
    const slice = upToTurnIndex === undefined ? this.turns : this.turns.slice(0, upToTurnIndex);
    return [
      { role: 'system', content: 'You are a helpful, clear, concise assistant.' },
      ...slice.map((t) => ({ role: t.role, content: t.content })),
    ];
  }

  private async handleSend(userText: string): Promise<void> {
    if (!userText.trim() || this.busy) return;
    this.busy = true;
    this.turns.push({
      id: 'u_' + Date.now(),
      role: 'user',
      content: userText.trim(),
    });
    this.render();

    try {
      const res = await sendChatXRay({
        messages: this.getHistoryMessages(),
        max_new_tokens: 90,
        temperature: 0.0,
        interventions: this.cb.getInterventions(),
        use_live_model: this.cb.getUseLiveModel(),
      });
      this.turns.push({
        id: 'a_' + Date.now(),
        role: 'assistant',
        content: res.reply_text,
        formattedPrompt: res.formatted_prompt,
        tokens: res.tokens,
        selectedIdx: null,
        sectionStart: null,
        sectionEnd: null,
      });
    } catch (err: any) {
      this.turns.push({
        id: 'e_' + Date.now(),
        role: 'assistant',
        content: `Error: ${err.message}`,
      });
    } finally {
      this.busy = false;
      this.render();
      const box = this.root.querySelector('.chat-messages');
      if (box) box.scrollTop = box.scrollHeight;
    }
  }

  private async handleForkWithRunnerUp(turnIdx: number, tokIdx: number): Promise<void> {
    const turn = this.turns[turnIdx];
    if (!turn || !turn.tokens || this.busy) return;
    const targetTok = turn.tokens[tokIdx];
    if (!targetTok) return;

    const prefix =
      turn.tokens
        .slice(0, tokIdx)
        .map((t) => t.token)
        .join('') + targetTok.runner_up;

    this.busy = true;
    // Truncate conversation right before this assistant reply and regenerate from the forked word!
    this.turns = this.turns.slice(0, turnIdx);
    this.render();

    try {
      const res = await sendChatXRay({
        messages: this.getHistoryMessages(),
        max_new_tokens: 90,
        temperature: 0.0,
        force_prefix: prefix,
        interventions: this.cb.getInterventions(),
        use_live_model: this.cb.getUseLiveModel(),
      });
      this.turns.push({
        id: 'a_' + Date.now(),
        role: 'assistant',
        content: res.reply_text,
        formattedPrompt: res.formatted_prompt,
        tokens: res.tokens,
        selectedIdx: tokIdx,
      });
    } catch (err: any) {
      this.turns.push({ id: 'e_' + Date.now(), role: 'assistant', content: `Fork error: ${err.message}` });
    } finally {
      this.busy = false;
      this.render();
    }
  }

  private async handleSectionMindMap(turn: ChatTurn, startIdx: number, endIdx: number): Promise<void> {
    if (!turn.tokens || !turn.formattedPrompt || this.sectionBusy) return;
    this.sectionBusy = true;
    this.render();
    try {
      const res = await fetchSectionMindMap({
        formatted_prompt: turn.formattedPrompt,
        reply_tokens: turn.tokens,
        start_idx: startIdx,
        end_idx: endIdx,
        use_live_model: this.cb.getUseLiveModel(),
      });
      this.cb.onShowSectionMindMap(res.mind_map, res.section_text);
    } catch (err) {
      console.error(err);
    } finally {
      this.sectionBusy = false;
      this.render();
    }
  }

  public render(): void {
    this.root.innerHTML = `
      <div class="chat-header">
        <div style="display:flex;align-items:center;gap:10px">
          <strong style="font-size:13px">💬 Conversation X-Ray</strong>
          <span style="font-size:11px;color:var(--text-1)">Click any word to inspect/fork · Shift+Click a second word to Mind Map a section</span>
        </div>
        <div style="display:flex;align-items:center;gap:6px">
          <button class="toggle-chip ${this.showHeatmap ? 'diff-on' : ''}" id="chat-heat-btn">Confidence Heatmap</button>
          <button class="btn btn-sm" id="chat-clear-btn">New Chat</button>
        </div>
      </div>

      <div class="chat-messages">
        ${
          this.turns.length === 0
            ? `<div class="note-box" style="margin-top:24px;text-align:center;padding:22px">
                 <div style="font-size:15px;font-weight:700;color:var(--text-0);margin-bottom:6px">Chat normally — with full J-Space X-Ray on every word</div>
                 <div style="color:var(--text-1);margin-bottom:14px">
                   Every assistant word records its confidence, unspoken mid-layer J-space thoughts, and what it almost said.<br/>
                   Click any word to X-Ray or <strong>Fork with Runner-Up</strong>, or highlight any section for a <strong>Section Mind Map</strong>!
                 </div>
                 <div style="display:flex;gap:8px;justify-content:center;flex-wrap:wrap">
                   <button class="btn btn-sm" data-quick-chat="Why is the sky blue? Explain in two sentences.">Try: Why is the sky blue?</button>
                   <button class="btn btn-sm" data-quick-chat="What is the currency of the country shaped like a boot, and why?">Try: Country shaped like a boot</button>
                   <button class="btn btn-sm" data-quick-chat="Write a 2-line rhyming poem about a midnight ocean.">Try: Midnight ocean rhyme</button>
                 </div>
               </div>`
            : this.turns
                .map((turn, tIdx) => {
                  if (turn.role === 'user') {
                    return `<div class="chat-bubble user">${esc(turn.content)}</div>`;
                  }
                  if (!turn.tokens || turn.tokens.length === 0) {
                    return `<div class="chat-bubble assistant">${esc(turn.content)}</div>`;
                  }

                  const s0 = turn.sectionStart ?? null;
                  const s1 = turn.sectionEnd ?? null;
                  const hasSection = s0 !== null && s1 !== null;
                  const minS = hasSection ? Math.min(s0, s1) : -1;
                  const maxS = hasSection ? Math.max(s0, s1) : -1;

                  const tokensHtml = turn.tokens
                    .map((tk) => {
                      const confCls = this.showHeatmap
                        ? tk.prob >= 0.72
                          ? 'xray-high'
                          : tk.prob < 0.38
                          ? 'xray-low'
                          : 'xray-mid'
                        : '';
                      const selCls = turn.selectedIdx === tk.index ? 'selected' : '';
                      const secCls = hasSection && tk.index >= minS && tk.index <= maxS ? 'in-section' : '';
                      const tip = `Said "${formatToken(tk.token, 14)}" (${Math.round(tk.prob * 100)}%) · Almost said "${formatToken(tk.runner_up, 14)}" (${Math.round(tk.runner_up_prob * 100)}%) · Silent J-space: ${tk.silent_thoughts.join(', ') || '—'}`;
                      return `<span class="chat-tok ${confCls} ${selCls} ${secCls}" data-tidx="${tIdx}" data-kidx="${tk.index}" title="${esc(tip)}">${esc(tk.token).replace(/\n/g, '<br/>')}</span>`;
                    })
                    .join('');

                  const selTok = turn.selectedIdx != null ? turn.tokens[turn.selectedIdx] : null;
                  const wordCardHtml = selTok
                    ? `<div class="chat-word-card">
                         <div style="display:flex;justify-content:space-between;align-items:center">
                           <span>Word #${selTok.index + 1}: <strong style="color:#38bdf8">"${esc(formatToken(selTok.token, 16))}"</strong> (${Math.round(selTok.prob * 100)}% sure · H=${selTok.entropy})</span>
                           <span style="color:#fbbf24">Almost said: <strong>"${esc(formatToken(selTok.runner_up, 14))}"</strong> (${Math.round(selTok.runner_up_prob * 100)}%)</span>
                         </div>
                         <div style="color:#c4b5fd">Silent mid-layer J-Space thoughts: <strong>${esc(selTok.silent_thoughts.join(' · ') || '—')}</strong></div>
                         <div style="display:flex;gap:6px;flex-wrap:wrap">
                           <button class="btn btn-sm btn-primary" data-xray-lab="${tIdx}:${selTok.index}">🔬 Deep X-Ray in Lab</button>
                           <button class="btn btn-sm btn-amber" data-fork-ru="${tIdx}:${selTok.index}">⇄ Fork with "${esc(formatToken(selTok.runner_up, 10))}"</button>
                         </div>
                       </div>`
                    : '';

                  return `
                    <div class="chat-bubble assistant">
                      <div>${tokensHtml}</div>
                      ${wordCardHtml}
                      <div class="chat-msg-footer">
                        <span>${turn.tokens.length} tokens · ${hasSection ? `Selected tokens #${minS + 1}–#${maxS + 1}` : 'Click a word to X-Ray, Shift+Click another to select a section'}</span>
                        <div style="display:flex;gap:6px">
                          ${
                            hasSection
                              ? `<button class="btn btn-sm btn-primary" data-sec-mm="${tIdx}:${minS}:${maxS}">${this.sectionBusy ? 'Building…' : '🧠 Mind Map Selected Section'}</button>`
                              : `<button class="btn btn-sm" data-sec-mm="${tIdx}:0:${turn.tokens.length - 1}">${this.sectionBusy ? 'Building…' : '🧠 Mind Map Whole Reply'}</button>`
                          }
                        </div>
                      </div>
                    </div>
                  `;
                })
                .join('')
        }
        ${this.busy ? `<div class="note-box">Thinking &amp; recording per-word J-Space X-Ray…</div>` : ''}
      </div>

      <form class="chat-composer" id="chat-form">
        <input id="chat-input" class="prompt-input" placeholder="Ask anything — hover or click any word in the reply to X-Ray its mind…" autocomplete="off" />
        <button type="submit" class="btn btn-primary" ${this.busy ? 'disabled' : ''}>Send</button>
      </form>
    `;

    this.root.querySelector('#chat-heat-btn')?.addEventListener('click', () => {
      this.showHeatmap = !this.showHeatmap;
      this.render();
    });

    this.root.querySelector('#chat-clear-btn')?.addEventListener('click', () => {
      this.turns = [];
      this.render();
    });

    this.root.querySelectorAll<HTMLButtonElement>('[data-quick-chat]').forEach((btn) => {
      btn.addEventListener('click', () => this.handleSend(btn.dataset.quickChat!));
    });

    this.root.querySelector('#chat-form')?.addEventListener('submit', (e) => {
      e.preventDefault();
      const inp = this.root.querySelector('#chat-input') as HTMLInputElement;
      const val = inp.value;
      inp.value = '';
      this.handleSend(val);
    });

    this.root.querySelectorAll<HTMLElement>('.chat-tok').forEach((el) => {
      el.addEventListener('click', (e) => {
        const tIdx = Number(el.dataset.tidx);
        const kIdx = Number(el.dataset.kidx);
        const turn = this.turns[tIdx];
        if (!turn) return;
        if (e.shiftKey && turn.selectedIdx != null) {
          turn.sectionStart = turn.selectedIdx;
          turn.sectionEnd = kIdx;
        } else {
          turn.selectedIdx = kIdx;
          turn.sectionStart = null;
          turn.sectionEnd = null;
        }
        this.render();
      });
    });

    this.root.querySelectorAll<HTMLButtonElement>('[data-xray-lab]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const [tStr, kStr] = btn.dataset.xrayLab!.split(':');
        const turn = this.turns[Number(tStr)];
        const kIdx = Number(kStr);
        if (!turn || !turn.tokens || !turn.formattedPrompt) return;
        const prefix = turn.tokens.slice(0, kIdx).map((t) => t.token).join('');
        this.cb.onInspectWordInLab(turn.formattedPrompt + prefix, turn.tokens[kIdx].token);
      });
    });

    this.root.querySelectorAll<HTMLButtonElement>('[data-fork-ru]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const [tStr, kStr] = btn.dataset.forkRu!.split(':');
        this.handleForkWithRunnerUp(Number(tStr), Number(kStr));
      });
    });

    this.root.querySelectorAll<HTMLButtonElement>('[data-sec-mm]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const [tStr, s0Str, s1Str] = btn.dataset.secMm!.split(':');
        const turn = this.turns[Number(tStr)];
        if (turn) this.handleSectionMindMap(turn, Number(s0Str), Number(s1Str));
      });
    });
  }
}
