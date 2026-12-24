// High-contrast, perceptually distinct neon-on-obsidian concept palette
const CONCEPT_PALETTE = [
  '#38bdf8', // sky
  '#f472b6', // pink
  '#a78bfa', // violet
  '#34d399', // emerald
  '#fbbf24', // amber
  '#fb7185', // rose
  '#2dd4bf', // teal
  '#818cf8', // indigo
  '#fb923c', // orange
  '#4ade80', // green
  '#e879f9', // fuchsia
  '#60a5fa', // blue
  '#facc15', // yellow
  '#22d3ee', // cyan
];

const colorCache = new Map<string, string>();

export function resetConceptColors(concepts: string[]): void {
  colorCache.clear();
  concepts.forEach((c, idx) => {
    colorCache.set(c, CONCEPT_PALETTE[idx % CONCEPT_PALETTE.length]);
  });
}

export function getConceptColor(token: string): string {
  const existing = colorCache.get(token);
  if (existing) return existing;
  // Deterministic hash fallback
  let h = 0;
  for (let i = 0; i < token.length; i++) {
    h = (h * 31 + token.charCodeAt(i)) | 0;
  }
  const color = CONCEPT_PALETTE[Math.abs(h) % CONCEPT_PALETTE.length];
  colorCache.set(token, color);
  return color;
}

export function hexToRgba(hex: string, alpha: number): string {
  const clean = hex.replace('#', '');
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

export function deltaColor(delta: number, alpha = 1): string {
  if (delta >= 0) {
    return `rgba(52, 211, 153, ${alpha})`; // emerald surge
  }
  return `rgba(251, 113, 133, ${alpha})`; // crimson suppression
}

export function pinModeColor(mode: string): string {
  switch (mode) {
    case 'boost':
      return '#34d399';
    case 'suppress':
      return '#fb7185';
    case 'ablate':
      return '#f43f5e';
    case 'swap':
      return '#fbbf24';
    case 'clamp':
      return '#38bdf8';
    default:
      return '#a78bfa';
  }
}

/** Formats raw tokenizer strings so whitespace/newlines are always visible. */
export function formatToken(raw: string, maxLen = 12): string {
  if (!raw) return '∅';
  let s = raw
    .replace(/\r\n/g, '↵')
    .replace(/\n/g, '↵')
    .replace(/\r/g, '↵')
    .replace(/\t/g, '⇥');
  if (s.trim() === '') {
    s = '␣'.repeat(Math.min(3, s.length));
  } else {
    s = s.trim();
  }
  if (s.length > maxLen) {
    return s.slice(0, maxLen - 1) + '…';
  }
  return s;
}

