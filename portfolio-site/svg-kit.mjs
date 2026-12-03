/**
 * Shared theme-aware SVG diagram primitives for portfolio project pages.
 * All visual tokens reference CSS custom properties (--accent, --text-primary,
 * --text-secondary, --rule, --bg-primary) so every diagram adapts seamlessly
 * across Cyanotype, Monograph, Slate, and Noir themes.
 */

export function svgFrame(body, { width = 760, height = 250, label = "Architecture diagram" } = {}) {
  return `<svg class="diagram-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${escAttr(label)}" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" class="d-arrow-head"/>
    </marker>
    <marker id="arr-accent" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 9 5 L 1 8.5 z" class="d-arrow-head-accent"/>
    </marker>
  </defs>
${body}
</svg>`;
}

export function esc(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function escAttr(s) {
  return esc(s).replace(/"/g, "&quot;");
}

export function box(x, y, w, h, title, sub = "", { accent = false, dashed = false, rx = 6 } = {}) {
  const cls = accent ? "d-box d-box-accent" : dashed ? "d-box d-box-dash" : "d-box";
  const cx = x + w / 2;
  const titleY = sub ? y + h / 2 - 5 : y + h / 2 + 4;
  const subEl = sub
    ? `<text x="${cx}" y="${y + h / 2 + 13}" text-anchor="middle" class="d-sub">${esc(sub)}</text>`
    : "";
  return `  <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" class="${cls}"/>
  <text x="${cx}" y="${titleY}" text-anchor="middle" class="d-title">${esc(title)}</text>
  ${subEl}`;
}

export function pill(x, y, w, h, text, { accent = false, muted = false } = {}) {
  const cls = accent ? "d-pill d-pill-accent" : muted ? "d-pill d-pill-muted" : "d-pill";
  const tcls = accent ? "d-pill-text d-accent" : "d-pill-text";
  return `  <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${h / 2}" class="${cls}"/>
  <text x="${x + w / 2}" y="${y + h / 2 + 3.5}" text-anchor="middle" class="${tcls}">${esc(text)}</text>`;
}

export function arrow(x1, y1, x2, y2, { accent = false, dashed = false } = {}) {
  const cls = accent
    ? dashed
      ? "d-line-accent d-dash"
      : "d-line-accent"
    : dashed
      ? "d-line d-dash"
      : "d-line";
  const marker = accent ? "url(#arr-accent)" : "url(#arr)";
  return `  <line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" class="${cls}" marker-end="${marker}"/>`;
}

export function pathArrow(d, { accent = false, dashed = false } = {}) {
  const cls = accent
    ? dashed
      ? "d-line-accent d-dash"
      : "d-line-accent"
    : dashed
      ? "d-line d-dash"
      : "d-line";
  const marker = accent ? "url(#arr-accent)" : "url(#arr)";
  return `  <path d="${d}" fill="none" class="${cls}" marker-end="${marker}"/>`;
}

export function text(x, y, str, { anchor = "start", cls = "d-sub" } = {}) {
  return `  <text x="${x}" y="${y}" text-anchor="${anchor}" class="${cls}">${esc(str)}</text>`;
}

export function panel(x, y, w, h, heading = "", { rx = 8 } = {}) {
  const hEl = heading
    ? `<text x="${x + 12}" y="${y + 18}" class="d-kicker">${esc(heading)}</text>`
    : "";
  return `  <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" class="d-panel"/>
  ${hEl}`;
}
