"use strict";
// The small timeline strip of one video: its arms as rows, colored by
// instrument class, tall while under surgeon control. The archive page
// draws one per row, and several end to end for a folded folder.
//
// Above the arms runs a thin rail that belongs to no arm. A search
// puts one tick there per hit, so a hit says when without claiming
// where. The arm it happened on stays lit below while the rest
// recedes.

// The rail's height, and the narrowest a hit is drawn.
const STRIP_RAIL_H = 4;
const STRIP_HIT_MIN = 2;

// One video's strip, painted into a span of a canvas: `left` and
// `width` in CSS pixels. A row's own strip fills its canvas. A
// folder's heading paints its videos one after another.
function paintStrip(context, ratio, strip, row, left, width, height) {
  if (!strip || !strip.arms.length) return;
  context.save();
  context.beginPath();
  context.rect(left, 0, width, height);
  context.clip();
  context.translate(left, 0);
  const types = new Map((row.summary?.instruments || []).map((use) => [use.name, use.type]));
  const colors = strip.names.map((name) => classColor(name === "endoscope" ? name : types.get(name)));
  const bin = width / strip.bins;
  const hasHits = Boolean(row.hits && row.hits.times.length);
  const rows = strip.arms.slice(0, 4);
  // The strip keeps one shape whether a search is on or not: the
  // rail is always there, empty without a search.
  const armsTop = STRIP_RAIL_H + 1;
  const band = Math.floor((height - armsTop - 1) / rows.length);
  const thin = Math.max(2, Math.round(band / 4));
  const paintArm = (arm, position, lit) => {
    const top = armsTop + position * band;
    for (const [start, length, name, level] of arm.runs) {
      context.fillStyle = colors[name];
      if (level === 0) {
        context.globalAlpha = lit ? 0.8 : 0.35;
        context.fillRect(start * bin, top + band - 1 - thin, length * bin + 0.5, thin);
      } else {
        context.globalAlpha = lit ? 1 : 0.45 + (0.55 * level) / 3;
        context.fillRect(start * bin, top, length * bin + 0.5, band - 1);
      }
    }
  };
  rows.forEach((arm, position) => paintArm(arm, position, false));
  context.globalAlpha = 1;
  // A span without the interface: hatched, so it reads as "nothing
  // was shown here" and not as an empty arm.
  if (strip.no_ui && strip.no_ui.length) {
    context.strokeStyle = INK.muted;
    context.globalAlpha = 0.5;
    context.lineWidth = 1;
    for (const [start, end] of strip.no_ui) {
      const left = (start / strip.duration_s) * width;
      const right = Math.max(left + 2, (end / strip.duration_s) * width);
      context.save();
      context.beginPath();
      context.rect(left, 0, right - left, height);
      context.clip();
      context.fillStyle = SURFACE.page;
      context.globalAlpha = 1;
      context.fillRect(left, 0, right - left, height);
      context.globalAlpha = 0.5;
      context.beginPath();
      for (let x = left - height; x < right; x += 5) {
        context.moveTo(x, height);
        context.lineTo(x + height, 0);
      }
      context.stroke();
      context.restore();
    }
    context.globalAlpha = 1;
  }
  if (hasHits) {
    const hits = row.hits;
    const scale = width / strip.duration_s;
    // Whole device pixels, so a narrow mark stays crisp.
    const snap = (x) => Math.round(x * ratio) / ratio;
    const spans = hits.times.map((time, index) => {
      const left = snap(time * scale);
      const end = hits.ends ? hits.ends[index] : time;
      return { left, width: Math.max(STRIP_HIT_MIN, snap(end * scale) - left), arm: hits.arms ? hits.arms[index] : null };
    });
    // Everything recedes...
    context.fillStyle = withAlpha(SURFACE.page, 0.62);
    context.fillRect(0, armsTop, width, height - armsTop);
    // ...except each hit on its own arm, for as long as it lasted.
    rows.forEach((arm, position) => {
      const own = spans.filter((span) => span.arm === arm.arm);
      if (!own.length) return;
      const top = armsTop + position * band;
      context.save();
      context.beginPath();
      for (const span of own) context.rect(span.left, top, span.width, band - 1);
      context.clip();
      context.fillStyle = withAlpha(MARK.accent, 0.3);
      context.fillRect(0, top, width, band - 1);
      paintArm(arm, position, true);
      context.restore();
    });
    context.globalAlpha = 1;
    // The rail: when each hit is, whichever arm it is on or none.
    context.fillStyle = MARK.accent;
    for (const span of spans) context.fillRect(span.left, 0, span.width, STRIP_RAIL_H - 1);
  }
  context.restore();
}
