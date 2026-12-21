"use strict";
// Drawing the timeline: the lanes and the overview, each on one canvas.
// Both are functions of a scene (the layout, the model, the window of
// time in view, what is filtered and what is selected) and touch
// nothing else. The plot returns the marks it drew, for hit-testing.

const MIN_MARK_PX = 2;
const FILTERED_ALPHA = 0.12;
const MOUNTED_H = 5;
const MOUNTED_ALPHA = 0.5;
// Canvas text uses the same type scale as the page.
const LABEL_FONT = `${token("--fs-small")} ${token("--sans")}`;
const MICRO_FONT = `${token("--fs-micro")} ${token("--sans")}`;

// The text, cut with an ellipsis to fit `width`, or empty when not even a
// few letters fit.
function fitText(context, text, width) {
  if (context.measureText(text).width <= width) return text;
  let low = 0;
  let high = text.length;
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    if (context.measureText(`${text.slice(0, mid)}…`).width <= width) low = mid;
    else high = mid - 1;
  }
  return low >= 3 ? `${text.slice(0, low).trimEnd()}…` : "";
}

// A canvas is sharp only when one of its pixels is one device pixel.
// The backing store takes whole device pixels and the element gets
// exactly that size back. At "100%" the browser would stretch the
// picture by a fraction of a pixel and blur it.
function fitCanvas(canvas, cssWidth, cssHeight) {
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(cssWidth * ratio));
  canvas.height = Math.max(1, Math.round(cssHeight * ratio));
  canvas.style.width = `${canvas.width / ratio}px`;
  canvas.style.height = `${canvas.height / ratio}px`;
}


// An edge between two device pixels is drawn half in each and looks
// soft. Snapped to the pixel grid it is crisp, and two runs that
// meet share one edge with no seam.
function snap(x) {
  const ratio = window.devicePixelRatio || 1;
  return Math.round(x * ratio) / ratio;
}


function drawTimelinePlot(canvas, scene) {
  const context = canvas.getContext("2d");
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.width / ratio;
  const height = scene.layout.height;
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.fillStyle = SURFACE.surface;
  context.fillRect(0, 0, width, height);
  const marks = [];
  const toX = (t) => ((t - scene.view.t0) / scene.view.span) * width;
  const dimmed = (event) => scene.matches !== null && (!event || !scene.matches.has(event));
  const t0 = scene.view.t0;
  const t1 = t0 + scene.view.span;
  const inView = (mark) => mark.t1 >= t0 && mark.t0 <= t1;

  const offscreenActive = stripePattern(context, MARK.warning, "#451a03");
  const offscreenInactive = stripePattern(context, "#52525b", SURFACE.raised);

  // One event mark: a filled rect, dimmed outside the filter, and a
  // hit-test entry.
  const mark = (event, rect, style, minWidth = MIN_MARK_PX) => {
    if (!inView(event)) return;
    const left = snap(Math.max(-2, toX(event.t0)));
    const right = snap(Math.min(width + 2, toX(event.t1)));
    context.globalAlpha = dimmed(event) ? FILTERED_ALPHA : 1;
    context.fillStyle = style || event.color;
    context.fillRect(left, rect.top, Math.max(right - left, minWidth), rect.height);
    context.globalAlpha = 1;
    marks.push({ t0: event.t0, t1: event.t1, top: rect.top - 2, height: rect.height + 4, event });
  };

  for (const row of scene.layout.rows) {
    if (row.kind === "banner") {
      const rect = { top: row.top + 5, height: 8 };
      for (const event of scene.model.banners) mark(event, rect);
      continue;
    }
    const lanes = scene.model.arm.get(row.arm);
    if (!lanes) continue;

    const bandRect = stripRect(row, "band");
    if (bandRect) {
      // Height says activity: a thin strip while the instrument is
      // only mounted, the full band while the surgeon controls it.
      const base = bandRect.top + bandRect.height - MOUNTED_H;
      for (const segment of lanes.segments) {
        if (!inView(segment)) continue;
        const left = snap(Math.max(-2, toX(segment.t0)));
        const right = snap(Math.min(width + 2, toX(segment.t1)));
        // A stretch under control stays lit when the filter asks for
        // its control period, also where it leaves the instrument out.
        const out = dimmed(segment.event) && (!segment.control || dimmed(segment.control));
        const fade = out ? FILTERED_ALPHA : 1;
        context.fillStyle = segment.color;
        if (segment.active) {
          context.globalAlpha = fade;
          context.fillRect(left, bandRect.top, Math.max(right - left, 1), bandRect.height);
        } else {
          context.globalAlpha = fade * MOUNTED_ALPHA;
          context.fillRect(left, base, Math.max(right - left, 1), MOUNTED_H);
        }
      }
      context.globalAlpha = 1;
      const labelRect = stripRect(row, "label");
      context.font = LABEL_FONT;
      context.textBaseline = "middle";
      context.textAlign = "left";
      for (const event of lanes.identities) {
        if (!inView(event)) continue;
        const start = toX(event.t0);
        const end = toX(event.t1);
        // A 1px ground seam where the instrument changes, so each
        // run reads as its own object.
        if (start > 0) {
          context.fillStyle = SURFACE.surface;
          context.fillRect(Math.round(start) - 1, bandRect.top, 1, bandRect.height);
        }
        marks.push({
          t0: event.t0,
          t1: event.t1,
          top: labelRect.top,
          height: bandRect.top + bandRect.height - labelRect.top,
          event,
        });
        // The label stays in view while its run is: it pins to the
        // left edge when the run starts before the window.
        const left = Math.max(start, 0) + 3;
        const room = Math.min(end, width) - left - 8;
        if (room < 26) continue;
        const text = fitText(context, event.label, room);
        if (!text) continue;
        context.globalAlpha = dimmed(event) ? 0.25 : 1;
        context.fillStyle = event === scene.selected ? INK.primary : INK.secondary;
        context.fillText(text, left, labelRect.top + labelRect.height / 2 + 0.5);
        context.globalAlpha = 1;
      }
    }

    // The popup lane carries the message itself once a mark is wide
    // and the lane tall enough: the text sits where it was shown.
    const popupRect = stripRect(row, "popup");
    if (popupRect) {
      const readable = popupRect.height >= 11;
      context.font = MICRO_FONT;
      context.textBaseline = "middle";
      context.textAlign = "left";
      for (const event of lanes.popups) {
        mark(event, popupRect);
        if (!readable || !inView(event)) continue;
        const left = Math.max(toX(event.t0), 0) + 4;
        const room = Math.min(toX(event.t1), width) - left - 4;
        if (room < 30) continue;
        const text = fitText(context, event.label, room);
        if (!text) continue;
        context.globalAlpha = dimmed(event) ? 0.25 : 1;
        context.fillStyle = INK.primary;
        context.fillText(text, left, popupRect.top + popupRect.height / 2 + 0.5);
        context.globalAlpha = 1;
      }
    }
    // One shared lane for the three sparse indicators: off-screen
    // fills it, a warning takes the upper half, a tool association
    // the lower, so two at once stay apart.
    const sharedRect = stripRect(row, "indicators");
    if (sharedRect) {
      const half = Math.ceil(sharedRect.height / 2);
      if (scene.layers.offscreen) {
        for (const event of lanes.offscreen) {
          mark(event, sharedRect, event.value === "inactive" ? offscreenInactive : offscreenActive);
        }
      }
      if (scene.layers.warning) {
        for (const event of lanes.warning) mark(event, { top: sharedRect.top, height: half });
      }
      if (scene.layers.association) {
        const lower = { top: sharedRect.top + sharedRect.height - half, height: half };
        for (const event of lanes.association) mark(event, lower);
      }
    }
    const pedalRect = stripRect(row, "pedals");
    if (pedalRect) for (const event of lanes.pedals) mark(event, pedalRect);
    const laserRect = stripRect(row, "laser");
    if (laserRect) for (const event of lanes.laser) mark(event, laserRect);
  }

  // The void: no-UI spans interrupt every lane. Opaque — runs end at
  // its edges — with a label once there is room for one.
  context.font = LABEL_FONT;
  context.textBaseline = "middle";
  for (const event of scene.model.noUi) {
    if (!inView(event)) continue;
    const left = Math.max(-2, toX(event.t0));
    const right = Math.min(width + 2, toX(event.t1));
    const voidWidth = Math.max(right - left, 1);
    context.fillStyle = SURFACE.page;
    context.fillRect(left, 0, voidWidth, height);
    context.strokeStyle = scene.matches?.has(event) ? MARK.accent : MARK.hairline;
    context.strokeRect(left + 0.5, -1, voidWidth - 1, height + 2);
    if (voidWidth > 96) {
      context.fillStyle = INK.muted;
      context.textAlign = "center";
      context.fillText("No interface", left + voidWidth / 2, height / 2);
    }
    marks.push({ t0: event.t0, t1: event.t1, top: 0, height, event });
  }
  context.strokeStyle = MARK.hairline;
  for (const row of scene.layout.rows) {
    if (!row.sep) continue;
    const bottom = row.top + row.height - 0.5;
    context.beginPath();
    context.moveTo(0, bottom);
    context.lineTo(width, bottom);
    context.stroke();
  }

  // The selected event: an outline around its own mark, and a wash
  // over its time span across all lanes.
  const selected = scene.selected;
  if (selected && inView(selected)) {
    const left = Math.max(-2, toX(selected.t0));
    const right = Math.min(width + 2, toX(selected.t1));
    const spanWidth = Math.max(right - left, 2);
    // A long run would wash the whole plot. Its outline is enough.
    if (spanWidth < width * 0.5) {
      context.fillStyle = withAlpha(MARK.accent, 0.07);
      context.fillRect(left, 0, spanWidth, height);
    }
    // A control period has no mark of its own: it is a stretch of its
    // instrument's band, and is outlined there.
    const anchor = selected.burst ? selected.children[0] : selected.kind === "control" ? selected.home : selected;
    const own = marks.findLast((entry) => entry.event === anchor);
    if (own) {
      context.strokeStyle = MARK.accent;
      context.lineWidth = 1.5;
      context.strokeRect(left - 1, own.top, spanWidth + 2, own.height);
      context.lineWidth = 1;
    }
  }
  return marks;
}

function drawTimelineOverview(canvas, scene) {
  const context = canvas.getContext("2d");
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.width / ratio;
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.fillStyle = SURFACE.surface;
  context.fillRect(0, 0, width, 34);
  const scale = (t) => (t / scene.duration) * width;
  scene.model.arms.slice(0, 4).forEach((arm, position) => {
    const top = 3 + position * 7;
    for (const segment of scene.model.arm.get(arm).segments) {
      context.globalAlpha = segment.active ? 0.9 : 0.3;
      context.fillStyle = segment.color;
      const left = snap(scale(segment.t0));
      const right = Math.max(snap(scale(segment.t1)), left + 1 / (window.devicePixelRatio || 1));
      context.fillRect(left, segment.active ? top : top + 3, right - left, segment.active ? 5 : 2);
    }
  });
  context.globalAlpha = 1;
  context.fillStyle = SURFACE.page;
  for (const event of scene.model.noUi) {
    context.fillRect(scale(event.t0), 0, Math.max(scale(event.t1) - scale(event.t0), 1), 34);
  }
  if (scene.matches) {
    context.fillStyle = MARK.accent;
    for (const event of scene.visible) context.fillRect(scale(event.t0) - 1, 28, 2, 6);
  }
  const left = scale(scene.view.t0);
  return { left, width: Math.max(scale(scene.view.t0 + scene.view.span) - left, 6) };
}

