"use strict";
// The rail left of the lanes: one tile per arm, reading out what the
// interface shows at the playhead.
//
// Each arm's header is a tile in the manner of the Xi's own status
// pods: the arm number, the instrument name, and the two pedal
// slots. The tile is bright while the surgeon controls the arm and a
// slot lights while its pedal is pressed. No class color: the band
// beside it carries that.
function createRail(rail) {
  let rows = null;
  // What the tiles show now, as one string: a repaint that would
  // change nothing is skipped.
  let shown = "";

  function layout(layoutRows) {
    rail.replaceChildren();
    rows = new Map();
    for (const row of layoutRows) {
      const node = el(`div.rail-row${row.sep ? ".sep" : ""}${row.kind === "banner" ? ".banner" : ""}`, {
        style: `height:${row.height}px`,
      });
      if (row.kind === "banner") node.textContent = "Banner";
      else {
        const slot = (color) => {
          const label = el("span");
          return { node: el(`span.slot.${color}`, {}, el("i"), label), label };
        };
        const parts = {
          name: el("span.tile-name"),
          yellow: slot("yellow"),
          blue: slot("blue"),
          popup: el("div.tile-tab"),
          popupText: el("span"),
        };
        parts.tile = el(
          "div.tile",
          {},
          el("span.tile-num", { text: String(row.arm) }),
          parts.name,
          el("span.tile-pedals", {}, parts.yellow.node, parts.blue.node)
        );
        // The tile grows with its row, up to a limit. A popup shows as
        // a tab above the tile, as on the Xi. A tall row reserves the
        // tab's height, so the tile does not move when a popup appears.
        // In a tight row the tab rides on the tile's top edge.
        const roomy = row.height >= 64;
        const tabHeight = roomy ? 15 : 0;
        const tileHeight = Math.max(34, Math.min(56, row.height - 14 - tabHeight));
        parts.tile.style.height = `${tileHeight}px`;
        parts.tile.classList.toggle("lg", tileHeight >= 46);
        parts.large = tileHeight >= 46;
        parts.popup.append(icon("chat_text_fill", 10), parts.popupText);
        parts.popup.classList.toggle("riding", !roomy);
        node.append(el("div.tile-wrap", {}, parts.popup, parts.tile));
        rows.set(row.arm, parts);
      }
      rail.append(node);
    }
    shown = "";
  }

  // Show a moment: `now` is stateAt(model, t). `pedalLabels` says what
  // each instrument's pedals do.
  function readout(now, pedalLabels) {
    if (!rows) return;
    const signature = [...now.arms.values()]
      .map(
        (arm) =>
          `${arm.segment ? `${arm.segment.name}${arm.segment.active}` : "-"}|` +
          `${arm.pedals.map((pedal) => pedal.id).join(",")}|${arm.popups.map((popup) => popup.id).join(",")}|` +
          `${arm.laser}${arm.warning}`
      )
      .join(";") + now.noUi;
    if (signature === shown) return;
    shown = signature;
    const catalog = pedalLabels;
    for (const [arm, parts] of rows) {
      const here = now.arms.get(arm);
      const segment = now.noUi ? null : here.segment;
      const camera = Boolean(segment && segment.type === "endoscope");
      const lit = Boolean(segment && segment.active);
      parts.tile.className =
        `tile${parts.large ? " lg" : ""}${lit ? " active" : ""}${camera ? " camera" : ""}${segment ? "" : " empty"}` +
        `${here.warning ? " warn" : ""}`;
      parts.name.textContent = now.noUi ? "No interface" : segment ? segment.name : "—";
      parts.tile.title = segment
        ? `Arm ${arm}: ${segment.name}, ${camera ? "camera" : lit ? "under surgeon control" : "idle"}`
        : `Arm ${arm}`;
      // A slot shows what its pedal would do, and lights with the
      // action it delivers while pressed.
      const labels = (segment && segment.key && catalog[segment.key]) || {};
      for (const color of ["yellow", "blue"]) {
        const pressed = segment ? here.pedals.find((pedal) => pedal.pedal === color) : null;
        const idle = (labels[color] || [])[0];
        const text = pressed ? pressed.label : idle ? idle.toUpperCase() : "";
        parts[color].label.textContent = text;
        parts[color].node.className = `slot ${color}${pressed ? " lit" : ""}${text ? "" : " none"}`;
      }
      if (camera && here.laser) {
        parts.blue.label.textContent = "LASER";
        parts.blue.node.className = "slot laser lit";
      }
      const popupText = now.noUi ? "" : here.popups.map((popup) => popup.label).join("\n");
      parts.popup.classList.toggle("on", Boolean(popupText));
      parts.popup.title = popupText;
      parts.popupText.textContent = here.popups.length ? here.popups[0].label : "";
    }
  }

  return { layout, readout };
}
