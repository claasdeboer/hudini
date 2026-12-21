"use strict";
// The case summary: the facts, what was used, and what the pedals did.
// The timeline page shows it beside the events, the archive page under
// an unfolded row. One builder for both, so the two cannot disagree.

// The three parts of a summary as DOM nodes, each with its heading.
// `pick` receives clicks: pick.instrument(name), pick.action(name,
// label). `hint` says in a tooltip what a click does.
function caseSummaryParts(model, duration, options) {
  const { extraFacts = [], pick, hint } = options;
  const summary = caseSummary(model);
  // The hidden time can exceed the length by a rounding step.
  const hidden = Math.min(duration, summary.no_ui_s);
  const covered = duration > 0 ? Math.max(0, Math.floor((100 * (duration - hidden)) / duration)) : 100;
  const used = summary.instruments.filter((entry) => entry.type !== "endoscope");

  const facts = el("dl.d-facts.sum-facts");
  for (const [label, value] of [
    ["Length", formatClock(duration)],
    ["Interface visible", `${covered}%`],
    ["Instruments", String(used.length)],
    ["Pedal presses", summary.presses.toLocaleString("en")],
    ...extraFacts,
  ]) {
    facts.append(el("dt", { text: label }), el("dd", { text: value, title: value }));
  }

  // One scale for all bars: the longest-mounted instrument fills the
  // width. The camera is mounted throughout and does not set it.
  const longest = Math.max(1, ...used.map((entry) => entry.mounted_s));
  const share = (seconds) => Math.min(100, (100 * seconds) / longest);
  const instruments = el("div.sum-list");
  for (const entry of summary.instruments) {
    instruments.append(
      el(
        "div.srow",
        {
          title:
            `${entry.name}: under surgeon control ${formatDuration(entry.active_s)} ` +
            `of ${formatDuration(entry.mounted_s)} mounted, arm ${entry.arms.join(", ")}. ${hint.instrument}`,
          onclick: () => pick.instrument(entry.name),
        },
        el("span.sw", { style: `background:${entry.color}` }),
        el("span.main", { text: entry.name }),
        el(
          "span.sum-bar",
          {},
          el("i.mounted", { style: `width:${share(entry.mounted_s)}%;background:${entry.color}` }),
          el("i.active", { style: `width:${share(entry.active_s)}%;background:${entry.color}` })
        ),
        el("span.val", { text: formatDuration(entry.active_s) })
      )
    );
  }

  const actions = [];
  for (const entry of summary.instruments) {
    for (const action of entry.actions) actions.push({ ...action, instrument: entry.name });
  }
  actions.sort((a, b) => b.count - a.count);
  const pedals = el("div.sum-list");
  for (const action of actions) {
    pedals.append(
      el(
        "div.srow.action",
        {
          title:
            `${action.label} with ${action.instrument}: ${action.count} presses, ` +
            `held ${formatDuration(action.held_s)} in total. ${hint.action}`,
          onclick: () => pick.action(action.instrument, action.label),
        },
        el("span.sw", { style: `background:${action.pedal === "yellow" ? MARK.pedalYellow : MARK.pedalBlue}` }),
        el("span.main", {}, action.label, el("span.ctx", { text: action.instrument })),
        el("span.val", { text: `${action.count} ×` }),
        el("span.val.dim", { text: formatDuration(action.held_s) })
      )
    );
  }
  if (!actions.length) pedals.append(el("div.sum-none", { text: "No pedal presses." }));

  const section = (title, note) =>
    el("div.sum-sec", {}, el("span", { text: title }), note ? el("span.note", {}, ...note) : null);
  return {
    facts: [section("Case"), facts],
    instruments: [section("Instruments", [el("i.solid"), "under control", el("i.pale"), "mounted"]), instruments],
    pedals: [section("Pedal actions", ["presses, time held"]), pedals],
  };
}
