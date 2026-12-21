"use strict";
// The pieces of the event list, as builders: a row for an event, a
// heading row for an instrument group, and the panel of facts for the
// selected event. Each takes what to show and what a click should do,
// and holds no state of its own.

const EVENT_ROW_H = 30;

// What a row says after its label: the context that makes it read
// without the timeline.
function eventContext(event) {
  // A control period is named after its instrument already.
  if (event.kind === "control") return "";
  if (event.kind === "instrument") {
    if (event.ontoEmpty) return "mounted on an empty arm";
    return event.replaces ? `replaces ${event.replaces}` : "";
  }
  return event.instrument || "";
}

// An instrument heading in the grouped list: its name, how often it
// was mounted and for how long in total. A click folds or unfolds it.
// look: {top, open, selected, onToggle}
function groupRowNode(row, look) {
  const mark = el("span.mark", { style: `color:${row.color || ""}` });
  mark.append(icon(row.color ? "wrench_fill" : "flag_banner_fill", 13));
  const facts = [];
  if (row.mounts) facts.push(`${row.mounts} ${row.mounts === 1 ? "mount" : "mounts"}`);
  const others = row.events.length - row.mounts;
  if (others) facts.push(`${others} ${others === 1 ? "event" : "events"}`);
  return el(
    `div.ev.group${look.selected ? ".sel" : ""}`,
    { style: `top:${look.top}px`, onclick: look.onToggle },
    el("span.twist", {}, icon(look.open ? "caret_down" : "caret_right", 11)),
    mark,
    el("span.label", {}, el("span.main", { text: row.label }), el("span.ctx", { text: facts.join(", ") })),
    el("span.len", {
      text: row.mounts ? formatDuration(row.mounted_s) : "",
      title: row.mounts ? "Time mounted in total" : "",
    })
  );
}

// One row of the list: an event, a burst of repeats, or one member of
// an unfolded burst.
// look: {top, selected, current, grouped, unfolded, onSelect(event), onToggle}
function eventRowNode(row, look) {
  const event = row.event || row;
  const wide = event.arm === null;
  const classes =
    `${look.selected ? ".sel" : ""}${look.current ? ".cur" : ""}` +
    `${row.child ? ".child" : ""}${wide ? ".wide" : ""}`;
  const mark = el("span.mark", { style: `color:${event.kind === "noui" ? "" : event.color}` });
  mark.append(icon(`${KIND_ICON[event.kind]}_fill`, 13));
  const context = eventContext(event);
  const label = el(
    "span.label",
    { title: context ? `${event.label} (${context})` : event.label },
    el("span.main", { text: event.label })
  );
  if (row.burst) label.append(el("span.times", { text: `×${row.count}` }));
  if (event.kind === "instrument" && event.replaces) {
    // A change of instrument: the swap sign, then the one that went off.
    label.append(el("span.ctx.swap", {}, icon("arrows_down_up", 11), el("span", { text: event.replaces })));
  } else if (event.kind === "instrument" && event.ontoEmpty) {
    // Mounted on an empty arm: the sign alone, with no name beside it.
    label.append(el("span.ctx.swap.alone", {}, icon("arrow_line_up", 11)));
  } else if (context && !(look.grouped && event.kind !== "instrument")) {
    // Inside an instrument group the heading already names the instrument.
    label.append(el("span.ctx", { text: context }));
  }
  const lead = row.burst
    ? el(
        "button.twist",
        {
          title: look.unfolded ? "Fold the burst" : "List each one",
          onclick: (click) => {
            click.stopPropagation();
            look.onToggle();
          },
        },
        icon(look.unfolded ? "caret_down" : "caret_right", 11)
      )
    : wide
      ? el("span")
      : el("span.arm", { text: String(event.arm) });
  return el(
    `div.ev${classes}`,
    { style: `top:${look.top}px`, onclick: () => look.onSelect(event) },
    el("span.t", { text: formatClock(event.t0) }),
    lead,
    mark,
    label,
    el("span.len", {
      text: formatDuration(event.duration),
      title: row.burst
        ? `${row.kind === "pedal" ? "Pressed" : "Shown"} for ${formatDuration(row.held_s)} in total`
        : "",
    })
  );
}

// The panel for the selected event: its name, a table of its facts,
// and what can be done with it.
// actions: {looping, onDeselect, onZoom, onLoop, queryCommand}
function eventDetailNodes(event, actions) {
  // Two facts to a row. Start and end always share a row. A row with
  // one fact leaves its second half empty.
  const present = (label, value) =>
    value === null || value === undefined || value === "" ? null : [label, String(value)];
  const rows = [
    [
      present(
        "Kind",
        event.burst
          ? `${event.count} ${event.kind === "pedal" ? "pedal presses" : "popups"}`
          : KIND_LABEL[event.kind]
      ),
      present("Arm", event.arm),
    ],
    [
      event.kind === "instrument"
        ? event.ontoEmpty
          ? present("Replaces", "Nothing, the arm was empty")
          : present("Replaces", event.replaces)
        : present("Instrument", event.instrument),
      present("Duration", formatDuration(event.duration)),
    ],
    [present("Start", formatClock(event.t0, true)), present("End", formatClock(event.t1, true))],
  ];
  if (event.kind === "instrument" && event.duration > 0) {
    const share = Math.round((100 * event.active_s) / event.duration);
    rows.push([present("Under control", `${formatDuration(event.active_s)} (${share}%)`), null]);
  }
  if (event.burst) {
    rows.push([present(event.kind === "pedal" ? "Pressed" : "Shown", formatDuration(event.held_s)), null]);
  }
  const facts = el("dl.d-facts");
  for (const row of rows) {
    const cells = row.filter(Boolean);
    for (const position of [0, 1]) {
      const [label, value] = cells[position] || ["", ""];
      facts.append(el("dt", { text: label }), el("dd", { text: value, title: value }));
    }
  }
  const copy = async (text, done) => toast((await copyText(text)) ? done : "Copy failed");
  return [
    el(
      "div.d-head",
      {},
      el("span.sw", { style: `background:${event.color}` }),
      el("div.d-title", { text: event.burst ? `${event.label} ×${event.count}` : event.label }),
      el("button.iconbtn", { title: "Deselect (Esc)", onclick: actions.onDeselect }, icon("x", 14))
    ),
    facts,
    el(
      "div.d-actions",
      {},
      el(
        "button.btn",
        { title: "Zoom to this event (zs)", onclick: actions.onZoom },
        icon("magnifying_glass_plus", 14),
        "Zoom"
      ),
      el(
        `button.btn${actions.looping ? ".on" : ""}`,
        { title: "Loop this event (o)", onclick: actions.onLoop },
        icon("repeat", 14),
        "Loop"
      ),
      el(
        "button.btn",
        { title: "Copy the start time", onclick: () => copy(formatClock(event.t0, true), "Time copied") },
        icon("copy", 14),
        "Copy time"
      ),
      el(
        "button.btn",
        {
          title: "Copy the hudini query command for this moment",
          onclick: () => copy(actions.queryCommand, "Command copied"),
        },
        icon("terminal_window", 14),
        "Copy query"
      )
    ),
  ];
}
