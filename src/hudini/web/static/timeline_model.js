"use strict";
// The timeline model: pure functions from the interval list to what
// the view draws and lists. Text variants fold into one form, runs
// become events, and a query string becomes a predicate over events.
// Nothing here touches the DOM.

const LAYERS = [
  { key: "banner", label: "Banner" },
  { key: "instruments", label: "Instruments" },
  { key: "popups", label: "Popups" },
  { key: "pedals", label: "Pedal presses" },
  { key: "laser", label: "Laser" },
  { key: "offscreen", label: "Off-screen" },
  { key: "association", label: "Tool association" },
  { key: "warning", label: "Warning" },
];
const DEFAULT_LAYERS = {
  banner: true,
  instruments: true,
  popups: true,
  pedals: true,
  laser: true,
  offscreen: false,
  association: false,
  warning: false,
};
const INDICATOR_KEYS = ["offscreen", "association", "warning"];
const LAYER_STORE = "hudini.layers";

// The layer that must be on for an event kind to show. A no-UI span
// has no layer: it interrupts every lane.
const KIND_LAYER = {
  instrument: "instruments",
  pedal: "pedals",
  popup: "popups",
  banner: "banner",
  laser: "laser",
  offscreen: "offscreen",
  association: "association",
  warning: "warning",
  control: "instruments",
};
const KIND_LABEL = {
  instrument: "Instrument",
  pedal: "Pedal press",
  popup: "Popup",
  banner: "Banner",
  laser: "Laser",
  noui: "No interface",
  offscreen: "Off-screen",
  association: "Tool association",
  warning: "Warning",
  control: "Under control",
};
// One icon per event kind. The "_fill" twin marks a kind that is on.
const KIND_ICON = {
  instrument: "wrench",
  pedal: "lightning",
  popup: "chat_text",
  banner: "flag_banner",
  laser: "flashlight",
  noui: "eye_slash",
  offscreen: "arrow_square_out",
  association: "link_simple",
  warning: "warning",
  control: "hand_grabbing",
};
// "name" is the archive's: it names a file, so every event of a video
// passes it.
const QUERY_FIELDS = ["arm", "kind", "instrument", "pedal", "popup", "banner", "control", "name"];
// Kinds the event list leaves out until they are switched on or asked
// for by name. A control period happens hundreds of times a video.
const OPT_IN_KINDS = ["control"];

// The intervals arrive with repeated readings already joined
// (fold_runs in views.py). Runs of one instrument on one arm closer
// than this are one mount.
const IDENTITY_GAP_S = 3;
// An arm without an instrument for longer than this was empty, not
// in the middle of an exchange.
const EMPTY_ARM_GAP_S = 60;
// The status reading can drop out for a moment while the surgeon
// keeps hold of an arm: stretches under control this close together
// are one period.
const CONTROL_GAP_S = 1;
// Repeats of one pedal action, or of one popup text, on one instrument
// list as one burst when each follows the last within the gap and
// there are at least BURST_MIN of them.
const BURST_GAP_S = { pedal: 8, popup: 45 };
const BURST_MIN = 3;
// The height of the instrument names' row above the band.
const LABEL_ROW_H = 12;
const GROUP_PAD = 4;
const BANNER_ROW_H = 18;

function loadLayers() {
  const layers = { ...DEFAULT_LAYERS };
  try {
    const stored = JSON.parse(window.localStorage.getItem(LAYER_STORE) || "{}");
    for (const [key, value] of Object.entries(stored)) {
      if (key in layers) layers[key] = Boolean(value);
    }
  } catch {
    // An unreadable store only costs the remembered choice.
  }
  return layers;
}

// Folded text is the match space: lowercase, umlauts and ß flattened,
// hyphenated line breaks joined, punctuation collapsed to single
// spaces. OCR variants of one message fold to one form.
function foldText(text) {
  return String(text)
    .toLowerCase()
    .replace(/(\w)-\s+(\w)/g, "$1$2")
    .replace(/ß/g, "ss")
    .normalize("NFKD")
    .replace(/[̀-ͯ]/g, "")
    .replace(/[^a-z0-9]+/g, " ")
    .trim();
}

function runAt(runs, t) {
  for (const run of runs) if (run.start_s <= t && t < run.end_s) return run;
  return null;
}

// The per-arm band: elementary segments between every boundary of the
// status, instrument and role lanes. Hue says identity, `active` says
// whether the surgeon controls the arm.
function bandSegments(lanes, typeOf) {
  const { status, instrument, role } = lanes;
  const bounds = new Set();
  for (const run of [...status, ...instrument, ...role]) {
    bounds.add(run.start_s);
    bounds.add(run.end_s);
  }
  const edges = [...bounds].sort((a, b) => a - b);
  const segments = [];
  for (let i = 0; i + 1 < edges.length; i += 1) {
    const mid = (edges[i] + edges[i + 1]) / 2;
    const statusRun = runAt(status, mid);
    const instrumentRun = runAt(instrument, mid);
    const roleRun = runAt(role, mid);
    if (!statusRun && !instrumentRun && !roleRun) continue;
    const camera = roleRun !== null && roleRun.value === "camera";
    const type = camera ? "endoscope" : instrumentRun ? typeOf(instrumentRun.value) : null;
    segments.push({
      t0: edges[i],
      t1: edges[i + 1],
      type,
      color: camera ? MARK.endoscope : classColor(type),
      active: statusRun === null || statusRun.value === "active" || statusRun.value === "warning",
      // Read as under control, not merely drawn so for want of a reading.
      controlled: statusRun !== null && (statusRun.value === "active" || statusRun.value === "warning"),
      known: camera || instrumentRun !== null,
      key: camera || !instrumentRun ? null : instrumentRun.value,
      name: camera ? "Endoscope" : instrumentRun ? titleCase(instrumentRun.value) : "Unknown instrument",
    });
  }
  return segments;
}

// Everything the view needs, derived once per log.
function buildModel(intervals, typeOf) {
  const armSet = new Set();
  for (const entry of intervals) {
    if (entry.arm !== null && entry.lane !== "no_ui" && entry.lane !== "banner") armSet.add(entry.arm);
  }
  // The Xi always shows four columns. Assume them until the intervals
  // say otherwise, so the empty skeleton already has the final height.
  const arms = armSet.size ? [...armSet].sort((a, b) => a - b) : [1, 2, 3, 4];
  const events = [];
  const add = (event) => {
    events.push(event);
    return event;
  };
  const model = { arms, arm: new Map(), banners: [], noUi: [], events };

  for (const arm of arms) {
    const lanes = {};
    for (const entry of intervals) {
      if (entry.arm !== arm) continue;
      (lanes[entry.lane] = lanes[entry.lane] || []).push(entry);
    }
    for (const lane of ["status", "instrument", "role", "popup"]) lanes[lane] = lanes[lane] || [];
    // A system message in the name field ("remove instrument") is a
    // message, not an instrument: it joins the popups.
    const messages = lanes.instrument.filter((run) => typeOf(run.value) === "system_message");
    if (messages.length) {
      lanes.instrument = lanes.instrument.filter((run) => !messages.includes(run));
      lanes.popup = [...lanes.popup, ...messages].sort((a, b) => a.start_s - b.start_s);
    }
    const segments = bandSegments(lanes, typeOf);
    // One identity run per stretch of one instrument on the arm,
    // joined across short reading gaps. It is the instrument event.
    const identities = [];
    for (const segment of segments) {
      const last = identities[identities.length - 1];
      if (last && last.label === segment.name && segment.t0 - last.t1 <= IDENTITY_GAP_S) {
        last.t1 = segment.t1;
      } else if (segment.known) {
        identities.push(
          add({
            kind: "instrument",
            arm,
            t0: segment.t0,
            t1: segment.t1,
            label: segment.name,
            color: segment.color,
            type: segment.type,
            active_s: 0,
          })
        );
      } else {
        identities.push({ label: segment.name, t0: segment.t0, t1: segment.t1, placeholder: true });
      }
      const home = identities[identities.length - 1];
      segment.event = home.placeholder ? null : home;
      if (segment.active && !home.placeholder) home.active_s += segment.t1 - segment.t0;
    }
    // One control event per period the surgeon drives the arm, named
    // after the instrument on it: what "every time the camera moves"
    // asks for.
    const controls = [];
    for (const segment of segments) {
      if (!segment.controlled || !segment.event) continue;
      const last = controls[controls.length - 1];
      if (last && last.home === segment.event && segment.t0 - last.t1 <= CONTROL_GAP_S) last.t1 = segment.t1;
      else {
        controls.push(
          add({
            kind: "control",
            arm,
            t0: segment.t0,
            t1: segment.t1,
            label: segment.name,
            color: segment.color,
            type: segment.type,
            home: segment.event,
          })
        );
      }
      segment.control = controls[controls.length - 1];
    }
    const popups = lanes.popup.map((run) =>
      add({
        kind: "popup",
        arm,
        t0: run.start_s,
        t1: run.end_s,
        label: sentenceCase(run.value || "") || "Popup",
        color: MARK.popupMark,
      })
    );
    const pedals = [];
    for (const color of ["yellow", "blue"]) {
      for (const run of lanes[`pedal_${color}`] || []) {
        pedals.push(
          add({
            kind: "pedal",
            arm,
            t0: run.start_s,
            t1: run.end_s,
            label: run.value ? run.value.toUpperCase() : `${titleCase(color)} press`,
            pedal: color,
            color: color === "yellow" ? MARK.pedalYellow : MARK.pedalBlue,
          })
        );
      }
    }
    const simple = (lane, kind, label, color) =>
      (lanes[lane] || []).map((run) =>
        add({ kind, arm, t0: run.start_s, t1: run.end_s, label: label(run), color, value: run.value })
      );
    model.arm.set(arm, {
      segments,
      identities: identities.filter((entry) => !entry.placeholder),
      controls,
      popups,
      pedals,
      laser: simple("laser", "laser", () => "Laser on", MARK.laser),
      offscreen: simple(
        "offscreen",
        "offscreen",
        (run) => `Off-screen${run.value ? `, bar ${run.value}` : ""}`,
        MARK.warning
      ),
      association: simple("tool_association", "association", () => "Tool association", INK.secondary),
      warning: (lanes.status || [])
        .filter((run) => run.value === "warning")
        .map((run) =>
          add({ kind: "warning", arm, t0: run.start_s, t1: run.end_s, label: "Warning", color: MARK.warning })
        ),
    });
  }

  const banners = intervals.filter((entry) => entry.lane === "banner");
  model.banners = banners.map((run) =>
    add({
      kind: "banner",
      arm: null,
      t0: run.start_s,
      t1: run.end_s,
      label: sentenceCase(run.value || "") || "Banner",
      color: MARK.popupMark,
    })
  );
  model.noUi = intervals
    .filter((entry) => entry.lane === "no_ui")
    .map((run) =>
      add({ kind: "noui", arm: null, t0: run.start_s, t1: run.end_s, label: "No interface", color: INK.muted })
    );

  // Context: every arm event names the instrument that was on its arm,
  // and an instrument event names the one it replaced, so a list row
  // reads without the timeline.
  for (const lanes of model.arm.values()) {
    lanes.identities.forEach((identity, position) => {
      const previous = lanes.identities[position - 1];
      const gap = previous ? identity.t0 - previous.t1 : Infinity;
      // After a long pause the arm was empty: the instrument then
      // replaces nothing, it is mounted on an empty arm. Not so at the
      // start of the video or of the interface, where it may have
      // been there all along.
      const appeared = identity.t0 <= 1 || model.noUi.some((run) => Math.abs(run.t1 - identity.t0) <= 2);
      identity.ontoEmpty = gap > EMPTY_ARM_GAP_S && !appeared;
      identity.replaces =
        previous && !identity.ontoEmpty && previous.label !== identity.label ? previous.label : null;
    });
  }
  events.sort((a, b) => a.t0 - b.t0 || (a.arm ?? 0) - (b.arm ?? 0));
  events.forEach((event, index) => {
    event.id = index;
    event.duration = event.t1 - event.t0;
    event.folded = foldText(event.label);
    event.instrument = null;
    let home = event.kind === "instrument" ? event : null;
    if (event.kind !== "instrument" && event.arm !== null) {
      home =
        model.arm
          .get(event.arm)
          .identities.find((identity) => identity.t0 <= event.t0 && event.t0 < identity.t1) || null;
      event.instrument = home ? home.label : null;
    }
    event.instrumentSearch = home ? foldText(`${home.label} ${home.type || ""}`) : "";
    event.search = foldText(
      `${KIND_LABEL[event.kind]} ${event.label} ${event.type || ""} ${event.pedal || ""} ` +
        `${event.instrument || ""}`
    );
  });
  model.vocabulary = buildVocabulary(events);
  return model;
}

// The rows of the event list: the events in time order, with repeats
// of one pedal action or one popup on one instrument folded into a
// burst row. A burst whose id is in `expanded` is followed by its
// members.
function listRows(events, expanded) {
  const chains = new Map();
  const rows = [];
  for (const event of events) {
    const gap = BURST_GAP_S[event.kind];
    if (gap === undefined) {
      rows.push(event);
      continue;
    }
    const key = `${event.kind}|${event.arm}|${event.pedal}|${event.label}|${event.instrument}`;
    const chain = chains.get(key);
    if (chain && event.t0 - chain.t1 <= gap) {
      chain.children.push(event);
      chain.t1 = Math.max(chain.t1, event.t1);
    } else {
      const fresh = { t1: event.t1, children: [event] };
      chains.set(key, fresh);
      rows.push(fresh);
    }
  }
  // Presses of a short chain return to their own moment. The members
  // of an unfolded burst stay together under it, even where another
  // row started in between.
  const flat = [];
  for (const row of rows) {
    if (!row.children) flat.push(row);
    else if (row.children.length < BURST_MIN) flat.push(...row.children);
    else {
      const first = row.children[0];
      flat.push({
        burst: true,
        id: `b${first.id}`,
        kind: first.kind,
        arm: first.arm,
        pedal: first.pedal,
        color: first.color,
        label: first.label,
        count: row.children.length,
        instrument: first.instrument,
        t0: first.t0,
        t1: row.t1,
        duration: row.t1 - first.t0,
        held_s: row.children.reduce((sum, member) => sum + member.duration, 0),
        children: row.children,
      });
    }
  }
  flat.sort((a, b) => a.t0 - b.t0);
  const out = [];
  for (const row of flat) {
    out.push(row);
    if (row.burst && expanded.has(row.id)) {
      for (const member of row.children) out.push({ child: true, event: member, t0: member.t0 });
    }
  }
  return out;
}

// The same events, arranged by instrument instead of by time: one
// header row per instrument, in order of first use, followed by its
// own events when `isOpen(id)` says so. An event belongs to the
// instrument that was on its arm. The rest gather under one last
// heading. Inside a group the order is time again.
function instrumentRows(events, expanded, isOpen) {
  const groups = new Map();
  const fresh = (id, label) => ({ group: true, id, label, color: null, events: [], mounts: 0, mounted_s: 0 });
  const loose = fresh("g:", "Not tied to an instrument");
  for (const event of events) {
    const name = event.kind === "instrument" ? event.label : event.instrument;
    let home = loose;
    if (name) {
      home = groups.get(name);
      if (!home) {
        home = fresh(`g:${name}`, name);
        groups.set(name, home);
      }
    }
    if (!home.events.length) home.t0 = event.t0;
    home.events.push(event);
    if (event.kind === "instrument") {
      home.mounts += 1;
      home.mounted_s += event.duration;
      home.color = event.color;
    }
  }
  const rows = [];
  for (const home of [...groups.values(), loose]) {
    if (!home.events.length) continue;
    rows.push(home);
    if (isOpen(home.id)) rows.push(...listRows(home.events, expanded));
  }
  return rows;
}

// The case at a glance: one row per instrument, most used first, with
// how long it was mounted, how long the surgeon controlled it, and
// what its pedals did. A pedal action belongs to its instrument: CUT
// on scissors and FIRE on a stapler share a pedal and nothing else.
function caseSummary(model) {
  const rows = new Map();
  const row = (name) => {
    if (!rows.has(name)) {
      rows.set(name, {
        name,
        type: null,
        color: null,
        arms: new Set(),
        mounts: 0,
        mounted_s: 0,
        active_s: 0,
        actions: new Map(),
      });
    }
    return rows.get(name);
  };
  let presses = 0;
  for (const event of model.events) {
    if (event.kind === "instrument") {
      const home = row(event.label);
      home.type = event.type;
      home.color = event.color;
      home.arms.add(event.arm);
      home.mounts += 1;
      home.mounted_s += event.duration;
      home.active_s += event.active_s;
    } else if (event.kind === "pedal") {
      presses += 1;
      if (!event.instrument) continue;
      const actions = row(event.instrument).actions;
      const action = actions.get(event.label) || { label: event.label, pedal: event.pedal, count: 0, held_s: 0 };
      action.count += 1;
      action.held_s += event.duration;
      actions.set(event.label, action);
    }
  }
  const instruments = [...rows.values()]
    .filter((entry) => entry.mounts > 0)
    .sort((a, b) => b.active_s - a.active_s || b.mounted_s - a.mounted_s);
  for (const entry of instruments) {
    entry.arms = [...entry.arms].sort((a, b) => a - b);
    entry.actions = [...entry.actions.values()].sort((a, b) => b.count - a.count);
  }
  return {
    instruments,
    presses,
    no_ui_s: model.noUi.reduce((sum, event) => sum + event.duration, 0),
  };
}

// The filter suggestions: only things this log contains, with counts.
function buildVocabulary(events) {
  const entries = new Map();
  const note = (field, text, label, hint) => {
    const key = `${field}|${text}`;
    const entry = entries.get(key) || { field, text, label, hint, count: 0 };
    entry.count += 1;
    entries.set(key, entry);
  };
  for (const event of events) {
    note("kind", event.kind, KIND_LABEL[event.kind], "kind");
    if (event.arm !== null) note("arm", String(event.arm), `Arm ${event.arm}`, "arm");
    if (event.kind === "instrument") {
      note("instrument", event.folded, event.label, "instrument");
      if (event.type) note("instrument", foldText(event.type), classLabel(event.type), "class");
    } else if (event.kind === "pedal") note("pedal", event.folded, event.label, "pedal");
    else if (event.kind === "popup") note("popup", event.folded, event.label, "popup");
    else if (event.kind === "banner") note("banner", event.folded, event.label, "banner");
    else if (event.kind === "control") note("control", event.folded, event.label, "under control");
  }
  return [...entries.values()].sort((a, b) => b.count - a.count);
}

// "arm:3 pedal:coag "tip in cannula"" -> [{field, text}], text folded.
// A quoted phrase is one token. An unknown prefix is plain text. A
// minus directly in front negates a token: {field, text, not: true}.
function parseQuery(query) {
  const tokens = [];
  const pattern = /(-)?(?:([a-z]+):)?(?:"([^"]*)"?|(\S+))/gi;
  for (const match of String(query).matchAll(pattern)) {
    let field = match[2] ? match[2].toLowerCase() : null;
    let text = match[3] ?? match[4] ?? "";
    if (field === "action") field = "pedal";
    if (field === "text") field = null;
    if (field && !QUERY_FIELDS.includes(field)) {
      text = `${field} ${text}`;
      field = null;
    }
    const folded = foldText(text);
    if (folded) tokens.push(match[1] ? { field, text: folded, not: true } : { field, text: folded });
  }
  return tokens;
}

// The stretches of the video that playing "the listed events only"
// shows: each event with a moment of lead-in and of tail, so a short
// press is seen coming, and stretches that touch joined into one. The
// spans are in time order and do not overlap.
const PLAY_LEAD_S = 1;
const PLAY_TAIL_S = 0.5;
function playSpans(events, duration) {
  const spans = [];
  const ordered = [...events].sort((a, b) => a.t0 - b.t0);
  for (const event of ordered) {
    const t0 = Math.max(0, event.t0 - PLAY_LEAD_S);
    const t1 = Math.min(duration, event.t1 + PLAY_TAIL_S);
    const last = spans[spans.length - 1];
    if (last && t0 <= last.t1) last.t1 = Math.max(last.t1, t1);
    else spans.push({ t0, t1 });
  }
  return spans;
}

// The span that holds `time` or, between spans, the next one, or null
// after the last.
function spanFrom(spans, time) {
  let low = 0;
  let high = spans.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (spans[middle].t1 > time) high = middle;
    else low = middle + 1;
  }
  return low < spans.length ? spans[low] : null;
}

// Whether a query asks for a kind by name: with a token of the kind's
// own field ("control:endoscope") or a kind token that reads as it
// ("kind:control").
function namesKind(tokens, kind) {
  return tokens.some(
    (token) =>
      !token.not &&
      (token.field === kind ||
        (token.field === "kind" && (kind.startsWith(token.text) || foldText(KIND_LABEL[kind]).includes(token.text))))
  );
}

// Whether two tokens ask the same thing.
function sameToken(a, b) {
  return a.field === b.field && a.text === b.text && Boolean(a.not) === Boolean(b.not);
}

function formatQuery(tokens) {
  return tokens
    .map((token) => {
      const text = token.text.includes(" ") ? `"${token.text}"` : token.text;
      return `${token.not ? "-" : ""}${token.field ? `${token.field}:${text}` : text}`;
    })
    .join(" ");
}

function tokenMatches(event, token) {
  if (token.field === null) return event.search.includes(token.text);
  if (token.field === "name") return true;
  if (token.field === "arm") return String(event.arm) === token.text;
  if (token.field === "kind") {
    return event.kind.startsWith(token.text) || foldText(KIND_LABEL[event.kind]).includes(token.text);
  }
  // An instrument token finds the instrument itself and everything
  // that happened on its arm while it was mounted.
  if (token.field === "instrument") return event.instrumentSearch.includes(token.text);
  if (token.field === "pedal") {
    return event.kind === "pedal" && `${event.folded} ${event.pedal}`.includes(token.text);
  }
  // A control token names the instrument under control, or its class.
  if (token.field === "control") return event.kind === "control" && event.instrumentSearch.includes(token.text);
  return event.kind === token.field && event.folded.includes(token.text);
}

// Tokens of one field are alternatives. Fields narrow each other.
// "pedal:cut pedal:coag arm:1" is cut or coag, on arm 1. Plain words
// must all be found. An event a negated token matches never passes.
function eventMatches(event, tokens) {
  const fields = new Map();
  for (const token of tokens) {
    const hit = tokenMatches(event, token);
    if (token.not) {
      if (hit && token.field !== "name") return false;
    } else if (token.field === null) {
      if (!hit) return false;
    } else fields.set(token.field, fields.get(token.field) || hit);
  }
  for (const hit of fields.values()) if (!hit) return false;
  return true;
}

// The vertical layout fills a given height: the banner row, then one
// equal row per arm. Each enabled lane takes a share of its row by
// weight, between a smallest and largest thickness, so switching a
// lane on thins its neighbors and moves nothing outside the row. When
// the height is too small, the rows keep their smallest size and the
// caller scrolls.
const LANE_SHAPE = {
  band: { weight: 3, min: 14, max: 34 },
  popup: { weight: 2, min: 7, max: 16 },
  indicators: { weight: 1, min: 5, max: 10 },
  pedals: { weight: 1.2, min: 5, max: 12 },
  laser: { weight: 0.8, min: 4, max: 8 },
};
const MIN_ARM_ROW_H = 48;

function laneLayout(model, layers, available) {
  const rows = [];
  let y = 0;
  if (layers.banner) {
    rows.push({ kind: "banner", top: y, height: BANNER_ROW_H, sep: true });
    y += BANNER_ROW_H;
  }
  const kinds = [];
  if (layers.instruments) kinds.push("band");
  if (layers.popups) kinds.push("popup");
  // The three indicators are sparse: they share one lane.
  if (INDICATOR_KEYS.some((key) => layers[key])) kinds.push("indicators");
  if (layers.pedals) kinds.push("pedals");
  if (layers.laser) kinds.push("laser");

  const labelHeight = layers.instruments ? LABEL_ROW_H + 1 : 0;
  const gaps = GROUP_PAD * (kinds.length + 1);
  const smallest = labelHeight + gaps + kinds.reduce((sum, kind) => sum + LANE_SHAPE[kind].min, 0);
  const arms = Math.max(1, model.arms.length);
  const rowHeight = Math.max(MIN_ARM_ROW_H, smallest, Math.floor(((available || 0) - y) / arms));

  // Share the free height by weight. A lane that hits a limit keeps
  // it, and the others share what is left.
  const heights = new Map();
  let free = rowHeight - labelHeight - gaps;
  let open = [...kinds];
  while (open.length) {
    const weight = open.reduce((sum, kind) => sum + LANE_SHAPE[kind].weight, 0);
    const pinned = open.filter((kind) => {
      const shape = LANE_SHAPE[kind];
      const share = (free * shape.weight) / weight;
      if (share >= shape.min && share <= shape.max) return false;
      heights.set(kind, share < shape.min ? shape.min : shape.max);
      return true;
    });
    if (!pinned.length) {
      for (const kind of open) heights.set(kind, Math.floor((free * LANE_SHAPE[kind].weight) / weight));
      break;
    }
    for (const kind of pinned) free -= heights.get(kind);
    open = open.filter((kind) => !pinned.includes(kind));
  }
  const used = labelHeight + gaps + kinds.reduce((sum, kind) => sum + heights.get(kind), 0);
  const strips = [];
  let offset = GROUP_PAD + Math.max(0, Math.floor((rowHeight - used) / 2));
  if (layers.instruments) {
    strips.push({ kind: "label", top: offset, height: LABEL_ROW_H });
    offset += labelHeight;
  }
  for (const kind of kinds) {
    strips.push({ kind, top: offset, height: heights.get(kind) });
    offset += heights.get(kind) + GROUP_PAD;
  }
  model.arms.forEach((arm, position) => {
    rows.push({
      kind: "arm",
      arm,
      top: y,
      height: rowHeight,
      strips,
      sep: position < model.arms.length - 1,
    });
    y += rowHeight;
  });
  return { rows, height: y, strips };
}

function stripRect(row, kind) {
  const strip = row.strips.find((entry) => entry.kind === kind);
  return strip ? { top: row.top + strip.top, height: strip.height } : null;
}

// What the interface showed at one moment, for the rail readout.
function stateAt(model, t) {
  const within = (event) => event.t0 <= t && t < event.t1;
  const arms = new Map();
  for (const arm of model.arms) {
    const lanes = model.arm.get(arm);
    const segment = lanes ? lanes.segments.find(within) : null;
    arms.set(arm, {
      segment: segment || null,
      pedals: lanes ? lanes.pedals.filter(within) : [],
      popups: lanes ? lanes.popups.filter(within) : [],
      laser: lanes ? lanes.laser.some(within) : false,
      warning: lanes ? lanes.warning.some(within) : false,
    });
  }
  return {
    arms,
    banner: model.banners.find(within) || null,
    noUi: model.noUi.some(within),
  };
}
