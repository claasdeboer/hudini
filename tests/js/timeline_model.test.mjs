// Tests for the timeline model: the pure functions that turn intervals
// into events, list rows, filter matches and lane layout. The two
// scripts load into one context with a stub of the few DOM calls
// shared.js makes when it loads.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

const STATIC = join(dirname(fileURLToPath(import.meta.url)), "../../src/hudini/web/static");

function loadModel() {
  const context = vm.createContext({
    document: { documentElement: {} },
    getComputedStyle: () => ({ getPropertyValue: () => "#000000" }),
    window: { localStorage: { getItem: () => null, setItem: () => {} } },
  });
  for (const name of ["shared.js", "timeline_model.js"]) {
    vm.runInContext(readFileSync(join(STATIC, name), "utf8"), context, { filename: name });
  }
  return vm.runInContext(
    "({ buildModel, listRows, instrumentRows, parseQuery, formatQuery, eventMatches, sameToken, namesKind, playSpans, spanFrom, laneLayout, stateAt, DEFAULT_LAYERS, LAYERS })",
    context
  );
}

const model = loadModel();
const run = (lane, arm, start_s, end_s, value = null) => ({ lane, arm, column: arm, start_s, end_s, value });
const TYPES = { "sureform 60": "stapler", "cadiere forceps": "grasper", "remove instrument": "system_message" };
const typeOf = (name) => TYPES[name] || null;
const plain = (value) => JSON.parse(JSON.stringify(value));

// One arm: forceps, then a stapler that fires; a popup; a system message.
function caseIntervals() {
  return [
    run("instrument", 1, 0, 100, "cadiere forceps"),
    run("instrument", 1, 100, 110, "remove instrument"),
    run("instrument", 1, 110, 300, "sureform 60"),
    run("status", 1, 0, 150, "inactive"),
    run("status", 1, 150, 300, "active"),
    run("popup", 1, 120, 125, "ready to fire"),
    run("pedal_yellow", 1, 200, 204, "fire"),
    run("pedal_blue", 1, 160, 161, "clamp"),
    run("pedal_blue", 1, 163, 164, "clamp"),
    run("pedal_blue", 1, 166, 167, "clamp"),
    run("banner", null, 0, 50, "training instrument"),
    run("no_ui", null, 400, 420),
  ];
}

test("events name the instrument on their arm", () => {
  const built = model.buildModel(caseIntervals(), typeOf);
  const fire = built.events.find((event) => event.kind === "pedal" && event.label === "FIRE");
  assert.equal(fire.instrument, "Sureform 60");
  assert.equal(fire.pedal, "yellow");
  const popup = built.events.find((event) => event.label === "Ready to fire");
  assert.equal(popup.instrument, "Sureform 60");
});

test("an instrument event says what it replaced", () => {
  const built = model.buildModel(caseIntervals(), typeOf);
  const mounts = built.events.filter((event) => event.kind === "instrument");
  assert.deepEqual(plain(mounts.map((event) => [event.label, event.replaces])), [
    ["Cadiere Forceps", null],
    ["Sureform 60", "Cadiere Forceps"],
  ]);
});

test("a system message in the name field is a popup, not an instrument", () => {
  const built = model.buildModel(caseIntervals(), typeOf);
  const message = built.events.find((event) => event.label === "Remove instrument");
  assert.equal(message.kind, "popup");
  assert.ok(!built.events.some((event) => event.kind === "instrument" && event.label === "Remove Instrument"));
});

test("time under control counts only the active part of a mount", () => {
  const built = model.buildModel(caseIntervals(), typeOf);
  const stapler = built.events.find((event) => event.label === "Sureform 60");
  assert.equal(stapler.active_s, 150);
});

test("three presses in a row fold into one burst; two stay apart", () => {
  const built = model.buildModel(caseIntervals(), typeOf);
  const rows = model.listRows(built.events, new Set());
  const burst = rows.find((row) => row.burst);
  assert.equal(burst.label, "CLAMP");
  assert.equal(burst.count, 3);
  assert.equal(burst.t0, 160);
  assert.equal(burst.t1, 167);
  assert.ok(!rows.some((row) => !row.burst && row.label === "CLAMP"));

  const two = caseIntervals().filter((entry) => entry.start_s !== 166);
  const twoRows = model.listRows(model.buildModel(two, typeOf).events, new Set());
  assert.ok(!twoRows.some((row) => row.burst));
  assert.equal(twoRows.filter((row) => row.label === "CLAMP").length, 2);
});

test("presses too far apart do not fold", () => {
  const apart = caseIntervals().map((entry) =>
    entry.start_s === 166 ? run("pedal_blue", 1, 190, 191, "clamp") : entry
  );
  const rows = model.listRows(model.buildModel(apart, typeOf).events, new Set());
  assert.ok(!rows.some((row) => row.burst));
});

test("an unfolded burst lists its members right under it", () => {
  const built = model.buildModel(caseIntervals(), typeOf);
  const folded = model.listRows(built.events, new Set());
  const burst = folded.find((row) => row.burst);
  const rows = model.listRows(built.events, new Set([burst.id]));
  const at = rows.findIndex((row) => row.burst);
  assert.deepEqual(plain(rows.slice(at + 1, at + 4).map((row) => [row.child, row.event.t0])), [
    [true, 160],
    [true, 163],
    [true, 166],
  ]);
});

test("grouping by instrument gathers each instrument's events", () => {
  const built = model.buildModel(caseIntervals(), typeOf);
  const heads = model.instrumentRows(built.events, new Set(), () => false);
  assert.deepEqual(plain(heads.map((row) => row.label)), [
    "Cadiere Forceps",
    "Sureform 60",
    "Not tied to an instrument",
  ]);
  const stapler = heads[1];
  assert.equal(stapler.mounts, 1);
  assert.equal(stapler.mounted_s, 190);
  const open = model.instrumentRows(built.events, new Set(), (id) => id === stapler.id);
  assert.ok(open.length > heads.length);
});

test("a query parses into fields, phrases and aliases", () => {
  assert.deepEqual(plain(model.parseQuery('arm:3 pedal:COAG "tip in cannula" action:fire text:grip bogus:x')), [
    { field: "arm", text: "3" },
    { field: "pedal", text: "coag" },
    { field: null, text: "tip in cannula" },
    { field: "pedal", text: "fire" },
    { field: null, text: "grip" },
    { field: null, text: "bogus x" },
  ]);
});

test("a name token names a file and excludes no event", () => {
  assert.deepEqual(plain(model.parseQuery("name:case_001")), [{ field: "name", text: "case 001" }]);
  const built = model.buildModel(caseIntervals(), typeOf);
  const tokens = model.parseQuery("name:anything pedal:fire");
  assert.equal(built.events.filter((event) => model.eventMatches(event, tokens)).length, 1);
});

test("a formatted query parses back to the same tokens", () => {
  const tokens = model.parseQuery('instrument:"sureform 60" pedal:fire grip');
  assert.deepEqual(plain(model.parseQuery(model.formatQuery(tokens))), plain(tokens));
});

test("tokens of one field are alternatives; fields narrow each other", () => {
  const built = model.buildModel(caseIntervals(), typeOf);
  const count = (query) =>
    built.events.filter((event) => model.eventMatches(event, model.parseQuery(query))).length;
  assert.equal(count("pedal:fire"), 1);
  assert.equal(count("pedal:fire pedal:clamp"), 4);
  assert.equal(count("pedal:fire pedal:clamp arm:2"), 0);
  assert.equal(count("instrument:stapler pedal:fire"), 1);
  assert.equal(count("instrument:grasper pedal:fire"), 0);
  // plain words must all be found
  assert.equal(count("fire ready"), 1);
  assert.equal(count("fire clamp"), 0);
});

test("a minus in front negates a token and excludes what it matches", () => {
  assert.deepEqual(plain(model.parseQuery('-pedal:fire -"tip in" tip-up a - b')), [
    { field: "pedal", text: "fire", not: true },
    { field: null, text: "tip in", not: true },
    { field: null, text: "tip up" },
    { field: null, text: "a" },
    { field: null, text: "b" },
  ]);
  const tokens = model.parseQuery('instrument:sureform -pedal:fire -"tip in"');
  assert.deepEqual(plain(model.parseQuery(model.formatQuery(tokens))), plain(tokens));
  assert.equal(model.sameToken(tokens[1], { field: "pedal", text: "fire" }), false);
  const built = model.buildModel(caseIntervals(), typeOf);
  const count = (query) =>
    built.events.filter((event) => model.eventMatches(event, model.parseQuery(query))).length;
  assert.equal(count("kind:pedal"), 4);
  assert.equal(count("kind:pedal -pedal:fire"), 3);
  assert.equal(count("-kind:pedal"), built.events.length - 4);
  assert.equal(count("pedal:fire -name:anything"), 1);
});

test("each period under control is an event named after its instrument", () => {
  const built = model.buildModel(
    [
      run("instrument", 1, 0, 20, "sureform 60"),
      run("instrument", 1, 20, 40, "cadiere forceps"),
      run("status", 1, 0, 10, "active"),
      run("status", 1, 10, 10.5, "inactive"),
      run("status", 1, 10.5, 30, "active"),
      run("status", 1, 30, 35, "inactive"),
      run("status", 1, 35, 40, "active"),
      run("role", 2, 0, 40, "camera"),
      run("status", 2, 5, 8, "active"),
    ],
    typeOf
  );
  const held = built.events.filter((event) => event.kind === "control");
  assert.deepEqual(plain(held.map((event) => [event.arm, event.t0, event.t1, event.label])), [
    [1, 0, 20, "Sureform 60"], // one period over the half-second dropout, up to the exchange
    [2, 5, 8, "Endoscope"],
    [1, 20, 30, "Cadiere Forceps"],
    [1, 35, 40, "Cadiere Forceps"],
  ]);
  const count = (query) =>
    built.events.filter((event) => model.eventMatches(event, model.parseQuery(query))).length;
  assert.equal(count("control:endoscope"), 1);
  assert.equal(count("control:stapler"), 1);
  assert.equal(count("kind:control arm:1"), 3);
  assert.equal(model.namesKind(model.parseQuery("control:endoscope"), "control"), true);
  assert.equal(model.namesKind(model.parseQuery("kind:control"), "control"), true);
  assert.equal(model.namesKind(model.parseQuery("instrument:endoscope"), "control"), false);
  assert.equal(model.namesKind(model.parseQuery("-kind:control"), "control"), false);
});

test("playing the listed events only runs through each with a lead-in and skips the rest", () => {
  const events = [
    { t0: 10, t1: 12 },
    { t0: 12.2, t1: 13 }, // touches the first once both have their margins
    { t0: 50, t1: 50.1 },
    { t0: 0.3, t1: 0.5 }, // out of order, and its lead-in stops at the start
    { t0: 99.8, t1: 100 }, // its tail stops at the end
  ];
  const spans = model.playSpans(events, 100);
  assert.deepEqual(plain(spans), [
    { t0: 0, t1: 1 },
    { t0: 9, t1: 13.5 },
    { t0: 49, t1: 50.6 },
    { t0: 98.8, t1: 100 },
  ]);
  assert.deepEqual(plain(model.spanFrom(spans, 0.5)), { t0: 0, t1: 1 }); // inside one
  assert.deepEqual(plain(model.spanFrom(spans, 20)), { t0: 49, t1: 50.6 }); // between two: the next
  assert.deepEqual(plain(model.spanFrom(spans, 13.5)), { t0: 49, t1: 50.6 }); // at an end: on
  assert.equal(model.spanFrom(spans, 100), null); // after the last
  assert.deepEqual(plain(model.playSpans([], 100)), []);
});

test("an instrument on an arm that stood empty replaces nothing", () => {
  const built = model.buildModel(
    [
      run("instrument", 1, 0, 100, "cadiere forceps"),
      run("instrument", 1, 110, 200, "sureform 60"),
      run("instrument", 1, 400, 500, "cadiere forceps"),
      run("instrument", 2, 300, 500, "sureform 60"),
      run("no_ui", null, 600, 700),
      run("instrument", 3, 700, 800, "cadiere forceps"),
    ],
    typeOf
  );
  const mounts = built.events.filter((event) => event.kind === "instrument");
  assert.deepEqual(plain(mounts.map((event) => [event.arm, event.t0, event.replaces, event.ontoEmpty])), [
    [1, 0, null, false], // there from the start
    [1, 110, "Cadiere Forceps", false], // an exchange
    [2, 300, null, true], // first on its arm, well into the video
    [1, 400, null, true], // after 200 s without an instrument
    [3, 700, null, false], // the interface came back with it mounted
  ]);
});

test("an instrument token finds what happened while it was mounted", () => {
  const built = model.buildModel(caseIntervals(), typeOf);
  const kinds = built.events
    .filter((event) => model.eventMatches(event, model.parseQuery("instrument:sureform")))
    .map((event) => event.kind);
  assert.ok(kinds.includes("instrument"));
  assert.ok(kinds.includes("pedal"));
  assert.ok(kinds.includes("popup"));
});

test("arm rows keep one height whatever lanes are on", () => {
  const built = model.buildModel(caseIntervals(), typeOf);
  const all = Object.fromEntries(model.LAYERS.map((layer) => [layer.key, true]));
  const few = { ...all, popups: false, pedals: false, laser: false, offscreen: false, association: false, warning: false };
  const heights = (layers) =>
    model.laneLayout(built, layers, 400).rows.filter((row) => row.kind === "arm").map((row) => row.height);
  assert.deepEqual(heights(all), heights(few));
  assert.deepEqual(heights(all), heights(model.DEFAULT_LAYERS));
});

test("lanes stay inside their row and do not overlap", () => {
  const built = model.buildModel(caseIntervals(), typeOf);
  for (const available of [120, 300, 700]) {
    const layout = model.laneLayout(built, model.DEFAULT_LAYERS, available);
    const row = layout.rows.find((entry) => entry.kind === "arm");
    let bottom = 0;
    for (const strip of row.strips) {
      assert.ok(strip.top >= bottom, `strip ${strip.kind} overlaps at ${available}`);
      bottom = strip.top + strip.height;
    }
    assert.ok(bottom <= row.height, `strips overflow the row at ${available}`);
  }
});

test("a short panel keeps the smallest rows instead of squashing them", () => {
  const built = model.buildModel(caseIntervals(), typeOf);
  const layout = model.laneLayout(built, model.DEFAULT_LAYERS, 10);
  assert.ok(layout.height > 10);
  assert.ok(layout.rows.find((row) => row.kind === "arm").height >= 48);
});

test("the state at a moment reads the arm's instrument, pedals and popups", () => {
  const built = model.buildModel(caseIntervals(), typeOf);
  const firing = model.stateAt(built, 201).arms.get(1);
  assert.equal(firing.segment.name, "Sureform 60");
  assert.equal(firing.segment.active, true);
  assert.deepEqual(plain(firing.pedals.map((pedal) => pedal.label)), ["FIRE"]);
  assert.equal(model.stateAt(built, 410).noUi, true);
});
