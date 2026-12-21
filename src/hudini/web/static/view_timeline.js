"use strict";
// The timeline view: a workspace that fills the viewport. The video
// and the event list sit on top. The timeline below shares one x-axis
// between the overview, the ruler and the lanes. The rail left of the
// lanes reads out what each arm shows at the playhead. The plot is one
// canvas. The model in timeline_model.js decides what it draws.

const MIN_SPAN_S = 1.0;
const RATES = [1, 2, 4, 8];

function renderTimelineView(root, data, name, navigateBack) {
  const params = hashParams();
  const state = {
    layers: loadLayers(),
    view: { t0: 0, span: 1 },
    duration: 1,
    time: 0,
    model: buildModel([], () => null),
    layout: null,
    row: null,
    marks: [],
    fps: 1,
    tokens: parseQuery(params.get("q") || ""),
    draft: [],
    matches: null,
    visible: [],
    rows: [],
    expanded: new Set(),
    grouping: window.localStorage.getItem("hudini.grouping") === "instrument" ? "instrument" : "time",
    // Play only the listed events. `playSpans` is what that plays.
    eventsOnly: false,
    playSpans: [],
    listHidden: new Set(),
    namedKinds: [],
    side: "events",
    openGroups: new Set(),
    closedGroups: new Set(),
    selected: null,
    loop: false,
    rate: 0,
    current: -1,
    readout: "",
    pendingG: false,
    pendingZ: false,
    dragging: false,
    suppressClick: false,
    listHover: false,
    ready: false,
    frame: 0,
  };

  const typeMap = new Map();
  const typeOf = (instrument) => typeMap.get(instrument) || null;

  // -- static skeleton -----------------------------------------------------
  const video = el("video", { preload: "metadata" });
  const stageNote = el("div.stage-note", { hidden: "hidden" });
  const playButton = el("button.playbtn", { title: "Play or pause (Space)", onclick: togglePlay });
  // The current time, then the length, right before the transport.
  const timeNow = el("b", { title: "Current time" });
  const timeTotal = el("span", { title: "Length of the video" });
  const clock = el("span.clock", {}, timeNow, el("i", { text: "/" }), timeTotal);
  const rateSeg = el("span.seg", { title: "Playback speed (< / >)" });
  // Play the listed events only: the video runs through each event in
  // the list and jumps over what lies between them.
  const eventsOnlyButton = el("button.toggle.events-only", { text: "Events only", onclick: toggleEventsOnly });
  const zoomLabel = el("span.seg-label", { text: "1.0×", title: "Zoom" });
  const lanePanel = el("div.lanepanel");
  const lanesButton = el("button.wide", {
    title: "Show or hide lanes",
    onclick: () => {
      lanePanel.classList.toggle("open");
      fitLanePanel();
    },
  });
  // The panel opens upward. In a short window it scrolls instead of
  // going past the top of the page.
  function fitLanePanel() {
    if (!lanePanel.classList.contains("open")) return;
    lanePanel.style.maxHeight = `${Math.max(120, lanesButton.getBoundingClientRect().top - 12)}px`;
  }
  const lanesReset = el(
    "button",
    {
      title: "Back to the default lanes",
      hidden: "hidden",
      onclick: () => setLayers({ ...DEFAULT_LAYERS }),
    },
    icon("arrow_counter_clockwise", 14)
  );
  const kindToggles = el("span.kinds");
  // The side panel has two faces: the events, and the case at a glance.
  const sideTabs = el("div.tabs", { role: "tablist" });
  const summaryPane = el("div.summary", { hidden: "hidden" });
  // One switch with a verb: the list is in time order unless this is on.
  const groupingSeg = el("button.toggle", {
    title: "List the events under their instrument instead of in one time-ordered list",
  });
  // The filter box. The page owns the tokens.
  const filter = createFilterBox({
    className: "tl-filter",
    placeholder: "Filter events",
    unit: "events",
    clearTitle: "Clear the filter (Esc)",
    debounce: 90,
    tokens: () => state.tokens,
    vocabulary: () => state.model.vocabulary,
    // Before anything is typed: the kinds of event and the arms.
    whenEmpty: (option) => option.field === "kind" || option.field === "arm",
    onCommit: (tokens) => commitTokens(tokens),
    onRemove: (tokens) => setTokens(tokens),
    onClear: () => setTokens([]),
    onDraft: (text) => applyDraft(text),
    // With nothing left to commit, Enter walks the matches, as in a
    // find bar: Enter for the next, Shift+Enter for the previous.
    onEnterEmpty: (shift) => stepEvent(shift ? -1 : 1),
  });
  const eventCount = filter.count;
  eventCount.title = "Events in the list";
  const overviewCanvas = el("canvas");
  const miniWindow = el("div.mini-window");
  const miniHead = el("div.mini-head");
  const ticks = el("div.ticks");
  const rail = el("div.rail");
  const plotCanvas = el("canvas");
  const playhead = el("div.playhead");
  const selectBox = el("div.selection", { hidden: "hidden" });
  const hoverLine = el("div.hoverline", { hidden: "hidden" });
  const lanesHint = el(
    "div.lanes-hint",
    { hidden: "hidden" },
    "Every lane is hidden. ",
    el("button", { text: "Show the default lanes", onclick: () => setLayers({ ...DEFAULT_LAYERS }) })
  );
  const plotWrap = el("div.plot-wrap", {}, plotCanvas, selectBox, hoverLine, playhead, lanesHint);
  const tooltip = el("div.tooltip");
  const eventPad = el("div.evpad");
  const eventList = el("div.evlist", {}, eventPad);
  const detail = el("div.detail", { hidden: "hidden" });
  // The keys follow vim where vim has an answer: h and l move along
  // the line (time), j and k move through the rows (events), w and b
  // step by word (event), / searches and n repeats it, g and G are the
  // ends, z shapes the view, y yanks.
  const keyhelp = keyHelpPanel([
    ["Time"],
    ["Space", "play or pause"],
    ["h / l", "one frame back / forward"],
    ["H / L | ← / →", "5 seconds back / forward"],
    ["gg / G", "start / end of the video"],
    ["1 … 9", "jump to 10% … 90% of the video"],
    ["f", "full screen, also a double-click on the picture"],
    ["< / >", "slower / faster playback"],
    ["e", "play the listed events only, skipping what lies between"],
    ["Events"],
    ["j / k | ↓ / ↑", "next / previous event"],
    ["w / b", "the same, as a motion along the timeline"],
    ["/", "filter events. A minus in front excludes, as in -pedal:coag"],
    ["control:endoscope", "as a filter: every period the camera is under control"],
    ["n / N", "next / previous match"],
    ["za", "fold or unfold the selected burst or group"],
    ["o", "loop the selected event"],
    ["y", "copy the current time"],
    ["View"],
    ["zi / zo | + / −", "zoom in / out at the playhead"],
    ["zz", "center on the playhead"],
    ["zf", "fit the whole video"],
    ["zs", "zoom to the selected event"],
    ["Esc", "close, deselect, clear the filter, then back"],
    ["?", "this overlay"],
    ["Mouse"],
    ["click the picture", "play or pause"],
    ["click the overview", "jump there"],
    ["drag", "zoom into the dragged span"],
    ["scroll", "zoom at the cursor, with shift to pan"],
    ["drag a divider", "resize a pane, double-click to reset"],
  ]);

  const eventsPane = el(
    "div.events-pane",
    {},
    el("div.side-find", {}, filter.node, groupingSeg),
    el("div.side-head", {}, kindToggles),
    eventList,
    detail
  );

  // Full screen shows the player alone: the picture with its transport.
  const fullscreenButton = el(
    "button.tbtn.fs",
    { title: "Full screen (f)", onclick: toggleFullscreen },
    icon("corners_out", 16)
  );
  // The transport sits centered under the video, as in a player:
  // event steps outside, frame steps inside, play in the middle.
  const transportButton = (title, name, size, onclick) =>
    el("button.tbtn", { title, onclick }, icon(name, size));
  const lanesScroll = el("div.lanes-scroll", {}, el("div.tl-row", {}, rail, plotWrap));
  const splitRows = el("div.split.split-y", { title: "Drag to resize the timeline" });
  const splitCols = el("div.split.split-x", { title: "Drag to resize the event list" });
  const workspace = el(
    "div.ws",
    {},
    el(
      "div.ws-top",
      {},
      // The player: the video with its transport below.
      el(
        "div.player",
        {},
        el("div.stage", {}, video, stageNote),
        el(
          "div.transport",
          {},
          // Left of the buttons: the keys' help at the edge, the
          // clock against the buttons. Right of them: the speed.
          el(
            "span.tr-left",
            {},
            el(
              "button.btn",
              { title: "Keyboard shortcuts (?)", onclick: () => keyhelp.toggleOpen() },
              icon("keyboard", 16),
              "Keys"
            ),
            el("span.grow"),
            clock
          ),
          el(
            "span.tl-center",
            {},
            transportButton("Previous event (k)", "skip_back", 18, () => stepEvent(-1)),
            transportButton("One frame back (h)", "caret_left", 18, () => seek(state.time - 1 / state.fps)),
            playButton,
            transportButton("One frame forward (l)", "caret_right", 18, () => seek(state.time + 1 / state.fps)),
            transportButton("Next event (j)", "skip_forward", 18, () => stepEvent(1))
          ),
          el("span.tr-right", {}, eventsOnlyButton, rateSeg, fullscreenButton)
        )
      ),
      splitCols,
      el(
        "aside.side",
        {},
        sideTabs,
        eventsPane,
        summaryPane
      )
    ),
    splitRows,
    el(
      "div.tl",
      {},
      el(
        "div.tl-row.tl-head",
        {},
        // The cell above the arm tiles: which lanes show, and how far
        // the ruler beside it is zoomed.
        el(
          "div.tc-cell",
          {},
          el("span.seg.railseg", {}, lanesButton, lanesReset),
          lanePanel,
          el(
            "span.seg.railseg",
            {},
            el("button", { title: "Zoom out (−)", onclick: () => zoomBy(2) }, icon("magnifying_glass_minus", 14)),
            zoomLabel,
            el("button", { title: "Zoom in (+)", onclick: () => zoomBy(0.5) }, icon("magnifying_glass_plus", 14)),
            el(
              "button",
              { title: "Fit the whole video (zf)", onclick: () => setView(0, state.duration) },
              icon("arrows_out_line_horizontal", 14)
            )
          )
        ),
        el("div", {}, el("div.overview-wrap", {}, overviewCanvas, miniWindow, miniHead), ticks)
      ),
      lanesScroll
    )
  );

  // -- pane sizes ----------------------------------------------------------
  // Two splitters: the timeline's height and the event list's width.
  // The sizes are the person's, remembered per browser, and never
  // change with what the panes hold.
  const LAYOUT_STORE = "hudini.panes";
  const panes = { timeline: null, side: null };
  try {
    Object.assign(panes, JSON.parse(window.localStorage.getItem(LAYOUT_STORE) || "{}"));
  } catch {
    // An unreadable store only costs the remembered sizes.
  }

  function applyPanes() {
    const room = window.innerHeight - 48;
    const timeline = Math.max(230, Math.min(room - 150, panes.timeline ?? Math.round(room * 0.5)));
    // The player keeps room for its transport.
    const side = Math.max(280, Math.min(window.innerWidth - 760, panes.side ?? 400));
    root.style.setProperty("--tl-h", `${timeline}px`);
    root.style.setProperty("--side-w", `${side}px`);
  }

  function dragSplit(handle, read) {
    handle.addEventListener("mousedown", (down) => {
      if (down.button !== 0) return;
      down.preventDefault();
      handle.classList.add("dragging");
      const move = (moved) => {
        Object.assign(panes, read(moved));
        applyPanes();
        onResize();
      };
      const stop = () => {
        handle.classList.remove("dragging");
        window.removeEventListener("mousemove", move);
        window.removeEventListener("mouseup", stop);
        try {
          window.localStorage.setItem(LAYOUT_STORE, JSON.stringify(panes));
        } catch {
          // The sizes still hold for this visit.
        }
      };
      window.addEventListener("mousemove", move);
      window.addEventListener("mouseup", stop);
    });
    // A double click returns the pane to its default size.
    handle.addEventListener("dblclick", () => {
      Object.assign(panes, read(null));
      applyPanes();
      onResize();
      window.localStorage.setItem(LAYOUT_STORE, JSON.stringify(panes));
    });
  }
  dragSplit(splitRows, (moved) => ({ timeline: moved ? window.innerHeight - moved.clientY : null }));
  dragSplit(splitCols, (moved) => ({ side: moved ? window.innerWidth - moved.clientX : null }));
  applyPanes();

  const leaf = name.slice(name.lastIndexOf("/") + 1);
  const folders = name.includes("/") ? name.slice(0, name.lastIndexOf("/")).split("/") : [];
  // The title sits centered over the video: the header shares the
  // workspace's columns, so its first cell is exactly as wide as the
  // stage below it.
  const title = el("span.vtitle", { title: name });
  // Each folder of the path lists the archive's videos under it.
  folders.forEach((folder, depth) => {
    const path = folders.slice(0, depth + 1).join("/");
    const part = navigateBack
      ? el("button.vfolder", {
          text: folder,
          title: `List the videos in ${path}`,
          onclick: () => {
            window.location.hash = `#/?q=${encodeURIComponent(`name:"${path}"`)}`;
          },
        })
      : el("span.vfolder", { text: folder });
    title.append(part, el("span.sep", { text: "/" }));
  });
  title.append(el("b", { text: leaf }));

  root.replaceChildren(
    el(
      "header.topbar.viewer",
      {},
      el(
        "div.tb-stage",
        {},
        brandMark(navigateBack),
        navigateBack
          ? el("button.back", { title: "Back to the archive (Esc)", onclick: navigateBack }, icon("arrow_left", 13), "Archive")
          : null,
        title
      ),
      el("span"),
      el("div.tb-side")
    ),
    workspace,
    tooltip,
    keyhelp
  );

  // -- time ----------------------------------------------------------------
  // state.time is the truth. The video follows it on a seek and leads
  // it during playback. Without a video file the lanes still scrub.
  function seek(t, options) {
    state.time = Math.max(0, Math.min(state.duration, t));
    if (state.ready) video.currentTime = state.time;
    if (!options || options.reveal !== false) revealTime(state.time);
    onTime();
    saveUrl();
  }

  function revealTime(t) {
    const { t0, span } = state.view;
    if (t < t0 || t > t0 + span) setView(t - span / 2, span);
  }

  function toggleFullscreen() {
    const player = video.closest(".player");
    if (document.fullscreenElement) document.exitFullscreen();
    else if (player.requestFullscreen) {
      player.requestFullscreen().catch(() => toast("Full screen is not available here"));
    }
  }

  function onFullscreenChange() {
    fullscreenButton.replaceChildren(icon(document.fullscreenElement ? "corners_in" : "corners_out", 16));
    onResize();
  }

  function togglePlay() {
    if (!state.ready) return;
    if (!video.paused) return video.pause();
    // Playing the listed events only starts at an event: the one the
    // playhead is in or the next, or the first again after the last.
    if (state.eventsOnly && state.playSpans.length && !state.loop) {
      const span = spanFrom(state.playSpans, state.time) || state.playSpans[0];
      if (state.time < span.t0 || state.time >= span.t1) seek(span.t0);
    }
    // A pause that follows at once interrupts the start. That is not
    // an error.
    return video.play().catch(() => {});
  }

  function toggleEventsOnly() {
    state.eventsOnly = !state.eventsOnly;
    paintEventsOnly();
  }

  function paintEventsOnly() {
    const spans = state.playSpans;
    const total = spans.reduce((sum, span) => sum + span.t1 - span.t0, 0);
    eventsOnlyButton.classList.toggle("on", state.eventsOnly);
    eventsOnlyButton.setAttribute("aria-pressed", String(state.eventsOnly));
    eventsOnlyButton.disabled = !spans.length;
    eventsOnlyButton.title = spans.length
      ? `Play the listed events only and skip what lies between them (e). ` +
        `${state.visible.length.toLocaleString("en")} ${state.visible.length === 1 ? "event" : "events"}, ` +
        `${formatDuration(total)} of ${formatDuration(state.duration)}.`
      : "Play the listed events only: the list is empty";
  }

  function setRate(position) {
    state.rate = Math.max(0, Math.min(RATES.length - 1, position));
    video.playbackRate = RATES[state.rate];
    rateSeg.replaceChildren(
      ...RATES.map((rate, index) =>
        el(`button${index === state.rate ? ".on" : ""}`, { text: `${rate}×`, onclick: () => setRate(index) })
      )
    );
  }

  function zoomBy(factor) {
    const { span } = state.view;
    setView(state.time - (span * factor) / 2, span * factor);
  }

  function paintPlayButton() {
    playButton.replaceChildren(icon(video.paused ? "play_fill" : "pause_fill", 14));
  }

  // One animation frame while the video plays: follow the playhead,
  // page the view when it leaves, and wrap the loop.
  function tick() {
    state.frame = 0;
    if (video.paused) return;
    state.time = video.currentTime;
    const selected = state.selected;
    if (state.loop && selected) {
      const end = Math.max(selected.t1, selected.t0 + 1);
      if (state.time >= end || state.time < selected.t0 - 0.05) {
        video.currentTime = selected.t0;
        state.time = selected.t0;
      }
    } else if (state.eventsOnly && state.playSpans.length) {
      // Between two listed events: on to the next. After the last:
      // done.
      const span = spanFrom(state.playSpans, state.time);
      if (!span) {
        video.pause();
        return;
      }
      if (state.time < span.t0) {
        video.currentTime = span.t0;
        state.time = span.t0;
      }
    }
    // The view pages along when the playhead runs out of it. A view
    // the user moved away is left alone until the playhead is back in
    // it: looking elsewhere while the video plays is allowed.
    const { t0, span } = state.view;
    const inView = state.time >= t0 && state.time <= t0 + span;
    if (!inView && state.inView) setView(state.time - span * 0.05, span);
    state.inView = state.time >= state.view.t0 && state.time <= state.view.t0 + state.view.span;
    onTime();
    state.frame = window.requestAnimationFrame(tick);
  }

  function onTime() {
    positionPlayhead();
    paintReadout();
    paintCurrentEvent();
  }

  // -- layers --------------------------------------------------------------
  function paintLanePanel() {
    const rows = LAYERS.map((layer) =>
      el(
        `button.lanerow${state.layers[layer.key] ? ".on" : ""}`,
        { onclick: () => setLayers({ [layer.key]: !state.layers[layer.key] }) },
        icon(state.layers[layer.key] ? "eye" : "eye_slash", 13),
        layer.label
      )
    );
    const on = LAYERS.filter((layer) => state.layers[layer.key]).length;
    lanesButton.replaceChildren(
      icon("stack", 14),
      el("span", { text: "Lanes" }),
      el("span.fig", { text: `${on} of ${LAYERS.length}` })
    );
    lanesButton.classList.toggle("on", on === 0);
    const isDefault = LAYERS.every((layer) => state.layers[layer.key] === DEFAULT_LAYERS[layer.key]);
    const all = Object.fromEntries(LAYERS.map((layer) => [layer.key, true]));
    const shortcuts = el("div.lane-actions");
    if (on < LAYERS.length) {
      shortcuts.append(el("button.btn", { text: "Show all", onclick: () => setLayers(all) }));
    }
    if (!isDefault) {
      shortcuts.append(
        el("button.btn", { text: "Default lanes", onclick: () => setLayers({ ...DEFAULT_LAYERS }) })
      );
    }
    lanePanel.replaceChildren(...rows, shortcuts, legendNode());
    lanesReset.hidden = isDefault;
    // With every lane hidden the plot is blank. Say why, and offer the way back.
    lanesHint.hidden = on > 0;
  }

  function setLayers(changes) {
    Object.assign(state.layers, changes);
    try {
      window.localStorage.setItem(LAYER_STORE, JSON.stringify(state.layers));
    } catch {
      // The choice still holds for this visit.
    }
    paintLanePanel();
    refreshEvents();
    layoutAndDraw();
  }

  // The legend lives in the lanes menu: the mark grammar, then the
  // instrument classes this case uses.
  function legendNode() {
    const legend = el("div.legend");
    const group = (label, entries) => {
      if (!entries.length) return;
      const items = el("div.lg-items");
      for (const [style, text] of entries) {
        items.append(el("span.item", {}, el("span.sw", { style }), text));
      }
      legend.append(el("div.lg-label", { text: label }), items);
    };
    group("Instrument band", [
      [`background:${INK.secondary};height:10px`, "Under control"],
      [`background:${INK.secondary};opacity:${MOUNTED_ALPHA};height:4px;margin-top:6px`, "Mounted, idle"],
    ]);
    group("Marks", [
      [`background:${MARK.pedalYellow}`, "Yellow press"],
      [`background:${MARK.pedalBlue}`, "Blue press"],
      [`background:${MARK.laser}`, "Laser on"],
      [`background:${MARK.popupMark}`, "Popup / banner"],
      [`background:${MARK.warning}`, "Warning"],
      [`background:repeating-linear-gradient(135deg, ${MARK.warning} 0 3px, #451a03 3px 6px)`, "Off-screen"],
    ]);
    const classes = [];
    const seen = new Set();
    for (const event of state.model.events) {
      if (event.kind !== "instrument" || seen.has(event.type)) continue;
      seen.add(event.type);
      classes.push([`background:${event.color}`, classLabel(event.type)]);
    }
    group("Instrument classes", classes);
    return legend;
  }

  // -- filter --------------------------------------------------------------
  // The list has its own switches, one per kind of event. They thin
  // the list only. The Lanes menu decides which lanes are drawn.
  const LIST_KINDS = [
    { key: "instrument", kind: "instrument", name: "Instrument changes" },
    { key: "control", kind: "control", name: "Periods under control (the arm follows the surgeon's hand)" },
    { key: "pedal", kind: "pedal", name: "Pedal presses" },
    { key: "popup", kind: "popup", name: "Popups" },
    { key: "banner", kind: "banner", name: "Banners" },
    { key: "laser", kind: "laser", name: "Laser", color: MARK.laser },
    { key: "noui", kind: "noui", name: "Spans without the interface" },
    { key: "offscreen", kind: "offscreen", name: "Off-screen" },
    { key: "association", kind: "association", name: "Tool association" },
    { key: "warning", kind: "warning", name: "Warnings", color: MARK.warning },
  ];
  const LIST_STORE = "hudini.listKinds";
  // The store holds the kinds switched off and the kinds it knew of
  // when it was written. A kind that is off until asked for starts
  // off for a store that never heard of it.
  try {
    const stored = JSON.parse(window.localStorage.getItem(LIST_STORE) || "{}");
    const hidden = stored.hidden || [];
    const known = stored.known || [];
    for (const key of hidden) state.listHidden.add(key);
    for (const key of OPT_IN_KINDS) if (!known.includes(key)) state.listHidden.add(key);
  } catch {
    for (const key of OPT_IN_KINDS) state.listHidden.add(key);
  }

  function listKey(event) {
    return event.kind;
  }

  // A kind is listed when its switch is on, or while the filter asks
  // for it by name: "control:endoscope" lists control periods without
  // changing the switch, and they leave the list with the filter.
  function kindListed(key) {
    return !state.listHidden.has(key) || state.namedKinds.includes(key);
  }

  function eventVisible(event) {
    return kindListed(listKey(event));
  }

  // The event list follows the filter tokens and its own kind
  // switches. The dimming in the lanes follows the filter tokens.
  function refreshEvents() {
    // The words still being typed filter too: the list narrows with
    // every keystroke, before anything is committed as a token.
    const tokens = [...state.tokens, ...state.draft];
    const filtering = tokens.length > 0;
    state.namedKinds = OPT_IN_KINDS.filter((kind) => namesKind(tokens, kind));
    const matching = filtering
      ? state.model.events.filter((event) => eventMatches(event, tokens))
      : state.model.events;
    state.matches = filtering ? new Set(matching) : null;
    // The selection belongs to the list: once the filter leaves it
    // out, nothing is selected.
    const selected = state.selected;
    if (selected && filtering) {
      const members = selected.burst ? selected.children : [selected];
      if (!members.some((event) => state.matches.has(event))) {
        state.selected = null;
        state.loop = false;
        paintDetail();
      }
    }
    state.visible = matching.filter(eventVisible);
    // The count sits in the filter box, as in a find bar: all events,
    // or how many of them the filter and the kind switches leave.
    // A kind that is off until asked for is not part of "all events"
    // while it is off: a plain list reads "797", not "797 of 1,260".
    const total = state.model.events.filter(
      (event) => !(OPT_IN_KINDS.includes(event.kind) && !kindListed(event.kind))
    ).length;
    eventCount.textContent =
      state.visible.length === total
        ? total.toLocaleString("en")
        : `${state.visible.length.toLocaleString("en")} of ${total.toLocaleString("en")}`;
    state.playSpans = playSpans(state.visible, state.duration);
    paintEventsOnly();
    paintKindToggles();
    layoutRows();
  }

  // A filter is a question, and the grouped list must answer it in
  // view: while one is set, every group that holds a match is open
  // unless it was closed by hand. Without a filter a group is closed
  // unless it was opened by hand.
  function filtering() {
    return state.tokens.length + state.draft.length > 0;
  }

  function groupOpen(id) {
    return filtering() ? !state.closedGroups.has(id) : state.openGroups.has(id);
  }

  function toggleGroup(id) {
    const set = filtering() ? state.closedGroups : state.openGroups;
    if (set.has(id)) set.delete(id);
    else set.add(id);
    layoutRows();
  }

  // The list rows follow the visible events: bursts fold, and an
  // expanded burst lists its presses.
  function layoutRows() {
    state.rows =
      state.grouping === "instrument"
        ? instrumentRows(state.visible, state.expanded, groupOpen)
        : listRows(state.visible, state.expanded);
    state.current = -1;
    eventPad.style.height = `${state.rows.length * EVENT_ROW_H}px`;
    paintEventRows();
    paintCurrentEvent();
  }

  // -- side panel faces ----------------------------------------------------
  function showSide(face) {
    state.side = face;
    eventsPane.hidden = face !== "events";
    summaryPane.hidden = face !== "summary";
    sideTabs.replaceChildren(
      ...[
        ["events", "Events"],
        ["summary", "Summary"],
      ].map(([key, label]) =>
        el(`button${face === key ? ".on" : ""}`, {
          text: label,
          role: "tab",
          "aria-selected": String(face === key),
          onclick: () => showSide(key),
        })
      )
    );
    if (face === "summary") paintSummary();
    else paintEventRows();
  }

  // The case at a glance. A click on a row filters the events to it.
  function paintSummary() {
    const filterTo = (tokens, reveal) => {
      showSide("events");
      commitTokens(tokens, reveal);
    };
    const parts = caseSummaryParts(state.model, state.duration, {
      hint: { instrument: "Click to list its events.", action: "Click to list them." },
      pick: {
        instrument: (name) => filterTo([{ field: "instrument", text: foldText(name) }], ["instrument"]),
        action: (name, label) =>
          filterTo(
            [
              { field: "instrument", text: foldText(name) },
              { field: "pedal", text: foldText(label) },
            ],
            ["pedal"]
          ),
      },
    });
    summaryPane.replaceChildren(...parts.facts, ...parts.instruments, ...parts.pedals);
  }

  function paintGrouping() {
    const on = state.grouping === "instrument";
    groupingSeg.textContent = "Group by instrument";
    groupingSeg.classList.toggle("on", on);
    groupingSeg.setAttribute("aria-pressed", String(on));
  }

  function toggleGrouping() {
    state.grouping = state.grouping === "instrument" ? "time" : "instrument";
    try {
      window.localStorage.setItem("hudini.grouping", state.grouping);
    } catch {
      // The choice still holds for this visit.
    }
    eventList.scrollTop = 0;
    paintGrouping();
    layoutRows();
  }

  // One switch per event kind this log has. It does not touch the lanes.
  function paintKindToggles() {
    // The figures are the case's summary and follow the filter: how
    // many events of each kind there are, or how many of them match.
    const pool = state.matches ? [...state.matches] : state.model.events;
    const present = new Set(state.model.events.map(listKey));
    const counts = new Map();
    for (const event of pool) counts.set(listKey(event), (counts.get(listKey(event)) || 0) + 1);
    const names = new Set(pool.filter((event) => event.kind === "instrument").map((event) => event.label));
    const nodes = [];
    for (const entry of LIST_KINDS) {
      if (!present.has(entry.key)) continue;
      const on = kindListed(entry.key);
      const count = counts.get(entry.key) || 0;
      let title = `${entry.name}: ${count.toLocaleString("en")}`;
      if (entry.key === "instrument") title = `${names.size} instruments, mounted ${count} times`;
      const mark = icon(on ? `${KIND_ICON[entry.kind]}_fill` : KIND_ICON[entry.kind], 14);
      if (on && entry.color) mark.style.color = entry.color;
      nodes.push(
        el(
          `button.kind${on ? ".on" : ""}`,
          {
            title: `${title}. Click to ${on ? "leave them out of" : "show them in"} the list.`,
            onclick: () => {
              if (on) state.listHidden.add(entry.key);
              else state.listHidden.delete(entry.key);
              saveListKinds();
              refreshEvents();
              draw();
            },
          },
          mark,
          el("span", { text: count.toLocaleString("en") })
        )
      );
    }
    kindToggles.replaceChildren(...nodes);
  }

  function setTokens(tokens) {
    state.tokens = tokens;
    state.draft = [];
    // A filter states intent: matches on a hidden lane turn that lane
    // on instead of filtering into a blank view.
    const reveal = {};
    if (tokens.length) {
      for (const event of state.model.events) {
        const layer = KIND_LAYER[event.kind];
        if (layer && !state.layers[layer] && eventMatches(event, tokens)) reveal[layer] = true;
      }
    }
    filter.paint();
    if (Object.keys(reveal).length) setLayers(reveal);
    else {
      refreshEvents();
      draw();
    }
    saveUrl();
  }

  // The typed text, applied live. Committing it (Enter, or picking a
  // suggestion) turns it into a token and puts it in the address.
  function applyDraft(text) {
    state.draft = parseQuery(text);
    refreshEvents();
    draw();
  }

  // Committing a filter (Enter, a picked suggestion, a click in the
  // summary) selects the next match from the playhead and seeks to it.
  // Typing or removing a token does not move the playhead.
  //
  // `reveal` names kinds the caller means to see, switched on here. If
  // every match is of a switched-off kind, those kinds come back on, so
  // a committed filter never shows an empty list.
  function commitTokens(tokens, reveal = []) {
    state.closedGroups.clear();
    for (const kind of reveal) state.listHidden.delete(kind);
    setTokens(tokens);
    if (!state.visible.length && state.matches && state.matches.size) showHiddenMatches();
    else if (reveal.length) saveListKinds();
    const matches = state.visible;
    if (!matches.length) return;
    const next = matches.find((event) => event.t0 >= state.time - 1e-6) || matches[0];
    const row = state.rows.find((entry) => entry.burst && entry.children.includes(next));
    selectEvent(row || next, { seek: true });
  }

  function saveListKinds() {
    try {
      window.localStorage.setItem(
        LIST_STORE,
        JSON.stringify({ hidden: [...state.listHidden], known: LIST_KINDS.map((entry) => entry.key) })
      );
    } catch {
      // The choice still holds for this visit.
    }
  }

  // Switch back on every kind that holds a match of the filter.
  function showHiddenMatches() {
    for (const event of state.matches || []) state.listHidden.delete(listKey(event));
    saveListKinds();
    refreshEvents();
    draw();
  }

  // -- event list ----------------------------------------------------------
  function isSelected(row) {
    const selected = state.selected;
    if (!selected) return false;
    if (row === selected || row.event === selected) return true;
    if (row.group) return !groupOpen(row.id) && row.events.includes(selected);
    return Boolean(row.burst && !state.expanded.has(row.id) && row.children.includes(selected));
  }

  function eventRow(row, position) {
    const top = position * EVENT_ROW_H;
    if (row.group) {
      return groupRowNode(row, {
        top,
        open: groupOpen(row.id),
        selected: isSelected(row),
        onToggle: () => toggleGroup(row.id),
      });
    }
    return eventRowNode(row, {
      top,
      selected: isSelected(row),
      current: position === state.current,
      grouped: state.grouping === "instrument",
      unfolded: Boolean(row.burst && state.expanded.has(row.id)),
      onSelect: (event) => selectEvent(event, { seek: true }),
      onToggle: () => {
        if (state.expanded.has(row.id)) state.expanded.delete(row.id);
        else state.expanded.add(row.id);
        layoutRows();
      },
    });
  }

  // Only the rows in view exist: the list stays light for any log.
  function paintEventRows() {
    const first = Math.max(0, Math.floor(eventList.scrollTop / EVENT_ROW_H) - 6);
    const last = Math.min(
      state.rows.length,
      first + Math.ceil((eventList.clientHeight || 400) / EVENT_ROW_H) + 12
    );
    const rows = [];
    for (let position = first; position < last; position += 1) {
      rows.push(eventRow(state.rows[position], position));
    }
    eventPad.replaceChildren(...rows);
    if (!state.rows.length && state.row) {
      // An empty list says why, and where the way out is when there
      // is one: matches of a kind that is switched off.
      const hidden = state.matches ? state.matches.size : state.model.events.length;
      const filtered = state.tokens.length + state.draft.length > 0;
      const note = el("div.ev-empty");
      if (hidden > 0) {
        note.append(
          filtered
            ? `${hidden.toLocaleString("en")} ${hidden === 1 ? "match is" : "matches are"} of a kind that is switched off above. `
            : "Every kind of event is switched off above. ",
          el("button", {
            text: filtered ? "Show them" : "Show all kinds",
            onclick: () => {
              if (filtered) showHiddenMatches();
              else {
                state.listHidden.clear();
                for (const kind of OPT_IN_KINDS) state.listHidden.add(kind);
                saveListKinds();
                refreshEvents();
                draw();
              }
            },
          })
        );
      } else note.textContent = filtered ? "No event matches the filter." : "This log has no events.";
      eventPad.append(note);
    }
  }

  function scrollEventIntoView(position) {
    const top = position * EVENT_ROW_H;
    const height = eventList.clientHeight;
    if (top < eventList.scrollTop + EVENT_ROW_H) eventList.scrollTop = Math.max(0, top - height / 3);
    else if (top + EVENT_ROW_H * 2 > eventList.scrollTop + height) eventList.scrollTop = top - height * 0.6;
  }

  // The current row: the last one in the list that started at or
  // before the playhead.
  function paintCurrentEvent() {
    const rows = state.rows;
    let current = -1;
    if (state.grouping === "instrument" || state.expanded.size) {
      // Grouped rows and unfolded bursts are not in time order: take
      // the latest start.
      let latest = -Infinity;
      rows.forEach((row, position) => {
        if (row.group || row.t0 > state.time + 1e-6 || row.t0 < latest) return;
        latest = row.t0;
        current = position;
      });
    } else {
      let low = 0;
      let high = rows.length;
      while (low < high) {
        const mid = (low + high) >> 1;
        if (rows[mid].t0 <= state.time + 1e-6) low = mid + 1;
        else high = mid;
      }
      current = low - 1;
    }
    if (current === state.current) return;
    state.current = current;
    if (current >= 0 && !state.listHover) scrollEventIntoView(current);
    paintEventRows();
  }

  function selectEvent(event, options) {
    state.selected = event;
    if (!event) state.loop = false;
    if (event && options && options.seek) seek(event.t0);
    const position = event ? state.rows.findIndex(isSelected) : -1;
    if (position >= 0) scrollEventIntoView(position);
    paintDetail();
    paintEventRows();
    draw();
  }

  // Stepping is always in time, whatever order the list is in: to
  // the nearest row that starts after the playhead, or before it. A
  // folded burst is one step. In the grouped list every event is.
  function stepEvent(delta) {
    const rows = state.grouping === "instrument" ? state.visible : state.rows;
    let best = null;
    for (const row of rows) {
      const ahead = delta > 0 ? row.t0 > state.time + 1e-6 : row.t0 < state.time - 1e-6;
      if (!ahead) continue;
      if (best === null || (delta > 0 ? row.t0 < best.t0 : row.t0 >= best.t0)) best = row;
    }
    if (best) selectEvent(best.event || best, { seek: true });
  }

  // za: fold or unfold the row the selection sits in — a burst, or an
  // instrument group in the grouped list.
  function toggleFold() {
    const selected = state.selected;
    if (!selected) return;
    const flip = (set, id) => (set.has(id) ? set.delete(id) : set.add(id));
    const burst = selected.burst
      ? selected
      : state.rows.find((row) => row.burst && row.children.includes(selected));
    if (burst) flip(state.expanded, burst.id);
    else if (state.grouping === "instrument") {
      const name = selected.kind === "instrument" ? selected.label : selected.instrument;
      toggleGroup(`g:${name || ""}`);
      return;
    } else return;
    layoutRows();
  }

  function zoomToEvent(event) {
    const pad = Math.max(event.duration * 0.6, 4);
    setView(event.t0 - pad, event.duration + pad * 2);
  }

  function paintDetail() {
    const event = state.selected;
    detail.hidden = !event;
    detail.classList.toggle("compact", detail.parentElement.clientHeight < 470);
    if (!event) return;
    detail.replaceChildren(
      ...eventDetailNodes(event, {
        looping: state.loop,
        onDeselect: () => selectEvent(null),
        onZoom: () => zoomToEvent(event),
        onLoop: toggleLoop,
        queryCommand: `hudini query "${leaf}.hudini.jsonl.gz" --at ${event.t0.toFixed(1)}`,
      })
    );
  }

  function toggleLoop() {
    if (!state.selected) return;
    state.loop = !state.loop;
    if (state.loop) {
      seek(state.selected.t0);
      if (state.ready && video.paused) video.play();
    }
    paintDetail();
  }

  // -- rail: the state at the playhead ------------------------------------
  const railView = createRail(rail);

  function paintReadout() {
    railView.readout(stateAt(state.model, state.time), state.row?.pedal_labels || {});
  }

  // -- view state ----------------------------------------------------------
  function setView(t0, span) {
    span = Math.min(state.duration, Math.max(MIN_SPAN_S, span));
    t0 = Math.max(0, Math.min(state.duration - span, t0));
    state.view = { t0, span };
    zoomLabel.textContent = `${(state.duration / span).toFixed(1)}×`;
    draw();
    saveUrl();
  }

  function toX(t, width) {
    return ((t - state.view.t0) / state.view.span) * width;
  }

  // The address bar carries the moment, the window and the filter, so
  // a reload or a pasted link lands on the same view.
  function saveUrl() {
    // Once the page is left, the address belongs to the next page: a
    // video that pauses as it is removed must not write to it.
    if (!state.row || state.left) return;
    window.clearTimeout(state.urlTimer);
    state.urlTimer = window.setTimeout(() => {
      const zoomed = state.view.span < state.duration - 1e-6;
      replaceHashParams({
        t: state.time > 0.05 ? state.time.toFixed(1) : null,
        v: zoomed ? `${state.view.t0.toFixed(1)},${state.view.span.toFixed(1)}` : null,
        q: formatQuery(state.tokens),
      });
    }, 250);
  }

  // -- layout + drawing ----------------------------------------------------
  function layoutAndDraw() {
    state.layout = laneLayout(state.model, state.layers, lanesScroll.clientHeight);
    railView.layout(state.layout.rows);
    paintReadout();
    sizeCanvases();
    draw();
  }

  function sizeCanvases() {
    fitCanvas(plotCanvas, plotWrap.getBoundingClientRect().width || 800, state.layout.height);
    fitCanvas(overviewCanvas, overviewCanvas.parentElement.getBoundingClientRect().width || 800, 34);
  }

  function draw() {
    if (!state.layout) return;
    const scene = {
      layout: state.layout,
      model: state.model,
      view: state.view,
      layers: state.layers,
      matches: state.matches,
      visible: state.visible,
      selected: state.selected,
      duration: state.duration,
    };
    state.marks = drawTimelinePlot(plotCanvas, scene);
    const inView = drawTimelineOverview(overviewCanvas, scene);
    miniWindow.style.left = `${inView.left}px`;
    miniWindow.style.width = `${inView.width}px`;
    drawTicks();
    positionPlayhead();
  }

  function drawTicks() {
    const nodes = [];
    if (state.row) {
      const step = chooseTickInterval(state.view.span);
      const first = Math.ceil(state.view.t0 / step) * step;
      const width = ticks.clientWidth || 800;
      for (let t = first; t <= state.view.t0 + state.view.span; t += step) {
        const x = (toX(t, width) / width) * 100;
        nodes.push(el("span", { style: `left:${x}%`, text: formatClock(t, step < 1) }));
      }
    }
    state.rulerHead = el("div.head");
    ticks.replaceChildren(...nodes, state.rulerHead);
  }

  function positionPlayhead() {
    const width = plotWrap.clientWidth || 800;
    const x = toX(state.time, width);
    const shown = x >= 0 && x <= width;
    playhead.style.display = shown ? "block" : "none";
    playhead.style.left = `${x}px`;
    if (state.rulerHead) {
      state.rulerHead.style.display = shown ? "block" : "none";
      state.rulerHead.style.left = `${x}px`;
    }
    const overviewWidth = overviewCanvas.clientWidth || 800;
    miniHead.style.left = `${(state.time / state.duration) * overviewWidth}px`;
    timeNow.textContent = formatClock(state.time, true);
    timeTotal.textContent = formatClock(state.duration);
  }

  // The run facts ride on the title: when and with what the log was
  // parsed.
  function paintStats() {
    const row = state.row;
    if (!row || !row.parsed_at) return;
    const fps = row.achieved_fps === null || row.achieved_fps === undefined ? "—" : row.achieved_fps;
    title.title =
      `${name}\nParsed ${formatDateTime(row.parsed_at)} with hudini ${row.version || "—"}, ` +
      `log v${row.log_version ?? "—"}, ${fps} fps achieved`;
  }

  // -- interaction ---------------------------------------------------------
  function timeAtX(clientX, node) {
    const bounds = node.getBoundingClientRect();
    return state.view.t0 + ((clientX - bounds.left) / bounds.width) * state.view.span;
  }

  function markAt(event) {
    const bounds = plotCanvas.getBoundingClientRect();
    const t = timeAtX(event.clientX, plotCanvas);
    const y = event.clientY - bounds.top;
    const slack = (2 * state.view.span) / bounds.width;
    return state.marks.findLast(
      (entry) => entry.t0 - slack <= t && t < entry.t1 + slack && entry.top <= y && y <= entry.top + entry.height
    );
  }

  const LANE_NAMES = {
    label: "Instruments",
    band: "Instruments",
    popup: "Popups",
    indicators: "Off-screen, warning, tool association",
    pedals: "Pedal presses",
    laser: "Laser",
  };

  function laneAt(y) {
    const row = state.layout.rows.find((entry) => entry.top <= y && y < entry.top + entry.height);
    if (!row) return null;
    if (row.kind === "banner") return "Banner";
    const strip = row.strips.find(
      (entry) => row.top + entry.top - 2 <= y && y <= row.top + entry.top + entry.height + 2
    );
    return strip ? `${LANE_NAMES[strip.kind]}, arm ${row.arm}` : null;
  }

  function onPlotMove(event) {
    if (state.dragging) return;
    const bounds = plotCanvas.getBoundingClientRect();
    hoverLine.hidden = !state.row;
    hoverLine.style.left = `${event.clientX - bounds.left}px`;
    const hit = markAt(event);
    if (!hit) {
      // Over an empty stretch the tooltip names the lane, so the thin
      // strips explain themselves.
      const lane = laneAt(event.clientY - bounds.top);
      tooltip.style.display = lane ? "block" : "none";
      if (lane) {
        tooltip.replaceChildren(el("div", { text: lane }));
        tooltip.style.left = `${Math.min(event.clientX + 14, window.innerWidth - 300)}px`;
        tooltip.style.top = `${Math.min(event.clientY + 16, window.innerHeight - 80)}px`;
      }
      return;
    }
    const where = hit.event.arm === null ? "" : `, arm ${hit.event.arm}`;
    tooltip.replaceChildren(
      el("b", { text: hit.event.label }),
      el("div", { text: `${KIND_LABEL[hit.event.kind]}${where}` }),
      el("span.when", {
        text: `${formatSpan(hit.event.t0, hit.event.t1)}  (${formatDuration(hit.event.duration)})`,
      })
    );
    tooltip.style.display = "block";
    tooltip.style.left = `${Math.min(event.clientX + 14, window.innerWidth - 300)}px`;
    tooltip.style.top = `${Math.min(event.clientY + 16, window.innerHeight - 80)}px`;
  }

  // The wheel zooms at the cursor. A sideways or shifted scroll pans.
  function onWheel(event) {
    event.preventDefault();
    const sideways = Math.abs(event.deltaX) > Math.abs(event.deltaY);
    if (sideways || event.shiftKey) {
      const delta = (sideways ? event.deltaX : event.deltaY) * (state.view.span / 800);
      setView(state.view.t0 + delta, state.view.span);
      return;
    }
    const anchor = timeAtX(event.clientX, plotCanvas);
    const factor = Math.exp(Math.max(-1, Math.min(1, event.deltaY / 240)));
    setView(anchor - (anchor - state.view.t0) * factor, state.view.span * factor);
  }

  function onPlotClick(event) {
    if (state.suppressClick) {
      state.suppressClick = false;
      return;
    }
    const hit = markAt(event);
    seek(timeAtX(event.clientX, plotCanvas), { reveal: false });
    if (hit) selectEvent(hit.event);
  }

  // Drag horizontally on the lanes to zoom into the dragged span. A
  // movement under the threshold stays a click.
  function onPlotDown(event) {
    if (event.button !== 0) return;
    event.preventDefault();
    const bounds = plotCanvas.getBoundingClientRect();
    const startX = event.clientX;
    const edges = (x) => [
      Math.max(0, Math.min(startX, x) - bounds.left),
      Math.min(bounds.width, Math.max(startX, x) - bounds.left),
    ];
    const move = (moved) => {
      if (!state.dragging && Math.abs(moved.clientX - startX) < 5) return;
      state.dragging = true;
      tooltip.style.display = "none";
      hoverLine.hidden = true;
      const [left, right] = edges(moved.clientX);
      selectBox.hidden = false;
      selectBox.style.left = `${left}px`;
      selectBox.style.width = `${right - left}px`;
    };
    const stop = (release) => {
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", stop);
      if (!state.dragging) return;
      state.dragging = false;
      selectBox.hidden = true;
      state.suppressClick = true;
      window.setTimeout(() => (state.suppressClick = false), 0);
      const [left, right] = edges(release.clientX);
      const from = state.view.t0 + (left / bounds.width) * state.view.span;
      const to = state.view.t0 + (right / bounds.width) * state.view.span;
      setView(from, to - from);
    };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", stop);
  }

  // Press and drag on the ruler scrubs the playhead.
  function onRulerDown(event) {
    if (event.button !== 0) return;
    event.preventDefault();
    const scrub = (moved) => seek(timeAtX(moved.clientX, ticks), { reveal: false });
    const stop = () => {
      window.removeEventListener("mousemove", scrub);
      window.removeEventListener("mouseup", stop);
    };
    scrub(event);
    window.addEventListener("mousemove", scrub);
    window.addEventListener("mouseup", stop);
  }

  // The overview is the whole video. A click anywhere on it jumps the
  // video there. Dragging the window moves the view and leaves the
  // video where it is.
  function onOverviewDown(event) {
    if (event.button !== 0) return;
    event.preventDefault();
    const bounds = overviewCanvas.getBoundingClientRect();
    const onWindow = event.target === miniWindow;
    const startT = state.view.t0;
    const startX = event.clientX;
    let dragged = false;
    const timeAt = (x) => ((x - bounds.left) / bounds.width) * state.duration;
    const move = (moved) => {
      if (Math.abs(moved.clientX - startX) > 3) dragged = true;
      if (!dragged) return;
      if (onWindow) {
        setView(startT + ((moved.clientX - startX) / bounds.width) * state.duration, state.view.span);
      } else setView(timeAt(moved.clientX) - state.view.span / 2, state.view.span);
    };
    const stop = (released) => {
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", stop);
      if (dragged) return;
      const t = Math.min(Math.max(timeAt(released.clientX), 0), state.duration);
      if (!onWindow) setView(t - state.view.span / 2, state.view.span);
      seek(t);
    };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", stop);
  }

  function onKey(event) {
    if (event.target instanceof HTMLInputElement) return;
    // While the key help is open the keys belong to it: "?" closes it
    // again, and the dialog closes itself on Esc.
    if (keyhelp.open) {
      if (event.key === "?") {
        keyhelp.close();
        event.preventDefault();
      }
      return;
    }
    if (event.ctrlKey || event.altKey || event.metaKey) return;
    const pendingG = state.pendingG;
    const pendingZ = state.pendingZ;
    state.pendingG = false;
    state.pendingZ = false;
    const t = state.time;
    const { span } = state.view;
    if (pendingZ) {
      if (event.key === "i") setView(t - span / 4, span / 2);
      else if (event.key === "o") setView(t - span, span * 2);
      else if (event.key === "z") setView(t - span / 2, span);
      else if (event.key === "f") setView(0, state.duration);
      else if (event.key === "s" && state.selected) zoomToEvent(state.selected);
      else if (event.key === "a") toggleFold();
      else return;
    } else if (event.key === " ") togglePlay();
    else if (event.key === "h" || event.key === ",") seek(t - 1 / state.fps);
    else if (event.key === "l" || event.key === ".") seek(t + 1 / state.fps);
    else if (event.key === "H" || event.key === "ArrowLeft") seek(t - 5);
    else if (event.key === "L" || event.key === "ArrowRight") seek(t + 5);
    else if (["j", "w", "n", "ArrowDown"].includes(event.key)) stepEvent(1);
    else if (["k", "b", "N", "ArrowUp"].includes(event.key)) stepEvent(-1);
    else if (event.key === "g" && !pendingG) state.pendingG = true;
    else if ((event.key === "g" && pendingG) || event.key === "0" || event.key === "Home") seek(0);
    else if (event.key === "G" || event.key === "$" || event.key === "End") seek(state.duration);
    // 1 to 9 jump to that many tenths of the video, as in a player.
    else if (/^[1-9]$/.test(event.key)) seek((state.duration * Number(event.key)) / 10);
    else if (event.key === "f") toggleFullscreen();
    else if (event.key === "e") toggleEventsOnly();
    else if (event.key === "+" || event.key === "=") setView(t - span / 4, span / 2);
    else if (event.key === "-") setView(t - span, span * 2);
    else if (event.key === "z") state.pendingZ = true;
    else if (event.key === ">") setRate(state.rate + 1);
    else if (event.key === "<") setRate(state.rate - 1);
    else if (event.key === "o") toggleLoop();
    else if (event.key === "y") {
      copyText(formatClock(t, true)).then((copied) => toast(copied ? "Time copied" : "Copy failed"));
    } else if (event.key === "/") filter.input.focus();
    else if (event.key === "?") keyhelp.toggleOpen();
    else if (event.key === "Escape") {
      if (lanePanel.classList.contains("open")) lanePanel.classList.remove("open");
      else if (state.selected) selectEvent(null);
      else if (state.tokens.length) setTokens([]);
      else if (navigateBack) navigateBack();
    } else return;
    event.preventDefault();
  }

  function onDocumentDown(event) {
    if (!lanePanel.contains(event.target) && !lanesButton.contains(event.target)) {
      lanePanel.classList.remove("open");
    }
  }

  // -- wiring --------------------------------------------------------------
  async function start() {
    filter.paint();
    paintPlayButton();
    setRate(0);
    paintGrouping();
    showSide(state.side);
    paintLanePanel();
    refreshEvents();
    layoutAndDraw();
    stageNote.hidden = false;
    stageNote.replaceChildren(el("b", { text: "Loading the log…" }), "A long case takes a few seconds.");
    // Not "video": that name is the player element in this scope.
    const [row, read] = await Promise.all([data.video(name), data.intervals(name)]);
    const intervals = read || [];
    state.unreadable = read === null;
    stageNote.hidden = !state.unreadable;
    if (state.unreadable) {
      stageNote.replaceChildren(
        el("b", { text: "This log cannot be read right now" }),
        "The archive folder may be out of reach, or the log changed or was removed. Go back to the archive and refresh it."
      );
    }
    state.row = row || { name };
    const lastEnd = intervals.reduce((end, entry) => Math.max(end, entry.end_s), 0);
    state.duration = state.row.duration_s || lastEnd || 1;
    state.fps = state.row.achieved_fps || 1;
    for (const use of state.row.summary?.instruments || []) typeMap.set(use.name, use.type);
    state.model = buildModel(intervals, typeOf);
    video.src = data.videoUrl(name);

    // Restore the linked view: the window, the moment, and the filter.
    state.view = { t0: 0, span: state.duration };
    const [viewStart, viewSpan] = (params.get("v") || "").split(",").map(Number);
    state.time = Math.max(0, Math.min(state.duration, Number(params.get("t")) || 0));
    const reveal = {};
    for (const event of state.model.events) {
      const layer = KIND_LAYER[event.kind];
      if (state.tokens.length && layer && !state.layers[layer] && eventMatches(event, state.tokens)) {
        reveal[layer] = true;
      }
    }
    Object.assign(state.layers, reveal);
    paintLanePanel();
    paintStats();
    refreshEvents();
    layoutAndDraw();
    if (viewSpan > 0) setView(viewStart, viewSpan);
    else setView(0, state.duration);
    revealTime(state.time);
    onTime();
    // A link that carries a filter but no moment asks to see what the
    // filter finds: open on its first match.
    if (state.tokens.length && !params.has("t") && state.visible.length) {
      const first = state.visible[0];
      const row = state.rows.find((entry) => entry.burst && entry.children.includes(first));
      selectEvent(row || first, { seek: true });
    }
  }

  video.addEventListener("click", togglePlay);
  video.addEventListener("dblclick", toggleFullscreen);
  document.addEventListener("fullscreenchange", onFullscreenChange);
  video.addEventListener("loadedmetadata", () => {
    state.ready = true;
    if (state.time > 0) video.currentTime = state.time;
    video.playbackRate = RATES[state.rate];
  });
  video.addEventListener("play", () => {
    paintPlayButton();
    if (!state.frame) state.frame = window.requestAnimationFrame(tick);
  });
  video.addEventListener("pause", () => {
    paintPlayButton();
    saveUrl();
  });
  video.addEventListener("timeupdate", () => {
    if (!state.ready || video.seeking) return;
    state.time = video.currentTime;
    onTime();
  });
  video.addEventListener("error", () => {
    state.ready = false;
    video.hidden = true;
    // A log that cannot be read says so already, and says more.
    if (state.unreadable) return;
    stageNote.hidden = false;
    stageNote.replaceChildren(
      el("b", { text: "No video file next to this log" }),
      "The timeline and the event list still work. Put the video beside the log to scrub it."
    );
  });
  groupingSeg.addEventListener("click", toggleGrouping);
  let listFrame = 0;
  eventList.addEventListener("scroll", () => {
    if (listFrame) return;
    listFrame = window.requestAnimationFrame(() => {
      listFrame = 0;
      paintEventRows();
    });
  });
  eventList.addEventListener("mouseenter", () => (state.listHover = true));
  eventList.addEventListener("mouseleave", () => (state.listHover = false));
  plotCanvas.addEventListener("mousemove", onPlotMove);
  plotCanvas.addEventListener("mouseleave", () => {
    tooltip.style.display = "none";
    hoverLine.hidden = true;
  });
  plotCanvas.addEventListener("click", onPlotClick);
  plotCanvas.addEventListener("dblclick", (event) => {
    const hit = markAt(event);
    if (hit) zoomToEvent(hit.event);
    else setView(0, state.duration);
  });
  plotWrap.addEventListener("mousedown", onPlotDown);
  plotWrap.addEventListener("wheel", onWheel, { passive: false });
  ticks.addEventListener("mousedown", onRulerDown);
  ticks.addEventListener("wheel", onWheel, { passive: false });
  overviewCanvas.addEventListener("mousedown", onOverviewDown);
  miniWindow.addEventListener("mousedown", onOverviewDown);
  document.addEventListener("keydown", onKey);
  document.addEventListener("mousedown", onDocumentDown);
  function onResize() {
    if (!state.layout) return;
    applyPanes();
    layoutAndDraw();
    detail.classList.toggle("compact", detail.parentElement.clientHeight < 470);
    paintEventRows();
    fitLanePanel();
  }
  window.addEventListener("resize", onResize);
  // Browser zoom or a move to another monitor changes the pixel ratio
  // without always resizing the window. The canvases must follow.
  let ratioQuery = null;
  function watchRatio() {
    if (ratioQuery) ratioQuery.removeEventListener("change", onRatio);
    ratioQuery = window.matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`);
    ratioQuery.addEventListener("change", onRatio);
  }
  function onRatio() {
    watchRatio();
    onResize();
  }
  watchRatio();
  start();

  return () => {
    document.removeEventListener("keydown", onKey);
    document.removeEventListener("fullscreenchange", onFullscreenChange);
    document.removeEventListener("mousedown", onDocumentDown);
    window.removeEventListener("resize", onResize);
    if (ratioQuery) ratioQuery.removeEventListener("change", onRatio);
    state.left = true;
    window.clearTimeout(state.urlTimer);
    filter.stop();
    if (state.frame) window.cancelAnimationFrame(state.frame);
    video.pause();
    video.removeAttribute("src");
  };
}
