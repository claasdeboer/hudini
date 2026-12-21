"use strict";
// The index view: the archive as a searchable list, one row per video.
// Each row carries a small strip of its instrument timeline. The search
// speaks the timeline page's filter language: a video is listed when
// one of its events matches, the row says how many do, the strip marks
// where, and opening the row carries the search into the timeline.

const INDEX_STRIP_H = 28;
const INDEX_DETAIL_STRIP_H = 72;
const INDEX_FLAGS = [
  { key: "running", label: "Still parsing", test: (row) => row.state === "running" },
  { key: "outdated", label: "Outdated summary", test: (row) => row.state === "outdated" },
];
// Which videos the page is about, by whether the da Vinci interface
// is ever on screen. A video without it holds nothing hudini could
// read, so the page starts with those left out.
const INDEX_SCOPES = [
  { key: "with", label: "With interface" },
  { key: "without", label: "Without interface" },
  { key: "all", label: "All videos" },
];
const INDEX_SCOPE_STORE = "hudini.index.scope";

function interfaceState(row) {
  const visible = interfaceSeconds(row);
  if (visible === null) return null;
  if (visible < 0.5) return "none";
  return row.duration_s - visible < 0.5 ? "full" : "part";
}
// What the list can be ordered by: the sortable columns, and the hits
// of a search.
const INDEX_SORT_KEYS = ["name", "duration_s", "interface", "instruments", "presses", "parsed_at", "hits"];
const INDEX_GROUP_STORE = "hudini.index.grouped";
const INDEX_PAGE = 200;

function pressCount(row) {
  const presses = row.summary?.presses;
  return presses ? presses.yellow.count + presses.blue.count : null;
}

// How long the da Vinci interface is on screen in a video, in
// seconds. The hidden time can exceed the video's length by a
// rounding step, so the result is kept at zero or above.
function interfaceSeconds(row) {
  if (!row.summary || !(row.duration_s > 0)) return null;
  return Math.max(0, row.duration_s - (row.summary.no_ui_duration_s || 0));
}

function sortValue(row, key) {
  if (key === "presses") return pressCount(row) ?? -1;
  if (key === "interface") return interfaceSeconds(row) ?? -1;
  if (key === "hits") return row.hits ? row.hits.count : -1;
  if (key === "instruments") {
    if (!row.summary) return -1;
    // unique instruments first, tool traffic (swaps) breaks ties
    return row.summary.instruments.length * 1000 + Math.min(row.summary.instrument_changes, 999);
  }
  const value = row[key];
  return value === null || value === undefined ? -1 : value;
}

function splitName(name) {
  const slash = name.lastIndexOf("/");
  return slash < 0 ? ["", name] : [name.slice(0, slash), name.slice(slash + 1)];
}

// The instruments of a video, longest use first, system messages out.
function rankedInstruments(row) {
  const uses = row.summary ? row.summary.instruments : [];
  return uses
    .filter((use) => use.type !== "system_message")
    .sort((a, b) => b.duration_s - a.duration_s);
}

// The view state lives at module level, so navigating to a timeline and
// back finds the list exactly as it was: same rows, search, sort, focus.
const INDEX_STATE = {
  tokens: null,
  // Unset, the list sorts by name, or by hits while a search is on.
  sort: null,
  flags: new Set(),
  scope: null,
  // Only the videos where the interface is missing for a part.
  partOnly: false,
  // The instrument classes whose instruments are listed in the panel.
  openClasses: new Set(),
  // The selected item: one video or one folder heading, or nothing
  // until the keys or a click choose one. Named by what it is, so it
  // stays put when the list is sorted, filtered or regrouped.
  selected: null,
  rows: null,
  all: null,
  directory: null,
  vocabulary: [],
  strips: new Map(),
  expanded: new Set(),
  models: new Map(),
  grouped: null,
  // Folders are closed while `foldAll`, which is how a grouped list
  // starts. A click on one makes it the exception to whichever is in
  // force.
  foldAll: true,
  folderExceptions: new Set(),
};

function renderIndexView(root, data, navigate) {
  const state = INDEX_STATE;
  // The address is the truth for the search: Back and Forward walk
  // through earlier searches, and a link opens the search it names.
  state.tokens = parseQuery(hashParams().get("q") || "");
  // The sort order is in the address too, so a reload and a shared
  // link show the list in the same order: "interface" ascending,
  // "-interface" descending.
  const sortParam = hashParams().get("sort") || "";
  const sortKey = sortParam.replace(/^-/, "");
  state.sort = INDEX_SORT_KEYS.includes(sortKey) ? { key: sortKey, descending: sortParam.startsWith("-") } : null;
  const addressParams = () => ({
    q: formatQuery(state.tokens),
    sort: state.sort ? `${state.sort.descending ? "-" : ""}${state.sort.key}` : null,
  });
  if (state.grouped === null) state.grouped = window.localStorage.getItem(INDEX_GROUP_STORE) === "1";
  if (state.scope === null) {
    const stored = window.localStorage.getItem(INDEX_SCOPE_STORE);
    state.scope = INDEX_SCOPES.some((scope) => scope.key === stored) ? stored : "with";
  }
  state.pendingG = false;
  state.pendingZ = false;
  state.loading = false;
  state.fresh = null;
  // Where the list stood when the reader left for a video.
  state.restoreScroll = state.scrollTop || null;
  // The list draws a page of rows at a time: thousands of rows at once
  // would stall every repaint. Coming back from a video, it draws as
  // far as before, so the scroll position can be restored.
  state.limit = state.limit || INDEX_PAGE;

  // The search box: the same filter box as the timeline page's. The
  // list follows the committed tokens and whatever is being typed.
  const search = createFilterBox({
    className: "ix-search",
    placeholder: "Search the archive",
    unit: "videos",
    clearTitle: "Clear the search (Esc)",
    debounce: 150,
    tokens: () => state.tokens,
    vocabulary: () => state.vocabulary,
    whenEmpty: () => false,
    onCommit: (tokens) => setTokens(tokens),
    onRemove: (tokens) => setTokens(tokens),
    onClear: () => setTokens([]),
    onDraft: () => fetchListing(),
    onEnterEmpty: () => search.input.blur(),
  });
  const searchInput = search.input;
  const found = search.count;
  const facets = el("aside.facets");
  const listNode = el("div.ix-main");
  const folder = el("span.crumbs");
  // How the videos are laid out: one flat list, or under their folders.
  const setGrouped = (grouped) => {
    if (state.grouped === grouped) return;
    state.grouped = grouped;
    // A grouped list starts as the folders alone.
    state.foldAll = true;
    state.folderExceptions.clear();
    state.limit = INDEX_PAGE;
    // The selection follows: a selected video hands over to its
    // folder, which is what is on screen now. A selected folder has
    // no row in the flat list.
    if (state.selected) {
      state.selected =
        grouped && state.selected.kind === "video"
          ? { kind: "folder", name: splitName(state.selected.name)[0] }
          : null;
    }
    try {
      window.localStorage.setItem(INDEX_GROUP_STORE, grouped ? "1" : "0");
    } catch {
      // The choice still holds for this visit.
    }
    paint();
  };
  const listMode = el(
    "button",
    // A press on the choice that is already on switches to the other,
    // so the pair also works as one toggle.
    { title: "One list of all videos", onclick: () => setGrouped(!state.grouped) },
    icon("list_bullets", 14),
    "List"
  );
  const folderMode = el(
    "button",
    { title: "The videos under the folder each is in", onclick: () => setGrouped(!state.grouped) },
    icon("folder", 14),
    "Folders"
  );
  const layoutSwitch = el("div.seg.layout", { role: "group", "aria-label": "Layout" }, listMode, folderMode);
  // With the list grouped: fold or unfold every folder.
  const toggleFoldAll = () => {
    state.foldAll = !state.foldAll;
    state.folderExceptions.clear();
    state.limit = INDEX_PAGE;
    listNode.scrollTop = 0;
    if (state.foldAll && state.selected && state.selected.kind === "video") {
      state.selected = { kind: "folder", name: splitName(state.selected.name)[0] };
    }
    paint();
  };
  const keyhelp = keyHelpPanel([
    ["j / k | ↓ / ↑", "move the selection"],
    ["Enter", "open the selected video, fold or unfold the selected folder"],
    ["l / h | → / ←", "unfold / fold the selection. h on a video goes to its folder"],
    ["za | Space", "toggle the fold"],
    ["gg / G | Home / End", "first / last row"],
    ["/", "search. A minus in front excludes, as in -pedal:fire"],
    ["r", "rescan the archive"],
    ["?", "this overlay"],
    ["Esc", "close, else clear the search"],
  ]);
  const progressNote = el("span.progress-note", { role: "status" });
  // What the server could not read: the folder, or single logs.
  const problemNote = el("details.problem-note", { hidden: "hidden" });
  const refreshButton = el(
    "button.iconbtn",
    { title: "Rescan the archive (r)", onclick: rescan },
    icon("arrows_clockwise", 16)
  );
  root.replaceChildren(
    el(
      "header.topbar",
      {},
      brandMark(),
      folder,
      el("span.grow"),
      search.node,
      el("span.grow"),
      layoutSwitch,
      refreshButton,
      el(
        "button.iconbtn",
        { title: "Keyboard shortcuts (?)", onclick: () => keyhelp.toggleOpen() },
        icon("keyboard", 17)
      )
    ),
    // What the server is still doing stands at the foot of the left
    // panel, where a status line belongs and where it moves nothing.
    el("div.ix", {}, el("div.ix-side", {}, facets, problemNote, progressNote), listNode),
    keyhelp
  );

  // Rows near the viewport ask for their strip first. The rest of the
  // drawn rows follow in the background (see prefetchStrips), so a
  // strip is usually there before its row scrolls into view.
  const observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        observer.unobserve(entry.target);
        if (entry.target.loadFolder) entry.target.loadFolder();
        else loadStrip(entry.target, true);
      }
    },
    { root: listNode, rootMargin: "800px" }
  );

  function folderClosed(folder) {
    return state.foldAll !== state.folderExceptions.has(folder);
  }

  function showMore() {
    state.limit += INDEX_PAGE;
    paint();
  }
  const moreObserver = new IntersectionObserver(
    (entries) => {
      if (entries.some((entry) => entry.isIntersecting)) showMore();
    },
    { root: listNode, rootMargin: "600px" }
  );

  // -- search --------------------------------------------------------------
  // The query is the committed tokens plus whatever is being typed. The
  // list follows both, so it narrows with every keystroke.
  function queryText() {
    return `${formatQuery(state.tokens)} ${searchInput.value}`.trim();
  }

  function searching() {
    return queryText().length > 0;
  }

  function setTokens(tokens) {
    state.tokens = tokens;
    state.limit = INDEX_PAGE;
    listNode.scrollTop = 0;
    search.paint();
    pushHashParams(addressParams());
    fetchListing();
  }

  function toggleToken(token) {
    const present = state.tokens.some((other) => sameToken(other, token));
    setTokens(present ? state.tokens.filter((other) => !sameToken(other, token)) : [...state.tokens, token]);
  }

  // The suggestions: what the archive holds, with the number of videos
  // that hold it. The folders and the videos are there by name.
  function buildVocabulary(rows) {
    const entries = new Map();
    const note = (field, text, label, hint) => {
      const key = `${field}|${text}`;
      const entry = entries.get(key) || { field, text, label, hint, videos: new Set() };
      entries.set(key, entry);
      return entry.videos;
    };
    for (const row of rows) {
      const parts = row.name.split("/");
      parts.slice(0, -1).forEach((_, depth) => {
        const folder = parts.slice(0, depth + 1).join("/");
        note("name", foldText(folder), folder, "folder").add(row.name);
      });
      note("name", foldText(row.name), parts.at(-1), "video").add(row.name);
      const summary = row.summary;
      if (!summary) continue;
      for (const use of rankedInstruments(row)) {
        note("instrument", foldText(use.name), titleCase(use.name), "instrument").add(row.name);
        note("instrument", foldText(use.type), classLabel(use.type), "class").add(row.name);
      }
      for (const action of Object.keys(summary.presses_by_action)) {
        note("pedal", foldText(action), action.toUpperCase(), "pedal").add(row.name);
      }
    }
    state.vocabulary = [...entries.values()]
      .map((entry) => ({ ...entry, count: entry.videos.size }))
      .sort((a, b) => b.count - a.count || (a.label < b.label ? -1 : 1));
    // The chips spell their terms as the vocabulary does.
    search.paint();
  }

  // What the timeline page gets when a row opens: the event tokens.
  // A file name is not an event.
  function timelineQuery() {
    return formatQuery(parseQuery(queryText()).filter((token) => token.field !== "name"));
  }

  // The address of a video's page, with the search and the first hit:
  // what a row's links point at, so they open in a new tab as well.
  function videoHref(row) {
    const params = {};
    const query = timelineQuery();
    if (query && row.hits && row.hits.count) params.q = query;
    if (row.hits && row.hits.times.length) params.t = row.hits.times[0].toFixed(1);
    const text = new URLSearchParams(params).toString();
    return `#/v/${encodeURIComponent(row.name)}${text ? `?${text}` : ""}`;
  }

  // A plain click opens the video here. A click with a modifier key or
  // the middle button is left to the browser, which opens a tab.
  function followLink(row) {
    return (click) => {
      click.stopPropagation();
      if (click.button !== 0 || click.ctrlKey || click.metaKey || click.shiftKey || click.altKey) return;
      click.preventDefault();
      open(row);
    };
  }

  function open(row, time) {
    // The opened video is the selected one on the way back.
    state.selected = { kind: "video", name: row.name };
    const params = {};
    const query = timelineQuery();
    if (query && row.hits && row.hits.count) params.q = query;
    const first = row.hits && row.hits.times.length ? row.hits.times[0] : null;
    const at = time ?? first;
    if (at !== null && at !== undefined) params.t = at.toFixed(1);
    navigate(row.name, params);
  }

  // -- rows ----------------------------------------------------------------
  function columns() {
    const list = [
      { key: null, label: "", numeric: false },
      { key: "name", label: "Name", numeric: false },
      { key: null, label: "Timeline", numeric: false },
      { key: "duration_s", label: "Length", numeric: true },
      {
        key: "interface",
        label: "Interface",
        numeric: true,
        title: "Time with the da Vinci interface on screen. Nothing can be read where it is not.",
      },
      { key: "instruments", label: "Instruments", numeric: false },
      { key: "presses", label: "Pedal presses", numeric: true },
      { key: "parsed_at", label: "Parsed", numeric: true, title: "When hudini parsed the video" },
    ];
    return list;
  }

  function sorting() {
    if (state.sort && (state.sort.key !== "hits" || searching())) return state.sort;
    return searching() ? { key: "hits", descending: true } : { key: "name", descending: false };
  }

  // The filters of the left panel that are not part of the search:
  // the parse-state flags, the interface states, and the switch that
  // leaves out videos without any interface.
  function passes(row, except) {
    if (!INDEX_FLAGS.every((flag) => !state.flags.has(flag.key) || flag.test(row))) return false;
    if (except === "interface") return true;
    const shown = interfaceState(row);
    // A video whose state is not known yet (still parsing) stays.
    if (shown === null) return true;
    if (state.scope === "with" && shown === "none") return false;
    if (state.scope === "without" && shown !== "none") return false;
    return !state.partOnly || shown === "part";
  }

  // A folder's figures: the sums over its videos, in the columns'
  // own terms. They head the folder and, when the list is grouped,
  // they are what the folders are ordered by.
  function folderTotals(members) {
    const names = new Set();
    let parsed = "";
    const totals = { members, videos: members.length, duration_s: 0, interface: 0, presses: 0, hits: 0 };
    for (const row of members) {
      totals.duration_s += row.duration_s || 0;
      totals.interface += interfaceSeconds(row) || 0;
      totals.presses += pressCount(row) || 0;
      totals.hits += row.hits ? row.hits.count : 0;
      for (const use of rankedInstruments(row)) names.add(use.name);
      if (row.parsed_at && row.parsed_at > parsed) parsed = row.parsed_at;
    }
    totals.instruments = names.size;
    totals.parsed_at = parsed;
    return totals;
  }

  function sorted() {
    const { key, descending } = sorting();
    const rows = state.rows.filter((row) => passes(row));
    const byKey = (left, right, tie) => {
      const order = left < right ? -1 : left > right ? 1 : tie;
      return descending ? -order : order;
    };
    // Grouped, the chosen order applies twice: to the folders, by
    // their totals, and to the videos inside each folder.
    state.folders = new Map();
    if (state.grouped) {
      const members = new Map();
      for (const row of rows) {
        const [folder] = splitName(row.name);
        if (!members.has(folder)) members.set(folder, []);
        members.get(folder).push(row);
      }
      for (const [folder, list] of members) state.folders.set(folder, folderTotals(list));
    }
    const folderValue = (folder) => (key === "name" ? folder : state.folders.get(folder)[key]);
    rows.sort((a, b) => {
      if (state.grouped) {
        const [folderA] = splitName(a.name);
        const [folderB] = splitName(b.name);
        if (folderA !== folderB) {
          return byKey(folderValue(folderA), folderValue(folderB), folderA < folderB ? -1 : 1);
        }
      }
      return byKey(sortValue(a, key), sortValue(b, key), a.name < b.name ? -1 : 1);
    });
    return rows;
  }

  function setSort(key) {
    const current = sorting();
    state.sort =
      current.key === key ? { key, descending: !current.descending } : { key, descending: key !== "name" };
    replaceHashParams(addressParams());
    paint();
  }

  // The folded words of the search that can name an instrument.
  function instrumentNeedles() {
    return parseQuery(queryText())
      .filter((token) => token.field === null || token.field === "instrument")
      .map((token) => token.text);
  }

  // Instruments as plain text, longest use first. The strip beside it
  // already carries the class colors. This column carries the names.
  // An instrument the search names moves to the front, emphasized.
  function instrumentsCell(row) {
    if (row.state === "running" || row.summary === undefined) return el("span.num.none", { text: "—" });
    const needles = instrumentNeedles();
    const named = (use) =>
      needles.some((needle) => foldText(`${use.name} ${use.type}`).includes(needle));
    const uses = rankedInstruments(row);
    const ordered = [...uses.filter(named), ...uses.filter((use) => !named(use))];
    const shown = ordered.slice(0, 3);
    const cell = el("span.instr", {
      title: ordered.map((use) => `${titleCase(use.name)}: ${formatDuration(use.duration_s)}`).join("\n"),
    });
    const names = el("span.instr-names");
    shown.forEach((use, position) => {
      if (position) names.append(", ");
      names.append(el(`span${named(use) ? ".hit" : ""}`, { text: titleCase(use.name) }));
    });
    cell.append(names);
    if (ordered.length > shown.length) cell.append(el("span.instr-more", { text: `+${ordered.length - shown.length}` }));
    return cell;
  }

  function numberCell(value, title) {
    if (value === null || value === undefined) return el("span.num.none", { text: "—" });
    const cell = el(`span.num${value === 0 ? ".none" : ""}`, { text: value.toLocaleString("en") });
    if (title) cell.title = title;
    return cell;
  }

  // The split of the presses by action, as the cell's hover text.
  function pressesTitle(row) {
    const actions = Object.entries(row.summary?.presses_by_action || {});
    return actions.map(([action, presses]) => `${action.toUpperCase()} ${presses}`).join("\n") || null;
  }

  function nameCell(row, grouped) {
    const [parent, leaf] = splitName(row.name);
    const text = el("span.ntext", { title: row.name });
    if (parent && !grouped) {
      // The folder part lists the folder: the search narrows to it.
      text.append(
        el("button.ndir", {
          text: `${parent}/`,
          title: `List the videos in ${parent}`,
          onclick: (click) => {
            click.stopPropagation();
            searchInput.value = "";
            setTokens([...state.tokens.filter((token) => token.field !== "name"), ...parseQuery(`name:"${parent}"`)]);
          },
        })
      );
    }
    text.append(el("a.nleaf", { href: videoHref(row), text: leaf, onclick: followLink(row) }));
    const cell = el("span.name", {}, text);
    // While a search is on, the row says how many of its events match.
    // The bright lines on its strip are those events.
    if (row.hits) {
      cell.append(
        el("span.hitbadge", {
          title: "Events in this video that match the search. Each bright line on the strip is one of them.",
          text: `${row.hits.count.toLocaleString("en")} ${row.hits.count === 1 ? "hit" : "hits"}`,
        })
      );
    }
    if (row.state === "running") {
      const percent = row.progress === null ? "…" : `${Math.round(row.progress * 100)}%`;
      cell.append(el("span.pulse", { title: "Still parsing" }, el("span.pct", { text: percent })));
    } else if (row.state === "outdated") {
      cell.append(el("span.badge", { text: "outdated", title: "Parsed with an older summary format. Parse again to refresh it" }));
    }
    return cell;
  }

  // A length is a length: "2h 04m", not a clock.
  function durationCell(row) {
    return el("span.num", {
      text: row.duration_s === null ? "—" : formatDuration(row.duration_s),
      title: row.duration_s === null ? "" : formatClock(row.duration_s),
    });
  }

  // The time with the interface on screen, as a length. The share of
  // the video is in the tooltip. It is not a fault, so it is never a
  // warning. It is dimmed when it is the whole video.
  function interfaceCell(row) {
    const visible = interfaceSeconds(row);
    if (visible === null) return el("span.num.none", { text: "—" });
    const share = Math.min(100, Math.floor((100 * visible) / row.duration_s));
    const whole = row.duration_s - visible < 0.5;
    return el(`span.num${whole ? ".none" : ""}`, {
      text: formatDuration(visible),
      title: whole
        ? "The interface is on screen throughout."
        : `The interface is on screen for ${formatDuration(visible)}, ${share}% of the video.`,
    });
  }

  function toggleExpanded(row) {
    if (state.expanded.has(row.name)) state.expanded.delete(row.name);
    else {
      state.expanded.add(row.name);
      state.fresh = row.name;
    }
    paint();
    state.fresh = null;
  }

  // The unfolded row: the strip across the whole width with a time
  // axis, then the timeline page's summary in three columns. The
  // events are fetched when a row is first unfolded.
  function detailNode(row) {
    const node = el("div.lrow-detail", { onclick: (click) => click.stopPropagation() });
    if (row.state !== "complete") {
      node.append(el("div.sum-none", { text: "This log is not finished. There is nothing to summarize yet." }));
      return node;
    }
    node.append(stripCell(row, INDEX_DETAIL_STRIP_H), axisNode(row));
    const columns = el("div.detail-cols", {}, el("div.sum-none", { text: "Loading the summary…" }));
    node.append(columns);
    loadModel(row).then((model) => {
      if (!node.isConnected) return;
      if (!model) {
        columns.replaceChildren(el("div.sum-none", { text: "The summary could not be loaded." }));
        return;
      }
      const openWith = (query) => navigate(row.name, { q: query });
      const quote = (text) => (text.includes(" ") ? `"${text}"` : text);
      const parts = caseSummaryParts(model, row.duration_s || 0, {
        extraFacts: [
          ["Parsed", formatDateTime(row.parsed_at)],
          ["Version", `hudini ${row.version || "—"}`],
        ],
        hint: {
          instrument: "Click to open the video on its events.",
          action: "Click to open the video on these presses.",
        },
        pick: {
          instrument: (name) => openWith(`instrument:${quote(foldText(name))}`),
          action: (name, label) =>
            openWith(`instrument:${quote(foldText(name))} pedal:${quote(foldText(label))}`),
        },
      });
      columns.replaceChildren(
        el("div", {}, ...parts.facts),
        el("div", {}, ...parts.instruments),
        el("div", {}, ...parts.pedals)
      );
    });
    return node;
  }

  // The time axis under the unfolded strip: a handful of round marks.
  function axisNode(row) {
    const axis = el("div.strip-axis");
    const duration = row.duration_s || 0;
    if (!duration) return axis;
    // Full hours:minutes:seconds, as everywhere else: "00:15" alone
    // would read as fifteen seconds.
    const step = [60, 120, 300, 600, 900, 1800, 3600, 7200].find((size) => duration / size <= 9) || 14400;
    for (let t = 0; t <= duration - step / 3; t += step) {
      axis.append(el("span", { style: `left:${(100 * t) / duration}%`, text: formatClock(t) }));
    }
    return axis;
  }

  // One video's model, built once per visit from its intervals.
  async function loadModel(row) {
    if (!state.models.has(row.name)) {
      try {
        const intervals = await data.intervals(row.name);
        // Not kept: the next try may reach the log again.
        if (intervals === null) return null;
        const types = new Map((row.summary?.instruments || []).map((use) => [use.name, use.type]));
        state.models.set(row.name, buildModel(intervals, (name) => types.get(name) || null));
      } catch {
        return null;
      }
    }
    return state.models.get(row.name);
  }

  function stripCell(row, height = INDEX_STRIP_H) {
    const canvas = el("canvas", { style: `height:${height}px` });
    const cell = el("span.stripcell", { style: `height:${height}px` }, canvas);
    cell.row = row;
    cell.stripHeight = height;
    if (row.state !== "complete") return cell;
    canvas.title = "Click to open the video at this moment";
    canvas.addEventListener("click", (event) => {
      event.stopPropagation();
      const strip = state.strips.get(row.name);
      const duration = (strip && strip.duration_s) || row.duration_s;
      if (!duration) return open(row);
      const bounds = canvas.getBoundingClientRect();
      let time = ((event.clientX - bounds.left) / bounds.width) * duration;
      // A click near a hit means that hit.
      const slack = (6 / bounds.width) * duration;
      const near = (row.hits ? row.hits.times : []).reduce(
        (best, hit) => (Math.abs(hit - time) < Math.abs(best - time) ? hit : best),
        Infinity
      );
      if (Math.abs(near - time) <= slack) time = near;
      open(row, time);
    });
    // The cell has no width until it is in the page, so a strip that
    // is already known is drawn on the next frame, not now.
    if (state.strips.has(row.name)) {
      window.requestAnimationFrame(() => {
        if (cell.isConnected) drawStrip(cell);
      });
    } else {
      // Until its strip arrives the cell shows a quiet bar, so "not
      // loaded yet" does not look like "nothing in this video".
      cell.classList.add("pending");
      observer.observe(cell);
    }
    return cell;
  }

  // Strips are asked for in batches: one request brings up to
  // STRIP_BATCH of them. Whoever wants a strip joins the queue. A row
  // coming into view goes to its front. Resolves to whether the strip
  // is known now.
  const STRIP_BATCH = 50;
  const stripLoads = new Map();
  let stripQueue = [];
  let stripFlights = 0;
  let stripTimer = 0;
  function fetchStrip(name, urgent = false) {
    if (state.strips.has(name)) return Promise.resolve(true);
    let load = stripLoads.get(name);
    if (!load) {
      load = {};
      load.promise = new Promise((resolve) => {
        load.resolve = resolve;
      });
      stripLoads.set(name, load);
      if (urgent) stripQueue.unshift(name);
      else stripQueue.push(name);
    } else if (urgent) {
      const at = stripQueue.indexOf(name);
      if (at > 0) {
        stripQueue.splice(at, 1);
        stripQueue.unshift(name);
      }
    }
    // Requests of one moment travel together.
    if (!stripTimer) stripTimer = window.setTimeout(sendStrips, 0);
    return load.promise;
  }

  function sendStrips() {
    stripTimer = 0;
    while (stripQueue.length && stripFlights < 2) {
      const names = stripQueue.splice(0, STRIP_BATCH);
      stripFlights += 1;
      data
        .strips(names)
        .catch(() => ({}))
        .then((found) => {
          for (const name of names) {
            if (found[name]) state.strips.set(name, found[name]);
            stripLoads.get(name).resolve(Boolean(found[name]));
            stripLoads.delete(name);
          }
          stripFlights -= 1;
          sendStrips();
        });
    }
  }

  async function loadStrip(cell, urgent = false) {
    if ((await fetchStrip(cell.row.name, urgent)) && cell.isConnected) drawStrip(cell);
  }

  // Ask for the strips of every drawn row that is still to come, top
  // to bottom, so a strip is there before its row scrolls into view.
  function prefetchStrips() {
    listNode.querySelectorAll(".stripcell.pending").forEach((cell) => loadStrip(cell));
  }

  function drawStrip(cell) {
    const strip = state.strips.get(cell.row.name);
    cell.classList.remove("pending");
    const canvas = cell.firstChild;
    // Whole device pixels, or the strip looks soft (see fitCanvas).
    const ratio = window.devicePixelRatio || 1;
    const height = cell.stripHeight;
    canvas.width = Math.max(1, Math.round((cell.getBoundingClientRect().width || 300) * ratio));
    canvas.height = Math.round(height * ratio);
    canvas.style.width = `${canvas.width / ratio}px`;
    const width = canvas.width / ratio;
    const context = canvas.getContext("2d");
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.fillStyle = SURFACE.surface;
    context.fillRect(0, 0, width, height);
    paintStrip(context, ratio, strip, cell.row, 0, width, height);
  }

  // A folded folder shows its videos as one strip, end to end, each
  // as wide as its share of the folder's length: the folder at a
  // glance. Unfolded, the rows below show the same strips in full, so
  // the heading does not repeat them.
  function folderStripCell(members) {
    const canvas = el("canvas", { style: `height:${INDEX_STRIP_H}px` });
    const cell = el("span.stripcell.folderstrip", { style: `height:${INDEX_STRIP_H}px` }, canvas);
    // In name order, whatever the list is sorted by: the parts of a
    // recording then stand in the order they were made.
    const shown = members
      .filter((row) => row.state === "complete")
      .sort((a, b) => (a.name < b.name ? -1 : 1))
      .slice(0, 40);
    cell.paintFolder = () => {
      if (!cell.isConnected) return;
      const ratio = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.round((cell.getBoundingClientRect().width || 300) * ratio));
      canvas.height = Math.round(INDEX_STRIP_H * ratio);
      canvas.style.width = `${canvas.width / ratio}px`;
      const width = canvas.width / ratio;
      const context = canvas.getContext("2d");
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      context.clearRect(0, 0, width, INDEX_STRIP_H);
      const gap = 2;
      const total = shown.reduce((sum, row) => sum + (row.duration_s || 0), 0) || 1;
      const room = Math.max(0, width - gap * (shown.length - 1));
      // A short clip keeps a sliver, so it is not lost among long
      // videos. What the slivers take, the longest video gives up.
      const shares = shown.map((row) => Math.max(3, Math.round((room * (row.duration_s || 0)) / total)));
      const over = shares.reduce((sum, share) => sum + share, 0) - room;
      if (over > 0 && shares.length) {
        const longest = shares.indexOf(Math.max(...shares));
        shares[longest] = Math.max(3, shares[longest] - over);
      }
      let left = 0;
      shown.forEach((row, index) => {
        const share = shares[index];
        context.fillStyle = SURFACE.surface;
        context.fillRect(left, 0, share, INDEX_STRIP_H);
        paintStrip(context, ratio, state.strips.get(row.name), row, left, share, INDEX_STRIP_H);
        left += share + gap;
      });
    };
    cell.loadFolder = async () => {
      // A strip that fails to load leaves its span plain.
      await Promise.all(shown.map((row) => fetchStrip(row.name, true)));
      cell.paintFolder();
    };
    observer.observe(cell);
    return cell;
  }

  // A row keeps its cells in place when it unfolds. Only the small
  // strip leaves, because the card below shows it in full.
  function rowNode(row, position, grouped) {
    const unfolded = state.expanded.has(row.name);
    const second = unfolded ? el("span.openslot") : stripCell(row);
    const twist = el(
      "button.twist",
      {
        title: unfolded ? "Fold the details (h)" : "Unfold the details (l)",
        "aria-expanded": String(unfolded),
        onclick: (click) => {
          click.stopPropagation();
          state.selected = { kind: "video", name: row.name };
          toggleExpanded(row);
        },
      },
      icon(unfolded ? "caret_down" : "caret_right", 12)
    );
    const cells = [
      twist,
      nameCell(row, grouped),
      second,
      durationCell(row),
      interfaceCell(row),
      instrumentsCell(row),
      numberCell(pressCount(row), pressesTitle(row)),
      el("span.num.none", {
        text: formatAgo(row.parsed_at),
        title: row.parsed_at ? `${formatDateTime(row.parsed_at)}, hudini ${row.version || "—"}` : "",
      }),
    ];
    return el(
      `div.lrow${isSelected("video", row.name) ? ".focused" : ""}${unfolded ? ".open" : ""}`,
      {
        // Opening a video selects it, so it is the marked row on the
        // way back.
        onclick: () => {
          state.selected = { kind: "video", name: row.name };
          open(row);
        },
        role: "link",
        tabindex: "-1",
      },
      ...cells
    );
  }

  // What the server is still doing. It has its own paint, so that a
  // change of it leaves the rows and their strips alone.
  function paintStatus() {
    refreshButton.classList.toggle("busy", state.loading);
    const [ready, known] = state.indexed || [0, 0];
    progressNote.textContent = state.loading
      ? "Checking the folder…"
      : ready < known
        ? `Indexing ${ready.toLocaleString("en")} of ${known.toLocaleString("en")}`
        : "";
    progressNote.title = ready < known ? "Timelines and search results fill in as the videos are indexed" : "";
  }

  function paintProblems(listing) {
    const unreadable = Object.entries(listing.unreadable || {});
    const count = listing.unreadable_count || unreadable.length;
    if (!listing.unavailable && !count) {
      problemNote.hidden = true;
      return;
    }
    problemNote.hidden = false;
    const items = [];
    if (listing.unavailable) {
      const why = listing.unavailable.charAt(0).toUpperCase() + listing.unavailable.slice(1);
      items.push(el("li", { text: `${why}. The list shows the last scan that could read it.` }));
    }
    for (const [name, reason] of unreadable) {
      items.push(el("li", {}, el("span.problem-name", { text: name }), ` ${reason}`));
    }
    if (count > unreadable.length) items.push(el("li", { text: `and ${(count - unreadable.length).toLocaleString("en")} more` }));
    const plural = count === 1 ? "log" : "logs";
    const summary = listing.unavailable
      ? "The archive folder cannot be read"
      : `${count.toLocaleString("en")} ${plural} could not be listed`;
    problemNote.replaceChildren(el("summary", { text: summary }), el("ul", {}, ...items));
  }

  function paint() {
    if (!state.rows) return;
    observer.disconnect();
    const rows = sorted();
    // What is on screen, top to bottom: folder headings and video
    // rows. The keys move the selection through these.
    const items = [];
    state.items = items;
    const total = state.all ? state.all.length : rows.length;
    const narrowed = searching() || rows.length !== total;
    found.textContent = narrowed
      ? `${rows.length.toLocaleString("en")} of ${total.toLocaleString("en")}`
      : total.toLocaleString("en");
    found.title = "Videos";
    paintStatus();
    listMode.classList.toggle("on", !state.grouped);
    folderMode.classList.toggle("on", state.grouped);
    listMode.setAttribute("aria-pressed", String(!state.grouped));
    folderMode.setAttribute("aria-pressed", String(state.grouped));

    const { key: sortKey, descending } = sorting();
    const header = el("div.cols");
    for (const column of columns()) {
      const active = column.key !== null && column.key === sortKey;
      const arrow = descending ? "↓" : "↑";
      // The arrow goes on the un-anchored side, so the label never jumps:
      // right-aligned columns prepend it, left-aligned columns append it.
      const label = !active
        ? column.label
        : column.numeric
          ? `${arrow} ${column.label}`
          : `${column.label} ${arrow}`;
      const cell = el(`span${column.numeric ? ".num" : ""}${active ? ".active-sort" : ""}`);
      if (column.key === null) {
        cell.textContent = label;
        // The first heading cell stands above the folders' fold marks.
        if (!label && state.grouped && header.childElementCount === 0) {
          cell.append(
            el(
              "button.fold-all",
              {
                title: state.foldAll ? "Unfold all folders" : "Fold all folders",
                "aria-label": state.foldAll ? "Unfold all folders" : "Fold all folders",
                onclick: toggleFoldAll,
              },
              icon(state.foldAll ? "arrows_out_line_vertical" : "arrows_in_line_vertical", 14)
            )
          );
        }
      } else {
        cell.append(
          el("button", { text: label, title: column.title || "Sort", onclick: () => setSort(column.key) })
        );
      }
      // The hit count lives in the name cell, so its sort control
      // lives in the name heading: no column comes or goes.
      if (column.key === "name" && searching()) {
        const byHits = sortKey === "hits";
        cell.classList.add("with-hits");
        cell.append(
          el(`button.by-hits${byHits ? ".active-sort" : ""}`, {
            text: byHits ? `Hits ${arrow}` : "Hits",
            title: "Sort by the number of matching events",
            onclick: () => setSort("hits"),
          })
        );
      }
      header.append(cell);
    }

    // Both layouts are one card of rows. Grouped, each folder is a
    // heading row in it, named by its path, with its videos below.
    const grouped = state.grouped;
    const nodes = [header];
    let parent = null;
    // Where the next row goes.
    let target = nodes;
    if (rows.length) {
      const listCard = el(`div.folder${grouped ? ".tree" : ".plain"}`);
      nodes.push(listCard);
      target = { push: (node) => listCard.append(node) };
    }
    let drawn = 0;
    let position = -1;
    let left = 0;
    for (const row of rows) {
      position += 1;
      if (drawn >= state.limit) {
        left = rows.length - position;
        break;
      }
      const [rowParent] = splitName(row.name);
      if (grouped && rowParent !== parent) {
        const totals = state.folders.get(rowParent);
        const closed = folderClosed(rowParent);
        // The path reads in parts, the last one in ink: it is the
        // folder the videos are in, the rest is how to get there.
        const path = el("span.g-path", { title: rowParent });
        const parts = rowParent ? rowParent.split("/") : ["(top folder)"];
        parts.forEach((part, index) => {
          if (index) path.append(el("span.sep", { text: "/" }));
          path.append(el(index === parts.length - 1 ? "b" : "span", { text: part }));
        });
        if (closed) path.append(el("span.g-n", { text: String(totals.videos), title: "Videos in this folder" }));
        // The heading is a row of the same table: the folder's totals
        // stand in the columns they are totals of.
        const total = (key, text) =>
          el(`span.num${key === sortKey ? ".active-sort" : ""}`, { text, title: "Total of this folder" });
        drawn += 1;
        items.push({ kind: "folder", name: rowParent });
        target.push(
          el(
            `button.group-head${closed ? ".closed" : ""}${isSelected("folder", rowParent) ? ".focused" : ""}`,
            {
              title: closed ? "Show the videos in this folder" : "Hide the videos in this folder",
              "aria-expanded": String(!closed),
              onclick: () => toggleFolder(rowParent),
            },
            el("span.g-caret", {}, icon(closed ? "caret_right" : "caret_down", 12)),
            path,
            closed
              ? folderStripCell(totals.members)
              : el(
                  "span.g-count",
                  {},
                  `${totals.videos} ${totals.videos === 1 ? "video" : "videos"}`,
                  totals.hits ? `, ${totals.hits.toLocaleString("en")} ${totals.hits === 1 ? "hit" : "hits"}` : ""
                ),
            total("duration_s", formatDuration(totals.duration_s)),
            total("interface", formatDuration(totals.interface)),
            el(`span.g-instr${sortKey === "instruments" ? ".active-sort" : ""}`, {
              text: `${totals.instruments} ${totals.instruments === 1 ? "instrument" : "instruments"}`,
            }),
            total("presses", totals.presses.toLocaleString("en")),
            total("parsed_at", formatAgo(totals.parsed_at))
          )
        );
      }
      parent = rowParent;
      if (grouped && folderClosed(rowParent)) continue;
      items.push({ kind: "video", name: row.name, row });
      target.push(rowNode(row, position, grouped));
      drawn += 1;
      if (state.expanded.has(row.name)) {
        const card = detailNode(row);
        if (state.fresh === row.name) card.classList.add("fresh");
        target.push(card);
      }
    }
    moreObserver.disconnect();
    if (left > 0) {
      const more = el("button.more-rows", {
        text: `Show more (${left.toLocaleString("en")} further videos)`,
        onclick: showMore,
      });
      nodes.push(more);
      moreObserver.observe(more);
    }
    // Replacing the rows empties the list for a moment, which would
    // throw the scroll position to the top. Put it back. On the first
    // paint after a return from a video, that is the remembered place.
    const top = state.restoreScroll ?? listNode.scrollTop;
    listNode.replaceChildren(...nodes);
    listNode.scrollTop = top;
    // Strips that are already known are drawn before the browser shows
    // the new rows, so a repaint of the list does not blink.
    listNode.querySelectorAll(".stripcell").forEach((cell) => {
      if (cell.paintFolder) cell.paintFolder();
      else if (state.strips.has(cell.row.name)) drawStrip(cell);
    });
    prefetchStrips();
    if (state.restoreScroll !== null && listNode.scrollTop >= Math.min(top, 1)) state.restoreScroll = null;
    if (!rows.length) {
      listNode.append(
        el(
          "div.empty-note",
          {},
          "No video matches. ",
          el("button", {
            text: "Clear the search",
            onclick: () => {
              state.flags.clear();
              state.partOnly = false;
              searchInput.value = "";
              setTokens([]);
            },
          })
        )
      );
    }
  }

  // -- filter panel ---------------------------------------------------------
  // What the listed videos hold, as rows to tick. Ticking a row adds
  // it to the search. Rows of one group are alternatives, groups
  // narrow each other. Each row counts the videos of the current
  // result that hold it, and a row none of them holds is dimmed.
  function paintFacets() {
    const rows = (state.rows || []).filter((row) => passes(row));
    const everything = state.all || state.rows || [];
    const tally = (list, pick) => {
      const counts = new Map();
      for (const row of list) {
        if (!row.summary) continue;
        for (const key of pick(row)) counts.set(key, (counts.get(key) || 0) + 1);
      }
      return counts;
    };
    const classesOf = (row) => new Set(rankedInstruments(row).map((use) => use.type));
    const namesOf = (row) => new Set(rankedInstruments(row).map((use) => use.name));
    const actionsOf = (row) => Object.keys(row.summary.presses_by_action);
    const share = (count) => `${count.toLocaleString("en")} of ${rows.length.toLocaleString("en")} listed videos`;
    // A group's heading says how its ticked rows combine once there
    // are two, and offers to clear them.
    const group = (title, entries, ticked, clear) => {
      if (!entries.length) return null;
      const heading = el("div.facet-title", {}, el("span", { text: title }));
      if (ticked > 1) heading.append(el("em", { text: "any of", title: "A video with any of the ticked rows is listed" }));
      if (clear) heading.append(el("button", { text: "clear", onclick: clear }));
      return el("div.facet-group", {}, heading, ...entries);
    };
    // One row: a box to tick, the label and the count. The bar behind
    // it is the row's share of the listed videos.
    const facet = (label, count, on, onclick, options = {}) =>
      el(
        `button.facet${options.radio ? ".radio" : ""}${on ? ".on" : ""}${options.part && !on ? ".part" : ""}` +
          `${count === 0 && !on ? ".empty" : ""}`,
        {
          onclick,
          // "mixed": some of the rows under this one are ticked.
          "aria-pressed": on ? "true" : options.part ? "mixed" : "false",
          title: options.title || share(count),
        },
        options.bar === false ? null : el("i.f-bar", { style: `width:${rows.length ? (100 * count) / rows.length : 0}%` }),
        el("i.box", {}, on && !options.radio ? icon("check", 10) : null),
        options.color ? el("span.dot", { style: `background:${options.color}` }) : null,
        el("span.f-label", { text: label }),
        el("span.f-count", { text: count.toLocaleString("en") })
      );
    const ticked = (field) => state.tokens.filter((token) => token.field === field && !token.not).length;
    const clearField = (field) => () => setTokens(state.tokens.filter((token) => token.field !== field));
    const has = (token) => state.tokens.some((other) => sameToken(other, token));
    const byCount = (all, current) =>
      [...all.keys()].sort((a, b) => (current.get(b) || 0) - (current.get(a) || 0) || (a < b ? -1 : 1));

    // Instruments: the classes, each unfolding to the instruments of
    // that class the archive holds.
    const classOfName = new Map();
    for (const row of everything) {
      for (const use of rankedInstruments(row)) classOfName.set(use.name, use.type);
    }
    const classCounts = tally(rows, classesOf);
    const nameCounts = tally(rows, namesOf);
    const instrumentRows = [];
    for (const type of byCount(tally(everything, classesOf), classCounts)) {
      const token = { field: "instrument", text: foldText(type) };
      const names = byCount(
        new Map([...classOfName].filter(([, kind]) => kind === type)),
        nameCounts
      );
      const chosenInside = names.some((name) => has({ field: "instrument", text: foldText(name) }));
      const open = state.openClasses.has(type) || chosenInside;
      instrumentRows.push(
        el(
          "div.facet-line",
          {},
          el(
            "button.f-twist",
            {
              title: open ? "Hide the instruments of this class" : "List the instruments of this class",
              "aria-expanded": String(open),
              onclick: () => {
                if (state.openClasses.has(type)) state.openClasses.delete(type);
                else state.openClasses.add(type);
                paintFacets();
              },
            },
            icon(open ? "caret_down" : "caret_right", 10)
          ),
          facet(classLabel(type), classCounts.get(type) || 0, has(token), () => toggleToken(token), {
            color: classColor(type),
            part: chosenInside,
          })
        )
      );
      if (!open) continue;
      for (const name of names) {
        const own = { field: "instrument", text: foldText(name) };
        instrumentRows.push(
          el(
            "div.facet-line.child",
            {},
            facet(titleCase(name), nameCounts.get(name) || 0, has(own), () => toggleToken(own), { bar: false })
          )
        );
      }
    }
    const actionCounts = tally(rows, actionsOf);
    const nodes = [
      el("div.facets-head", {}, el("b", { text: "Filter videos" })),
      scopeGroup(group, facet),
      group("Instruments used", instrumentRows, ticked("instrument"), ticked("instrument") ? clearField("instrument") : null),
      group(
        "Pedals pressed",
        byCount(tally(everything, actionsOf), actionCounts).map((action) => {
          const token = { field: "pedal", text: foldText(action) };
          return facet(action.toUpperCase(), actionCounts.get(action) || 0, has(token), () => toggleToken(token));
        }),
        ticked("pedal"),
        ticked("pedal") ? clearField("pedal") : null
      ),
      group(
        "Parse state",
        INDEX_FLAGS.map((flag) => [flag, (state.rows || []).filter(flag.test).length])
          .filter(([flag, count]) => count > 0 || state.flags.has(flag.key))
          .map(([flag, count]) =>
            facet(flag.label, count, state.flags.has(flag.key), () => {
              if (state.flags.has(flag.key)) state.flags.delete(flag.key);
              else state.flags.add(flag.key);
              paintFacets();
              paint();
            })
          ),
        0,
        state.flags.size
          ? () => {
              state.flags.clear();
              paintFacets();
              paint();
            }
          : null
      ),
    ].filter(Boolean);
    facets.replaceChildren(...nodes);
  }

  // Which videos the page is about: those that show the interface,
  // those that never do, or all: a choice of one. Below it, one box
  // narrows to the videos where the interface is missing for a part.
  // The counts are of the videos the search leaves.
  function scopeGroup(group, facet) {
    const others = (state.rows || []).filter((row) => passes(row, "interface"));
    const counts = { with: 0, without: 0, all: others.length, part: 0 };
    for (const row of others) {
      const shown = interfaceState(row);
      if (shown === "none") counts.without += 1;
      else counts.with += 1;
      if (shown === "part") counts.part += 1;
    }
    const repaint = () => {
      state.limit = INDEX_PAGE;
      paintFacets();
      paint();
    };
    const entries = INDEX_SCOPES.map((scope) =>
      facet(
        scope.label,
        counts[scope.key],
        state.scope === scope.key,
        () => {
          state.scope = scope.key;
          if (scope.key === "without") state.partOnly = false;
          try {
            window.localStorage.setItem(INDEX_SCOPE_STORE, scope.key);
          } catch {
            // The choice still holds for this visit.
          }
          repaint();
        },
        {
          radio: true,
          bar: false,
          title:
            scope.key === "without"
              ? "Videos that never show the da Vinci interface: nothing in them could be read"
              : scope.key === "with"
                ? "Videos that show the da Vinci interface at some point"
                : "Every video",
        }
      )
    );
    if (state.scope !== "without") {
      entries.push(
        facet(
          "Missing in part",
          counts.part,
          state.partOnly,
          () => {
            state.partOnly = !state.partOnly;
            repaint();
          },
          { bar: false, title: "Only videos where the interface is on screen for a part of the video and not for the rest" }
        )
      );
      entries[entries.length - 1].classList.add("after-choice");
    }
    return group("Interface on screen", entries, 0, null);
  }

  // -- data ----------------------------------------------------------------
  function paintFolder() {
    const path = state.directory || "";
    const leaf = path.replace(/[\\/]+$/, "").split(/[\\/]/).pop() || path;
    // The archive's own folder: back to all of its videos.
    folder.replaceChildren(
      el("span.sep", { text: "/" }),
      el("button", {
        text: leaf,
        title: `${path}\nShow all videos`,
        onclick: () => {
          searchInput.value = "";
          state.flags.clear();
          state.partOnly = false;
          setTokens([]);
        },
      })
    );
  }

  // The listing is asked for again and again while the server checks
  // the folder. An answer that says what the page already shows only
  // moves the status line: redrawing the same rows would make their
  // strips blink.
  let adopted = null;
  function adopt(listing, query) {
    const text = JSON.stringify([query, listing.directory, listing.videos]);
    if (text === adopted && state.rows) return paintStatus();
    adopted = text;
    state.rows = listing.videos;
    state.directory = listing.directory;
    paintFolder();
    if (!query) {
      state.all = listing.videos;
      buildVocabulary(listing.videos);
    }
    paintFacets();
    paint();
  }

  // A search that a newer one replaced is dropped: its answer would
  // only be thrown away, and waiting for it holds the newer one up.
  let listingRequest = null;
  async function fetchListing() {
    const query = queryText();
    state.loading = true;
    paintStatus();
    if (listingRequest) listingRequest.abort();
    const request = new AbortController();
    listingRequest = request;
    let listing;
    try {
      // The suggestions, the facets and the "of N" need the whole
      // archive once.
      if (query && !state.all) {
        state.all = (await data.listVideos("")).videos;
        buildVocabulary(state.all);
      }
      listing = await data.listVideos(query, request.signal);
    } catch {
      if (request.signal.aborted) return;
      state.loading = false;
      if (!state.rows) {
        listNode.replaceChildren(el("div.empty-note", { text: "The server is not reachable." }));
      }
      paint();
      return;
    }
    if (query !== queryText()) return;
    // The server lists from its index at once and checks the folder
    // behind the scenes. Until that is done, ask again now and then.
    state.loading = Boolean(listing.scanning);
    state.indexed = listing.indexed || null;
    const indexing = state.indexed && state.indexed[0] < state.indexed[1];
    window.clearTimeout(state.recheck);
    if (listing.scanning || indexing) state.recheck = window.setTimeout(fetchListing, 3000);
    paintProblems(listing);
    adopt(listing, query);
    if (!query) data.saveListing(listing);
  }

  async function rescan() {
    if (state.loading) return;
    state.loading = true;
    paint();
    try {
      await data.refresh();
    } catch {
      // fetchListing reports the unreachable server.
    }
    state.loading = false;
    state.all = null;
    state.strips.clear();
    state.models.clear();
    await fetchListing();
  }

  // Moving the focus only restyles two rows. The strips stay drawn.
  function isSelected(kind, name) {
    return state.selected !== null && state.selected.kind === kind && state.selected.name === name;
  }

  // Mark one item of the list as selected and bring it into view.
  function select(item) {
    state.selected = item ? { kind: item.kind, name: item.name } : null;
    let marked = null;
    const nodes = listNode.querySelectorAll(".lrow, .group-head");
    nodes.forEach((node, index) => {
      const on = item !== null && state.items[index] === item;
      node.classList.toggle("focused", on);
      if (on) marked = node;
    });
    if (marked) marked.scrollIntoView({ block: "nearest" });
  }

  // Move the selection by `step` items. With nothing selected, the
  // first key press selects the first item.
  function moveSelection(step) {
    const items = state.items || [];
    if (!items.length) return;
    const at = items.findIndex((item) => isSelected(item.kind, item.name));
    let next = at < 0 ? 0 : at + step;
    // Past the last drawn item there may be more to draw.
    if (next >= items.length && listNode.querySelector(".more-rows")) {
      showMore();
      return moveSelection(step);
    }
    next = Math.max(0, Math.min(state.items.length - 1, next));
    select(state.items[next]);
  }

  // Fold or unfold a folder. A video selected inside a folder that
  // folds hands the selection to the folder.
  function toggleFolder(folder) {
    if (state.folderExceptions.has(folder)) state.folderExceptions.delete(folder);
    else state.folderExceptions.add(folder);
    state.selected = { kind: "folder", name: folder };
    paint();
  }

  // The keys on the selected item, as in a file tree: l unfolds, h
  // folds, and h on a video that is already folded goes up to its
  // folder.
  function actOnSelection(key) {
    const item = (state.items || []).find((entry) => isSelected(entry.kind, entry.name));
    if (!item) return moveSelection(1);
    const toggle = key === " " || key === "a";
    const wantOpen = key === "ArrowRight" || key === "l";
    if (item.kind === "folder") {
      if (key === "Enter" || toggle || wantOpen === folderClosed(item.name)) toggleFolder(item.name);
      else if (wantOpen) moveSelection(1);
      return undefined;
    }
    if (key === "Enter") return open(item.row);
    const isOpen = state.expanded.has(item.name);
    if (toggle || wantOpen !== isOpen) toggleExpanded(item.row);
    else if (!wantOpen && state.grouped) {
      const [parent] = splitName(item.name);
      const heading = state.items.find((entry) => entry.kind === "folder" && entry.name === parent);
      if (heading) select(heading);
    }
    return undefined;
  }

  function onKey(event) {
    if (event.target === searchInput) return;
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
    if (event.key === "j" || event.key === "ArrowDown") moveSelection(1);
    else if (event.key === "k" || event.key === "ArrowUp") moveSelection(-1);
    else if (event.key === "g" && !pendingG) state.pendingG = true;
    else if ((event.key === "g" && pendingG) || event.key === "Home") select((state.items || [])[0] || null);
    else if (event.key === "G" || event.key === "End") select((state.items || []).at(-1) || null);
    else if (["Enter", " ", "ArrowRight", "ArrowLeft", "l", "h", "a"].includes(event.key)) {
      // l and h open and close as in a vim file tree, and za toggles.
      if (event.key === "a" && !pendingZ) return;
      actOnSelection(event.key);
    } else if (event.key === "z") state.pendingZ = true;
    else if (event.key === "/") searchInput.focus();
    else if (event.key === "r") rescan();
    else if (event.key === "?") keyhelp.toggleOpen();
    else if (event.key === "Escape") {
      if (searching()) {
        searchInput.value = "";
        setTokens([]);
      } else return;
    } else return;
    event.preventDefault();
  }

  let resizeTimer = 0;
  const onResize = () => {
    window.clearTimeout(resizeTimer);
    resizeTimer = window.setTimeout(() => {
      listNode.querySelectorAll(".stripcell").forEach((cell) => {
        if (cell.paintFolder) cell.paintFolder();
        else if (state.strips.has(cell.row.name)) drawStrip(cell);
      });
    }, 120);
  };
  document.addEventListener("keydown", onKey);
  window.addEventListener("resize", onResize);

  // Paint whatever is already known — the rows from the last visit, or
  // the localStorage snapshot — then revalidate against the server.
  search.paint();
  replaceHashParams(addressParams());
  if (state.rows) {
    paintFolder();
    paintFacets();
    paint();
  } else {
    const snapshot = searching() ? null : data.cachedListing();
    if (snapshot) adopt(snapshot, "");
    else {
      listNode.replaceChildren(
        el("div.empty-note", {}, el("span.pulse", { text: "Scanning the archive…" }))
      );
    }
  }
  fetchListing();
  return () => {
    state.scrollTop = listNode.scrollTop;
    document.removeEventListener("keydown", onKey);
    window.removeEventListener("resize", onResize);
    search.stop();
    stripQueue = [];
    window.clearTimeout(stripTimer);
    window.clearTimeout(state.recheck);
    observer.disconnect();
    moreObserver.disconnect();
  };
}
