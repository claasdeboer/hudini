"use strict";
// The filter box both pages use: committed tokens as chips, a text
// input, suggestions with counts, a count of what the filter leaves,
// and a clear button. The page owns the tokens and says what a change
// means. The box owns the typing.
//
// options:
//   className     extra class for the box
//   placeholder   shown while there are no tokens and no text
//   clearTitle    tooltip of the clear button
//   debounce      milliseconds between a keystroke and onDraft
//   tokens()      the committed tokens, [{field, text}]
//   vocabulary()  what can be suggested, [{field, text, label, hint, count}]
//   unit          what a suggestion's count counts: "videos", "events"
//   whenEmpty(o)  whether to suggest option o before anything is typed
//   onCommit(ts)  tokens were added (Enter, or a picked suggestion)
//   onRemove(ts)  a token was removed (its x, or Backspace)
//   onClear()     the clear button
//   onDraft(text) the typed text changed
//   onEnterEmpty(shift)  Enter with nothing to commit
// Each of onCommit and onRemove receives the whole new token list.
function createFilterBox(options) {
  const input = el("input", { type: "text", placeholder: options.placeholder, spellcheck: "false" });
  const suggest = el("div.suggest");
  const count = el("span.found");
  // The count and the clear button stay together when the box wraps.
  const end = el("span.end");
  const node = el(`span.searchbox${options.className ? `.${options.className}` : ""}`);
  let suggestions = [];
  // Whether the token being typed excludes. A picked suggestion keeps it.
  let negated = false;
  let chosen = -1;
  let timer = 0;

  const same = sameToken;
  const active = () => options.tokens().length > 0 || input.value.length > 0;

  // Repainting moves the input in the DOM, which drops its focus. A
  // person typing a second token keeps typing.
  function paint() {
    const typing = document.activeElement === input;
    const tokens = options.tokens();
    const vocabulary = options.vocabulary();
    const chips = tokens.map((token, position) => {
      // A chip says what kind of thing it filters by and then the
      // thing, as the suggestions spell both: "class" for a token
      // that names an instrument class, the name in its own casing.
      const known = vocabulary.find((option) => option.field === token.field && option.text === token.text);
      const category = known ? known.hint : token.field || "text";
      const value = known ? known.label : token.field === "pedal" ? token.text.toUpperCase() : token.text;
      const what = token.field ? `${category}: ${value}` : `Any text that holds "${value}"`;
      return el(
        `span.qchip${token.not ? ".not" : ""}`,
        { title: token.not ? `Excluded, ${what}` : what },
        el("small.cat", {}, token.not ? el("b", { text: "not" }) : null, category),
        el("span.val", { text: value }),
        el(
          "button",
          { title: "Remove", onclick: () => options.onRemove(tokens.filter((_, index) => index !== position)) },
          icon("x", 11)
        )
      );
    });
    input.placeholder = tokens.length ? "" : options.placeholder;
    end.replaceChildren(
      count,
      active()
        ? el(
            "button.clear",
            {
              title: options.clearTitle,
              onclick: () => {
                input.value = "";
                hideSuggestions();
                options.onClear();
              },
            },
            icon("x", 12)
          )
        : el("kbd", { text: "/" })
    );
    node.replaceChildren(icon("magnifying_glass", 14), ...chips, input, end);
    node.append(suggest);
    if (typing) input.focus();
  }

  function hideSuggestions() {
    suggest.classList.remove("open");
  }

  // The suggestions stand in groups, one per kind of thing, in a
  // fixed order, so the same thing is always found in the same place.
  // Which ones make the list is a matter of fit: a word that starts
  // with what was typed goes before one that merely holds it, then
  // the more frequent first.
  const GROUPS = ["kind", "arm", "class", "instrument", "pedal", "under control", "popup", "banner", "folder", "video"];
  const MOST = 8;

  function starts(option, needle) {
    return (
      option.text.startsWith(needle) ||
      option.text.includes(` ${needle}`) ||
      foldText(option.label).startsWith(needle)
    );
  }

  // The label with the typed part set apart.
  function marked(label, needle) {
    // At the start of a word if it is there, as that is what was meant.
    const lower = label.toLowerCase();
    const word = needle ? ` ${lower}`.indexOf(` ${needle}`) : -1;
    const at = word >= 0 ? word : needle ? lower.indexOf(needle) : -1;
    if (at < 0) return [label];
    return [label.slice(0, at), el("b", { text: label.slice(at, at + needle.length) }), label.slice(at + needle.length)];
  }

  function paintSuggestions() {
    // A field with nothing after it yet ("pedal:") lists that field.
    const typed = input.value.trim();
    const bare = /^(-?)([a-z]+):$/i.exec(typed);
    const [parsed] = bare && QUERY_FIELDS.includes(bare[2].toLowerCase())
      ? [{ field: bare[2].toLowerCase(), text: "", not: bare[1] === "-" }]
      : parseQuery(typed);
    const needle = parsed ? parsed.text : "";
    const field = parsed ? parsed.field : null;
    negated = Boolean(parsed && parsed.not);
    const tokens = options.tokens();
    const fitting = options.vocabulary().filter((option) => {
      if (tokens.some((token) => same(token, option))) return false;
      if (field && option.field !== field) return false;
      if (!needle) return field ? true : options.whenEmpty(option);
      return option.text.includes(needle) || foldText(option.label).includes(needle);
    });
    const rank = (option) => (needle && starts(option, needle) ? 0 : 1);
    const best = fitting
      .map((option, order) => ({ option, order }))
      .sort((a, b) => rank(a.option) - rank(b.option) || b.option.count - a.option.count || a.order - b.order)
      // Before a word is typed the list is a menu, and is shown whole.
      .slice(0, needle ? MOST : 2 * MOST)
      .map((entry) => entry.option);
    const place = (option) => (GROUPS.indexOf(option.hint) + 1 || GROUPS.length + 1);
    suggestions = best
      .map((option, order) => ({ option, order }))
      .sort(
        (a, b) =>
          place(a.option) - place(b.option) ||
          // Arms stand in their own order, not by how busy they were.
          (a.option.field === "arm" && b.option.field === "arm" ? Number(a.option.text) - Number(b.option.text) : 0) ||
          a.order - b.order
      )
      .map((entry) => entry.option);
    chosen = Math.min(chosen, suggestions.length - 1);
    const nodes = [];
    suggestions.forEach((option, index) => {
      if (index === 0 || suggestions[index - 1].hint !== option.hint) {
        nodes.push(
          el(
            "div.sg-group",
            {},
            el("span", { text: option.hint }),
            // The first heading says what the numbers count.
            index === 0 && options.unit ? el("span.sg-unit", { text: options.unit }) : null
          )
        );
      }
      nodes.push(
        el(
          `button.suggest-row${index === chosen ? ".sel" : ""}`,
          { onclick: () => pick(option), tabindex: "-1" },
          negated ? el("small.neg", { text: "not" }) : null,
          el("span.sg-label", {}, ...marked(option.label, needle)),
          el("span.sg-count", { text: option.count.toLocaleString("en") })
        )
      );
    });
    if (suggestions.length) {
      const left = fitting.length - suggestions.length;
      nodes.push(
        el(
          "div.sg-foot",
          {},
          el("span", {}, el("kbd", { text: "↑" }), el("kbd", { text: "↓" }), "choose"),
          el("span", {}, el("kbd", { text: "Enter" }), "add"),
          el("span", {}, el("kbd", { text: "-" }), "in front excludes"),
          left > 0 ? el("span.sg-more", { text: `${left.toLocaleString("en")} more, keep typing` }) : null
        )
      );
    }
    suggest.replaceChildren(...nodes);
    suggest.classList.toggle("open", suggestions.length > 0);
    const lit = suggest.querySelector(".sel");
    if (lit) lit.scrollIntoView({ block: "nearest" });
  }

  function pick(option) {
    add([negated ? { field: option.field, text: option.text, not: true } : { field: option.field, text: option.text }]);
  }

  function add(fresh) {
    input.value = "";
    hideSuggestions();
    const tokens = options.tokens();
    const added = fresh.filter((token) => !tokens.some((other) => same(other, token)));
    if (added.length) options.onCommit([...tokens, ...added]);
    else paint();
    input.focus();
  }

  function onKey(event) {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      const size = suggestions.length;
      if (size) {
        const step = event.key === "ArrowDown" ? 1 : -1;
        chosen = chosen === -1 && step === -1 ? size - 1 : (chosen + step + size) % size;
      }
      paintSuggestions();
    } else if (event.key === "Enter" || event.key === "Tab") {
      const option = suggestions[chosen];
      const typed = parseQuery(input.value);
      if (option) pick(option);
      else if (typed.length) add(typed);
      else if (event.key === "Tab") return;
      else options.onEnterEmpty(event.shiftKey);
    } else if (event.key === "Backspace" && !input.value && options.tokens().length) {
      options.onRemove(options.tokens().slice(0, -1));
    } else if (event.key === "Escape") {
      if (input.value) {
        input.value = "";
        hideSuggestions();
        paint();
        options.onDraft("");
      } else input.blur();
    } else return;
    event.preventDefault();
  }

  input.addEventListener("input", () => {
    chosen = -1;
    paintSuggestions();
    // The clear button comes and goes with the first and last character.
    if (Boolean(node.querySelector(".clear")) !== active()) paint();
    window.clearTimeout(timer);
    timer = window.setTimeout(() => options.onDraft(input.value), options.debounce);
  });
  input.addEventListener("focus", () => {
    chosen = -1;
    paintSuggestions();
  });
  // Repainting the box blurs the input for a moment. Only a blur that
  // lasts closes the suggestions.
  input.addEventListener("blur", () =>
    window.setTimeout(() => {
      if (document.activeElement !== input) hideSuggestions();
    }, 100)
  );
  input.addEventListener("keydown", onKey);
  suggest.addEventListener("mousedown", (event) => event.preventDefault());
  node.addEventListener("mousedown", (event) => {
    if (event.target === node) {
      event.preventDefault();
      input.focus();
    }
  });

  return {
    node,
    input,
    count,
    paint,
    stop: () => window.clearTimeout(timer),
  };
}
