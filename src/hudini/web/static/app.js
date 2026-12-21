"use strict";
// The router: hash-based, two views, one data source. The part of the
// hash before a "?" names the view. The part after it is that view's
// own state, which the view rewrites in place without a navigation.
// A bake carries exactly one video, so the embedded app opens on its
// timeline and has no index to go back to.

(function main() {
  const data = makeDataSource();
  const root = document.getElementById("app");
  let teardown = null;
  let indexHash = "#/";

  function route() {
    if (teardown) teardown();
    const path = window.location.hash.split("?")[0];
    const match = path.match(/^#\/v\/(.+)$/);
    if (data.embedded) {
      const name = window.HUDINI_EMBEDDED.video.name;
      teardown = renderTimelineView(root, data, name, null);
      return;
    }
    if (match) {
      const name = decodeURIComponent(match[1]);
      teardown = renderTimelineView(root, data, name, () => {
        window.location.hash = indexHash;
      });
      return;
    }
    teardown = renderIndexView(root, data, (name, params) => {
      indexHash = window.location.hash || "#/";
      const query = new URLSearchParams(params || {}).toString();
      window.location.hash = `#/v/${encodeURIComponent(name)}${query ? `?${query}` : ""}`;
    });
  }

  window.addEventListener("hashchange", route);
  route();
})();
