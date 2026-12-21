"use strict";
// The one data-source switch. A bake sets window.HUDINI_EMBEDDED to
// {video, intervals}. The served app leaves it null and talks to its
// own local server. Nothing else in the app knows which mode it is in.
// The served source also remembers the last listing in localStorage,
// so a fresh page paints the previous inventory while the fetch runs.

const LISTING_KEY = "hudini.index.listing";
// The archive this page belongs to, as the server tags the page.
const ARCHIVE = document.querySelector('meta[name="hudini-archive"]')?.content || null;

function makeDataSource() {
  const embedded = window.HUDINI_EMBEDDED;
  if (embedded) {
    return {
      embedded: true,
      async listVideos() {
        return { directory: null, videos: [embedded.video] };
      },
      async refresh() {
        return this.listVideos();
      },
      cachedListing() {
        return null;
      },
      saveListing() {},
      async video() {
        return embedded.video;
      },
      async intervals() {
        return embedded.intervals;
      },
      async strip() {
        return null;
      },
      async strips() {
        return {};
      },
      videoUrl(name) {
        return embedded.video_file || `${name}.mp4`;
      },
    };
  }
  return {
    embedded: false,
    // `signal` lets the page drop a search that a newer one replaced.
    async listVideos(query, signal) {
      const url = query ? `/api/videos?q=${encodeURIComponent(query)}` : "/api/videos";
      const response = await fetch(url, { signal });
      return response.json();
    },
    async refresh() {
      const response = await fetch("/api/refresh", { method: "POST" });
      return response.json();
    },
    // One listing is kept, with the archive it belongs to: a server
    // for another archive on the same address must not show it.
    cachedListing() {
      try {
        const stored = JSON.parse(window.localStorage.getItem(LISTING_KEY));
        return stored && stored.archive === ARCHIVE && stored.listing ? stored.listing : null;
      } catch {
        return null;
      }
    },
    saveListing(listing) {
      try {
        window.localStorage.setItem(LISTING_KEY, JSON.stringify({ archive: ARCHIVE, listing }));
      } catch {
        // A full or unavailable localStorage only costs the warm start.
      }
    },
    // One video's row in full. The listing's rows are slim: an archive
    // of thousands would otherwise send megabytes to open one video.
    async video(name) {
      const response = await fetch(`/api/video/${encodeURIComponent(name)}`);
      if (!response.ok) return null;
      return response.json();
    },
    // null when the log cannot be read: the folder may be out of
    // reach, or the log changed or went away since the listing.
    async intervals(name) {
      try {
        const response = await fetch(`/api/intervals/${encodeURIComponent(name)}`);
        return response.ok ? await response.json() : null;
      } catch {
        return null;
      }
    },
    async strip(name) {
      const response = await fetch(`/api/strip/${encodeURIComponent(name)}`);
      if (!response.ok) return null;
      return response.json();
    },
    // Many strips in one request: {name: strip} for the names known.
    async strips(names) {
      const response = await fetch("/api/strips", { method: "POST", body: JSON.stringify(names) });
      if (!response.ok) return {};
      return response.json();
    },
    videoUrl(name) {
      return `/video/${encodeURIComponent(name)}`;
    },
  };
}
