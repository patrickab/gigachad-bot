/**
 * The viewer's HTML: one template for the served page and the static copy, plus the content security policy both carry.
 *
 * - The two pages differ in one thing: STATIC_PAGE loads `./graph.js` (which sets `window.REPO_MAP_STATIC`) before the client
 * - Both views live in this one page: `body[data-view]` (set by client.ts) shows the start list `#start` or the graph
 *   view `#main`; elements of class `graph-only` show in the graph view only
 * - Every URL is relative to the page and names a file of the fixed layout the server and the static copy share
 * - Only classic scripts: a browser refuses module scripts from file://
 * - The policy names no remote origin; `file:` stands beside 'self' because Firefox may not match 'self' for a file:// page
 * - Adapted from OpenWiki's src/visualize/page.ts (MIT; licence text in ts/visualize/vendor/LICENSE.openwiki.txt)
 */

export const CONTENT_SECURITY_POLICY = [
  "default-src 'none'",
  "script-src 'self' file:",
  "style-src 'self' file: 'unsafe-inline'",
  "img-src 'self' file: data:",
  "font-src data:",
  "connect-src 'self'",
  "base-uri 'none'",
  "form-action 'none'",
].join("; ");

const VENDOR_SCRIPTS = ["./vendor/force-graph.min.js", "./vendor/marked.min.js", "./vendor/purify.min.js"];
const STATIC_GRAPH_SCRIPT = "./graph.js";
const CLIENT_SCRIPT = "./client.js";

/** Inline SVG icons: stroked with currentColor, so they follow the theme; inline markup needs no CSP source. */
const svg = (body: string): string =>
  `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">${body}</svg>`;

const ICONS = {
  back: svg(`<path d="M15 18l-6-6 6-6"/>`),
  search: svg(`<circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/>`),
  panel: svg(`<rect x="3" y="4" width="18" height="16" rx="2.5"/><path d="M9 4v16"/>`),
  theme: svg(`<circle cx="12" cy="12" r="8"/><path d="M12 4a8 8 0 0 0 0 16z" fill="currentColor"/>`),
  mark: svg(`<circle cx="6" cy="6" r="2.2"/><circle cx="18" cy="8" r="2.2"/><circle cx="9" cy="18" r="2.2"/><path d="M8 7l8 1M7 8l1.5 8M16.5 9.8L10.6 16.6"/>`),
};

function scriptTag(url: string): string {
  return `<script src="${url}"></script>`;
}

function renderPage(isStaticCopy: boolean): string {
  const scriptUrls = [...VENDOR_SCRIPTS, ...(isStaticCopy ? [STATIC_GRAPH_SCRIPT] : []), CLIENT_SCRIPT];
  return /* html */ `<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta http-equiv="Content-Security-Policy" content="${CONTENT_SECURITY_POLICY}" />
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>repo-map</title>
<link rel="stylesheet" href="./styles.css" />
</head>
<body data-view="start">
<div class="topbar">
  <button class="back graph-only" id="back" type="button" title="All repositories" aria-label="All repositories">${ICONS.back}</button>
  <div class="brand">
    <span class="brand-mark" aria-hidden="true">${ICONS.mark}</span>
    <div class="title">repo-map<small id="repository-name"></small></div>
  </div>
  <div class="spacer"></div>
  <label class="search-box graph-only">${ICONS.search}<input class="search" id="search" type="search" placeholder="Search paths and summaries" aria-label="Search paths and summaries" /></label>
  <div class="toggles graph-only" id="state-toggles" role="group" aria-label="States shown"></div>
  <button class="toggle graph-only" id="toggle-imports" type="button" aria-pressed="true" title="Show or hide imports edges">Imports</button>
  <div class="divider graph-only" aria-hidden="true"></div>
  <div class="live-pill graph-only" id="live"><span class="live-dot"></span><span id="live-text"></span></div>
  <button class="icon-btn graph-only" id="toggle-graph" type="button" title="Hide graph" aria-label="Show or hide the graph">${ICONS.panel}</button>
  <button class="icon-btn" id="theme" type="button" title="Toggle theme" aria-label="Toggle theme">${ICONS.theme}</button>
</div>
<div class="start" id="start"></div>
<div class="main" id="main">
  <nav class="sidebar" id="sidebar"></nav>
  <div id="graph">
    <div id="graph-canvas"></div>
    <div class="graph-overlay" id="graph-overlay">
      <div class="legend" id="legend"></div>
      <div class="graph-hint">Drag to pan · Scroll to zoom · Click a node to read</div>
    </div>
  </div>
  <div class="splitter" id="splitter" title="Drag to resize"></div>
  <div class="detail" id="detail">
    <div class="empty">Select a file or directory to read it, or explore the graph.</div>
  </div>
</div>
<div class="toast" id="toast">Map updated</div>
${scriptUrls.map(scriptTag).join("\n")}
</body>
</html>`;
}

/** The served page. */
export const PAGE = renderPage(false);

/** The static copy's page: the document comes from the sibling `graph.js`. */
export const STATIC_PAGE = renderPage(true);
