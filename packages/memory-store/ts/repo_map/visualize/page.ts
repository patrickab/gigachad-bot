/**
 * The viewer's HTML page, for the served viewer and the static copy, with the content security policy both carry.
 * Adapted from OpenWiki's src/visualize/page.ts (MIT; licence text in vendor/LICENSE.openwiki.txt).
 */

// `file:` stands beside 'self' because Firefox may not match 'self' for a file:// page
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

// Relative URLs, so the page works from disk and behind a path prefix
const VENDOR_DIRECTORY_URL = "./vendor/";
const STATIC_GRAPH_SCRIPT = "./graph.js";
const CLIENT_SCRIPT = "./client.js";

const svg = (body: string): string =>
  `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">${body}</svg>`;

const ICONS = {
  back: svg(`<path d="M15 18l-6-6 6-6"/>`),
  forward: svg(`<path d="M9 18l6-6-6-6"/>`),
  home: svg(`<rect x="4" y="4" width="6.5" height="6.5" rx="1.5"/><rect x="13.5" y="4" width="6.5" height="6.5" rx="1.5"/><rect x="4" y="13.5" width="6.5" height="6.5" rx="1.5"/><rect x="13.5" y="13.5" width="6.5" height="6.5" rx="1.5"/>`),
  leftPanel: svg(`<rect x="3" y="4" width="18" height="16" rx="2.5"/><path d="M9 4v16"/>`),
  rightPanel: svg(`<rect x="3" y="4" width="18" height="16" rx="2.5"/><path d="M15 4v16"/>`),
  close: svg(`<path d="M6 6l12 12M18 6L6 18"/>`),
  theme: svg(`<circle cx="12" cy="12" r="8"/><path d="M12 4a8 8 0 0 0 0 16z" fill="currentColor"/>`),
  mark: svg(`<circle cx="6" cy="6" r="2.2"/><circle cx="18" cy="8" r="2.2"/><circle cx="9" cy="18" r="2.2"/><path d="M8 7l8 1M7 8l1.5 8M16.5 9.8L10.6 16.6"/>`),
};

/** A classic script: a browser refuses module scripts from file://. */
function scriptTag(url: string): string {
  return `<script src="${url}"></script>`;
}

/** The page; it loads the scripts `vendorScriptNames` of vendor/ in the given order, before the client. */
export function renderPage(vendorScriptNames: readonly string[], isStaticCopy: boolean): string {
  const vendorScriptUrls = vendorScriptNames.map((name) => VENDOR_DIRECTORY_URL + name);
  const scriptUrls = [...vendorScriptUrls, ...(isStaticCopy ? [STATIC_GRAPH_SCRIPT] : []), CLIENT_SCRIPT];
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
  <button class="icon-btn graph-only" id="toggle-sidebar" type="button" aria-controls="sidebar">${ICONS.leftPanel}</button>
  <div class="history-buttons" role="group" aria-label="History">
    <button class="icon-btn" id="history-back" type="button" title="Back (Alt+Left)" aria-label="Back">${ICONS.back}</button>
    <button class="icon-btn" id="history-forward" type="button" title="Forward (Alt+Right)" aria-label="Forward">${ICONS.forward}</button>
  </div>
  <button class="icon-btn graph-only" id="home" type="button" title="All repositories" aria-label="All repositories">${ICONS.home}</button>
  <div class="brand">
    <span class="brand-mark" aria-hidden="true">${ICONS.mark}</span>
    <div class="title">repo-map<small id="repository-name"></small></div>
  </div>
  <div class="spacer"></div>
  <div class="parse-errors-pill graph-only" id="parse-errors" hidden></div>
  <div class="live-pill graph-only" id="live"><span class="live-dot"></span><span id="live-text"></span></div>
  <button class="icon-btn graph-only" id="toggle-wiki" type="button" aria-controls="wiki-frame">${ICONS.rightPanel}</button>
  <button class="icon-btn" id="theme" type="button" title="Toggle theme" aria-label="Toggle theme">${ICONS.theme}</button>
</div>
<div class="start" id="start"></div>
<div class="main" id="main">
  <nav class="sidebar" id="sidebar"></nav>
  <div class="canvas" id="canvas"></div>
  <aside class="wiki-frame" id="wiki-frame" aria-label="Page">
    <div class="splitter" id="splitter" role="separator" aria-orientation="vertical" aria-label="Resize the page panel" title="Drag to resize, double-click to close"></div>
    <button class="icon-btn close-wiki" id="close-wiki" type="button" title="Close the page panel" aria-label="Close the page panel">${ICONS.close}</button>
    <div class="detail" id="wiki"></div>
  </aside>
</div>
<div class="palette" id="palette" hidden></div>
<div class="load-error graph-only" id="load-error" hidden></div>
<div class="toast" id="toast">Map updated</div>
${scriptUrls.map(scriptTag).join("\n")}
</body>
</html>`;
}
