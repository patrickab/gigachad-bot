/** The page's frame: the top bar's buttons and the two side panels, which close, resize and keep their layout across visits. */
import type { ExplorerApp } from "./app.ts";
import { $ } from "frontend/repo-map/dom";

const SIDEBAR_COLLAPSED_KEY = "repo-map-sidebar-collapsed";
const WIKI_WIDTH_KEY = "repo-map-wiki-width";
const WIKI_CLOSED_KEY = "repo-map-wiki-closed";
const DEFAULT_WIKI_WIDTH_PX = 520;

export function mountShell(app: ExplorerApp): void {
  $("#home").addEventListener("click", () => app.openRepository(null));
  $("#history-back").addEventListener("click", () => history.back());
  $("#history-forward").addEventListener("click", () => history.forward());
  $("#theme").addEventListener("click", () => app.setTheme(app.state.theme === "dark" ? "light" : "dark"));
  initSidebarCollapse();
  initWikiPanel(app);
}

function initSidebarCollapse(): void {
  const mainElement = $("#main");
  const toggleButton = $("#toggle-sidebar");
  const sidebar = $("#sidebar");

  function setCollapsed(isCollapsed: boolean): void {
    localStorage.setItem(SIDEBAR_COLLAPSED_KEY, isCollapsed ? "1" : "0");
    mainElement.classList.toggle("sidebar-collapsed", isCollapsed);
    sidebar.inert = isCollapsed;
    toggleButton.setAttribute("aria-expanded", String(!isCollapsed));
    toggleButton.title = isCollapsed ? "Show the sidebar" : "Hide the sidebar";
    toggleButton.setAttribute("aria-label", toggleButton.title);
  }
  setCollapsed(localStorage.getItem(SIDEBAR_COLLAPSED_KEY) === "1");
  toggleButton.addEventListener("click", () => setCollapsed(!mainElement.classList.contains("sidebar-collapsed")));
}

function initWikiPanel(app: ExplorerApp): void {
  const mainElement = $("#main");
  const frame = $("#wiki-frame");
  const splitter = $("#splitter");
  const toggleButton = $("#toggle-wiki");
  const storedWidthPx = Number(localStorage.getItem(WIKI_WIDTH_KEY));
  let widthPx = storedWidthPx > 0 ? storedWidthPx : DEFAULT_WIKI_WIDTH_PX;

  function setClosed(isClosed: boolean): void {
    localStorage.setItem(WIKI_CLOSED_KEY, isClosed ? "1" : "0");
    mainElement.classList.toggle("wiki-closed", isClosed);
    frame.inert = isClosed;
    toggleButton.setAttribute("aria-expanded", String(!isClosed));
    toggleButton.title = isClosed ? "Show the page panel" : "Hide the page panel";
    toggleButton.setAttribute("aria-label", toggleButton.title);
  }
  function applyWidth(): void {
    frame.style.setProperty("--wiki-width", `${widthPx}px`);
  }

  let isResized = false;
  applyWidth();
  setClosed(localStorage.getItem(WIKI_CLOSED_KEY) === "1");
  toggleButton.addEventListener("click", () => setClosed(!mainElement.classList.contains("wiki-closed")));
  $("#close-wiki").addEventListener("click", () => setClosed(true));
  splitter.addEventListener("dblclick", () => setClosed(true));
  app.subscribe((event) => {
    // Not on a repository change, so that a closed panel stays closed across a reload
    if (event.kind === "selection" && app.state.selectedId !== null) setClosed(false);
  });

  splitter.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    event.preventDefault();
    splitter.setPointerCapture(event.pointerId);
    mainElement.classList.add("dragging");
    isResized = false;
  });
  splitter.addEventListener("pointermove", (event) => {
    if (!splitter.hasPointerCapture(event.pointerId)) return;
    widthPx = frame.getBoundingClientRect().right - event.clientX;
    applyWidth();
    // styles.css holds the limits (the panel's minimum, the canvas's minimum): keep the width the layout allowed.
    widthPx = frame.offsetWidth;
    applyWidth();
    isResized = true;
  });
  // Capture ends on release and on cancel alike.
  splitter.addEventListener("lostpointercapture", () => {
    mainElement.classList.remove("dragging");
    if (isResized) localStorage.setItem(WIKI_WIDTH_KEY, String(widthPx));
  });
}
