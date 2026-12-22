/**
 * The search palette (region `#palette`): an overlay that ranks the shown repository's nodes as the user types and
 * selects the chosen one.
 *
 * - Opens on Ctrl+K (also from a text field) or the app's `search` event, only while a repository is shown; closes on
 *   Esc, a click outside the card, a choice or a repository change. Choosing is `app.select(id, "search")`
 * - While open it owns Esc and calls `preventDefault`, so client.ts does not also clear the selection; it never handles
 *   Ctrl with =, +, - or 0
 * - The search index (contract explorer-api) is loaded at the first opening per repository and again at the first
 *   opening after a `graph` event (at once when open). Until it arrives, or when it failed, the graph's paths and
 *   summaries are ranked and the status line says so. `loadGeneration` drops an answer for a left graph
 * - Ranking and row HTML live in palette-lib.ts; every string reaches the DOM escaped there
 * - While closed the region is hidden and inert
 */
import type { MapGraph, SearchEntry, SearchIndex } from "../types.ts";
import type { ExplorerApp, ExplorerEvent } from "./app.ts";
import { fetchDocument, staticDocument } from "./data.ts";
import { $, errorMessage, insertHtml } from "./dom.ts";
import { type PreparedEntry, type SearchResult, prepareSearch, rankEntries, resultRowHtml } from "./palette-lib.ts";

const RESULT_LIMIT = 50;
const ROW_ID_PREFIX = "palette-row-";
const SEARCH_ICON =
  `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" ` +
  `stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>`;

type IndexLoad = { status: "loading" } | { status: "loaded"; entries: PreparedEntry[] } | { status: "failed"; message: string };

let app: ExplorerApp;
let region: HTMLElement;
let input: HTMLInputElement;
let list: HTMLElement;
let statusLine: HTMLElement;
let isOpen = false;
let focusBeforeOpening: Element | null = null;
let results: SearchResult[] = [];
let activeIndex = 0;
/** The search index of the current graph; null until its load starts. */
let indexLoad: IndexLoad | null = null;
/** Bumped on every graph or repository change; an index load of an older generation is dropped. */
let loadGeneration = 0;
/** The graph's paths and summaries, ranked until the index arrived; built when first needed. */
let graphEntries: PreparedEntry[] | null = null;
/** The last pointer position over the list: a row is activated by moving the pointer, not by scrolling under it. */
let lastPointerPosition = "";

export function mountPalette(paletteRegion: HTMLElement, explorerApp: ExplorerApp): void {
  app = explorerApp;
  region = paletteRegion;
  buildPalette();
  setOpen(false);
  window.addEventListener("keydown", handleGlobalKey);
  app.subscribe(handleEvent);
}

function buildPalette(): void {
  insertHtml(
    region,
    `<div class="pl-card" role="dialog" aria-label="Search">` +
      `<div class="pl-search">${SEARCH_ICON}<input class="pl-input" type="text" role="combobox" autocomplete="off" ` +
      `spellcheck="false" aria-label="Search paths, summaries and pages" aria-controls="palette-list" aria-expanded="false" ` +
      `placeholder="Search paths, summaries and pages" /></div>` +
      `<div class="pl-list" id="palette-list" role="listbox" aria-label="Results"></div>` +
      `<div class="pl-footer"><span class="pl-status"></span>` +
      `<span class="pl-keys"><kbd>↑</kbd><kbd>↓</kbd> move <kbd>Enter</kbd> open <kbd>Esc</kbd> close</span></div>` +
      `</div>`,
  );
  input = $(".pl-input", region) as HTMLInputElement;
  list = $(".pl-list", region);
  statusLine = $(".pl-status", region);
  input.addEventListener("input", showResults);
  input.addEventListener("keydown", handleInputKey);
  region.addEventListener("click", (event) => {
    if (event.target === region) setOpen(false);
  });
  list.addEventListener("mousedown", (event) => event.preventDefault());
  list.addEventListener("click", (event) => {
    const rowIndex = rowIndexAt(event.target);
    if (rowIndex !== null) choose(rowIndex);
  });
  list.addEventListener("mousemove", (event) => {
    const pointerPosition = `${event.clientX},${event.clientY}`;
    if (pointerPosition === lastPointerPosition) return;
    lastPointerPosition = pointerPosition;
    const rowIndex = rowIndexAt(event.target);
    if (rowIndex !== null) setActive(rowIndex, false);
  });
}

function handleEvent(event: ExplorerEvent): void {
  if (event.kind === "search") open();
  else if (event.kind === "repository") {
    forgetIndex();
    setOpen(false);
  } else if (event.kind === "graph") {
    forgetIndex();
    if (isOpen) {
      loadIndex();
      showResults();
    }
  }
}

// --- Keys ------------------------------------------------------------------------------

function handleGlobalKey(event: KeyboardEvent): void {
  const isOpenShortcut = event.ctrlKey && !event.altKey && !event.metaKey && event.key.toLowerCase() === "k";
  if (isOpenShortcut && app.state.repository !== null) {
    event.preventDefault();
    open();
    return;
  }
  if (isOpen && event.key === "Escape") {
    event.preventDefault();
    setOpen(false);
  }
}

function handleInputKey(event: KeyboardEvent): void {
  const hasModifier = event.ctrlKey || event.altKey || event.metaKey;
  if (hasModifier) return;
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    const step = event.key === "ArrowDown" ? 1 : -1;
    if (results.length > 0) setActive((activeIndex + step + results.length) % results.length, true);
  } else if (event.key === "Enter") {
    event.preventDefault();
    if (results.length > 0) choose(activeIndex);
  }
}

// --- Open, close, choose --------------------------------------------------------------------

function open(): void {
  if (app.state.repository === null) return;
  if (!isOpen) {
    focusBeforeOpening = document.activeElement;
    setOpen(true);
    loadIndex();
    showResults();
  }
  input.focus();
  input.select();
}

function setOpen(isNowOpen: boolean): void {
  const wasOpen = isOpen;
  isOpen = isNowOpen;
  region.hidden = !isNowOpen;
  region.inert = !isNowOpen;
  if (wasOpen && !isNowOpen && focusBeforeOpening instanceof HTMLElement && focusBeforeOpening.isConnected) {
    focusBeforeOpening.focus();
  }
}

function choose(rowIndex: number): void {
  const result = results[rowIndex];
  if (result === undefined) return;
  setOpen(false);
  app.select(result.id, "search");
}

// --- Index ------------------------------------------------------------------------------------

function forgetIndex(): void {
  loadGeneration += 1;
  indexLoad = null;
  graphEntries = null;
}

/** Start loading the current repository's search index unless it is loaded or loading. */
function loadIndex(): void {
  const repository = app.state.repository;
  if (indexLoad !== null || repository === null) return;
  indexLoad = { status: "loading" };
  const generation = loadGeneration;
  void fetchSearchIndex(repository).then(
    (index) => finishIndexLoad(generation, { status: "loaded", entries: prepareSearch(index.entries) }),
    (error: unknown) => finishIndexLoad(generation, { status: "failed", message: errorMessage(error) }),
  );
}

async function fetchSearchIndex(repository: string): Promise<SearchIndex> {
  if (staticDocument === undefined) return fetchDocument<SearchIndex>("search-index", { repository });
  const index = staticDocument.searchIndexes[repository];
  if (index === undefined) throw new Error(`This copy holds no search index of ${repository}`);
  return index;
}

function finishIndexLoad(generation: number, load: IndexLoad): void {
  if (generation !== loadGeneration) return;
  indexLoad = load;
  if (isOpen) showResults();
}

/** The index's entries once loaded, else the graph's paths and summaries. */
function searchedEntries(): PreparedEntry[] {
  if (indexLoad?.status === "loaded") return indexLoad.entries;
  graphEntries ??= prepareSearch(graphSearchEntries(app.state.graph));
  return graphEntries;
}

function graphSearchEntries(graph: MapGraph | null): SearchEntry[] {
  return (graph?.nodes ?? []).map((node) => ({ id: node.id, summary: node.summary, text: "" }));
}

// --- Rendering ------------------------------------------------------------------------------------

function showResults(): void {
  const query = input.value;
  results = rankEntries(searchedEntries(), query, RESULT_LIMIT);
  activeIndex = 0;
  input.setAttribute("aria-expanded", String(results.length > 0));
  showStatus();
  if (results.length === 0) {
    const message = query.trim() === "" ? "Type to search paths, summaries and pages" : "No match";
    insertHtml(list, `<div class="pl-empty">${message}</div>`);
    input.removeAttribute("aria-activedescendant");
    return;
  }
  const rows = results.map((result, rowIndex) => {
    const state = app.nodeById(result.id)?.state ?? null;
    return resultRowHtml(result, state, rowIndex, ROW_ID_PREFIX + rowIndex);
  });
  insertHtml(list, rows.join(""));
  list.scrollTop = 0;
  setActive(0, false);
}

/** The index's state below the list: loading, failed with its message, or nothing once loaded. */
function showStatus(): void {
  const isFailed = indexLoad?.status === "failed";
  statusLine.classList.toggle("failed", isFailed);
  if (indexLoad?.status === "failed") {
    statusLine.textContent = `Page text could not be loaded (${indexLoad.message}); searching paths and summaries`;
  } else {
    statusLine.textContent = indexLoad?.status === "loaded" ? "" : "Loading page text…";
  }
}

function setActive(rowIndex: number, isScrolledIntoView: boolean): void {
  const previousRow = list.querySelector(".pl-row.active");
  previousRow?.classList.remove("active");
  previousRow?.setAttribute("aria-selected", "false");
  activeIndex = rowIndex;
  const row = list.querySelector<HTMLElement>(`#${ROW_ID_PREFIX}${rowIndex}`);
  if (row === null) return;
  row.classList.add("active");
  row.setAttribute("aria-selected", "true");
  input.setAttribute("aria-activedescendant", row.id);
  if (isScrolledIntoView) row.scrollIntoView({ block: "nearest" });
}

function rowIndexAt(target: EventTarget | null): number | null {
  const row = target instanceof Element ? target.closest<HTMLElement>(".pl-row") : null;
  const rowIndex = row?.dataset.index;
  return rowIndex === undefined ? null : Number(rowIndex);
}
