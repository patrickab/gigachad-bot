/**
 * The right panel (region `#wiki`): the store's page of the selected node (contract explorer-api `NodePage`).
 *
 * - Shows at once what the graph node holds (wiki-lib's stand-in), then the page when its load answers; a page of the
 *   static copy is taken from its document without a stand-in. A failed load shows its message in the stand-in
 * - Pages are kept until the next `repository` or `graph` event; an answer from before that event, or for a selection
 *   already left, is never shown (one of the latter is still kept)
 * - A new selection scrolls to the top; a graph reload keeps the shown page until the fresh page replaces it, and
 *   that replacement keeps the scroll position and the interface rows the reader opened (matched by name)
 * - A click on a `[data-id]` link is `app.select(id, "page")`
 * - Markdown goes through marked followed by DOMPurify (globals of the vendored classic scripts, declared below);
 *   every other string is escaped by wiki-lib.ts, which builds all HTML
 * - A failed first load of the graph is not shown here: client.ts shows it, this panel then sees no graph
 */
import type { NodePage } from "../types.ts";
import type { ExplorerApp, ExplorerEvent } from "./app.ts";
import { fetchDocument, staticDocument } from "./data.ts";
import { errorMessage, insertHtml } from "./dom.ts";
import { EMPTY_PAGE_HTML, type PageContext, pageHtml, pendingPageHtml } from "./wiki-lib.ts";

declare const marked: {
  parse(markdown: string): string;
  setOptions(options: { gfm: boolean; breaks: boolean }): void;
};

/** Strips scripts, event handlers and unsafe URL schemes from HTML before it is inserted. */
declare const DOMPurify: {
  sanitize(dirty: string): string;
};

const UNKNOWN_SELECTION_HTML = `<div class="empty">This repository's map holds no node by the selected name.</div>`;

let app: ExplorerApp;
let region: HTMLElement;
let context: PageContext;

/** Pages of the current graph by node id. */
const pages = new Map<string, NodePage>();
/** Node ids whose served page is being requested for the current graph. */
const requestedIds = new Set<string>();
/** Counts `repository` and `graph` events, so an answer from before the last one is recognised and dropped. */
let graphGeneration = 0;

export function mountWiki(wikiRegion: HTMLElement, explorerApp: ExplorerApp): void {
  app = explorerApp;
  region = wikiRegion;
  marked.setOptions({ gfm: true, breaks: false });
  context = {
    renderMarkdown: (markdown) => DOMPurify.sanitize(marked.parse(markdown)),
    nodeById: (id) => app.nodeById(id),
  };
  region.addEventListener("click", selectClickedLink);
  app.subscribe(handleEvent);
  showSelection();
}

function selectClickedLink(event: MouseEvent): void {
  const link = (event.target as Element).closest<HTMLElement>("[data-id]");
  const id = link?.dataset.id;
  if (id === undefined) return;
  // A link inside an interface's <summary> must not also fold or unfold it
  event.preventDefault();
  app.select(id, "page");
}

function handleEvent(event: ExplorerEvent): void {
  if (event.kind === "repository" || event.kind === "graph") forgetPages();
  if (event.kind === "graph" && event.isReload) {
    refreshAfterReload();
    return;
  }
  if (event.kind === "repository" || event.kind === "graph" || event.kind === "selection") {
    showSelection();
    region.scrollTop = 0;
  }
}

function forgetPages(): void {
  pages.clear();
  requestedIds.clear();
  graphGeneration += 1;
}

/** The shown page stays until the selection's fresh page replaces it; a selection gone from the graph clears it. */
function refreshAfterReload(): void {
  const node = app.selectedNode();
  if (node === null) {
    showSelection();
    return;
  }
  if (staticDocument !== undefined) {
    showKeepingPlace(() => showSelection());
    return;
  }
  void requestPage(node.id);
}

function showSelection(): void {
  const node = app.selectedNode();
  if (node === null) {
    insertHtml(region, emptyHtml());
    return;
  }
  const page = pages.get(node.id) ?? staticPage(node.id);
  if (page !== undefined) {
    insertHtml(region, pageHtml(page, context));
    return;
  }
  if (staticDocument !== undefined) {
    const message = "This copy holds no page of this node.";
    insertHtml(region, pendingPageHtml(node, { kind: "failed", message }, context));
    return;
  }
  insertHtml(region, pendingPageHtml(node, { kind: "loading" }, context));
  void requestPage(node.id);
}

function emptyHtml(): string {
  const { graph, selectedId } = app.state;
  if (selectedId === null) return EMPTY_PAGE_HTML;
  const isGraphLoading = graph === null;
  return isGraphLoading ? "" : UNKNOWN_SELECTION_HTML;
}

function staticPage(id: string): NodePage | undefined {
  const repository = app.state.repository;
  if (staticDocument === undefined || repository === null) return undefined;
  return staticDocument.pages[repository]?.[id];
}

async function requestPage(id: string): Promise<void> {
  const repository = app.state.repository;
  if (repository === null || requestedIds.has(id)) return;
  requestedIds.add(id);
  const generation = graphGeneration;
  try {
    const page = await fetchDocument<NodePage>("page", { repository, node: id });
    if (generation !== graphGeneration) return;
    pages.set(id, page);
    if (app.state.selectedId === id) showKeepingPlace(() => insertHtml(region, pageHtml(page, context)));
  } catch (error) {
    if (generation !== graphGeneration) return;
    requestedIds.delete(id);
    const node = app.selectedNode();
    if (node?.id !== id) return;
    showKeepingPlace(() => insertHtml(region, pendingPageHtml(node, { kind: "failed", message: errorMessage(error) }, context)));
  }
}

/** Re-render the shown node's page where the reader left it: same scroll position, same interface rows open. */
function showKeepingPlace(show: () => void): void {
  const scrollTop = region.scrollTop;
  const openInterfaceNames = new Set([...interfaceRows()].filter((row) => row.open).map(interfaceName));
  show();
  for (const row of interfaceRows()) row.open = openInterfaceNames.has(interfaceName(row));
  region.scrollTop = scrollTop;
}

function interfaceRows(): NodeListOf<HTMLDetailsElement> {
  return region.querySelectorAll<HTMLDetailsElement>("details.interface");
}

function interfaceName(row: HTMLDetailsElement): string {
  return row.querySelector(".interface-name")?.textContent ?? "";
}
