/** The left sidebar: the repository switcher, the search trigger and the file tree, which mouse and keyboard move through. */
import type { KnownRepository } from "../../index.ts";
import { ROOT_ID, STATE_LABELS, ancestorIds, escapeHtml, parentId } from "frontend/repo-map/nodes";
import type { ExplorerEvent } from "../types.ts";
import type { ExplorerApp } from "./app.ts";
import { $, insertHtml } from "frontend/repo-map/dom";
import { type TreeEntry, type TreeRow, buildTree, visibleRows } from "frontend/repo-map/sidebar-lib";

const chevronSvg = (size: number): string =>
  `<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 6l6 6-6 6"/></svg>`;
const SEARCH_ICON =
  `<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>`;

const SIDEBAR_HTML =
  `<div class="sb-header">` +
  `<details class="sb-switcher"><summary class="sb-switcher-current" title="Switch repository"></summary><div class="sb-menu" role="menu"></div></details>` +
  `<button class="sb-search" type="button" title="Search (Ctrl+K)">${SEARCH_ICON}<span>Search</span><kbd>Ctrl K</kbd></button>` +
  `</div>` +
  `<div class="sb-tree" role="tree" tabindex="0" aria-label="Files"></div>`;

let app: ExplorerApp;
let region: HTMLElement;
let switcher: HTMLDetailsElement;
let treeElement: HTMLElement;
let tree: TreeEntry | null = null;
let openIds = new Set<string>();
let rows: TreeRow[] = [];
let rowElements: HTMLElement[] = [];
let rowIndexById = new Map<string, number>();
/** The row the keyboard acts on. */
let cursorId: string | null = null;

export function mountSidebar(sidebarRegion: HTMLElement, explorerApp: ExplorerApp): void {
  app = explorerApp;
  region = sidebarRegion;
  insertHtml(region, SIDEBAR_HTML);
  switcher = $(".sb-switcher", region) as HTMLDetailsElement;
  treeElement = $(".sb-tree", region);
  $(".sb-menu", region).addEventListener("click", handleMenuClick);
  switcher.addEventListener("keydown", closeMenuOnEscape);
  document.addEventListener("click", (event) => {
    if (!switcher.contains(event.target as Node)) switcher.open = false;
  });
  $(".sb-search", region).addEventListener("click", () => app.requestSearch());
  treeElement.addEventListener("click", handleTreeClick);
  treeElement.addEventListener("keydown", handleTreeKey);
  app.subscribe(handleEvent);
  renderSwitcher();
  showGraph(false);
}

function handleEvent(event: ExplorerEvent): void {
  if (event.kind === "repositories") renderSwitcher();
  else if (event.kind === "repository") {
    renderSwitcher();
    showGraph(false);
  } else if (event.kind === "graph") showGraph(event.isReload);
  else if (event.kind === "selection") revealSelection();
}

function renderSwitcher(): void {
  const current = app.state.repository;
  const name = `<span class="sb-switcher-name">${escapeHtml(current ?? "Repositories")}</span>`;
  insertHtml($(".sb-switcher-current", region), name + `<span class="sb-switcher-chevron">${chevronSvg(12)}</span>`);
  const isCurrentListed = app.state.repositories.some((repository) => repository.name === current);
  const currentOnly: KnownRepository[] = current === null ? [] : [{ name: current, checkoutDir: "", isAvailable: true }];
  const repositories = isCurrentListed ? app.state.repositories : [...currentOnly, ...app.state.repositories];
  const startItem = `<button class="sb-menu-item" type="button" role="menuitem" data-start>All repositories</button>`;
  const items = repositories.map((repository) => repositoryItemHtml(repository, repository.name === current));
  insertHtml($(".sb-menu", region), startItem + `<div class="sb-menu-separator" role="separator"></div>` + items.join(""));
}

function repositoryItemHtml(repository: KnownRepository, isCurrent: boolean): string {
  const name = `<span class="sb-menu-name">${escapeHtml(repository.name)}</span>`;
  if (!repository.isAvailable) {
    return `<button class="sb-menu-item unavailable" type="button" role="menuitem" disabled title="${escapeHtml(repository.checkoutDir)}">${name}<span class="sb-menu-note">not available</span></button>`;
  }
  const current = isCurrent ? ` aria-current="true"` : "";
  return `<button class="sb-menu-item" type="button" role="menuitem" data-repository="${escapeHtml(repository.name)}"${current}>${name}</button>`;
}

function handleMenuClick(event: MouseEvent): void {
  const item = (event.target as Element).closest<HTMLButtonElement>(".sb-menu-item");
  if (item === null || item.disabled) return;
  switcher.open = false;
  app.openRepository(item.dataset.repository ?? null);
}

function closeMenuOnEscape(event: KeyboardEvent): void {
  if (event.key !== "Escape" || !switcher.open) return;
  // Else Esc would also clear the selection
  event.preventDefault();
  switcher.open = false;
  $(".sb-switcher-current", region).focus();
}

function showGraph(isReload: boolean): void {
  const graph = app.state.graph;
  tree = graph === null ? null : buildTree(graph);
  if (isReload) {
    const scrollTop = treeElement.scrollTop;
    renderRows();
    treeElement.scrollTop = scrollTop;
    return;
  }
  const selectedId = app.state.selectedId;
  openIds = new Set([ROOT_ID, ...(selectedId === null ? [] : ancestorIds(selectedId))]);
  cursorId = selectedId ?? ROOT_ID;
  treeElement.scrollTop = 0;
  renderRows();
  scrollRowIntoView(selectedId);
}

function revealSelection(): void {
  const selectedId = app.state.selectedId;
  if (selectedId !== null) cursorId = selectedId;
  const closedAncestors = selectedId === null ? [] : ancestorIds(selectedId).filter((id) => !openIds.has(id));
  for (const id of closedAncestors) openIds.add(id);
  if (closedAncestors.length > 0) renderRows();
  else markRows();
  scrollRowIntoView(selectedId);
}

function renderRows(): void {
  rows = tree === null ? [] : visibleRows(tree, openIds);
  insertHtml(treeElement, rows.map(rowHtml).join(""));
  rowElements = [...treeElement.children] as HTMLElement[];
  rowIndexById = new Map(rows.map((row, index) => [row.entry.node.id, index]));
  markRows();
}

function rowHtml(row: TreeRow, index: number): string {
  const { node, name } = row.entry;
  const isDirectory = node.kind === "directory";
  const fold = isDirectory ? `<span class="sb-fold" data-fold>${chevronSvg(12)}</span>` : `<span class="sb-fold"></span>`;
  const expanded = isDirectory ? ` aria-expanded="${openIds.has(node.id)}"` : "";
  const marker = `<span class="dot ${node.kind} state-${node.state}" title="${STATE_LABELS[node.state]}"></span>`;
  return (
    `<div class="sb-row" role="treeitem" id="sb-row-${index}" data-index="${index}" aria-level="${row.depth + 1}"${expanded} ` +
    `style="--sidebar-depth: ${row.depth}" title="${escapeHtml(node.summary ?? "")}">` +
    `${fold}${marker}<span class="sb-name">${escapeHtml(name)}</span></div>`
  );
}

function markRows(): void {
  const selectedId = app.state.selectedId;
  rows.forEach((row, index) => {
    const id = row.entry.node.id;
    const rowElement = rowElements[index] as HTMLElement;
    rowElement.classList.toggle("active", id === selectedId);
    rowElement.setAttribute("aria-selected", String(id === selectedId));
    rowElement.classList.toggle("cursor", id === cursorId);
  });
  const cursorIndex = cursorId === null ? undefined : rowIndexById.get(cursorId);
  if (cursorIndex === undefined) treeElement.removeAttribute("aria-activedescendant");
  else treeElement.setAttribute("aria-activedescendant", `sb-row-${cursorIndex}`);
}

function scrollRowIntoView(id: string | null): void {
  const index = id === null ? undefined : rowIndexById.get(id);
  if (index !== undefined) rowElements[index]?.scrollIntoView({ block: "nearest" });
}

function toggleOpen(id: string): void {
  if (openIds.has(id)) openIds.delete(id);
  else openIds.add(id);
  renderRows();
}

function handleTreeClick(event: MouseEvent): void {
  const target = event.target as Element;
  const rowElement = target.closest<HTMLElement>(".sb-row");
  if (rowElement === null) return;
  const id = (rows[Number(rowElement.dataset.index)] as TreeRow).entry.node.id;
  cursorId = id;
  if (target.closest("[data-fold]") !== null) toggleOpen(id);
  else {
    app.select(id, "tree");
    markRows();
  }
}

function moveCursor(index: number): void {
  const clampedIndex = Math.max(0, Math.min(rows.length - 1, index));
  cursorId = (rows[clampedIndex] as TreeRow).entry.node.id;
  markRows();
  scrollRowIntoView(cursorId);
}

/** Keys with a modifier are left alone: Alt+Left/Right is the history navigation. */
function handleTreeKey(event: KeyboardEvent): void {
  const hasModifier = event.altKey || event.ctrlKey || event.metaKey || event.shiftKey;
  if (hasModifier || rows.length === 0) return;
  const index = (cursorId === null ? undefined : rowIndexById.get(cursorId)) ?? 0;
  const row = rows[index] as TreeRow;
  const id = row.entry.node.id;
  const isDirectory = row.entry.node.kind === "directory";
  const isOpenDirectory = isDirectory && openIds.has(id);
  const hasVisibleChildren = (rows[index + 1]?.depth ?? 0) > row.depth;
  switch (event.key) {
    case "ArrowDown":
      moveCursor(index + 1);
      break;
    case "ArrowUp":
      moveCursor(index - 1);
      break;
    case "Home":
      moveCursor(0);
      break;
    case "End":
      moveCursor(rows.length - 1);
      break;
    case "ArrowRight":
      if (isOpenDirectory && hasVisibleChildren) moveCursor(index + 1);
      else if (isDirectory && !isOpenDirectory) toggleOpen(id);
      break;
    case "ArrowLeft": {
      const parent = parentId(id);
      if (isOpenDirectory) toggleOpen(id);
      else if (parent !== null) moveCursor(rowIndexById.get(parent) ?? index);
      break;
    }
    case "Enter":
      cursorId = id;
      app.select(id, "tree");
      markRows();
      break;
    default:
      return;
  }
  event.preventDefault();
}
