/**
 * The entry of the viewer's browser bundle: creates the app store, mounts the shell and the four panels, and owns the
 * start view, the top bar's heading, live and parse error pills, the graph's load error, the toast and Esc.
 *
 * - Panels (client/canvas.ts, sidebar.ts, wiki.ts, palette.ts) each own their region of page.ts and react only to the
 *   app's events (client/app.ts, contract explorer-client); this file never reaches into a region
 * - Start view: the list at once, then each available repository's graph loads on its own and fills its entry when it
 *   arrives; `startGeneration` drops the answers of a start view that was left
 * - Data: client/data.ts decides between the static copy (`window.REPO_MAP_STATIC`, never fetches) and the server
 * - Esc clears the selection unless an open panel (the palette) already handled it (`defaultPrevented`)
 */
import type { KnownRepository } from "../index.ts";
import { type GraphLoad, STATE_COLORS, STATE_ORDER, escapeHtml, parseErrorNotice, repositoryEntryHtml, summarizeGraph } from "./client-lib.ts";
import { type ExplorerApp, type ExplorerEvent, createExplorerApp } from "./client/app.ts";
import { mountCanvas } from "./client/canvas.ts";
import { loadGraph, staticDocument } from "./client/data.ts";
import { $, errorMessage, insertHtml } from "./client/dom.ts";
import { mountPalette } from "./client/palette.ts";
import { mountShell } from "./client/shell.ts";
import { mountSidebar } from "./client/sidebar.ts";
import { mountWiki } from "./client/wiki.ts";

const TOAST_DURATION_MS = 1800;

let app: ExplorerApp;
/** Bumped whenever the start view is shown anew or left; an entry's answer of an older generation is dropped. */
let startGeneration = 0;

/** The stylesheet colours states through these variables, so the colours have one home: STATE_COLORS. */
function defineStateColorVariables(): void {
  for (const state of STATE_ORDER) document.documentElement.style.setProperty(`--state-${state}-color`, STATE_COLORS[state]);
}

function handleEvent(event: ExplorerEvent): void {
  if (event.kind === "repository") showView();
  else if (event.kind === "repositories") showStartList(app.state.repositories);
  else if (event.kind === "graph") showGraphSummary(event.isReload);
  else if (event.kind === "loadError") showLoadError();
}

// --- Views ------------------------------------------------------------------------

function showView(): void {
  startGeneration += 1;
  const repository = app.state.repository;
  document.body.dataset.view = repository === null ? "start" : "graph";
  // The heading says a repository loads until showGraphSummary or a failed first load replaces it
  $("#repository-name").textContent = repository === null ? "Repositories" : `${repository} · loading…`;
  if (repository === null) insertHtml($("#start"), `<div class="empty">Loading…</div>`);
  showParseErrorNotice(0);
  showLoadError();
}

/** The list at once, then each available repository's entry as soon as its own graph arrived. */
function showStartList(repositories: readonly KnownRepository[]): void {
  if (app.state.repository !== null) return;
  const startElement = $("#start");
  if (repositories.length === 0) {
    insertHtml(startElement, `<div class="empty">No repository is known yet: run repo-map in one.</div>`);
    return;
  }
  const headElement = document.createElement("div");
  headElement.className = "start-head";
  insertHtml(headElement, `<h1>Repositories</h1><span>${repositories.length}</span>`);
  const listElement = document.createElement("ul");
  listElement.className = "repo-list";
  for (const repository of repositories) {
    const itemElement = document.createElement("li");
    itemElement.className = "repo-item";
    insertHtml(itemElement, repositoryEntryHtml(repository, { status: "loading" }));
    listElement.append(itemElement);
    if (repository.isAvailable) void fillStartEntry(repository, itemElement, startGeneration);
  }
  startElement.replaceChildren(headElement, listElement);
}

async function fillStartEntry(repository: KnownRepository, itemElement: HTMLElement, generation: number): Promise<void> {
  let load: GraphLoad;
  try {
    load = { status: "loaded", summary: summarizeGraph(await loadGraph(repository.name)) };
  } catch (error) {
    load = { status: "failed", message: errorMessage(error) };
  }
  if (generation === startGeneration) insertHtml(itemElement, repositoryEntryHtml(repository, load));
}

function showGraphSummary(isReload: boolean): void {
  const graph = app.state.graph;
  if (graph === null) return;
  const fileCount = graph.nodes.filter((node) => node.kind === "file").length;
  const directoryCount = graph.nodes.length - fileCount;
  $("#repository-name").textContent = `${graph.repository} · ${fileCount} files · ${directoryCount} directories`;
  showParseErrorNotice(graph.parseErrorFileCount);
  if (isReload) toast("Map updated");
}

// --- Status: live pill, load error, parse errors, toast -----------------------------

/** The start view shows a failed list in its own place; a repository view shows a failed first load in `#load-error`. */
function showLoadError(): void {
  const { repository, graph, loadError } = app.state;
  if (repository === null && loadError !== null) {
    insertHtml($("#start"), `<div class="empty error">${escapeHtml(loadError)}</div>`);
  }
  const loadErrorElement = $("#load-error");
  const isFirstLoadFailed = repository !== null && graph === null && loadError !== null;
  loadErrorElement.hidden = !isFirstLoadFailed;
  loadErrorElement.textContent = isFirstLoadFailed ? loadError : "";
  if (isFirstLoadFailed) $("#repository-name").textContent = repository;
  setLiveIndicator();
}

function setLiveIndicator(): void {
  const isLive = staticDocument === undefined && app.state.loadError === null;
  const text = staticDocument !== undefined ? "Static" : isLive ? "Live" : "Not live";
  $("#live").classList.toggle("stale", staticDocument === undefined && !isLive);
  $("#live-text").textContent = text;
}

function toast(message: string): void {
  const toastElement = $("#toast");
  toastElement.textContent = message;
  toastElement.classList.add("show");
  setTimeout(() => toastElement.classList.remove("show"), TOAST_DURATION_MS);
}

/** The topbar's pill of files that parsed with errors, beside the live pill; page.ts has no element for it. */
function createStatusElements(): void {
  const pill = document.createElement("div");
  pill.id = "parse-errors";
  pill.className = "parse-errors-pill graph-only";
  pill.hidden = true;
  $("#live").before(pill);
  const loadErrorElement = document.createElement("div");
  loadErrorElement.id = "load-error";
  loadErrorElement.className = "load-error graph-only";
  loadErrorElement.hidden = true;
  $("#toast").before(loadErrorElement);
}

function showParseErrorNotice(parseErrorFileCount: number): void {
  const notice = parseErrorNotice(parseErrorFileCount);
  const pill = $("#parse-errors");
  pill.hidden = notice === null;
  pill.textContent = notice ?? "";
}

// --- Bootstrap ------------------------------------------------------------------

function clearSelectionOnEscape(event: KeyboardEvent): void {
  if (event.key !== "Escape" || event.defaultPrevented) return;
  app.select(null, "url");
}

function start(): void {
  defineStateColorVariables();
  app = createExplorerApp();
  createStatusElements();
  mountShell(app);
  mountSidebar($("#sidebar"), app);
  mountCanvas($("#canvas"), app);
  mountWiki($("#wiki"), app);
  mountPalette($("#palette"), app);
  app.subscribe(handleEvent);
  window.addEventListener("keydown", clearSelectionOnEscape);
  showView();
}

start();
