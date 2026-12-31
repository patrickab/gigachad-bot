/** The entry of the viewer's browser bundle: mounts the panels and shows the start view, the top bar's status, load errors and the toast. */
import type { KnownRepository } from "../index.ts";
import { type SummaryLoad, errorMessage, parseErrorNotice, repositoryEntryHtml } from "./client-lib.ts";
import { STATE_COLORS, STATE_ORDER, escapeHtml } from "frontend/repo-map/nodes";
import { type ExplorerApp, createExplorerApp } from "./client/app.ts";
import { mountCanvas } from "frontend/repo-map/canvas";
import { loadSummary, staticDocument } from "./client/data.ts";
import { $, insertHtml } from "frontend/repo-map/dom";
import { mountPalette } from "./client/palette.ts";
import { mountShell } from "./client/shell.ts";
import { mountSidebar } from "./client/sidebar.ts";
import { mountWiki } from "./client/wiki.ts";
import type { ExplorerEvent } from "./types.ts";

const TOAST_DURATION_MS = 1800;

let app: ExplorerApp;
/** Bumped whenever the start view is shown or left, so that late answers of an older one are dropped. */
let startGeneration = 0;

function defineStateColorVariables(): void {
  for (const state of STATE_ORDER) document.documentElement.style.setProperty(`--state-${state}-color`, STATE_COLORS[state]);
}

function handleEvent(event: ExplorerEvent): void {
  if (event.kind === "repository") showView();
  else if (event.kind === "repositories") showStartList(app.state.repositories);
  else if (event.kind === "graph") showGraphSummary(event.isReload);
  else if (event.kind === "loadError") showLoadError();
}

function showView(): void {
  startGeneration += 1;
  const repository = app.state.repository;
  document.body.dataset.view = repository === null ? "start" : "graph";
  $("#repository-name").textContent = repository === null ? "Repositories" : `${repository} · loading…`;
  if (repository === null) insertHtml($("#start"), `<div class="empty">Loading…</div>`);
  showParseErrorNotice(0);
  showLoadError();
}

/** Shows the list at once and fills each available repository's entry when its summary arrives. */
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
  let load: SummaryLoad;
  try {
    load = { status: "loaded", summary: await loadSummary(repository.name) };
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

/** The start view shows the failed load in place of its list, a repository view only a failed first load. */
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

function showParseErrorNotice(parseErrorFileCount: number): void {
  const notice = parseErrorNotice(parseErrorFileCount);
  const pill = $("#parse-errors");
  pill.hidden = notice === null;
  pill.textContent = notice ?? "";
}

function clearSelectionOnEscape(event: KeyboardEvent): void {
  if (event.key !== "Escape" || event.defaultPrevented) return;
  app.select(null, "url");
}

function start(): void {
  defineStateColorVariables();
  app = createExplorerApp();
  mountShell(app);
  mountSidebar($("#sidebar"), app);
  mountCanvas($("#canvas"), app, { frameOf: () => document.body, hasFitKey: true });
  mountWiki($("#wiki"), app);
  mountPalette($("#palette"), app);
  app.subscribe(handleEvent);
  window.addEventListener("keydown", clearSelectionOnEscape);
  showView();
}

start();
