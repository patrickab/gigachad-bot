/**
 * The explorer's app store (contract explorer-client): state, events, URL fragment navigation, history, title, theme,
 * graph loading and the reload loop. Panels read `app.state`, react to events and never call each other.
 *
 * - The URL fragment is the only source of `repository` and `selectedId`: `select`/`openRepository` push a new history
 *   entry with the new fragment and apply it; back, forward, reload and pasted links arrive as `popstate`/`hashchange`
 *   and are applied with source "url". Applying an unchanged fragment changes nothing, so both browser events may fire
 * - `transition` is the pure core (tested in app.test.ts); `createExplorerApp` is the imperative shell around it
 * - Every repository change bumps `viewGeneration`; a load of an older generation ends without effect, so a `graph`
 *   event always belongs to `state.repository`
 * - Reload loop (served page only): fetch, pause max(10 s, 10 × the fetch's duration), fetch again naming the revision
 *   held; an unchanged answer or a graph equal to the last one changes nothing, a different one is a `graph` event with `isReload: true`; the selection stays as the
 *   fragment names it
 * - Beyond the contract: `state.loadError` with its `loadError` event reports the failed load the current view depends
 *   on (the repository list on the start view, the graph in a repository view) for the live pill and error displays
 * - The repository list also loads once on entering a repository view while it is still empty (a deep link), for the
 *   sidebar's switcher; there its failure is not reported, the switcher then lists the open repository only
 * - Owns Alt+Left/Right and mouse buttons 3/4 (one history step per press, the browser's own handling prevented)
 */
import type { KnownRepository } from "../../index.ts";
import { type FragmentTarget, documentTitle, fragmentOf, parseFragment } from "../client-lib.ts";
import type { MapGraph, MapNode } from "../types.ts";
import { loadRepositories, pollGraph, staticDocument } from "./data.ts";
import { errorMessage } from "./dom.ts";

/** Who changed the selection. The canvas keeps its camera for "canvas" and moves it to the node for every other source. */
export type SelectionSource = "canvas" | "tree" | "page" | "search" | "url";

export type Theme = "dark" | "light";

export interface ExplorerState {
  /** Every known repository as the data source lists it; [] until loaded. Loaded on every start view and on a deep link. */
  repositories: readonly KnownRepository[];
  /** The repository the URL fragment names; null on the start view. */
  repository: string | null;
  /** That repository's graph document; null on the start view, while its first load runs and after a failed first load. */
  graph: MapGraph | null;
  /** The MapNode.id the URL fragment names; null without selection. May name no node of `graph`. */
  selectedId: string | null;
  theme: Theme;
  /** The last load of the current view failed with this message; null once one succeeded or the view changed. */
  loadError: string | null;
}

export type ExplorerEvent =
  /** state.repositories was loaded or loaded again. */
  | { kind: "repositories" }
  /** state.repository changed; state.graph is null again and state.selectedId is what the fragment names. */
  | { kind: "repository" }
  /** state.graph was set: the first load (isReload false) or a reload whose document differs (isReload true). */
  | { kind: "graph"; isReload: boolean }
  /** state.selectedId changed within the same repository. */
  | { kind: "selection"; source: SelectionSource }
  | { kind: "theme" }
  /** The user asked for the search palette (sidebar trigger); the palette opens. */
  | { kind: "search" }
  /** state.loadError changed. */
  | { kind: "loadError" };

export interface ExplorerApp {
  readonly state: Readonly<ExplorerState>;
  /** The node of state.graph with this id. */
  nodeById(id: string): MapNode | undefined;
  /** nodeById(state.selectedId); null without selection, without graph or when the id names no node. */
  selectedNode(): MapNode | null;
  /** Listeners are called synchronously after the state changed, in subscription order. */
  subscribe(listener: (event: ExplorerEvent) => void): void;
  /** The user selects a node (null clears): one new history entry; no entry and no event when it is already the selection. */
  select(id: string | null, source: SelectionSource): void;
  /** Show a repository (null: the start view): one new history entry. */
  openRepository(name: string | null): void;
  setTheme(theme: Theme): void;
  requestSearch(): void;
}

// --- Pure core -----------------------------------------------------------------

/** A change of the store's inputs: what the shell observed or loaded. */
export type StoreChange =
  | { kind: "navigate"; target: FragmentTarget; source: SelectionSource }
  | { kind: "repositories"; repositories: readonly KnownRepository[] }
  | { kind: "graph"; graph: MapGraph }
  | { kind: "loadError"; message: string | null }
  | { kind: "theme"; theme: Theme };

export interface Transition {
  state: ExplorerState;
  events: ExplorerEvent[];
}

/** The state after `change` and the events it produces; an unchanged state produces none. */
export function transition(state: ExplorerState, change: StoreChange): Transition {
  switch (change.kind) {
    case "navigate":
      return navigationTransition(state, change.target, change.source);
    case "repositories":
      return { state: { ...state, repositories: change.repositories }, events: [{ kind: "repositories" }] };
    case "graph":
      return { state: { ...state, graph: change.graph }, events: [{ kind: "graph", isReload: state.graph !== null }] };
    case "loadError":
      if (change.message === state.loadError) return { state, events: [] };
      return { state: { ...state, loadError: change.message }, events: [{ kind: "loadError" }] };
    case "theme":
      if (change.theme === state.theme) return { state, events: [] };
      return { state: { ...state, theme: change.theme }, events: [{ kind: "theme" }] };
  }
}

function navigationTransition(state: ExplorerState, target: FragmentTarget, source: SelectionSource): Transition {
  if (target.repository !== state.repository) {
    const enteredState = { ...state, repository: target.repository, selectedId: target.selectedId, graph: null, loadError: null };
    return { state: enteredState, events: [{ kind: "repository" }] };
  }
  if (target.selectedId === state.selectedId) return { state, events: [] };
  return { state: { ...state, selectedId: target.selectedId }, events: [{ kind: "selection", source }] };
}

// --- Imperative shell ------------------------------------------------------------

const THEME_KEY = "repo-map-theme";
const MIN_RELOAD_PAUSE_MS = 10_000;
const RELOAD_PAUSE_PER_FETCH_DURATION = 10;
const MOUSE_BUTTON_BACK = 3;
const MOUSE_BUTTON_FORWARD = 4;

export function createExplorerApp(): ExplorerApp {
  const openRepository = staticDocument?.openRepository ?? null;
  const listeners: Array<(event: ExplorerEvent) => void> = [];
  const initialTarget = parseFragment(location.hash, openRepository);
  let state: ExplorerState = {
    repositories: [],
    repository: initialTarget.repository,
    graph: null,
    selectedId: initialTarget.selectedId,
    theme: initialTheme(),
    loadError: null,
  };
  let nodeById = new Map<string, MapNode>();
  /** Bumped on every repository change; a load of an older generation belongs to a left view. */
  let viewGeneration = 0;

  function apply(change: StoreChange): void {
    const result = transition(state, change);
    state = result.state;
    for (const event of result.events) {
      reactToEvent(event);
      for (const listener of listeners) listener(event);
    }
    for (const event of result.events) if (event.kind === "repository") loadView();
  }

  /** What the store itself derives from an event before any listener sees it. */
  function reactToEvent(event: ExplorerEvent): void {
    if (event.kind === "repository" || event.kind === "selection") document.title = documentTitle(state);
    if (event.kind === "repository" || event.kind === "graph") nodeById = new Map((state.graph?.nodes ?? []).map((node) => [node.id, node]));
    if (event.kind === "theme") applyTheme(state.theme);
  }

  function loadView(): void {
    viewGeneration += 1;
    const generation = viewGeneration;
    // A deep link skips the start view, yet the sidebar's switcher still needs the list
    const isRepositoryListNeeded = state.repository === null || state.repositories.length === 0;
    if (isRepositoryListNeeded) void loadRepositoryList(generation);
    if (state.repository !== null) void followRepository(state.repository, generation);
  }

  async function loadRepositoryList(generation: number): Promise<void> {
    try {
      const repositories = await loadRepositories();
      if (generation === viewGeneration) apply({ kind: "repositories", repositories });
    } catch (error) {
      const isStartView = state.repository === null;
      if (generation === viewGeneration && isStartView) apply({ kind: "loadError", message: errorMessage(error) });
    }
  }

  /** Load the repository's graph; served, keep fetching it until the view leaves it. */
  async function followRepository(name: string, generation: number): Promise<void> {
    let lastText: string | null = null;
    let heldRevision: string | null = null;
    while (generation === viewGeneration) {
      const fetchStartMs = performance.now();
      try {
        const polled = await pollGraph(name, heldRevision);
        if (generation !== viewGeneration) return;
        if (polled !== null) {
          heldRevision = polled.revision;
          const text = JSON.stringify(polled.graph);
          if (text !== lastText) {
            lastText = text;
            apply({ kind: "graph", graph: polled.graph });
          }
        }
        apply({ kind: "loadError", message: null });
      } catch (error) {
        if (generation !== viewGeneration) return;
        apply({ kind: "loadError", message: errorMessage(error) });
      }
      if (staticDocument !== undefined) return;
      const fetchDurationMs = performance.now() - fetchStartMs;
      await delay(Math.max(MIN_RELOAD_PAUSE_MS, RELOAD_PAUSE_PER_FETCH_DURATION * fetchDurationMs));
    }
  }

  /** One new history entry with the target's fragment, then the state follows it. */
  function navigate(target: FragmentTarget, source: SelectionSource): void {
    history.pushState(null, "", fragmentOf(target));
    apply({ kind: "navigate", target, source });
  }

  function followLocation(): void {
    const isInPageAnchor = location.hash.length > 1 && !location.hash.startsWith("#/");
    if (isInPageAnchor) return;
    apply({ kind: "navigate", target: parseFragment(location.hash, openRepository), source: "url" });
  }

  window.addEventListener("hashchange", followLocation);
  window.addEventListener("popstate", followLocation);
  installHistoryInputs();
  applyTheme(state.theme);
  document.title = documentTitle(state);
  loadView();

  return {
    get state() {
      return state;
    },
    nodeById: (id) => nodeById.get(id),
    selectedNode: () => (state.selectedId === null ? null : (nodeById.get(state.selectedId) ?? null)),
    subscribe: (listener) => {
      listeners.push(listener);
    },
    select: (id, source) => {
      if (state.repository === null || id === state.selectedId) return;
      navigate({ repository: state.repository, selectedId: id }, source);
    },
    openRepository: (name) => {
      if (name === state.repository && state.selectedId === null) return;
      navigate({ repository: name, selectedId: null }, "url");
    },
    setTheme: (theme) => {
      localStorage.setItem(THEME_KEY, theme);
      apply({ kind: "theme", theme });
    },
    requestSearch: () => {
      for (const listener of listeners) listener({ kind: "search" });
    },
  };
}

/** The stored theme, else the system's preference. */
function initialTheme(): Theme {
  const stored = localStorage.getItem(THEME_KEY);
  if (stored === "light" || stored === "dark") return stored;
  return matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

function applyTheme(theme: Theme): void {
  document.documentElement.setAttribute("data-theme", theme);
}

/**
 * Alt+Left/Right and mouse buttons 3/4 step through the session history, one step per press.
 * The browser's own handling is prevented, else it would take a second step.
 */
function installHistoryInputs(): void {
  window.addEventListener("keydown", (event) => {
    const isAltOnly = event.altKey && !event.ctrlKey && !event.metaKey && !event.shiftKey;
    if (!isAltOnly) return;
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    if (event.key === "ArrowLeft") history.back();
    else history.forward();
  });
  const isHistoryButton = (event: MouseEvent): boolean => event.button === MOUSE_BUTTON_BACK || event.button === MOUSE_BUTTON_FORWARD;
  window.addEventListener("mousedown", (event) => {
    if (isHistoryButton(event)) event.preventDefault();
  });
  window.addEventListener("mouseup", (event) => {
    if (!isHistoryButton(event)) return;
    event.preventDefault();
    if (event.button === MOUSE_BUTTON_BACK) history.back();
    else history.forward();
  });
}

function delay(durationMs: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, durationMs));
}
