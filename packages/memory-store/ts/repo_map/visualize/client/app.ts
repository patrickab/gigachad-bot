/**
 * The viewer page's store: state, events, URL navigation, theme and the loading of graphs. Panels read `state`, react
 * to events and never call each other.
 */
import type { KnownRepository } from "../../index.ts";
import { type FragmentTarget, documentTitle, fragmentOf, parseFragment } from "../client-lib.ts";
import type { MapGraph, MapNode } from "../types.ts";
import { loadRepositories, pollGraph, staticDocument } from "./data.ts";
import { errorMessage } from "./dom.ts";

/** Who changed the selection; the canvas moves its camera for every source but "canvas". */
export type SelectionSource = "canvas" | "tree" | "page" | "search" | "url";

export type Theme = "dark" | "light";

export interface ExplorerState {
  /** [] until loaded. */
  repositories: readonly KnownRepository[];
  /** Null on the start view. */
  repository: string | null;
  /** Null on the start view and until the repository's first successful load. */
  graph: MapGraph | null;
  /** A `MapNode.id`, null without selection; may name no node of `graph`. */
  selectedId: string | null;
  theme: Theme;
  /** Why the current view's last load failed; null once one succeeded or the view changed. */
  loadError: string | null;
}

export type ExplorerEvent =
  | { kind: "repositories" }
  /** `state.graph` is null again and `state.selectedId` belongs to the new repository. */
  | { kind: "repository" }
  /** `isReload`: the map of a repository already shown changed. */
  | { kind: "graph"; isReload: boolean }
  /** Within the same repository; entering another one is only a `repository` event. */
  | { kind: "selection"; source: SelectionSource }
  | { kind: "theme" }
  | { kind: "search" }
  | { kind: "loadError" };

export interface ExplorerApp {
  readonly state: Readonly<ExplorerState>;
  nodeById(id: string): MapNode | undefined;
  /** Null without selection, without graph or when the graph holds no such node. */
  selectedNode(): MapNode | null;
  /** Listeners are called synchronously after the state changed, in subscription order. */
  subscribe(listener: (event: ExplorerEvent) => void): void;
  /** Null clears the selection. Adds a history entry unless `id` is already selected. */
  select(id: string | null, source: SelectionSource): void;
  /** Null shows the start view. Adds a history entry unless it is already shown without selection. */
  openRepository(name: string | null): void;
  setTheme(theme: Theme): void;
  requestSearch(): void;
}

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
  /** Bumped on every repository change, so that a late load of a view already left is dropped. */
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

  /** Runs before any listener sees the event. */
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

  /** Served, it polls the graph until the view leaves the repository. */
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

  function navigate(target: FragmentTarget, source: SelectionSource): void {
    history.pushState(null, "", fragmentOf(target));
    apply({ kind: "navigate", target, source });
  }

  function followLocation(): void {
    const isInPageAnchor = location.hash.length > 1 && !location.hash.startsWith("#/");
    if (isInPageAnchor) return;
    apply({ kind: "navigate", target: parseFragment(location.hash, openRepository), source: "url" });
  }

  // Both may fire for one step; applying an unchanged fragment changes nothing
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

function initialTheme(): Theme {
  const stored = localStorage.getItem(THEME_KEY);
  if (stored === "light" || stored === "dark") return stored;
  return matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

function applyTheme(theme: Theme): void {
  document.documentElement.setAttribute("data-theme", theme);
}

/** One history step per press: without preventDefault the browser would take a second one. */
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
