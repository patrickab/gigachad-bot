/**
 * The viewer page's pure helpers shared by several browser modules: escaping, state order/colours/labels, the URL
 * fragment codec, the document title, the start page's entries and the parse error notice.
 *
 * - Fragment: `#/<encodeURIComponent(repository)>` is that repository without selection, `#/` (or any fragment without
 *   the `#/` prefix) the start view, no fragment the static copy's `openRepository`. A selection follows after one more
 *   "/": the node id with each "/"-separated segment through encodeURIComponent, so its slashes stay readable
 *   (`#/repo/ts/a.ts`, `#/repo/ts/`, the root `#/repo//`). `fragmentOf` and `parseFragment` are each other's inverse
 * - A pure function used by one module only lives in that module's `client/*-lib.ts`, not here
 * - No DOM access; imports only types (types.ts, ts/index.ts), so nothing of Node or Bun reaches the browser bundle
 * - Adapted from OpenWiki's src/visualize/client-lib.ts (MIT; licence text in ts/visualize/vendor/LICENSE.openwiki.txt)
 */
import type { FileState, KnownRepository } from "../index.ts";
import type { MapGraph } from "./types.ts";

/** The id of the root directory node. */
export const ROOT_ID = "/";

/** The id of the directory directly holding `id` (a node id or a path); null for the root. */
export function parentId(id: string): string | null {
  if (id === ROOT_ID) return null;
  const path = id.endsWith("/") ? id.slice(0, -1) : id;
  const lastSlash = path.lastIndexOf("/");
  return lastSlash < 0 ? ROOT_ID : path.slice(0, lastSlash + 1);
}

/** The directories that must be open for the row of `id` to show, outermost first; [] for the root. */
export function ancestorIds(id: string): string[] {
  const ancestors: string[] = [];
  for (let ancestor = parentId(id); ancestor !== null; ancestor = parentId(ancestor)) ancestors.unshift(ancestor);
  return ancestors;
}

/** The order of the canvas legend and of the start page's counts: what needs attention first. */
export const STATE_ORDER: readonly FileState[] = ["stale", "check", "unexplored", "current"];

/** One fixed colour per state, shared by every panel and the start page. */
export const STATE_COLORS: Readonly<Record<FileState, string>> = {
  stale: "#E5534B",
  check: "#E0A63E",
  unexplored: "#8A94A6",
  current: "#4CB782",
};

export const STATE_LABELS: Readonly<Record<FileState, string>> = {
  stale: "Stale",
  check: "Check",
  unexplored: "Unexplored",
  current: "Current",
};

const HTML_ESCAPES: Record<string, string> = {
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
};

/** Escape a string for use as HTML text or a quoted attribute value. */
export function escapeHtml(value: string): string {
  return value.replace(/[&<>"']/g, (character) => HTML_ESCAPES[character] ?? character);
}

// --- Fragment and title -----------------------------------------------------------

/** What the URL fragment names: a repository (null: the start view) and a selected node id within it. */
export interface FragmentTarget {
  repository: string | null;
  selectedId: string | null;
}

const FRAGMENT_PREFIX = "#/";
const SEGMENT_SEPARATOR = "/";
const TITLE_SEPARATOR = " · ";
const APPLICATION_NAME = "repo-map";

/** The fragment that names `target`; a selection without repository is dropped. */
export function fragmentOf(target: FragmentTarget): string {
  if (target.repository === null) return FRAGMENT_PREFIX;
  const repositoryPart = FRAGMENT_PREFIX + encodeURIComponent(target.repository);
  if (target.selectedId === null) return repositoryPart;
  const encodedId = target.selectedId.split(SEGMENT_SEPARATOR).map(encodeURIComponent).join(SEGMENT_SEPARATOR);
  return repositoryPart + SEGMENT_SEPARATOR + encodedId;
}

/**
 * What a fragment names.
 *
 * - No fragment (`location.hash` is ""): `openRepository`, the static copy's choice, without selection
 * - `#/` or a fragment without the `#/` prefix: the start view
 * - A part that does not decode stays as written, so it fails as an unknown repository or node
 */
export function parseFragment(fragment: string, openRepository: string | null = null): FragmentTarget {
  if (fragment === "" || fragment === "#") return { repository: openRepository, selectedId: null };
  const startView = { repository: null, selectedId: null };
  if (!fragment.startsWith(FRAGMENT_PREFIX)) return startView;
  const rest = fragment.slice(FRAGMENT_PREFIX.length);
  const separatorIndex = rest.indexOf(SEGMENT_SEPARATOR);
  const encodedRepository = separatorIndex === -1 ? rest : rest.slice(0, separatorIndex);
  const encodedId = separatorIndex === -1 ? "" : rest.slice(separatorIndex + 1);
  if (encodedRepository === "") return startView;
  const selectedId = encodedId === "" ? null : encodedId.split(SEGMENT_SEPARATOR).map(decodeOrKeep).join(SEGMENT_SEPARATOR);
  return { repository: decodeOrKeep(encodedRepository), selectedId };
}

function decodeOrKeep(encoded: string): string {
  try {
    return decodeURIComponent(encoded);
  } catch {
    return encoded;
  }
}

/** The fragment that shows a repository's graph without selection. */
export function repositoryFragment(name: string): string {
  return fragmentOf({ repository: name, selectedId: null });
}

/** The repository a fragment shows, null for the start page (rules of `parseFragment`). */
export function repositoryOfFragment(fragment: string, openRepository: string | null = null): string | null {
  return parseFragment(fragment, openRepository).repository;
}

/** `<selection> · <repository> · repo-map`, `<repository> · repo-map` or `repo-map`; the selection is the node id. */
export function documentTitle(target: FragmentTarget): string {
  if (target.repository === null) return APPLICATION_NAME;
  const parts = target.selectedId === null ? [target.repository] : [target.selectedId, target.repository];
  return [...parts, APPLICATION_NAME].join(TITLE_SEPARATOR);
}

// --- Start page ------------------------------------------------------------------

/** What the start page shows of an available repository, derived from its graph. */
export interface RepositorySummary {
  /** The summary of the root directory node: the first line of the root overview, null without one. */
  overviewLine: string | null;
  /** The number of file nodes per state; directories are not counted. */
  fileCountByState: Record<FileState, number>;
}

/** Where the load of one repository's graph stands on the start page. */
export type GraphLoad =
  | { status: "loading" }
  | { status: "loaded"; summary: RepositorySummary }
  | { status: "failed"; message: string };

const ROOT_DIRECTORY_ID = "/";

export function summarizeGraph(graph: Pick<MapGraph, "nodes">): RepositorySummary {
  const fileCountByState: Record<FileState, number> = { unexplored: 0, stale: 0, check: 0, current: 0 };
  for (const node of graph.nodes) if (node.kind === "file") fileCountByState[node.state] += 1;
  const rootNode = graph.nodes.find((node) => node.id === ROOT_DIRECTORY_ID);
  return { overviewLine: rootNode?.summary ?? null, fileCountByState };
}

/** The page's notice of files that parsed with errors; null for none, so nothing is shown. */
export function parseErrorNotice(parseErrorFileCount: number): string | null {
  if (parseErrorFileCount === 0) return null;
  return `${parseErrorFileCount} ${parseErrorFileCount === 1 ? "file" : "files"} parsed with errors`;
}

/** A start page entry: an available repository links to its graph, one that is not available shows its last path (`load` unused). */
export function repositoryEntryHtml(repository: KnownRepository, load: GraphLoad): string {
  const name = `<span class="repo-name">${escapeHtml(repository.name)}</span>`;
  if (!repository.isAvailable) {
    const lastPath = `<code>${escapeHtml(repository.checkoutDir)}</code>`;
    return `<div class="repo-entry unavailable">${name}<span class="repo-line">Not available · last at ${lastPath}</span></div>`;
  }
  const href = escapeHtml(repositoryFragment(repository.name));
  return `<a class="repo-entry" href="${href}">${name}${graphLoadHtml(load)}</a>`;
}

function graphLoadHtml(load: GraphLoad): string {
  if (load.status === "loading") return `<span class="repo-line muted">Loading…</span>`;
  if (load.status === "failed") return `<span class="repo-line error">${escapeHtml(load.message)}</span>`;
  const { overviewLine, fileCountByState } = load.summary;
  const line =
    overviewLine === null ? `<span class="repo-line muted">No overview.</span>` : `<span class="repo-line">${escapeHtml(overviewLine)}</span>`;
  const total = STATE_ORDER.reduce((sum, state) => sum + fileCountByState[state], 0);
  const segments = STATE_ORDER.filter((state) => fileCountByState[state] > 0).map(
    (state) => `<span class="state-${state}" style="flex: ${fileCountByState[state]}"></span>`,
  );
  const bar = total === 0 ? "" : `<span class="repo-bar" aria-hidden="true">${segments.join("")}</span>`;
  const counts = STATE_ORDER.map(
    (state) =>
      `<span class="repo-count${fileCountByState[state] === 0 ? " zero" : ""} state-${state}"><span class="swatch"></span>${fileCountByState[state]} ${STATE_LABELS[state].toLowerCase()}</span>`,
  );
  return line + bar + `<span class="repo-counts">${counts.join("")}</span>`;
}
