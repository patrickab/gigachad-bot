/**
 * Helpers several modules of the viewer share: node ids, state colours, escaping, error messages, the URL fragment,
 * the start page's entries and the parse error notice.
 * Adapted from OpenWiki's src/visualize/client-lib.ts (MIT; licence text in vendor/LICENSE.openwiki.txt).
 */
import type { FileState, KnownRepository } from "../index.ts";
import { ROOT_DIRECTORY } from "../paths.ts";
import type { MapGraph } from "./types.ts";

export const ROOT_ID = "/";

export function directoryId(directoryPath: string): string {
  return directoryPath === ROOT_DIRECTORY ? ROOT_ID : `${directoryPath}/`;
}

/** The id of the directory directly holding `id` (a node id or a path); null for the root. */
export function parentId(id: string): string | null {
  if (id === ROOT_ID) return null;
  const path = id.endsWith("/") ? id.slice(0, -1) : id;
  const lastSlash = path.lastIndexOf("/");
  return lastSlash < 0 ? ROOT_ID : path.slice(0, lastSlash + 1);
}

/** The directories above `id`, outermost first; [] for the root. */
export function ancestorIds(id: string): string[] {
  const ancestors: string[] = [];
  for (let ancestor = parentId(id); ancestor !== null; ancestor = parentId(ancestor)) ancestors.unshift(ancestor);
  return ancestors;
}

/** What needs attention first. */
export const STATE_ORDER: readonly FileState[] = ["stale", "check", "unexplored", "current"];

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

/** Safe as HTML text and as a quoted attribute value. */
export function escapeHtml(value: string): string {
  return value.replace(/[&<>"']/g, (character) => HTML_ESCAPES[character] ?? character);
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** `repository` null is the start view. */
export interface FragmentTarget {
  repository: string | null;
  selectedId: string | null;
}

const FRAGMENT_PREFIX = "#/";
const SEGMENT_SEPARATOR = "/";
const TITLE_SEPARATOR = " · ";
const APPLICATION_NAME = "repo-map";

/** `#/<repository>/<node id>`, the id's slashes kept readable; a selection without repository is dropped. */
export function fragmentOf(target: FragmentTarget): string {
  if (target.repository === null) return FRAGMENT_PREFIX;
  const repositoryPart = FRAGMENT_PREFIX + encodeURIComponent(target.repository);
  if (target.selectedId === null) return repositoryPart;
  const encodedId = target.selectedId.split(SEGMENT_SEPARATOR).map(encodeURIComponent).join(SEGMENT_SEPARATOR);
  return repositoryPart + SEGMENT_SEPARATOR + encodedId;
}

/**
 * The inverse of `fragmentOf`.
 *
 * - No fragment: `openRepository` without selection
 * - `#/` or a fragment without that prefix: the start view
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

export function repositoryFragment(name: string): string {
  return fragmentOf({ repository: name, selectedId: null });
}

export function documentTitle(target: FragmentTarget): string {
  if (target.repository === null) return APPLICATION_NAME;
  const parts = target.selectedId === null ? [target.repository] : [target.selectedId, target.repository];
  return [...parts, APPLICATION_NAME].join(TITLE_SEPARATOR);
}

export interface RepositorySummary {
  /** The root directory's summary; null without an overview. */
  overviewLine: string | null;
  fileCountByState: Record<FileState, number>;
}

export type SummaryLoad =
  | { status: "loading" }
  | { status: "loaded"; summary: RepositorySummary }
  | { status: "failed"; message: string };

export function summarizeGraph(graph: Pick<MapGraph, "nodes">): RepositorySummary {
  const fileCountByState: Record<FileState, number> = { unexplored: 0, stale: 0, check: 0, current: 0 };
  for (const node of graph.nodes) if (node.kind === "file") fileCountByState[node.state] += 1;
  const rootNode = graph.nodes.find((node) => node.id === ROOT_ID);
  return { overviewLine: rootNode?.summary ?? null, fileCountByState };
}

/** Null for no such file. */
export function parseErrorNotice(parseErrorFileCount: number): string | null {
  if (parseErrorFileCount === 0) return null;
  return `${parseErrorFileCount} ${parseErrorFileCount === 1 ? "file" : "files"} parsed with errors`;
}

/** `load` is unused for a repository that is not available. */
export function repositoryEntryHtml(repository: KnownRepository, load: SummaryLoad): string {
  const name = `<span class="repo-name">${escapeHtml(repository.name)}</span>`;
  if (!repository.isAvailable) {
    const lastPath = `<code>${escapeHtml(repository.checkoutDir)}</code>`;
    return `<div class="repo-entry unavailable">${name}<span class="repo-line">Not available · last at ${lastPath}</span></div>`;
  }
  const href = escapeHtml(repositoryFragment(repository.name));
  return `<a class="repo-entry" href="${href}">${name}${summaryLoadHtml(load)}</a>`;
}

function summaryLoadHtml(load: SummaryLoad): string {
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
