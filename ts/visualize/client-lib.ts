/**
 * The viewer page's pure logic: state colours, the search and state filter, the topology signature, the reader's HTML,
 * the fragment of a repository, the start page's entries and the parse error notice.
 *
 * - A fragment `#/<encodeURIComponent(name)>` shows that repository, `#/` the start page; `repositoryOfFragment` and
 *   `repositoryFragment` are each other's inverse, so any name survives the way into the URL and back
 * - No DOM access: client.ts owns the DOM and canvas and calls in here; the tests run without a browser
 * - Text reaches the reader's HTML by two paths only: a note's description and an overview's text through the
 *   `MarkdownRenderer` the caller passes (marked followed by DOMPurify in the page), every other string through `escapeHtml`
 * - Imports only types (types.ts, ts/index.ts), so nothing of Node or Bun reaches the browser bundle
 * - Adapted from OpenWiki's src/visualize/client-lib.ts (MIT; licence text in ts/visualize/vendor/LICENSE.openwiki.txt)
 */
import type { FileState, KnownRepository, StaleReason } from "../index.ts";
import type { DirectoryNode, FileNode, MapGraph, MapNode } from "./types.ts";

/** The order of the index's groups and of the filter's toggles: what needs attention first. */
export const STATE_ORDER: readonly FileState[] = ["stale", "check", "unexplored", "current"];

/** One fixed colour per state, shared by the graph, the legend, the index and the reader. */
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

/** Markdown to HTML that is safe to insert: the page passes marked followed by DOMPurify.sanitize. */
export type MarkdownRenderer = (markdown: string) => string;

/** The search text and the states whose nodes show. */
export interface NodeFilter {
  query: string;
  states: ReadonlySet<FileState>;
}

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

/** `#RRGGBB` plus an alpha as `rgba(...)`, for the canvas. */
export function withAlpha(hexColor: string, alpha: number): string {
  const channel = (offset: number): number => parseInt(hexColor.slice(offset, offset + 2), 16);
  return `rgba(${channel(1)}, ${channel(3)}, ${channel(5)}, ${alpha})`;
}

/** Whether a node's path or summary contains the query (case-insensitive) and its state is chosen. */
export function matchesFilter(node: Pick<MapNode, "path" | "summary" | "state">, filter: NodeFilter): boolean {
  if (!filter.states.has(node.state)) return false;
  const query = filter.query.toLowerCase();
  if (query === "") return true;
  const isInPath = node.path.toLowerCase().includes(query);
  const isInSummary = node.summary !== null && node.summary.toLowerCase().includes(query);
  return isInPath || isInSummary;
}

/** The node ids and the edges with their kind; equal signatures let a reload keep the layout. */
export function topologySignature(graph: Pick<MapGraph, "nodes" | "edges">): string {
  const nodeIds = graph.nodes.map((node) => node.id).sort();
  const edges = graph.edges.map((edge) => JSON.stringify([edge.kind, edge.source, edge.target])).sort();
  return JSON.stringify([nodeIds, edges]);
}

/** The short name the graph draws beside a node: the last path segment, a directory with its "/". */
export function nodeLabel(node: MapNode): string {
  if (node.path === "") return node.id;
  const name = node.path.slice(node.path.lastIndexOf("/") + 1);
  return node.kind === "directory" ? `${name}/` : name;
}

/** The id of the directory directly holding a node; null for the root directory. */
export function parentIdOf(node: MapNode): string | null {
  if (node.path === "") return null;
  const lastSlash = node.path.lastIndexOf("/");
  return lastSlash === -1 ? "/" : `${node.path.slice(0, lastSlash)}/`;
}

/** Per directory id, the number of files anywhere below it. */
export function descendantFileCounts(nodes: readonly MapNode[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const node of nodes) {
    if (node.kind !== "file") continue;
    for (let path = node.path; ; ) {
      const lastSlash = path.lastIndexOf("/");
      const id = lastSlash === -1 ? "/" : `${path.slice(0, lastSlash)}/`;
      counts.set(id, (counts.get(id) ?? 0) + 1);
      if (lastSlash === -1) break;
      path = path.slice(0, lastSlash);
    }
  }
  return counts;
}

const FILE_RADIUS = { unknown: 4, min: 2.5, max: 14, perDoubling: 1.4, unitBytes: 512 };
const DIRECTORY_RADIUS = { min: 5, max: 16, perDoubling: 1.5 };

/**
 * A node's drawn radius: a file by its size, a directory by the files below it.
 * Logarithmic, so a lockfile or a generated bundle does not dwarf the rest: 1 KB ≈ 4.7, 10 KB ≈ 8.7, 100 KB ≈ 13.2.
 */
export function nodeRadius(node: MapNode, descendantFiles: number): number {
  if (node.kind === "directory") {
    return Math.min(DIRECTORY_RADIUS.max, DIRECTORY_RADIUS.min + DIRECTORY_RADIUS.perDoubling * Math.log2(1 + descendantFiles));
  }
  if (node.bytes === undefined) return FILE_RADIUS.unknown;
  const radius = FILE_RADIUS.min + FILE_RADIUS.perDoubling * Math.log2(1 + node.bytes / FILE_RADIUS.unitBytes);
  return Math.min(FILE_RADIUS.max, radius);
}

/** The reader's HTML of a node; `hasNode` decides whether a path becomes a link that selects its node. */
export function readerHtml(node: MapNode, renderMarkdown: MarkdownRenderer, hasNode: (id: string) => boolean): string {
  return node.kind === "file" ? fileReaderHtml(node, renderMarkdown, hasNode) : directoryReaderHtml(node, renderMarkdown, hasNode);
}

const FILE_STATE_REASONS: Readonly<Record<FileState, string>> = {
  stale: "The file's content changed since the note was written or confirmed.",
  check: "Imported files changed since the note was confirmed:",
  unexplored: "Neither note nor header comment.",
  current: "Nothing changed since the note was written or confirmed.",
};

const DIRECTORY_STATE_REASONS: Readonly<Record<FileState, string>> = {
  stale: "The directory changed since the overview was written:",
  check: "",
  unexplored: "No overview.",
  current: "Nothing changed since the overview was written.",
};

/** The lists of a note in the order the reader shows them, with their headings. */
const NOTE_LISTS: ReadonlyArray<[heading: string, key: "consumes" | "provides" | "invariants" | "state" | "facts"]> = [
  ["Consumes", "consumes"],
  ["Provides", "provides"],
  ["Invariants", "invariants"],
  ["State", "state"],
  ["Facts", "facts"],
];

function fileReaderHtml(node: FileNode, renderMarkdown: MarkdownRenderer, hasNode: (id: string) => boolean): string {
  const { status, note, imports, importedBy } = node.file;
  const changedImports = status.state === "check" ? linkList(status.changedImports, hasNode) : "";
  const summary = node.summary === null ? "" : `<p class="desc">${escapeHtml(node.summary)}</p>`;
  return (
    headingHtml("File", node.id) +
    stateLineHtml(node.state, FILE_STATE_REASONS[node.state]) +
    changedImports +
    summary +
    `<hr class="rule" />` +
    (note === null ? `<p class="no-note">This file has no note.</p>` : noteHtml(note, renderMarkdown)) +
    linkSection("Imports", imports, hasNode) +
    linkSection("Imported by", importedBy, hasNode)
  );
}

function noteHtml(note: NonNullable<FileNode["file"]["note"]>, renderMarkdown: MarkdownRenderer): string {
  const description = note.description === "" ? "" : `<div class="md">${renderMarkdown(note.description)}</div>`;
  const lists = NOTE_LISTS.filter(([, key]) => note[key].length > 0).map(
    ([heading, key]) => `<div class="section-head">${heading}</div><ul class="note-list">${note[key].map(listItemHtml).join("")}</ul>`,
  );
  return description + lists.join("") + authorHtml(note.author, note.time);
}

function directoryReaderHtml(node: DirectoryNode, renderMarkdown: MarkdownRenderer, hasNode: (id: string) => boolean): string {
  const { overview } = node.directory;
  const staleReasons =
    overview === null || overview.stale.length === 0
      ? ""
      : `<ul class="note-list">${overview.stale.map((reason) => staleReasonHtml(reason, hasNode)).join("")}</ul>`;
  const overviewHtml =
    overview === null ? "" : `<div class="md">${renderMarkdown(overview.text)}</div>` + authorHtml(overview.author, overview.time);
  return (
    headingHtml("Directory", node.id) +
    stateLineHtml(node.state, DIRECTORY_STATE_REASONS[node.state]) +
    staleReasons +
    `<hr class="rule" />` +
    overviewHtml
  );
}

/** A stale reason names a file, or a directory for the `child_` kinds. */
function staleReasonHtml(reason: StaleReason, hasNode: (id: string) => boolean): string {
  const isDirectoryReason = reason.kind.startsWith("child_");
  const directoryId = reason.path === "" ? "/" : `${reason.path}/`;
  const targetId = isDirectoryReason ? directoryId : reason.path;
  const kindText = reason.kind.replaceAll("_", " ");
  return `<li>${escapeHtml(kindText)}: ${nodeLinkHtml(targetId, hasNode)}</li>`;
}

function headingHtml(kind: string, id: string): string {
  return `<div class="eyebrow">${kind}</div><h1 class="doc-title">${escapeHtml(id)}</h1>`;
}

function stateLineHtml(state: FileState, reason: string): string {
  return `<div class="state-line"><span class="state-badge state-${state}">${STATE_LABELS[state]}</span>${escapeHtml(reason)}</div>`;
}

function authorHtml(author: { role: string; id: string }, time: string): string {
  return `<div class="meta">By ${escapeHtml(author.role)} ${escapeHtml(author.id)} · ${escapeHtml(time)}</div>`;
}

function listItemHtml(line: string): string {
  return `<li>${escapeHtml(line)}</li>`;
}

/** A chip that selects the node `id`, or its plain text when the document holds no such node. */
function nodeLinkHtml(id: string, hasNode: (id: string) => boolean): string {
  const text = escapeHtml(id);
  return hasNode(id) ? `<button class="chip" data-id="${text}">${text}</button>` : `<span class="chip missing">${text}</span>`;
}

function linkList(ids: readonly string[], hasNode: (id: string) => boolean): string {
  return `<div class="links">${ids.map((id) => nodeLinkHtml(id, hasNode)).join("")}</div>`;
}

function linkSection(heading: string, ids: readonly string[], hasNode: (id: string) => boolean): string {
  if (ids.length === 0) return "";
  return `<div class="section-head">${heading}</div>` + linkList(ids, hasNode);
}

// --- Start page and fragments ---------------------------------------------------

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
const REPOSITORY_FRAGMENT_PREFIX = "#/";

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

/** The fragment that shows a repository's graph. */
export function repositoryFragment(name: string): string {
  return REPOSITORY_FRAGMENT_PREFIX + encodeURIComponent(name);
}

/**
 * The repository a fragment shows, null for the start page.
 *
 * - `#/<name>`: that name; `#/` or any other fragment: the start page
 * - No fragment (`location.hash` is ""): `openRepository`, the static copy's choice
 * - A name that does not decode stays as written, so it fails as an unknown repository
 */
export function repositoryOfFragment(fragment: string, openRepository: string | null = null): string | null {
  if (fragment === "" || fragment === "#") return openRepository;
  if (!fragment.startsWith(REPOSITORY_FRAGMENT_PREFIX)) return null;
  const encodedName = fragment.slice(REPOSITORY_FRAGMENT_PREFIX.length);
  if (encodedName === "") return null;
  try {
    return decodeURIComponent(encodedName);
  } catch {
    return encodedName;
  }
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
