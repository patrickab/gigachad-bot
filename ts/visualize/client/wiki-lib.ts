/**
 * The wiki panel's pure logic: the HTML of a node's page (contract explorer-api `NodePage`) and of the stand-in the
 * panel shows from the graph node while that page loads or after its load failed.
 *
 * - Text reaches the HTML by two paths only: a note's description and an overview's text through the
 *   `MarkdownRenderer` the caller passes (marked followed by DOMPurify in the page), every other string through
 *   `escapeHtml`; a one-line string may carry `code` spans, which become `<code>` only after escaping
 * - A path becomes a `[data-id]` link exactly when `nodeById` knows its graph node id (a directory's id ends with "/",
 *   the root is "/"); inline code naming a node, in rendered markdown too, becomes such a link; wiki.ts turns a click
 *   on it into a selection
 * - Both the page and the stand-in are built from the same section functions, so the content has one implementation
 * - No DOM access; imports only types and client-lib.ts, so tests run without a browser
 */
import type { DirectoryFull, FileInterface, FileState, FileStatus, FileView, NoteRead, Overview, StaleReason } from "../../index.ts";
import { ROOT_ID, STATE_LABELS, escapeHtml, parentId } from "../client-lib.ts";
import type { DirectoryNode, FileNode, MapNode, NodePage } from "../types.ts";

/** Markdown to HTML that is safe to insert: the page passes marked followed by DOMPurify.sanitize. */
export type MarkdownRenderer = (markdown: string) => string;

/** What the page HTML needs besides the page: the markdown renderer and the graph's nodes, which decide the links. */
export interface PageContext {
  renderMarkdown: MarkdownRenderer;
  nodeById(id: string): MapNode | undefined;
}

/** Why the stand-in shows instead of the page: its load still runs, or it failed with this message. */
export type PagePending = { kind: "loading" } | { kind: "failed"; message: string };

export const EMPTY_PAGE_HTML = `<div class="empty">Select a file or directory in the tree, on the canvas or with Ctrl+K to read its page.</div>`;

/** The graph node id of a directory path; "" is the root "/". */
function directoryId(path: string): string {
  return path === "" ? ROOT_ID : `${path}/`;
}

/** The page HTML of a node as the store answered it at detail full. */
export function pageHtml(page: NodePage, context: PageContext): string {
  return page.kind === "file" ? filePageHtml(page.path, page.full, page.interfaces, context) : directoryPageHtml(page, context);
}

/** The stand-in for a node's page from what its graph node holds, with a line saying the page loads or why it failed. */
export function pendingPageHtml(node: MapNode, pending: PagePending, context: PageContext): string {
  const pendingLine =
    pending.kind === "loading"
      ? `<p class="page-pending">Loading the page…</p>`
      : `<p class="page-pending failed">The page could not be loaded: ${escapeHtml(pending.message)}</p>`;
  return node.kind === "file" ? pendingFileHtml(node, pendingLine, context) : pendingDirectoryHtml(node, pendingLine, context);
}

function pendingFileHtml(node: FileNode, pendingLine: string, context: PageContext): string {
  const { file } = node;
  const base = parentDirectory(file.path);
  return (
    fileHeadHtml(file.path, file.status, file.carriedFrom, context) +
    fileNoteHtml(file, context) +
    pendingLine +
    pathSection("Imports", file.imports, base, context) +
    pathSection("Imported by", file.importedBy, base, context)
  );
}

function pendingDirectoryHtml(node: DirectoryNode, pendingLine: string, context: PageContext): string {
  const { path, overview } = node.directory;
  return directoryHeadHtml(path, node.state, overview, context) + overviewHtml(overview, path, context) + pendingLine;
}

function filePageHtml(path: string, read: NoteRead | undefined, interfaces: FileInterface[] | undefined, context: PageContext): string {
  if (read === undefined) throw new Error(`The page of ${path} holds no full read: it was not read at detail full.`);
  const base = parentDirectory(path);
  return (
    fileHeadHtml(path, read.status, read.carriedFrom, context) +
    fileNoteHtml(read, context) +
    pathSection("Imports", read.imports, base, context) +
    pathSection("Imported by", read.importedBy, base, context) +
    interfacesHtml(interfaces ?? [], false, base, context)
  );
}

function directoryPageHtml(page: Extract<NodePage, { kind: "directory" }>, context: PageContext): string {
  const full: DirectoryFull | undefined = page.full;
  if (full === undefined) throw new Error(`The page of ${directoryId(page.path)} holds no full view: it was not read at detail full.`);
  return (
    directoryHeadHtml(page.path, page.state, full.overview, context) +
    overviewHtml(full.overview, page.path, context) +
    childrenHtml(page.path, full, context) +
    entryPointsHtml(page.path, full, context) +
    directoryLinksSection("Imports from", full.importsFrom, context) +
    directoryLinksSection("Imported by", full.importedBy, context) +
    interfacesHtml(page.interfaces ?? [], true, page.path, context)
  );
}

// ---- Heads: kind, path, place and state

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

function fileHeadHtml(path: string, status: FileStatus, carriedFrom: string | undefined, context: PageContext): string {
  const directory = parentDirectory(path);
  const place = `<div class="page-place">In ${pathLinkHtml(directoryId(directory), context)}</div>`;
  const changedImports = status.state === "check" ? `<ul class="path-list">${status.changedImports.map((id) => pathRowHtml(id, directory, context)).join("")}</ul>` : "";
  const carried =
    carriedFrom === undefined ? "" : `<p class="page-pending">The note follows this file from ${escapeHtml(carriedFrom)}.</p>`;
  return (
    titleHtml("File", path) + place + stateLineHtml(status.state, FILE_STATE_REASONS[status.state]) + changedImports + carried
  );
}

function directoryHeadHtml(path: string, state: FileState, overview: Overview | null, context: PageContext): string {
  const parent = path === "" ? "" : `<div class="page-place">In ${pathLinkHtml(directoryId(parentDirectory(path)), context)}</div>`;
  const staleReasons = overview === null || overview.stale.length === 0 ? "" : staleReasonsHtml(overview.stale, path, context);
  return titleHtml("Directory", directoryId(path)) + parent + stateLineHtml(state, DIRECTORY_STATE_REASONS[state]) + staleReasons;
}

function titleHtml(kind: string, id: string): string {
  return `<div class="page-kind">${kind}</div><h1 class="page-title">${escapeHtml(id)}</h1>`;
}

function stateLineHtml(state: FileState, reason: string): string {
  return `<div class="page-state"><span class="state-badge state-${state}">${STATE_LABELS[state]}</span>${escapeHtml(reason)}</div>`;
}

/** A stale reason names a file, or a directory for the `child_` kinds. */
function staleReasonsHtml(reasons: readonly StaleReason[], directory: string, context: PageContext): string {
  const rows = reasons.map((reason) => {
    const isDirectoryReason = reason.kind.startsWith("child_");
    const targetId = isDirectoryReason ? directoryId(reason.path) : reason.path;
    const kindText = reason.kind.replaceAll("_", " ");
    const label = relativeLabel(targetId, directory);
    return `<li><span class="reason-kind">${escapeHtml(kindText)}</span>${pathLinkHtml(targetId, context, label)}</li>`;
  });
  return `<ul class="stale-reasons">${rows.join("")}</ul>`;
}

// ---- Note and overview

/** The note's lists in the order the page shows them, with their headings. */
const NOTE_LISTS: ReadonlyArray<[heading: string, key: "consumes" | "provides" | "invariants" | "state" | "facts"]> = [
  ["Consumes", "consumes"],
  ["Provides", "provides"],
  ["Invariants", "invariants"],
  ["State", "state"],
  ["Facts", "facts"],
];

/** The note, else the header comment's line, else that the file is unexplored. */
function fileNoteHtml(file: FileView, context: PageContext): string {
  const base = parentDirectory(file.path);
  const { note } = file;
  if (note === null && file.summary !== null) {
    return sectionHtml("Header comment", `<p class="page-lead">${inlineHtml(file.summary, base, context)}</p><p class="page-muted">This file has no note.</p>`);
  }
  if (note === null) return sectionHtml("Note", `<p class="page-muted">This file has no note and no header comment.</p>`);
  const entry = note.entry === undefined ? "" : `<p class="page-entry"><span class="entry-label">Entry</span>${inlineHtml(note.entry, base, context)}</p>`;
  const description = note.description === "" ? "" : markdownHtml(note.description, base, context);
  const lists = NOTE_LISTS.filter(([, key]) => note[key].length > 0).map(
    ([heading, key]) => `<h3 class="note-list-head">${heading}</h3><ul class="note-list">${note[key].map((line) => `<li>${inlineHtml(line, base, context)}</li>`).join("")}</ul>`,
  );
  const body = `<p class="page-lead">${inlineHtml(note.summary, base, context)}</p>` + entry + description + lists.join("");
  return sectionHtml("Note", body + authorHtml(note.author, note.time));
}

function overviewHtml(overview: Overview | null, directory: string, context: PageContext): string {
  if (overview === null) return sectionHtml("Overview", `<p class="page-muted">This directory has no overview.</p>`);
  return sectionHtml("Overview", markdownHtml(overview.text, directory, context) + authorHtml(overview.author, overview.time));
}

function authorHtml(author: { role: string; id: string }, time: string): string {
  return `<div class="page-author">By ${escapeHtml(author.role)} ${escapeHtml(author.id)} · ${escapeHtml(time)}</div>`;
}

// ---- A directory's children and neighbours

function childrenHtml(directory: string, full: DirectoryFull, context: PageContext): string {
  const subdirectoryRows = full.subdirectories.map((child) =>
    entryRowHtml(directoryId(child.path), child.state, child.summary, directory, context),
  );
  const fileRows = full.files.map((file) => entryRowHtml(file.path, file.status.state, file.summary, directory, context));
  return listSection("Directories", subdirectoryRows) + listSection("Files", fileRows);
}

function entryPointsHtml(directory: string, full: DirectoryFull, context: PageContext): string {
  const entryByPath = new Map(full.files.map((file) => [file.path, file.entry ?? null]));
  const rows = full.entryPoints.map((path) => {
    const node = context.nodeById(path);
    return entryRowHtml(path, node?.state ?? null, entryByPath.get(path) ?? null, directory, context);
  });
  return listSection("Entry points", rows);
}

function directoryLinksSection(heading: string, directories: readonly string[], context: PageContext): string {
  return pathSection(heading, directories.map(directoryId), null, context);
}

/** A list of graph ids, each with the state and summary its graph node holds. */
function pathSection(heading: string, ids: readonly string[], base: string | null, context: PageContext): string {
  return listSection(heading, ids.map((id) => pathRowHtml(id, base, context)));
}

function pathRowHtml(id: string, base: string | null, context: PageContext): string {
  const node = context.nodeById(id);
  return entryRowHtml(id, node?.state ?? null, node?.summary ?? null, base, context);
}

/** One entry: state marker, path link (relative to `base` when inside it) and its one line. */
function entryRowHtml(id: string, state: FileState | null, line: string | null, base: string | null, context: PageContext): string {
  const label = base === null ? id : relativeLabel(id, base);
  const lineHtml = line === null ? "" : `<span class="entry-line">${inlineHtml(line, base ?? "", context)}</span>`;
  return `<li class="entry">${stateMarkerHtml(state, id.endsWith("/"))}${pathLinkHtml(id, context, label)}${lineHtml}</li>`;
}

/**
 * A dot in the state's colour for entries needing attention; current and unknown entries keep an empty slot.
 * A directory's dot is square, as in the tree and the palette.
 */
function stateMarkerHtml(state: FileState | null, isDirectory: boolean): string {
  if (state === null || state === "current") return `<span class="state-dot"></span>`;
  const kindClass = isDirectory ? " directory" : "";
  return `<span class="state-dot state-${state}${kindClass}" title="${STATE_LABELS[state]}"></span>`;
}

// ---- Interfaces

function interfacesHtml(rows: readonly FileInterface[], isDirectoryPage: boolean, base: string, context: PageContext): string {
  if (rows.length === 0) return "";
  const items = rows.map((row) => interfaceHtml(row, isDirectoryPage, base, context)).join("");
  return sectionHtml(`Interfaces <span class="section-count">${rows.length}</span>`, `<div class="interfaces">${items}</div>`);
}

/** One row, folded to name, kind, description and counts; open it for signature, location and importers. */
function interfaceHtml(row: FileInterface, isDirectoryPage: boolean, base: string, context: PageContext): string {
  const importerCount = row.importedBy.length;
  const counts = importerCount === 0 ? "not imported" : `${importerCount} ${importerCount === 1 ? "importer" : "importers"} · ${row.useCount} ${row.useCount === 1 ? "use" : "uses"}`;
  const pathHint = isDirectoryPage ? `<span class="interface-path">${escapeHtml(relativeLabel(row.path, base))}</span>` : "";
  const description = row.description === "" ? "" : `<span class="interface-description">${inlineHtml(row.description, base, context)}</span>`;
  const summary =
    `<summary><span class="interface-title"><code class="interface-name">${escapeHtml(row.name)}</code>` +
    `<span class="interface-kind">${escapeHtml(row.kind)}</span>${pathHint}<span class="interface-counts">${counts}</span></span>${description}</summary>`;
  const signature = row.signature === "" ? "" : `<pre class="interface-signature"><code>${escapeHtml(row.signature)}</code></pre>`;
  const body = signature + interfaceLocationHtml(row, context) + importersHtml(row, base, context);
  return `<details class="interface">${summary}<div class="interface-body">${body}</div></details>`;
}

function interfaceLocationHtml(row: FileInterface, context: PageContext): string {
  const lines = row.line === null ? "" : row.endLine === null || row.endLine === row.line ? `:${row.line}` : `:${row.line}–${row.endLine}`;
  const location = `${pathLinkHtml(row.path, context)}<span class="interface-lines">${lines}</span>`;
  const definedAs = row.definedAs === undefined ? "" : ` as <code>${escapeHtml(row.definedAs)}</code>`;
  const definedIn = row.definedIn === undefined ? "" : ` · defined in ${pathLinkHtml(row.definedIn, context)}${definedAs}`;
  return `<div class="interface-location">${location}${definedIn}</div>`;
}

function importersHtml(row: FileInterface, base: string, context: PageContext): string {
  if (row.importedBy.length === 0) return "";
  const items = row.importedBy.map((importer) => {
    const uses = row.useCountByImporter[importer] ?? 0;
    return `<li>${pathLinkHtml(importer, context, relativeLabel(importer, base))}<span class="importer-uses">${uses}</span></li>`;
  });
  return `<ul class="importers">${items.join("")}</ul>`;
}

// ---- Links, inline code and markdown

/** A link that selects the node `id`, or its plain text when the graph holds no such node. */
function pathLinkHtml(id: string, context: PageContext, label: string = id): string {
  const text = escapeHtml(label);
  if (context.nodeById(id) === undefined) return `<span class="path-text">${text}</span>`;
  return `<button type="button" class="path-link" data-id="${escapeHtml(id)}" title="${escapeHtml(id)}">${text}</button>`;
}

/** A one-line string escaped, its `code` spans as `<code>` and those naming a node as links. */
function inlineHtml(line: string, base: string, context: PageContext): string {
  const withCode = escapeHtml(line).replace(/`([^`]+)`/g, "<code>$1</code>");
  return linkInlineCode(withCode, base, context);
}

function markdownHtml(markdown: string, base: string, context: PageContext): string {
  return `<div class="markdown">${linkInlineCode(context.renderMarkdown(markdown), base, context)}</div>`;
}

const HTML_ENTITIES: Record<string, string> = { "&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'" };

/** Wraps every inline `<code>` (not a code block's, nor one inside a link) naming a graph node into a link to it. */
function linkInlineCode(html: string, base: string, context: PageContext): string {
  const codeOrLink = /(<a\b[^>]*>[\s\S]*?<\/a>)|(<pre[^>]*>\s*)?<code>([^<]*)<\/code>/g;
  return html.replace(codeOrLink, (match, link: string | undefined, blockStart: string | undefined, escapedText: string) => {
    if (link !== undefined || blockStart !== undefined) return match;
    const text = escapedText.replace(/&(amp|lt|gt|quot|#39);/g, (entity) => HTML_ENTITIES[entity] ?? entity);
    const id = resolveCodePath(text, base, context);
    if (id === null) return match;
    return `<button type="button" class="path-link code-link" data-id="${escapeHtml(id)}" title="${escapeHtml(id)}">${match}</button>`;
  });
}

/** The node id a code span names: relative to `base` first, else from the root, each also as a directory; null when none. */
function resolveCodePath(text: string, base: string, context: PageContext): string | null {
  const path = text.startsWith("./") ? text.slice(2) : text;
  if (path === "" || path === "/" || /\s/.test(path)) return null;
  const relative = base === "" ? path : `${base}/${path}`;
  const candidates = [relative, `${relative}/`, path, `${path}/`].map((candidate) => candidate.replace(/\/\/$/, "/"));
  return candidates.find((candidate) => context.nodeById(candidate) !== undefined) ?? null;
}

// ---- Small shapes

function sectionHtml(headingHtml: string, bodyHtml: string): string {
  return `<section class="page-section"><h2 class="section-head">${headingHtml}</h2>${bodyHtml}</section>`;
}

function listSection(heading: string, rowsHtml: readonly string[]): string {
  if (rowsHtml.length === 0) return "";
  return sectionHtml(`${heading} <span class="section-count">${rowsHtml.length}</span>`, `<ul class="path-list">${rowsHtml.join("")}</ul>`);
}

/** The directory holding `path` ("" for the root's own entries). */
function parentDirectory(path: string): string {
  const id = parentId(path);
  return id === null || id === ROOT_ID ? "" : id.slice(0, -1);
}

/** A node id shown relative to the directory `base` when it lies inside it, else whole. */
function relativeLabel(id: string, base: string): string {
  if (base === "" || !id.startsWith(`${base}/`) || id === `${base}/`) return id;
  return id.slice(base.length + 1);
}
