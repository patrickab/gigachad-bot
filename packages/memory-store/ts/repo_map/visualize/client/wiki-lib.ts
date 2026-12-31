/**
 * Builds the HTML of a node's page and of its stand-in while the page loads or after its load failed. Every string is
 * escaped, except markdown, which the caller's renderer must make safe.
 */
import type { FileInterface, FileState, FileStatus, FileView, NoteRead, Overview, StaleReason } from "../../index.ts";
import { NOTE_LISTS } from "../../notes/render.ts";
import { isBelow, parentDirectoryOf, ROOT_DIRECTORY } from "../../paths.ts";
import { STATE_LABELS, directoryId, escapeHtml } from "frontend/repo-map/nodes";
import type { DirectoryPage, DirectoryPageFull, MapNode, NodePage } from "../types.ts";

/** Markdown to HTML that is safe to insert: the page passes marked followed by DOMPurify.sanitize. */
export type MarkdownRenderer = (markdown: string) => string;

/** Exactly the paths `nodeById` knows become links. */
export interface PageContext {
  renderMarkdown: MarkdownRenderer;
  nodeById(id: string): MapNode | undefined;
}

export type PagePending = { kind: "loading" } | { kind: "failed"; message: string };

export const EMPTY_PAGE_HTML = `<div class="empty">Select a file or directory in the tree, on the canvas or with Ctrl+K to read its page.</div>`;

export function pageHtml(page: NodePage, context: PageContext): string {
  return page.kind === "file" ? filePageHtml(page.path, page.full, page.interfaces, context) : directoryPageHtml(page, context);
}

/** The stand-in: what the graph node tells, and that the page loads or why it failed. */
export function pendingPageHtml(node: MapNode, pending: PagePending, context: PageContext): string {
  const pendingLine =
    pending.kind === "loading"
      ? `<p class="page-pending">Loading the page…</p>`
      : `<p class="page-pending failed">The page could not be loaded: ${escapeHtml(pending.message)}</p>`;
  const isFile = node.kind === "file";
  const head = titleHtml(isFile ? "File" : "Directory", node.id) + placeHtml(node.path, context) + stateLineHtml(node.state, "");
  const base = isFile ? parentDirectoryOf(node.path) : node.path;
  const summary = node.summary === null ? "" : `<p class="page-lead">${inlineHtml(node.summary, base, context)}</p>`;
  return head + summary + pendingLine;
}

function filePageHtml(path: string, read: NoteRead | undefined, interfaces: FileInterface[] | undefined, context: PageContext): string {
  if (read === undefined) throw new Error(`The page of ${path} holds no full read: it was not read at detail full.`);
  const base = parentDirectoryOf(path);
  return (
    fileHeadHtml(path, read.status, read.carriedFrom, context) +
    fileNoteHtml(read, context) +
    pathSection("Imports", read.imports, base, context) +
    pathSection("Imported by", read.importedBy, base, context) +
    interfacesHtml(interfaces ?? [], false, base, context)
  );
}

function directoryPageHtml(page: DirectoryPage, context: PageContext): string {
  const { full } = page;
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

const FILE_STATE_REASONS: Readonly<Record<FileState, string>> = {
  stale: "The note was written for other code than this file holds: an earlier state or another branch.",
  check: "Imported files changed since the note was confirmed:",
  unexplored: "Neither note nor header comment.",
  current: "Nothing changed since the note was written or confirmed.",
};

const DIRECTORY_STATE_REASONS: Readonly<Record<FileState, string>> = {
  stale: "The overview was written for other code (an earlier state or another branch). This tree differs from it in:",
  check: "",
  unexplored: "No overview.",
  current: "File names, header comments and child overviews match those the overview was written for.",
};

function fileHeadHtml(path: string, status: FileStatus, carriedFrom: string | undefined, context: PageContext): string {
  const directory = parentDirectoryOf(path);
  const changedImports = status.state === "check" ? `<ul class="path-list">${status.changedImports.map((id) => pathRowHtml(id, directory, context)).join("")}</ul>` : "";
  const carried = carriedHtml("The note follows this file", carriedFrom);
  return (
    titleHtml("File", path) + placeHtml(path, context) + stateLineHtml(status.state, FILE_STATE_REASONS[status.state]) + changedImports + carried
  );
}

function directoryHeadHtml(path: string, state: FileState, overview: Overview | null, context: PageContext): string {
  const staleReasons = overview === null || overview.stale.length === 0 ? "" : staleReasonsHtml(overview.stale, path, context);
  const carried = carriedHtml("The overview follows this directory", overview?.carriedFrom);
  return titleHtml("Directory", directoryId(path)) + placeHtml(path, context) + stateLineHtml(state, DIRECTORY_STATE_REASONS[state]) + staleReasons + carried;
}

/** Says from which earlier path a text is shown; nothing for a text of the path itself. */
function carriedHtml(claim: string, carriedFrom: string | undefined): string {
  return carriedFrom === undefined ? "" : `<p class="page-pending">${claim} from ${escapeHtml(carriedFrom)}.</p>`;
}

function placeHtml(path: string, context: PageContext): string {
  return path === ROOT_DIRECTORY ? "" : `<div class="page-place">In ${pathLinkHtml(directoryId(parentDirectoryOf(path)), context)}</div>`;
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

function fileNoteHtml(file: FileView, context: PageContext): string {
  const base = parentDirectoryOf(file.path);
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

function childrenHtml(directory: string, full: DirectoryPageFull, context: PageContext): string {
  const subdirectoryRows = full.subdirectories.map((child) =>
    entryRowHtml(directoryId(child.path), child.state, child.summary, directory, context),
  );
  const fileRows = full.files.map((file) => entryRowHtml(file.path, file.status.state, file.summary, directory, context));
  return listSection("Directories", subdirectoryRows) + listSection("Files", fileRows);
}

function entryPointsHtml(directory: string, full: DirectoryPageFull, context: PageContext): string {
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

function pathSection(heading: string, ids: readonly string[], base: string | null, context: PageContext): string {
  return listSection(heading, ids.map((id) => pathRowHtml(id, base, context)));
}

function pathRowHtml(id: string, base: string | null, context: PageContext): string {
  const node = context.nodeById(id);
  return entryRowHtml(id, node?.state ?? null, node?.summary ?? null, base, context);
}

/** `id` is shown relative to `base` when it lies inside it. */
function entryRowHtml(id: string, state: FileState | null, line: string | null, base: string | null, context: PageContext): string {
  const label = base === null ? id : relativeLabel(id, base);
  const lineHtml = line === null ? "" : `<span class="entry-line">${inlineHtml(line, base ?? "", context)}</span>`;
  return `<li class="entry">${stateMarkerHtml(state, id.endsWith("/"))}${pathLinkHtml(id, context, label)}${lineHtml}</li>`;
}

/** Only entries needing attention get a dot; the others keep an empty slot. */
function stateMarkerHtml(state: FileState | null, isDirectory: boolean): string {
  if (state === null || state === "current") return `<span class="state-dot"></span>`;
  const kindClass = isDirectory ? " directory" : "";
  return `<span class="state-dot state-${state}${kindClass}" title="${STATE_LABELS[state]}"></span>`;
}

function interfacesHtml(rows: readonly FileInterface[], isDirectoryPage: boolean, base: string, context: PageContext): string {
  if (rows.length === 0) return "";
  const items = rows.map((row) => interfaceHtml(row, isDirectoryPage, base, context)).join("");
  return sectionHtml(`Interfaces <span class="section-count">${rows.length}</span>`, `<div class="interfaces">${items}</div>`);
}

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

/** Plain text when the graph holds no such node. */
function pathLinkHtml(id: string, context: PageContext, label: string = id): string {
  const text = escapeHtml(label);
  if (context.nodeById(id) === undefined) return `<span class="path-text">${text}</span>`;
  return `<button type="button" class="path-link" data-id="${escapeHtml(id)}" title="${escapeHtml(id)}">${text}</button>`;
}

/** `code` spans become `<code>`, and those naming a node links; escaping comes first, so a line adds no other markup. */
function inlineHtml(line: string, base: string, context: PageContext): string {
  const withCode = escapeHtml(line).replace(/`([^`]+)`/g, "<code>$1</code>");
  return linkInlineCode(withCode, base, context);
}

function markdownHtml(markdown: string, base: string, context: PageContext): string {
  return `<div class="markdown">${linkInlineCode(context.renderMarkdown(markdown), base, context)}</div>`;
}

const HTML_ENTITIES: Record<string, string> = { "&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'" };

/** Links every inline `<code>` naming a graph node, but none of a code block or inside a link. */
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
  const relative = base === ROOT_DIRECTORY ? path : `${base}/${path}`;
  const candidates = [relative, `${relative}/`, path, `${path}/`].map((candidate) => candidate.replace(/\/\/$/, "/"));
  return candidates.find((candidate) => context.nodeById(candidate) !== undefined) ?? null;
}

function sectionHtml(headingHtml: string, bodyHtml: string): string {
  return `<section class="page-section"><h2 class="section-head">${headingHtml}</h2>${bodyHtml}</section>`;
}

function listSection(heading: string, rowsHtml: readonly string[]): string {
  if (rowsHtml.length === 0) return "";
  return sectionHtml(`${heading} <span class="section-count">${rowsHtml.length}</span>`, `<ul class="path-list">${rowsHtml.join("")}</ul>`);
}

function relativeLabel(id: string, base: string): string {
  if (base === ROOT_DIRECTORY || !isBelow(base, id) || id === `${base}/`) return id;
  return id.slice(base.length + 1);
}
