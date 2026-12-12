/**
 * Renders a directory page as compact markdown for agents (tool answers, contexts) and people (the CLI).
 *
 * - Consumes the Page of ts/types.ts and the note lines and state markers of ts/notes/render.ts; provides `renderPage`; pure, no I/O
 * - A noted file shows its note where a file without note shows its header comment; a file without note renders as before
 */

import { noteLines, stateMarker } from "../notes/render.ts";
import type { FileStatus } from "../notes/types.ts";
import type { Overview, Page, PageChild, PageFile, StaleReason } from "../types.ts";

const ROOT_TITLE = "(repository root)";
const SEPARATOR = " — ";
const HEADER_INDENT = "  ";

const STALE_REASON_WORDS: Record<StaleReason["kind"], string> = {
  file_added: "file added",
  file_removed: "file removed",
  header_changed: "header changed",
  child_added: "directory added",
  child_removed: "directory removed",
  child_overview_replaced: "directory overview replaced",
};

function renderOverview(overview: Overview | null): string {
  if (overview === null) return "## Overview\nNone written yet; a first write names no base.";
  const { version, author, time, stale, text } = overview;
  const versionLine = `Version \`${version}\` by ${author.role} ${author.id} at ${time}`;
  const staleLines = stale.map((reason) => `- ${STALE_REASON_WORDS[reason.kind]}: ${reason.path}`);
  const staleMark = stale.length === 0 ? [] : ["Stale:", ...staleLines];
  return ["## Overview", versionLine, ...staleMark, "", text].join("\n");
}

function indented(lines: string[]): string[] {
  return lines.map((line) => (line === "" ? "" : `${HEADER_INDENT}${line}`));
}

/** The path line of a noted file: its state marker and, for check, the changed imports; a current one its path alone. */
function notedPathLine(path: string, status: FileStatus): string {
  const marker = stateMarker(status);
  if (marker === "") return `- ${path}`;
  const changedImports = status.state === "check" ? ` changed imports: ${status.changedImports.join(", ")}` : "";
  return `- ${path}${SEPARATOR}${marker}${changedImports}`;
}

function renderFile(file: PageFile): string {
  if (file.note !== undefined && file.noteStatus !== undefined) {
    return [notedPathLine(file.path, file.noteStatus), ...indented(noteLines(file.note))].join("\n");
  }
  const pathLine = `- ${file.path}`;
  if (file.header === null) return pathLine;
  return [pathLine, ...indented(file.header.split("\n"))].join("\n");
}

function renderChild(child: PageChild): string {
  const name = `${child.path}/`;
  return child.overviewLine === null ? `- ${name}` : `- ${name}${SEPARATOR}${child.overviewLine}`;
}

/** The page as markdown: title, overview, files with headers, child directories; empty sections left out. */
export function renderPage(page: Page): string {
  const title = `# ${page.directory === "" ? ROOT_TITLE : `${page.directory}/`}`;
  const sections = [title, renderOverview(page.overview)];
  if (page.files.length > 0) sections.push(["## Files", ...page.files.map(renderFile)].join("\n"));
  if (page.children.length > 0) sections.push(["## Directories", ...page.children.map(renderChild)].join("\n"));
  return `${sections.join("\n\n")}\n`;
}
