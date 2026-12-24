/**
 * Renders a directory's overview as compact markdown: the answer of a writer whose base version is outdated.
 *
 * - Consumes the overview of a Page of ts/types.ts; provides `renderPage`; pure, no I/O
 * - The page's files and child directories are not shown; the views (ts/views/render.ts) render those
 */

import type { Overview, Page, StaleReason } from "../types.ts";

const ROOT_TITLE = "(repository root)";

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

/** The page's title and overview as markdown. */
export function renderPage({ directory, overview }: Pick<Page, "directory" | "overview">): string {
  const title = `# ${directory === "" ? ROOT_TITLE : `${directory}/`}`;
  return `${title}\n\n${renderOverview(overview)}\n`;
}
