/**
 * The documentation of units whose doc comment is a `/** … *\/` block or a run of line comments directly above a
 * definition (rust.ts, typescript.ts); the `documentation` field of ./unit.ts.
 *
 * - The generic layer (ts/analysis/extract.ts) passes the comments directly above, in file order; the last one decides:
 *   a `/**` block alone, else the trailing run of comments starting with one of the line markers
 * - Markers are stripped (a line marker with one space after it), the indentation all lines share is removed, leading
 *   and trailing blank lines dropped; a plain `/*` block or any other comment gives ""
 */

/** The documentation function of a unit whose line comments start with one of `lineMarkers` (e.g. "//", "#"). */
export function commentDocumentation(lineMarkers: readonly string[]): (commentTexts: readonly string[]) => string {
  const markersLongestFirst = [...lineMarkers].sort((a, b) => b.length - a.length);
  const lineMarkerOf = (text: string): string | undefined => markersLongestFirst.find((marker) => text.startsWith(marker));
  return (commentTexts) => {
    const lastComment = commentTexts.at(-1);
    if (lastComment === undefined) return "";
    if (lastComment.startsWith("/**")) return blockText(lastComment);
    const lineTexts: string[] = [];
    for (const text of [...commentTexts].reverse()) {
      const marker = lineMarkerOf(text);
      if (marker === undefined) break;
      lineTexts.unshift(text.slice(marker.length).replace(/^ /, ""));
    }
    return dedentedText(lineTexts);
  };
}

/** A `/** … *\/` block without its opening, closing and leading `*` markers. */
function blockText(block: string): string {
  const lines = block
    .split("\n")
    .map((line) => line.trimStart().replace(/^\/\*\* ?/, "").replace(/\*\/\s*$/, "").replace(/^\s*\* ?/, ""));
  return dedentedText(lines);
}

/** The lines without trailing spaces, without the indentation all non-blank lines share, without leading and trailing blank lines. */
function dedentedText(lines: readonly string[]): string {
  const trimmedLines = lines.map((line) => line.trimEnd());
  const indentations = trimmedLines.filter((line) => line !== "").map((line) => line.length - line.trimStart().length);
  const commonIndentation = Math.min(...indentations);
  return trimmedLines
    .map((line) => line.slice(commonIndentation))
    .join("\n")
    .replace(/^\n+|\n+$/g, "");
}
