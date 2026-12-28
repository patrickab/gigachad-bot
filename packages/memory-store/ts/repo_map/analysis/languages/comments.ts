/** Turns the doc comments above a definition into its documentation, comment markers stripped. */

/**
 * Reads a `/**` block if the last comment is one, else the trailing run of line comments starting with a marker.
 *
 * @param lineMarkers e.g. "//"
 */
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
    return textWithoutOuterBlankLines(dedentedLines(lineTexts));
  };
}

function blockText(block: string): string {
  const lines = block
    .split("\n")
    .map((line) => line.trimStart().replace(/^\/\*\* ?/, "").replace(/\*\/\s*$/, "").replace(/^\s*\* ?/, ""));
  return textWithoutOuterBlankLines(dedentedLines(lines));
}

/** `lines` without trailing whitespace and without the indentation its non-blank lines share. */
export function dedentedLines(lines: readonly string[]): string[] {
  const trimmedLines = lines.map((line) => line.trimEnd());
  const indentations = trimmedLines.filter((line) => line !== "").map((line) => line.length - line.trimStart().length);
  const commonIndentation = Math.min(...indentations);
  return trimmedLines.map((line) => line.slice(commonIndentation));
}

export function textWithoutOuterBlankLines(lines: readonly string[]): string {
  return lines.join("\n").replace(/^\n+|\n+$/g, "");
}
