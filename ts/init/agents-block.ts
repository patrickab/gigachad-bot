/**
 * Computes the next text of an AGENTS.md holding, refreshing or losing repo-map's marker-delimited block.
 *
 * - Pure, no I/O: `repo-map init` (ts/init) supplies the body and reads and writes the file
 * - Every byte outside the block stays when the block is replaced; appending and removing only normalise
 *   the blank lines around it
 * - Malformed markers throw before anything is computed, so the caller writes nothing
 * - Idempotent: applying the same body to the result gives the result
 */

export const AGENTS_BLOCK_START = "<!-- repo-map:start -->";
export const AGENTS_BLOCK_END = "<!-- repo-map:end -->";

const LEADING_BLANK_LINES = /^\s*\n/;

/** `agentsText` with repo-map's block holding `body`; null = without the block. Throws an Error on malformed markers. */
export function withAgentsBlock(agentsText: string, body: string | null): string {
  const blockRange = findBlockRange(agentsText);
  if (blockRange === null) {
    return body === null ? agentsText : appendBlock(agentsText, renderBlock(body));
  }
  const textBefore = agentsText.slice(0, blockRange.start);
  const textAfter = agentsText.slice(blockRange.end);
  if (body === null) return joinWithoutBlock(textBefore, textAfter);
  return textBefore + renderBlock(body) + textAfter;
}

interface BlockRange {
  start: number;
  /** Index just past the end marker. */
  end: number;
}

function findBlockRange(agentsText: string): BlockRange | null {
  const startMarkerCount = countOccurrences(agentsText, AGENTS_BLOCK_START);
  const endMarkerCount = countOccurrences(agentsText, AGENTS_BLOCK_END);
  if (startMarkerCount === 0 && endMarkerCount === 0) return null;
  if (startMarkerCount !== 1 || endMarkerCount !== 1) {
    throw new Error(
      `AGENTS.md needs exactly one "${AGENTS_BLOCK_START}" followed by one "${AGENTS_BLOCK_END}", ` +
        `found ${startMarkerCount} start and ${endMarkerCount} end markers`,
    );
  }
  const start = agentsText.indexOf(AGENTS_BLOCK_START);
  const endMarkerIndex = agentsText.indexOf(AGENTS_BLOCK_END);
  if (endMarkerIndex < start) {
    throw new Error(`AGENTS.md has "${AGENTS_BLOCK_END}" before "${AGENTS_BLOCK_START}"`);
  }
  return { start, end: endMarkerIndex + AGENTS_BLOCK_END.length };
}

function countOccurrences(text: string, marker: string): number {
  return text.split(marker).length - 1;
}

function renderBlock(body: string): string {
  return `${AGENTS_BLOCK_START}\n${body.trimEnd()}\n${AGENTS_BLOCK_END}`;
}

function appendBlock(agentsText: string, block: string): string {
  const existingText = agentsText.trimEnd();
  if (existingText === "") return `${block}\n`;
  return `${existingText}\n\n${block}\n`;
}

function joinWithoutBlock(textBefore: string, textAfter: string): string {
  const keptBefore = textBefore.trimEnd();
  const keptAfter = textAfter.replace(LEADING_BLANK_LINES, "");
  const hasTextBefore = keptBefore !== "";
  const hasTextAfter = keptAfter.trim() !== "";
  if (hasTextBefore && hasTextAfter) return `${keptBefore}\n\n${keptAfter}`;
  if (hasTextBefore) return `${keptBefore}\n`;
  if (hasTextAfter) return keptAfter;
  return "";
}
