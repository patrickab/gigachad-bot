/**
 * The report of an exploration: its confirmed findings as Markdown by rank and area, its rejected ones as one line each.
 * Pure: `records.ts` gives the types and the order of ranks and statuses, the caller the items.
 *
 * The texts come from models, so nothing in them may reach past their own finding:
 * - A multi-line text stands in a block quote, whose end closes every heading, list and fence opened inside it
 * - Raw HTML ignores that end (an open comment hides the rest of the page), so every `<` outside code is escaped
 * - Where code is has to be certain: `quoted` moves fences to the start of their line, out of any list that could end
 *   them early, and `escapedLine` leaves no backtick that could pair up with one on another line
 * - A link is parsed before code, so a backtick in its target would shift every later pair: only links whose target is
 *   plain and complete stay links
 */
import { RANKS, STATUSES, type Exploration, type Finding } from "./records.ts";

const LINE_BREAK = /\r\n|\r|\n/;
/** A line that opens a code fence: its marker, then its info string, which holds no backtick after a backtick marker. */
const FENCE_OPENING = /^\s*(?:(`{3,})[^`]*|(~{3,}).*)$/s;
/** The rest of a link after its `]`: a target or a reference without backticks, nesting or escapes, closed on the line. */
const PLAIN_LINK_TARGET = /\([^\s`()<\\]*\)|\[[^`[\]\\]*\]/;
/** The `]` of a link with any other target. */
const UNSAFE_LINK_BRACKET = new RegExp(`\\](?=[([])(?!${PLAIN_LINK_TARGET.source})`);
/** An escaped character, a code span (its content captured), backticks without a partner, a `<`, or an unsafe link's `]`. */
const INLINE_TOKEN = new RegExp(`\\\\.|(?<!\`)(\`+)(?!\`)(.*?)(?<!\`)\\1(?!\`)|\`+|<|${UNSAFE_LINK_BRACKET.source}`, "gs");

/** Entities rather than backslashes: a backslash already in front of the character would cancel an added one. */
function escapeCharacters(source: string): string {
  return source.replaceAll("<", "&lt;").replaceAll("`", "&#96;").replaceAll("]", "&#93;");
}

/** One line of Markdown with its raw HTML shown as text; code spans keep their content. */
function escapedLine(source: string): string {
  // A table splits its cells at a pipe even inside a code span, which would turn the span's content into prose.
  const hasSpanWithPipe = [...source.matchAll(INLINE_TOKEN)].some(([, , code]) => code?.includes("|"));
  return source.replace(INLINE_TOKEN, (token, _delimiter, code?: string) => {
    const isEscaped = token.startsWith("\\");
    const isIntactSpan = code !== undefined && !hasSpanWithPipe;
    return isEscaped || isIntactSpan ? token : escapeCharacters(token);
  });
}

function isFenceClosing(source: string, openMarker: string): boolean {
  const marker = source.trim();
  return marker.startsWith(openMarker) && marker === openMarker.charAt(0).repeat(marker.length);
}

/** A text as a block quote. */
function quoted(source: string): string {
  let openMarker: string | null = null;
  const shownLines = source.trim().split(LINE_BREAK).map((sourceLine) => {
    if (openMarker !== null) {
      if (!isFenceClosing(sourceLine, openMarker)) return sourceLine;
      openMarker = null;
      return sourceLine.trim();
    }
    const opening = FENCE_OPENING.exec(sourceLine);
    if (opening === null) return escapedLine(sourceLine);
    openMarker = opening[1] ?? opening[2] ?? null;
    return sourceLine.trim();
  });
  return shownLines.map((shown) => `> ${shown}`.trimEnd()).join("\n");
}

/** A text on one line, its line breaks folded into spaces. */
function folded(source: string): string {
  return source.trim().replace(/\s*[\r\n]\s*/g, " ");
}

function inline(source: string): string {
  return escapedLine(folded(source));
}

function location(finding: Finding): string {
  const place = `${folded(finding.file)}:${finding.line}`;
  return place.includes("`") ? escapedLine(place) : `\`${place}\``;
}

function labelled(label: string, source: string): string {
  return `**${label}**\n\n${quoted(source)}`;
}

function head(exploration: Exploration, findings: readonly Finding[]): string[] {
  const counts = STATUSES.map((status) => `${findings.filter((finding) => finding.status === status).length} ${status}`);
  return [
    "# Exploration report",
    `- Repository: ${inline(exploration.repository)}\n- Findings: ${counts.join(", ")}`,
    labelled("Goal", exploration.goal),
    labelled("Yardstick", exploration.yardstick),
  ];
}

function findingSection(finding: Finding): string[] {
  return [
    `#### ${finding.id}: ${inline(finding.title)}`,
    `- Kind: ${finding.kind}\n- Place: ${location(finding)}`,
    labelled("Evidence", finding.evidence),
    labelled("Proposed change", finding.proposed_change),
    labelled("Expected gain", finding.expected_gain),
    labelled("Added complexity", finding.added_complexity),
    labelled("Status reason", finding.status_reason),
  ];
}

function rankSection(rank: Finding["rank"], confirmed: readonly Finding[]): string[] {
  const ranked = confirmed.filter((finding) => finding.rank === rank);
  if (ranked.length === 0) return [];
  const areas = [...new Set(ranked.map((finding) => finding.area))].toSorted((a, b) => a.localeCompare(b, "en"));
  const areaSections = areas.flatMap((area) => {
    const inArea = ranked.filter((finding) => finding.area === area);
    return [`### ${inline(area)}`, ...inArea.flatMap(findingSection)];
  });
  return [`## ${rank.charAt(0).toUpperCase()}${rank.slice(1)}`, ...areaSections];
}

function rejectedSection(rejected: readonly Finding[]): string[] {
  if (rejected.length === 0) return [];
  // The id comes first: a title starting with a list or heading marker would be one at the start of a list item.
  const entries = rejected.map((finding) => `- ${finding.id}: ${inline(finding.title)} (${location(finding)}): ${inline(finding.status_reason)}`);
  return ["## Rejected", entries.join("\n")];
}

/** The report of `exploration` over `findings`, given in the order they were added. */
export function reportMarkdown(exploration: Exploration, findings: readonly Finding[]): string {
  const confirmed = findings.filter((finding) => finding.status === "confirmed");
  const rejected = findings.filter((finding) => finding.status === "rejected");
  const blocks = [
    ...head(exploration, findings),
    ...RANKS.flatMap((rank) => rankSection(rank, confirmed)),
    ...rejectedSection(rejected),
  ];
  return `${blocks.join("\n\n")}\n`;
}
