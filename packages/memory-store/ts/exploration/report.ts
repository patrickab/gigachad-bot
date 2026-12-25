/**
 * The report of an exploration: its confirmed findings as Markdown by rank and area, its rejected ones as one line each.
 * Confirmed map errors stand in a section of their own, so that the ranks hold only findings about the code. So do
 * findings with a boundary, together per boundary whatever their rank, so that work can be planned per boundary.
 * Resolved findings are left out unless all are asked for; the counts always cover them.
 * Pure: `records.ts` gives the types, the order of ranks and statuses and what is resolved, the caller the items.
 *
 * The texts come from models, so nothing in them may reach past their own finding:
 * - A multi-line text stands in a block quote, whose end closes every heading, list and fence opened inside it
 * - Raw HTML ignores that end (an open comment hides the rest of the page), so every `<` outside code is escaped
 * - Where code is has to be certain: `quoted` moves fences to the start of their line, out of any list that could end
 *   them early, and `escapedLine` leaves no backtick that could pair up with one on another line
 * - A link is parsed before code, so a backtick in its target would shift every later pair: only links whose target is
 *   plain and complete stay links
 */
import { FINDING_KINDS, isResolved, RANKS, STATUSES, type Exploration, type Finding } from "./records.ts";

const BOUNDARY_SEPARATOR = " | ";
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

/**
 * One line per kind among `counted`: how many are open and resolved, judged by all `findings` of the exploration.
 * With `showsConfirmed` also how many of the open ones are confirmed.
 */
export function kindCounts(counted: readonly Finding[], findings: readonly Finding[], { showsConfirmed = false } = {}): string[] {
  return FINDING_KINDS.flatMap((kind) => {
    const ofKind = counted.filter((finding) => finding.kind === kind);
    if (ofKind.length === 0) return [];
    const open = ofKind.filter((finding) => !isResolved(finding, findings));
    const confirmedCount = open.filter((finding) => finding.status === "confirmed").length;
    const confirmed = showsConfirmed ? ` (${confirmedCount} confirmed)` : "";
    return [`- ${kind}: ${open.length} open${confirmed}, ${ofKind.length - open.length} resolved`];
  });
}

/** What became of a resolved finding, on one line. */
function outcome({ resolution, resolved_commit, resolved_on, resolution_reason }: Finding): string {
  return `${resolution} at ${resolved_commit} on ${resolved_on}: ${inline(resolution_reason)}`;
}

function head(exploration: Exploration, findings: readonly Finding[]): string[] {
  const counts = STATUSES.map((status) => `${findings.filter((finding) => finding.status === status).length} ${status}`);
  return [
    "# Exploration report",
    [
      `- Repository: ${inline(exploration.repository)}`,
      `- Findings: ${counts.join(", ")}`,
      ...kindCounts(findings, findings, { showsConfirmed: true }),
    ].join("\n"),
    labelled("Goal", exploration.goal),
    labelled("Yardstick", exploration.yardstick),
  ];
}

const hasBoundary = (finding: Finding): boolean => finding.boundary.length > 0;

function findingSection(finding: Finding): string[] {
  const rankEntry = hasBoundary(finding) ? `- Rank: ${finding.rank}\n` : "";
  const resolutionEntry = finding.resolution ? `\n- Resolution: ${outcome(finding)}` : "";
  return [
    `#### ${finding.id}: ${inline(finding.title)}`,
    `${rankEntry}- Kind: ${finding.kind}\n- Place: ${location(finding)}${resolutionEntry}`,
    labelled("Evidence", finding.evidence),
    labelled("Proposed change", finding.proposed_change),
    labelled("Expected gain", finding.expected_gain),
    labelled("Added complexity", finding.added_complexity),
    labelled("Status reason", finding.status_reason),
  ];
}

/** Findings in full under `heading`, grouped by area; nothing when there are none. */
function sectionByArea(heading: string, findings: readonly Finding[]): string[] {
  if (findings.length === 0) return [];
  const areas = [...new Set(findings.map((finding) => finding.area))].toSorted((a, b) => a.localeCompare(b, "en"));
  const areaSections = areas.flatMap((area) => {
    const inArea = findings.filter((finding) => finding.area === area);
    return [`### ${inline(area)}`, ...inArea.flatMap(findingSection)];
  });
  return [`## ${heading}`, ...areaSections];
}

function rankSection(rank: Finding["rank"], codeFindings: readonly Finding[]): string[] {
  const heading = `${rank.charAt(0).toUpperCase()}${rank.slice(1)}`;
  return sectionByArea(heading, codeFindings.filter((finding) => finding.rank === rank));
}

/** Orders folders, and boundaries as `boundaryName` writes them, so that a folder comes right before those inside it. */
function byPath(left: string, right: string): number {
  // Both separators sort before every character of a name: `src/a/b` belongs before `src/a-b`.
  const [leftKey, rightKey] = [left, right].map((path) => path.replaceAll(BOUNDARY_SEPARATOR, "\u0000").replaceAll("/", "\u0001"));
  if (leftKey === rightKey) return 0;
  return leftKey! < rightKey! ? -1 : 1;
}

/** The same for every order in which a finding names the folders. */
function boundaryName(finding: Finding): string {
  return [...new Set(finding.boundary)].toSorted(byPath).join(BOUNDARY_SEPARATOR);
}

function byRank(left: Finding, right: Finding): number {
  return RANKS.indexOf(left.rank) - RANKS.indexOf(right.rank);
}

function decouplingSection(findings: readonly Finding[]): string[] {
  if (findings.length === 0) return [];
  const boundaries = [...new Set(findings.map(boundaryName))].toSorted(byPath);
  const boundarySections = boundaries.flatMap((boundary) => {
    const aboutBoundary = findings.filter((finding) => boundaryName(finding) === boundary);
    return [`### ${inline(boundary)}`, ...aboutBoundary.toSorted(byRank).flatMap(findingSection)];
  });
  return ["## Decoupling", ...boundarySections];
}

function rejectedSection(rejected: readonly Finding[]): string[] {
  if (rejected.length === 0) return [];
  // The id comes first: a title starting with a list or heading marker would be one at the start of a list item.
  const entries = rejected.map((finding) => {
    const resolution = finding.resolution ? ` [${outcome(finding)}]` : "";
    return `- ${finding.id}: ${inline(finding.title)} (${location(finding)}): ${inline(finding.status_reason)}${resolution}`;
  });
  return ["## Rejected", entries.join("\n")];
}

/** The report of `exploration` over `findings`, given in the order they were added; `all` shows the resolved ones too. */
export function reportMarkdown(exploration: Exploration, findings: readonly Finding[], { all = false } = {}): string {
  const listed = all ? findings : findings.filter((finding) => !isResolved(finding, findings));
  const confirmed = listed.filter((finding) => finding.status === "confirmed");
  const mapErrors = confirmed.filter((finding) => finding.kind === "map error");
  const decouplingFindings = confirmed.filter(hasBoundary);
  const codeFindings = confirmed.filter((finding) => finding.kind !== "map error" && !hasBoundary(finding));
  const rejected = listed.filter((finding) => finding.status === "rejected");
  const blocks = [
    ...head(exploration, findings),
    ...RANKS.flatMap((rank) => rankSection(rank, codeFindings)),
    ...decouplingSection(decouplingFindings),
    ...sectionByArea("Map errors", mapErrors),
    ...rejectedSection(rejected),
  ];
  return `${blocks.join("\n\n")}\n`;
}
