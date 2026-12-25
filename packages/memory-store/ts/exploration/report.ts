/**
 * The report of an exploration: its confirmed findings as Markdown by rank and area, its rejected ones as one line each.
 * Confirmed map errors stand in a section of their own, so that the ranks hold only findings about the code. So do
 * findings with a boundary, together per boundary whatever their rank, so that work can be planned per boundary.
 * Resolved findings are left out unless all are asked for; the counts always cover them.
 * The overview is the short form to decide from: every open finding on one line by kind and priority, then what waits
 * for a judge, was settled or was closed.
 * Pure: `records.ts` gives the types, the order of ranks and statuses, what is resolved and what is due for a judge, the caller the items.
 *
 * The texts come from models, so nothing in them may reach past their own finding:
 * - A multi-line text stands in a block quote, whose end closes every heading, list and fence opened inside it
 * - Raw HTML ignores that end (an open comment hides the rest of the page), so every `<` outside code is escaped
 * - The app's renderer reads text between two `$` as a formula, so every `$` outside code is escaped too
 * - Where code is has to be certain: `quoted` moves fences to the start of their line, out of any list that could end
 *   them early, and `escapedLine` leaves no backtick that could pair up with one on another line
 * - A link is parsed before code, so a backtick in its target would shift every later pair: only links whose target is
 *   plain and complete stay links
 */
import { FINDING_KINDS, isJudgementDue, isResolved, LEVELS, RANKS, STATUSES, type Exploration, type Finding } from "./records.ts";

const BOUNDARY_SEPARATOR = " | ";
const LINE_BREAK = /\r\n|\r|\n/;
/** A line that opens a code fence: its marker, then its info string, which holds no backtick after a backtick marker. */
const FENCE_OPENING = /^\s*(?:(`{3,})[^`]*|(~{3,}).*)$/s;
/** The rest of a link after its `]`: a target or a reference without backticks, nesting or escapes, closed on the line. */
const PLAIN_LINK_TARGET = /\([^\s`()<\\]*\)|\[[^`[\]\\]*\]/;
/** The `]` of a link with any other target. */
const UNSAFE_LINK_BRACKET = new RegExp(`\\](?=[([])(?!${PLAIN_LINK_TARGET.source})`);
/** An escaped character, a code span (its content captured), backticks without a partner, a `<` or `$`, or an unsafe link's `]`. */
const INLINE_TOKEN = new RegExp(`\\\\.|(?<!\`)(\`+)(?!\`)(.*?)(?<!\`)\\1(?!\`)|\`+|[<$]|${UNSAFE_LINK_BRACKET.source}`, "gs");

/** Entities rather than backslashes: a backslash already in front of the character would cancel an added one. */
function escapeCharacters(source: string): string {
  return source.replaceAll("<", "&lt;").replaceAll("$", "&#36;").replaceAll("`", "&#96;").replaceAll("]", "&#93;");
}

/** One line of Markdown with its raw HTML and dollar signs shown as text; code spans keep their content. */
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
 * One line per kind among `counted`: how many are unresolved and resolved, judged by all `findings` of the exploration.
 * With `showsConfirmed` also how many of the unresolved ones are confirmed, which are the open findings.
 */
export function kindCounts(counted: readonly Finding[], findings: readonly Finding[], { showsConfirmed = false } = {}): string[] {
  return FINDING_KINDS.flatMap((kind) => {
    const ofKind = counted.filter((finding) => finding.kind === kind);
    if (ofKind.length === 0) return [];
    const unresolved = ofKind.filter((finding) => !isResolved(finding, findings));
    const confirmedCount = unresolved.filter((finding) => finding.status === "confirmed").length;
    const confirmed = showsConfirmed ? ` (${confirmedCount} confirmed)` : "";
    return [`- ${kind}: ${unresolved.length} unresolved${confirmed}, ${ofKind.length - unresolved.length} resolved`];
  });
}

/** What became of a resolved finding, on one line. */
function outcome({ resolution, resolved_commit, resolved_on, resolution_reason }: Finding): string {
  const commit = resolved_commit === "" ? "" : ` at ${resolved_commit}`;
  return `${resolution}${commit} on ${resolved_on}: ${inline(resolution_reason)}`;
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
  const assessmentEntry = finding.gain && finding.complexity ? `\n- Gain: ${finding.gain}, complexity: ${finding.complexity}` : "";
  const resolutionEntry = finding.resolution ? `\n- Resolution: ${outcome(finding)}` : "";
  return [
    `#### ${finding.id}: ${inline(finding.title)}`,
    `${rankEntry}- Kind: ${finding.kind}\n- Place: ${location(finding)}${assessmentEntry}${resolutionEntry}`,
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

/** The most valuable of one rank first: the higher gain, then the lower complexity; one not assessed comes last. */
function byPriority(left: Finding, right: Finding): number {
  const gainOrder = ({ gain }: Finding): number => (gain ? LEVELS.indexOf(gain) : LEVELS.length);
  const complexityOrder = ({ complexity }: Finding): number => (complexity ? -LEVELS.indexOf(complexity) : 1);
  return gainOrder(left) - gainOrder(right) || complexityOrder(left) - complexityOrder(right);
}

const shortId = (finding: Finding): string => finding.id.replace("finding-", "");

/** The findings as one list per rank, the most valuable first. */
function priorityLists(findings: readonly Finding[]): string[] {
  return RANKS.flatMap((rank) => {
    const ofRank = findings.filter((finding) => finding.rank === rank).toSorted(byPriority);
    if (ofRank.length === 0) return [];
    const entries = ofRank.map((finding) => {
      const assessment = finding.gain && finding.complexity ? `gain ${finding.gain}, complexity ${finding.complexity}, ` : "";
      return `- **${shortId(finding)}** ${inline(finding.title)} (${assessment}${location(finding)})`;
    });
    return [`#### ${rank}`, entries.join("\n")];
  });
}

function lineSection(heading: string, findings: readonly Finding[], note: (finding: Finding) => string): string[] {
  if (findings.length === 0) return [];
  return [`## ${heading} (${findings.length})`, findings.map((finding) => `- ${finding.id}: ${inline(finding.title)}${note(finding)}`).join("\n")];
}

/** The findings of `exploration` by phase: what is open to decide on, what waits for a judge, what was settled or closed; with `sessions` only what these recorded. */
export function overviewMarkdown(exploration: Exploration, findings: readonly Finding[], { sessions }: { sessions?: readonly string[] } = {}): string {
  // A duplicate's original may be another session's, so states are read against all findings
  const listed = sessions === undefined ? findings : findings.filter(({ session }) => sessions.includes(session));
  const open = listed.filter((finding) => finding.status === "confirmed" && !isResolved(finding, findings));
  const unjudged = listed.filter((finding) => isJudgementDue(finding, findings));
  const closed = listed.filter((finding) => finding.resolution === "dropped");
  const settled = listed.filter((finding) => finding.resolution && finding.resolution !== "dropped");
  const countOf = (status: Finding["status"]): number => listed.filter((finding) => finding.status === status).length;

  const openSections = FINDING_KINDS.flatMap((kind) => {
    const ofKind = open.filter((finding) => finding.kind === kind);
    return ofKind.length === 0 ? [] : [`### ${kind} (${ofKind.length})`, ...priorityLists(ofKind)];
  });
  const withOutcome = (finding: Finding): string => ` (${outcome(finding)})`;
  const blocks = [
    "# Findings",
    labelled("Goal", exploration.goal),
    [
      `- Scouts: ${listed.length} found, ${unjudged.length} wait for a judge`,
      `- Judges: ${countOf("confirmed")} confirmed, ${countOf("rejected")} rejected, ${countOf("duplicate")} duplicates`,
      `- Now: ${open.length} open, ${settled.length} settled, ${closed.length} closed`,
    ].join("\n"),
    `## Open (${open.length})`,
    ...(open.length === 0 ? ["Nothing is open."] : openSections),
    ...lineSection("Waiting for a judge", unjudged, () => ""),
    ...lineSection("Closed", closed, withOutcome),
    ...lineSection("Settled", settled, withOutcome),
  ];
  return `${blocks.join("\n\n")}\n`;
}
