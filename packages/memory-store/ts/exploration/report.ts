/**
 * The report of an exploration: its confirmed findings as Markdown by impact and area, its rejected ones as one line each.
 * Confirmed map errors stand in a section of their own, so that the impacts hold only findings about the code. So do
 * findings with a boundary, together per boundary whatever their impact, so that work can be planned per boundary.
 * Resolved findings are left out unless all are asked for; the counts always cover them.
 * The overview is the short form to decide from: every open finding by category and priority, then what is not checked
 * yet, was closed or was settled.
 * Both show an explanation where there is one, who closed a finding and why, and that a finding could not be explained.
 * A proposed change, expected gain and added complexity stand only on findings stored in the old format.
 * Pure: `records.ts` gives the types, the order of categories and statuses, what is resolved and what is due for a check,
 * `explainer.ts` what could not be explained, the caller the items.
 *
 * The texts come from models, so nothing in them may reach past their own finding:
 * - A multi-line text stands in a block quote, whose end closes every heading, list and fence opened inside it
 * - The input and output of a command stand there as code, fenced longer than any fence inside them
 * - Raw HTML ignores that end (an open comment hides the rest of the page), so every `<` outside code is escaped
 * - The app's renderer reads text between two `$` as a formula, so every `$` outside code is escaped too
 * - Where code is has to be certain: `quoted` moves fences to the start of their line, out of any list that could end
 *   them early, and `escapedLine` leaves no backtick that could pair up with one on another line
 * - A link is parsed before code, so a backtick in its target would shift every later pair: only links whose target is
 *   plain and complete stay links
 */
import { explanationState, isClosedByExplainer } from "./explainer.ts";
import {
  evidencePlace, EXPLORATION_CATEGORIES, isJudgementDue, isResolved, isSeenBy, LEVELS, STATUSES, type Exploration, type Finding,
} from "./records.ts";
import { IMPACTS, type Evidence } from "./report-tool.ts";
import { REPORTED_EXPLORATION } from "./reported.ts";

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

function shownPlace(entry: Evidence): string {
  const place = folded(evidencePlace(entry));
  return place.includes("`") ? escapedLine(place) : `\`${place}\``;
}

/** The clearest place of a finding, as a list with one entry; none for an imported finding without evidence. */
function firstPlace({ evidence }: Finding): string[] {
  return evidence.slice(0, 1).map(shownPlace);
}

function labelled(label: string, source: string): string {
  return `**${label}**\n\n${quoted(source)}`;
}

/** A text as code inside a block quote, every character kept. */
function quotedCode(source: string): string {
  const longestBacktickRun = Math.max(0, ...[...source.matchAll(/`+/g)].map(([run]) => run.length));
  const fence = "`".repeat(Math.max(3, longestBacktickRun + 1));
  return [fence, ...source.split(LINE_BREAK), fence].map((shown) => `> ${shown}`.trimEnd()).join("\n");
}

/** What went into a command and came out of it; nothing for a line of a file, whose place says it all. */
function commandBlocks(entry: Evidence): string[] {
  if ("file" in entry) return [];
  const parts = [["Input", entry.input], ["Output", entry.output]] as const;
  return parts.flatMap(([label, source]) => (source === undefined ? [] : [`**${label}** of ${shownPlace(entry)}\n\n${quotedCode(source)}`]));
}

/** The categories `findings` have: those of an exploration in their order, then all others by name. */
export function categoriesOf(findings: readonly Finding[]): string[] {
  const used = new Set(findings.map(({ category }) => category));
  const known: string[] = EXPLORATION_CATEGORIES.filter((category) => used.has(category));
  const others = [...used].filter((category) => !known.includes(category)).toSorted();
  return [...known, ...others];
}

/**
 * One line per category among `counted`: how many are unresolved and resolved, judged by all `findings` of the exploration.
 * With `showsConfirmed` also how many of the unresolved ones are confirmed, which are the open findings.
 */
export function categoryCounts(counted: readonly Finding[], findings: readonly Finding[], { showsConfirmed = false } = {}): string[] {
  return categoriesOf(counted).map((category) => {
    const ofCategory = counted.filter((finding) => finding.category === category);
    const unresolved = ofCategory.filter((finding) => !isResolved(finding, findings));
    const confirmedCount = unresolved.filter((finding) => finding.status === "confirmed").length;
    const confirmed = showsConfirmed ? ` (${confirmedCount} confirmed)` : "";
    return `- ${inline(category)}: ${unresolved.length} unresolved${confirmed}, ${ofCategory.length - unresolved.length} resolved`;
  });
}

/** What became of a resolved finding, on one line. */
function outcome({ resolution, resolved_commit, resolved_on, resolution_reason, closed_by }: Finding): string {
  const closer = closed_by === null ? "" : ` by the ${closed_by}`;
  const commit = resolved_commit === "" ? "" : ` at ${resolved_commit}`;
  return `${resolution}${closer}${commit} on ${resolved_on}: ${inline(resolution_reason)}`;
}

/** Why a finding could not be explained; null for every other. */
function explainFailure(finding: Finding): string | null {
  // Failures are only recorded on findings that were to be explained, so whichever log it is in counts as the reported one.
  if (explanationState(finding, REPORTED_EXPLORATION) !== "failed") return null;
  return `Could not be explained: ${inline(finding.explain_failures.at(-1)!.reason)}`;
}

function explanationBlocks({ explanation }: Finding): string[] {
  if (explanation === null) return [];
  const solutions = explanation.solutions.map(({ title, description, effort }, index) => {
    const recommended = index === explanation.recommended ? "recommended, " : "";
    return `- Solution ${index + 1} (${recommended}effort ${effort}): **${inline(title)}** – ${inline(description)}`;
  });
  return [
    labelled("In plain words", explanation.problem),
    labelled("Who notices", explanation.impact),
    solutions.join("\n"),
    labelled("Recommendation", explanation.recommendation),
  ];
}

function head(exploration: Exploration, findings: readonly Finding[]): string[] {
  const counts = STATUSES.map((status) => `${findings.filter((finding) => finding.status === status).length} ${status}`);
  return [
    "# Exploration report",
    [
      `- Repository: ${inline(exploration.repository)}`,
      `- Findings: ${counts.join(", ")}`,
      ...categoryCounts(findings, findings, { showsConfirmed: true }),
    ].join("\n"),
    labelled("Goal", exploration.goal),
    labelled("Yardstick", exploration.yardstick),
  ];
}

const hasBoundary = (finding: Finding): boolean => finding.boundary.length > 0;

function findingSection(finding: Finding): string[] {
  const impactEntry = hasBoundary(finding) ? `- Impact: ${finding.impact}\n` : "";
  const placesEntry = finding.evidence.length > 0 ? `\n- Evidence: ${finding.evidence.map(shownPlace).join(", ")}` : "";
  const assessmentEntry = finding.gain && finding.complexity ? `\n- Gain: ${finding.gain}, complexity: ${finding.complexity}` : "";
  const resolutionEntry = finding.resolution ? `\n- Resolution: ${outcome(finding)}` : "";
  const failure = explainFailure(finding);
  const failureEntry = failure === null ? "" : `\n- ${failure}`;
  const oldProposal = [
    ["Proposed change", finding.proposed_change],
    ["Expected gain", finding.expected_gain],
    ["Added complexity", finding.added_complexity],
  ] as const;
  return [
    `#### ${finding.id}: ${inline(finding.title)}`,
    `${impactEntry}- Category: ${inline(finding.category)}${placesEntry}${assessmentEntry}${resolutionEntry}${failureEntry}`,
    ...explanationBlocks(finding),
    labelled("Problem", finding.problem),
    ...finding.evidence.flatMap(commandBlocks),
    ...oldProposal.flatMap(([label, source]) => (source === "" ? [] : [labelled(label, source)])),
    labelled("Status reason", finding.status_reason),
  ];
}

/** Findings in full under `heading`, grouped by area; nothing when there are none. */
function sectionByArea(heading: string, findings: readonly Finding[]): string[] {
  if (findings.length === 0) return [];
  const areas = [...new Set(findings.map((finding) => finding.area))].toSorted((a, b) => a.localeCompare(b, "en"));
  const areaSections = areas.flatMap((area) => {
    const inArea = findings.filter((finding) => finding.area === area);
    return [`### ${inline(area) || "No area"}`, ...inArea.flatMap(findingSection)];
  });
  return [`## ${heading}`, ...areaSections];
}

function impactSection(impact: Finding["impact"], codeFindings: readonly Finding[]): string[] {
  const heading = `${impact.charAt(0).toUpperCase()}${impact.slice(1)}`;
  return sectionByArea(heading, codeFindings.filter((finding) => finding.impact === impact));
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

function byImpact(left: Finding, right: Finding): number {
  return IMPACTS.indexOf(left.impact) - IMPACTS.indexOf(right.impact);
}

function decouplingSection(findings: readonly Finding[]): string[] {
  if (findings.length === 0) return [];
  const boundaries = [...new Set(findings.map(boundaryName))].toSorted(byPath);
  const boundarySections = boundaries.flatMap((boundary) => {
    const aboutBoundary = findings.filter((finding) => boundaryName(finding) === boundary);
    return [`### ${inline(boundary)}`, ...aboutBoundary.toSorted(byImpact).flatMap(findingSection)];
  });
  return ["## Decoupling", ...boundarySections];
}

function rejectedSection(rejected: readonly Finding[]): string[] {
  if (rejected.length === 0) return [];
  // The id comes first: a title starting with a list or heading marker would be one at the start of a list item.
  const entries = rejected.map((finding) => {
    const closer = isClosedByExplainer(finding) ? " [closed by the explainer]" : "";
    const resolution = finding.resolution ? ` [${outcome(finding)}]` : closer;
    const place = firstPlace(finding).map((shown) => ` (${shown})`);
    return `- ${finding.id}: ${inline(finding.title)}${place}: ${inline(finding.status_reason)}${resolution}`;
  });
  return ["## Rejected", entries.join("\n")];
}

/** The report of `exploration` over `findings`, given in the order they were added; `all` shows the resolved ones too. */
export function reportMarkdown(exploration: Exploration, findings: readonly Finding[], { all = false } = {}): string {
  const listed = all ? findings : findings.filter((finding) => !isResolved(finding, findings));
  const confirmed = listed.filter((finding) => finding.status === "confirmed");
  const mapErrors = confirmed.filter((finding) => finding.category === "map error");
  const decouplingFindings = confirmed.filter(hasBoundary);
  const codeFindings = confirmed.filter((finding) => finding.category !== "map error" && !hasBoundary(finding));
  const rejected = listed.filter((finding) => finding.status === "rejected");
  const blocks = [
    ...head(exploration, findings),
    ...IMPACTS.flatMap((impact) => impactSection(impact, codeFindings)),
    ...decouplingSection(decouplingFindings),
    ...sectionByArea("Map errors", mapErrors),
    ...rejectedSection(rejected),
  ];
  return `${blocks.join("\n\n")}\n`;
}

/** The most valuable of one impact first: the higher gain, then the lower complexity; one not assessed comes last. */
export function byPriority(left: Finding, right: Finding): number {
  const gainOrder = ({ gain }: Finding): number => (gain ? LEVELS.indexOf(gain) : LEVELS.length);
  const complexityOrder = ({ complexity }: Finding): number => (complexity ? -LEVELS.indexOf(complexity) : 1);
  return gainOrder(left) - gainOrder(right) || complexityOrder(left) - complexityOrder(right);
}

const shortId = (finding: Finding): string => finding.id.replace("finding-", "");

/** The lines below an open finding: its explanation in short, or why it has none. */
function entryNotes(finding: Finding): string[] {
  const { explanation } = finding;
  if (explanation === null) {
    const failure = explainFailure(finding);
    return failure === null ? [] : [`  - ${failure}`];
  }
  const solution = explanation.solutions[explanation.recommended]!;
  return [`  - Problem: ${inline(explanation.problem)}`, `  - Recommended: ${inline(solution.title)} (effort ${solution.effort})`];
}

/** The findings as one list per impact, the most valuable first. */
function priorityLists(findings: readonly Finding[]): string[] {
  return IMPACTS.flatMap((impact) => {
    const ofImpact = findings.filter((finding) => finding.impact === impact).toSorted(byPriority);
    if (ofImpact.length === 0) return [];
    const entries = ofImpact.map((finding) => {
      const assessment = finding.gain && finding.complexity ? [`gain ${finding.gain}`, `complexity ${finding.complexity}`] : [];
      const details = [...assessment, ...firstPlace(finding)].join(", ");
      const entry = `- **${shortId(finding)}** ${inline(finding.title)}${details === "" ? "" : ` (${details})`}`;
      return [entry, ...entryNotes(finding)].join("\n");
    });
    return [`#### ${impact}`, entries.join("\n")];
  });
}

function lineSection(heading: string, findings: readonly Finding[], note: (finding: Finding) => string): string[] {
  if (findings.length === 0) return [];
  return [`## ${heading} (${findings.length})`, findings.map((finding) => `- ${finding.id}: ${inline(finding.title)}${note(finding)}`).join("\n")];
}

/** The findings of `exploration` by phase: what is open to decide on, what is not checked yet, what was closed or settled; with `sessions` only what these recorded or saw again. */
export function overviewMarkdown(exploration: Exploration, findings: readonly Finding[], { sessions }: { sessions?: readonly string[] } = {}): string {
  // A duplicate's original may be another session's, so states are read against all findings
  const listed = sessions === undefined ? findings : findings.filter((finding) => isSeenBy(finding, sessions));
  const open = listed.filter((finding) => finding.status === "confirmed" && !isResolved(finding, findings));
  const unchecked = listed.filter((finding) => isJudgementDue(finding, findings));
  // The explainer closes what is not real by rejecting it, without a resolution.
  const isClosed = (finding: Finding): boolean => finding.resolution === "dropped" || (!finding.resolution && isClosedByExplainer(finding));
  const closed = listed.filter(isClosed);
  const settled = listed.filter((finding) => finding.resolution && finding.resolution !== "dropped");
  const countOf = (status: Finding["status"]): number => listed.filter((finding) => finding.status === status).length;

  const openSections = categoriesOf(open).flatMap((category) => {
    const ofCategory = open.filter((finding) => finding.category === category);
    return [`### ${inline(category)} (${ofCategory.length})`, ...priorityLists(ofCategory)];
  });
  const withOutcome = (finding: Finding): string =>
    finding.resolution ? ` (${outcome(finding)})` : ` (not real, closed by the explainer: ${inline(finding.status_reason)})`;
  const withFailure = (finding: Finding): string => {
    const failure = explainFailure(finding);
    return failure === null ? "" : ` (${failure})`;
  };
  const blocks = [
    "# Findings",
    labelled("Goal", exploration.goal),
    [
      `- ${listed.length} found, ${unchecked.length} not checked yet`,
      `- Verdicts: ${countOf("confirmed")} confirmed, ${countOf("rejected")} rejected, ${countOf("duplicate")} duplicates`,
      `- Now: ${open.length} open, ${settled.length} settled, ${closed.length} closed`,
    ].join("\n"),
    `## Open (${open.length})`,
    ...(open.length === 0 ? ["Nothing is open."] : openSections),
    ...lineSection("Not checked yet", unchecked, withFailure),
    ...lineSection("Closed", closed, withOutcome),
    ...lineSection("Settled", settled, withOutcome),
  ];
  return `${blocks.join("\n\n")}\n`;
}
