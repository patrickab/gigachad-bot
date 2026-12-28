/**
 * The records of an exploration, one search through a repository with a goal and a yardstick, and of its findings: their
 * fields, the rules every write must keep, and what follows from a finding's state.
 */
import { EXPLORATION_CATEGORIES, LEVELS, MAX_SOLUTIONS, type CodeFindings, type FindingOutcomes } from "agent-definitions/contracts";
import { choice, json, line, lines, MemoryStoreError, record, text, type Field, type Item, type RecordWrite } from "../plugin-kit.ts";
import { checkedEvidence, EVIDENCE_FORMS, IMPACTS, type Evidence } from "./report-tool.ts";

export { EXPLORATION_CATEGORIES, LEVELS, MAX_SOLUTIONS };

export const STATUSES = ["proposed", "confirmed", "rejected", "duplicate"] as const;
export const RESOLUTIONS = ["fixed", "obsolete", "dropped"] as const;

/** How much a change gains and how much complexity it adds, from the most to the least. */
export type Level = (typeof LEVELS)[number];
/** Who closed a finding, by a resolution or as not real. */
export const CLOSERS = ["user", "explainer"] as const;

export const GAIN_SCALE = "high: users or every agent run notice it, medium: noticeable on one path, small: local tidiness";
export const COMPLEXITY_SCALE = "high: a new concept or several modules change, medium: one module changes, small: a few lines, or less code than before";

/** One time the finding was reported; `date` is ISO 8601. */
export interface Sighting {
  session: string;
  chat: string;
  task: string;
  date: string;
}

/** A finding in plain words, for a person who does not know the code. */
export type Explanation = NonNullable<FindingOutcomes["findings"][number]["explanation"]>;
export type Solution = Explanation["solutions"][number];

/** What a finder says about a finding, with its category as a free name and `boundary` always a list. */
export type FindingProposal = Omit<CodeFindings["findings"][number], "category" | "boundary"> & { category: string; boundary: string[] };

/** A run that left the finding without a usable outcome; `date` is ISO 8601. */
export interface ExplainFailure {
  date: string;
  reason: string;
}

export const OPEN_RESOLUTION = { resolution: null, resolved_commit: "", resolved_on: "", resolution_reason: "", closed_by: null };

const COMMIT = /^[0-9a-f]{7,40}$/i;
const DATE = /^\d{4}-\d{2}-\d{2}$/;

const EXPLORATION_FIELDS = {
  goal: text({ required: true, describe: "what the exploration is to find out" }),
  yardstick: text({ required: true, describe: "what a finding is measured against: when it is worth recording" }),
  repository: line({ required: true, describe: "the repository explored" }),
  clean_up_requested_on: line({ describe: "when the unfinished clean-up of the repository's findings was requested, set by the store; empty without one" }),
};

const CALLING_SESSION = process.env.MEMORY_STORE_SESSION ?? process.env.PI_SESSION_ID ?? "";

// The generated tool does not list the options of a choice, so each choice's description names them.
export const PROPOSED_FIELDS = {
  title: line({ required: true, describe: "the problem or opportunity in one plain sentence" }),
  category: line({
    required: true,
    describe: `for an exploration one of ${EXPLORATION_CATEGORIES.join(", ")}; map error: the repository's map says something the source contradicts`,
  }),
  impact: choice(IMPACTS, { required: true, describe: `one of ${IMPACTS.join(", ")}; a finding of low impact is not recorded` }),
  area: line({ describe: "the part of the repository it concerns, worded the same for every finding of that part" }),
  problem: text({ required: true, describe: "what happens, when, and for whom, with the code quoted that proves it" }),
  evidence: json<Evidence[]>({
    required: true,
    describe: `a list of one or more places that show it, the clearest first, each ${EVIDENCE_FORMS}; file: relative to the repository's root, line: a whole number from 1`,
  }),
  boundary: lines({
    describe:
      "only for a finding of category structure about a line to draw between parts: the folders on its sides, at least two, relative to the repository's root; left out for every other finding",
  }),
} satisfies Record<keyof FindingProposal, Field>;

/** `gain`, `complexity` and `explanation` hold what an explainer gave; `impact`, `duplicate_of` and reasons can come from it too. */
const ADDED_FIELDS = {
  status: choice(STATUSES, {
    initial: "proposed",
    describe: `one of ${STATUSES.join(", ")}; a finding starts as proposed, the others are verdicts`,
  }),
  // Not `reason`: the log's tool keeps that name for the why of any write and never passes it on as a field.
  status_reason: text({ describe: "why the finding has its verdict; every verdict brings its own" }),
  gain: choice(LEVELS, {
    nullable: true,
    describe: `the explainer's assessment of what solving it gains, ${GAIN_SCALE}; required to confirm a finding`,
  }),
  complexity: choice(LEVELS, {
    nullable: true,
    describe: `the explainer's assessment of the complexity solving it adds, ${COMPLEXITY_SCALE}; required to confirm a finding, high for a small gain is a reason to reject it`,
  }),
  duplicate_of: line({ describe: "the id of the finding it repeats, for status duplicate; that finding must not be a duplicate itself" }),
  resolution: choice(RESOLUTIONS, {
    nullable: true,
    describe: `one of ${RESOLUTIONS.join(", ")}; what became of the finding, dropped: dropped on purpose; null while it is open`,
  }),
  resolved_commit: line({ describe: "the commit the resolution was checked at; may be empty for dropped" }),
  resolved_on: line({ describe: "the date of the resolution" }),
  resolution_reason: line({ describe: "why the finding has its resolution" }),
  closed_by: choice(CLOSERS, {
    nullable: true,
    describe: `one of ${CLOSERS.join(", ")}; who closed the finding, set by the store; null while it is open or when unknown`,
  }),
  explanation: json<Explanation>({ nullable: true, describe: "the finding in plain words with its solutions, set by the store; null while it is not explained" }),
  explain_failures: json<ExplainFailure[]>({ initial: [], describe: "the runs that left it without a usable outcome, set by the store" }),
  reopened_on: line({ describe: "when it was last reopened, set by the store; empty when never" }),
  checked_on: line({ describe: "when an explainer last checked it and left it open, set by the store; empty when never" }),
  session: line({ initial: CALLING_SESSION, describe: "the agent session whose search recorded it, set by the store; empty when unknown" }),
  chat: line({ describe: "the chat the plan of the reporting agent came from, set by the store; empty for none" }),
  task: line({ describe: "the factory task it was seen in, set by the store; empty for none" }),
  wave: line({ describe: "the factory wave it was seen in, set by the store; empty for none" }),
  plan: line({ describe: "the plan it was seen in, set by the store; empty for none" }),
  commit: line({ describe: "the HEAD of the checkout it was seen in, set by the store; empty when unknown" }),
  sightings: json<Sighting[]>({ initial: [], describe: "every time it was reported, the first included, set by the store" }),
  imported_from: line({ describe: "the id of the record it was imported from, set by the store; empty when not imported" }),
  proposed_change: text({ describe: "only on older findings: the change the finder proposed" }),
  expected_gain: text({ describe: "only on older findings: what the finder expected it to gain" }),
  added_complexity: text({ describe: "only on older findings: what the finder expected it to cost" }),
};

const FINDING_FIELDS = { ...PROPOSED_FIELDS, ...ADDED_FIELDS };

/** What a finding reads as in the fields it was stored without. */
const UNSTORED_VALUES = { ...Object.fromEntries(Object.entries(FINDING_FIELDS).map(([name, field]) => [name, field.initial])), session: "" };

function refuse(field: string, rule: string): never {
  throw new MemoryStoreError("invalid", `field ${field} ${rule}`);
}

const isBlank = (value: unknown): boolean => typeof value === "string" && value.trim() === "";

function refuseBlankRequired(fields: Record<string, Field>, values: Record<string, unknown>): void {
  const blank = Object.keys(fields).find((name) => fields[name]!.required && isBlank(values[name]));
  if (blank !== undefined) refuse(blank, "must not be blank");
}

const isText = (value: unknown): value is string => typeof value === "string";
const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const isDateTime = (value: unknown): boolean => isText(value) && !Number.isNaN(Date.parse(value));

/** `value` when it is an object, else throws `invalid` naming its `place`; so do the other `...At` functions. */
export function objectAt(value: unknown, place: string): Record<string, unknown> {
  return isObject(value) ? value : refuse(place, `must be an object, got ${JSON.stringify(value)}`);
}

function textAt(value: unknown, place: string): string {
  return isText(value) && !isBlank(value) ? value : refuse(place, `must be a text that is not blank, got ${JSON.stringify(value)}`);
}

function choiceAt<Choice extends string>(value: unknown, place: string, choices: readonly Choice[]): Choice {
  return choices.find((option) => option === value) ?? refuse(place, `must be one of ${choices.join(", ")}, got ${JSON.stringify(value)}`);
}

function listAt<Entry>(value: unknown, place: string, entryAt: (entry: unknown, place: string) => Entry): Entry[] {
  if (!Array.isArray(value)) refuse(place, `must be a list, got ${JSON.stringify(value)}`);
  return value.map((entry, index) => entryAt(entry, `${place}[${index}]`));
}

/** The explanation in `value`, without unknown fields. */
function explanationAt(value: unknown, place: string): Explanation {
  const { problem, impact, solutions, recommended, recommendation } = objectAt(value, place);
  const explanation = {
    problem: textAt(problem, `${place}.problem`),
    impact: textAt(impact, `${place}.impact`),
    solutions: listAt(solutions, `${place}.solutions`, solutionAt),
    recommended: recommended as number,
    recommendation: textAt(recommendation, `${place}.recommendation`),
  };
  const solutionCount = explanation.solutions.length;
  if (solutionCount < 1 || solutionCount > MAX_SOLUTIONS) refuse(`${place}.solutions`, `must hold one to ${MAX_SOLUTIONS} solutions, got ${solutionCount}`);
  const isIndex = Number.isInteger(recommended) && explanation.recommended >= 0 && explanation.recommended < solutionCount;
  if (!isIndex) refuse(`${place}.recommended`, `must be the index of a solution, from 0 to ${solutionCount - 1}, got ${JSON.stringify(recommended)}`);
  return explanation;
}

function solutionAt(value: unknown, place: string): Solution {
  const { title, description, effort } = objectAt(value, place);
  return {
    title: textAt(title, `${place}.title`),
    description: textAt(description, `${place}.description`),
    effort: choiceAt(effort, `${place}.effort`, LEVELS),
  };
}

function refuseWrongFailures(failures: unknown): void {
  const isFailure = (entry: unknown): boolean => isObject(entry) && isDateTime(entry.date) && isText(entry.reason) && !isBlank(entry.reason);
  const areFailures = Array.isArray(failures) && failures.every(isFailure);
  if (!areFailures) refuse("explain_failures", "must be a list of {date, reason}, the date in ISO 8601");
}

function refuseWrongDateTime(field: string, value: string): void {
  if (value !== "" && !isDateTime(value)) refuse(field, `must be a date and time in ISO 8601 or empty, got ${JSON.stringify(value)}`);
}

/** What is wrong with one entry of `evidence`, null for a sound one. */
function evidenceFault(entry: unknown): string | null {
  try {
    const checkedKeys = Object.keys(checkedEvidence(entry));
    // The log stores the entry as given, so a key the check leaves out is a fault, except a blank input or output:
    // a command may print nothing.
    const isBlankStream = (key: string, value: unknown): boolean => (key === "input" || key === "output") && "command" in (entry as Evidence) && isBlank(value);
    const strayKey = Object.entries(entry as Evidence).find(([key, value]) => !checkedKeys.includes(key) && !isBlankStream(key, value))?.[0];
    return strayKey === undefined ? null : `has a blank or unknown ${strayKey}, expected ${EVIDENCE_FORMS}`;
  } catch (error) {
    if (!(error instanceof MemoryStoreError)) throw error;
    return `is refused: ${error.message}`;
  }
}

function refuseWrongEvidence(evidence: unknown, isImported: boolean): void {
  if (!Array.isArray(evidence)) refuse("evidence", `must be a list of entries, each ${EVIDENCE_FORMS}`);
  if (evidence.length === 0 && !isImported) refuse("evidence", `needs at least one entry: ${EVIDENCE_FORMS}`);
  const faults = evidence.map(evidenceFault);
  const faultyIndex = faults.findIndex((fault) => fault !== null);
  if (faultyIndex !== -1) refuse(`evidence[${faultyIndex}]`, faults[faultyIndex]!);
}

function refuseWrongSightings(sightings: unknown): void {
  const isSighting = (entry: unknown): boolean =>
    isObject(entry) && [entry.session, entry.chat, entry.task].every(isText) && isDateTime(entry.date);
  const areSightings = Array.isArray(sightings) && sightings.every(isSighting);
  if (!areSightings) refuse("sightings", "must be a list of {session, chat, task, date}, the date in ISO 8601");
}

function refuseWrongBoundary(category: string, boundary: readonly string[]): void {
  if (boundary.length === 0) return;
  if (category !== "structure") refuse("boundary", `belongs only to a finding of category structure, got category ${category}`);
  if (boundary.some(isBlank)) refuse("boundary", "must not name a blank folder");
  if (new Set(boundary).size < 2) refuse("boundary", `must name at least two different folders, got ${JSON.stringify(boundary)}`);
}

function refuseWrongResolution({ resolution, resolved_commit, resolved_on, resolution_reason }: Finding): void {
  const isOpen = resolution === null && resolved_commit === "" && resolved_on === "" && resolution_reason === "";
  if (isOpen) return;
  if (resolution === null) refuse("resolution", "is required with a commit, date or reason of a resolution");
  const needsCommit = resolution !== "dropped" || resolved_commit !== "";
  if (needsCommit && !COMMIT.test(resolved_commit)) refuse("resolved_commit", `must be 7 to 40 hex digits, got ${JSON.stringify(resolved_commit)}`);
  if (!DATE.test(resolved_on)) refuse("resolved_on", `must be a date YYYY-MM-DD, got ${JSON.stringify(resolved_on)}`);
  if (isBlank(resolution_reason)) refuse("resolution_reason", "must say why the finding is resolved");
}

function refuseWrongAssessment({ gain, complexity, reopened_on }: Finding): void {
  if (!gain) refuse("gain", "is required to confirm a finding");
  if (!complexity) refuse("complexity", "is required to confirm a finding");
  if (isTooCostly(gain, complexity) && reopened_on === "") refuse("status", "cannot be confirmed for a small gain at high complexity: reject it");
}

export function isTooCostly(gain: Level, complexity: Level): boolean {
  return gain === "small" && complexity === "high";
}

/** The finding whose resolution counts for `finding`: itself or, for a duplicate, its original; undefined without one. */
export function resolvingFinding(finding: Finding, findings: readonly Finding[]): Finding | undefined {
  if (finding.resolution) return finding;
  if (finding.status !== "duplicate") return undefined;
  const original = findings.find(({ id }) => id === finding.duplicate_of);
  return original && resolvingFinding(original, findings);
}

export function isResolved(finding: Finding, findings: readonly Finding[]): boolean {
  return resolvingFinding(finding, findings) !== undefined;
}

/** Whether `finding` is resolved because its problem is gone, not dropped on purpose. */
export function isResolvedAsGone(finding: Finding, findings: readonly Finding[]): boolean {
  const resolution = resolvingFinding(finding, findings)?.resolution;
  return resolution === "fixed" || resolution === "obsolete";
}

type OldFields = { kind: string; rank: (typeof IMPACTS)[number]; file: string; line: number; evidence: string | Evidence[] };
/** With `impact`, `problem` and entries as `evidence` once a later edit set them. */
type OldFinding = Omit<Finding, "category" | "impact" | "problem" | "evidence"> &
  Partial<Pick<Finding, "impact" | "problem">> & OldFields;

function isOldFinding(stored: Finding | OldFinding): stored is OldFinding {
  return "kind" in stored;
}

/** The old format's fields under their present names; an impact set by a later verdict wins over the old rank. */
function renamedFields({ kind, rank, file, line: lineNumber, evidence, ...kept }: OldFinding): Finding {
  const present = { ...kept, category: kind, impact: kept.impact ?? rank };
  if (typeof evidence !== "string") return { ...present, problem: kept.problem ?? "", evidence };
  return { ...present, problem: evidence, evidence: [{ file, line: lineNumber }] };
}

/** A stored finding, in the old format too, in the present shape; a field it was stored without has its default. */
export function currentFinding(stored: Finding): Finding {
  const finding: Finding = { ...UNSTORED_VALUES, ...(isOldFinding(stored) ? renamedFields(stored) : stored) };
  const { session, chat, task, at } = finding;
  const sightings = finding.sightings.length > 0 ? finding.sightings : [{ session, chat, task, date: at }];
  return { ...finding, sightings };
}

function validateFinding({ id, changes, items }: RecordWrite<typeof FINDING_FIELDS>): void {
  const held = items.find((item) => item.id === id);
  const isEdit = held !== undefined;
  // Not from the write's `values`: they lack the fields only the old format has.
  const values = currentFinding({ ...held, ...changes } as Finding);
  refuseBlankRequired(FINDING_FIELDS, values);
  // Not on every edit: evidence stored in the old format never met these rules and must not block a verdict.
  if (changes.evidence !== undefined) refuseWrongEvidence(changes.evidence, values.imported_from !== "");
  if (changes.sightings !== undefined) refuseWrongSightings(changes.sightings);
  if (changes.explanation) explanationAt(changes.explanation, "explanation");
  refuseWrongFailures(values.explain_failures);
  refuseWrongDateTime("reopened_on", values.reopened_on);
  refuseWrongDateTime("checked_on", values.checked_on);
  if (values.commit !== "" && !COMMIT.test(values.commit)) refuse("commit", `must be 7 to 40 hex digits, got ${JSON.stringify(values.commit)}`);
  const isImportedAlready = values.imported_from !== "" && items.some((item) => item.id !== id && item.imported_from === values.imported_from);
  if (isImportedAlready) refuse("imported_from", `must be unique, but ${values.imported_from} is imported already`);
  refuseWrongBoundary(values.category, values.boundary);
  refuseWrongResolution(values);

  const isEditOfStatus = isEdit && changes.status !== undefined;
  if (isEditOfStatus && changes.status === "proposed" && !changes.reopened_on) refuse("status", "cannot go back to proposed");
  if (isEditOfStatus && changes.status_reason === undefined) refuse("status_reason", "is required with every new status");
  if (values.status !== "proposed" && isBlank(values.status_reason)) refuse("status_reason", `must say why the finding is ${values.status}`);

  const changesAssessment = changes.status !== undefined || changes.gain !== undefined || changes.complexity !== undefined;
  if (isEdit && changesAssessment && values.status === "confirmed") refuseWrongAssessment(values);

  if (values.status !== "duplicate") return;
  const original = items.find((item) => item.id === values.duplicate_of && item.id !== id);
  if (original === undefined) {
    refuse("duplicate_of", `must be the id of another finding of the exploration, got ${JSON.stringify(values.duplicate_of)}`);
  }
  // Only when the link is set: the original may become a duplicate later, and an impact edit must stay possible then.
  const setsDuplicateLink = changes.status !== undefined || changes.duplicate_of !== undefined;
  if (setsDuplicateLink && original.status === "duplicate") {
    refuse("duplicate_of", `must name a finding that is not itself a duplicate, but ${original.id} is a duplicate of ${original.duplicate_of}`);
  }
}

export const EXPLORATION_RECORD = record("exploration", {
  describe: "One exploration of a repository",
  fields: EXPLORATION_FIELDS,
  validate({ values, changes }) {
    refuseBlankRequired(EXPLORATION_FIELDS, values);
    refuseWrongDateTime("clean_up_requested_on", changes.clean_up_requested_on ?? "");
  },
});

export const FINDING_RECORD = record("finding", {
  describe: "One finding of the exploration; list leaves out the resolved ones unless data holds all: true.",
  fields: FINDING_FIELDS,
  validate: validateFinding,
});

export type Exploration = Item<typeof EXPLORATION_RECORD.fields>;
export type Finding = Item<typeof FINDING_RECORD.fields>;

/** Where one entry of evidence points: `file:line` or the command. */
export function evidencePlace(entry: Evidence): string {
  return "file" in entry ? `${entry.file}:${entry.line}` : entry.command;
}

/** The places of a finding's evidence on one line. */
export function placesLine({ evidence }: Pick<Finding, "evidence">): string {
  return evidence.map(evidencePlace).join(", ").replace(/\s*[\r\n]\s*/g, " ");
}

/** Equal for two reports of one finding: same category, title and set of evidence places. */
export function repetitionKey({ title, category, evidence }: Pick<Finding, "title" | "category" | "evidence">): string {
  const places = [...new Set(evidence.map(evidencePlace))].toSorted();
  return JSON.stringify([title.trim(), category, places]);
}

/** Whether one of `sessions`, agent sessions or chats, recorded `finding` or saw it again. */
export function isSeenBy(finding: Finding, sessions: readonly string[]): boolean {
  return [finding, ...finding.sightings].some(({ session, chat }) => sessions.includes(session) || sessions.includes(chat));
}

/** Whether `finding` needs a verdict: it is open, and proposed or a duplicate whose original among `findings` is rejected. */
export function isJudgementDue(finding: Finding, findings: readonly Finding[]): boolean {
  if (isResolved(finding, findings)) return false;
  if (finding.status !== "duplicate") return finding.status === "proposed";
  const original = findings.find(({ id }) => id === finding.duplicate_of);
  return original?.status === "rejected";
}
