/**
 * The records of the exploration plugin: an exploration is one run with a goal and a yardstick, a finding one entry in
 * it, proposed by a finder and settled by a judge.
 * - The descriptions are what agents read in the generated tool. It lists no options for a choice, so each choice's
 *   description names them
 * - A confirmed finding carries the judge's `gain` and `complexity`; a small gain at high complexity is never confirmed.
 *   A finding judged before these fields existed lacks them
 * - A resolution says what became of a finding afterwards. It stands beside the verdict and never changes it; its
 *   fields are set together and emptied together, only a dropped finding needs no commit. A finding stored before they
 *   existed lacks them
 * - `session` is filled in on every add from the environment, never by the finder; a finding stored before it existed has none
 * - The reason of a verdict is named `status_reason`: a log's tool keeps `reason` for the why of any write and never
 *   passes it on as a field
 * - Rules that hold on every write path live in `validate`, not in a role's schema: a direct write to the log passes no
 *   schema. The log refuses a missing required field itself, a blank one passes it
 * - Works with the log primitive through `ts/plugin-kit.ts`; `report.ts` renders the items
 */
import { choice, line, lines, MemoryStoreError, number, record, text, type Field, type Item, type RecordWrite } from "../plugin-kit.ts";

export const FINDING_KINDS = ["bug", "security", "performance", "structure", "map error"] as const;
/** From the highest impact to the lowest, the order of the report. */
export const RANKS = ["critical", "high", "medium"] as const;
export const STATUSES = ["proposed", "confirmed", "rejected", "duplicate"] as const;
export const RESOLUTIONS = ["fixed", "obsolete", "dropped"] as const;
/** How much a change gains and how much complexity it adds, from the most to the least. */
export const LEVELS = ["high", "medium", "small"] as const;

/** What the levels of a judge's assessment mean: judges never see each other's work, and the overview sorts by them. */
export const GAIN_SCALE = "high: users or every agent run notice it, medium: noticeable on one path, small: local tidiness";
export const COMPLEXITY_SCALE = "high: a new concept or several modules change, medium: one module changes, small: a few lines, or less code than before";

/** The judge's assessment of a finding that has none. */
export const UNASSESSED = { gain: null, complexity: null };

/** The resolution fields of a finding that has none. */
export const OPEN_RESOLUTION = { resolution: null, resolved_commit: "", resolved_on: "", resolution_reason: "" };

const COMMIT = /^[0-9a-f]{7,40}$/i;
const DATE = /^\d{4}-\d{2}-\d{2}$/;

const EXPLORATION_FIELDS = {
  goal: text({ required: true, describe: "what the exploration is to find out" }),
  yardstick: text({ required: true, describe: "what a finding is measured against: when it is worth recording" }),
  repository: line({ required: true, describe: "the repository explored" }),
};

/**
 * The agent session this process runs for, "" when unknown: `MEMORY_STORE_SESSION`, which gigachad's terminals set, else
 * `PI_SESSION_ID` of an agent's own shell.
 */
const CALLING_SESSION = process.env.MEMORY_STORE_SESSION ?? process.env.PI_SESSION_ID ?? "";

const FINDING_FIELDS = {
  title: line({ required: true, describe: "the problem in one line" }),
  kind: choice(FINDING_KINDS, {
    required: true,
    describe: `one of ${FINDING_KINDS.join(", ")}; map error: the repository's map says something the source contradicts`,
  }),
  area: line({ required: true, describe: "the part of the repository it concerns, worded the same for every finding of that part" }),
  file: line({ required: true, describe: "the file that shows it, relative to the repository's root" }),
  line: number({ required: true, describe: "the line in that file, a whole number from 1" }),
  evidence: text({ required: true, describe: "what in the source proves it, with the code quoted" }),
  proposed_change: text({ required: true, describe: "what to change, and where" }),
  expected_gain: text({ required: true, describe: "what gets better, measured against the exploration's yardstick" }),
  added_complexity: text({ required: true, describe: "what the change costs in code, concepts or upkeep" }),
  rank: choice(RANKS, { required: true, describe: `impact, one of ${RANKS.join(", ")}; a finding of low impact is not recorded` }),
  boundary: lines({
    describe:
      "only for a finding of kind structure about a line to draw between parts: the folders on its sides, at least two, relative to the repository's root; left out for every other finding",
  }),
  status: choice(STATUSES, {
    initial: "proposed",
    describe: `one of ${STATUSES.join(", ")}; a finding starts as proposed, the others are verdicts`,
  }),
  status_reason: text({ describe: "why the finding has its verdict; every verdict brings its own" }),
  gain: choice(LEVELS, {
    nullable: true,
    describe: `the judge's assessment of what the change gains, ${GAIN_SCALE}; required to confirm a finding`,
  }),
  complexity: choice(LEVELS, {
    nullable: true,
    describe: `the judge's assessment of the complexity the change adds, ${COMPLEXITY_SCALE}; required to confirm a finding, high for a small gain is a reason to reject it`,
  }),
  duplicate_of: line({ describe: "the id of the finding it repeats, for status duplicate; that finding must not be a duplicate itself" }),
  resolution: choice(RESOLUTIONS, {
    nullable: true,
    describe: `one of ${RESOLUTIONS.join(", ")}; what became of the finding, dropped: dropped on purpose; null while it is open`,
  }),
  resolved_commit: line({ describe: "the commit the resolution was checked at; may be empty for dropped" }),
  resolved_on: line({ describe: "the date of the resolution" }),
  resolution_reason: line({ describe: "why the finding has its resolution" }),
  session: line({ initial: CALLING_SESSION, describe: "the agent session whose search recorded it, set by the store; empty when unknown" }),
};

function refuse(field: string, rule: string): never {
  throw new MemoryStoreError("invalid", `field ${field} ${rule}`);
}

const isBlank = (value: unknown): boolean => typeof value === "string" && value.trim() === "";

function refuseBlankRequired(fields: Record<string, Field>, values: Record<string, unknown>): void {
  const blank = Object.keys(fields).find((name) => fields[name]!.required && isBlank(values[name]));
  if (blank !== undefined) refuse(blank, "must not be blank");
}

/** `boundary` is undefined for a finding stored before the field existed. */
function refuseWrongBoundary(kind: string, boundary: readonly string[] | undefined = []): void {
  if (boundary.length === 0) return;
  if (kind !== "structure") refuse("boundary", `belongs only to a finding of kind structure, got kind ${kind}`);
  if (boundary.some(isBlank)) refuse("boundary", "must not name a blank folder");
  if (new Set(boundary).size < 2) refuse("boundary", `must name at least two different folders, got ${JSON.stringify(boundary)}`);
}

/** The fields are undefined for a finding stored before they existed. */
function refuseWrongResolution(values: Partial<Finding>): void {
  const { resolution = null, resolved_commit = "", resolved_on = "", resolution_reason = "" } = values;
  const isOpen = resolution === null && resolved_commit === "" && resolved_on === "" && resolution_reason === "";
  if (isOpen) return;
  if (resolution === null) refuse("resolution", "is required with a commit, date or reason of a resolution");
  const needsCommit = resolution !== "dropped" || resolved_commit !== "";
  if (needsCommit && !COMMIT.test(resolved_commit)) refuse("resolved_commit", `must be 7 to 40 hex digits, got ${JSON.stringify(resolved_commit)}`);
  if (!DATE.test(resolved_on)) refuse("resolved_on", `must be a date YYYY-MM-DD, got ${JSON.stringify(resolved_on)}`);
  if (isBlank(resolution_reason)) refuse("resolution_reason", "must say why the finding is resolved");
}

function refuseWrongAssessment({ gain, complexity }: Pick<Finding, "gain" | "complexity">): void {
  if (!gain) refuse("gain", "is required to confirm a finding");
  if (!complexity) refuse("complexity", "is required to confirm a finding");
  if (gain === "small" && complexity === "high") refuse("status", "cannot be confirmed for a small gain at high complexity: reject it");
}

/**
 * The finding whose resolution resolves `finding`: itself, or for a duplicate the one it repeats, through a chain of
 * duplicates; undefined while `finding` is open.
 */
export function resolvingFinding(finding: Finding, findings: readonly Finding[]): Finding | undefined {
  if (finding.resolution) return finding;
  if (finding.status !== "duplicate") return undefined;
  const original = findings.find(({ id }) => id === finding.duplicate_of);
  return original && resolvingFinding(original, findings);
}

export function isResolved(finding: Finding, findings: readonly Finding[]): boolean {
  return resolvingFinding(finding, findings) !== undefined;
}

/** Whether `finding` is resolved because its problem is gone from the source, not dropped on purpose. */
export function isResolvedAsGone(finding: Finding, findings: readonly Finding[]): boolean {
  const resolution = resolvingFinding(finding, findings)?.resolution;
  return resolution === "fixed" || resolution === "obsolete";
}

function validateFinding({ id, values, changes, items }: RecordWrite<typeof FINDING_FIELDS>): void {
  refuseBlankRequired(FINDING_FIELDS, values);
  const isLineNumber = Number.isInteger(values.line) && values.line >= 1;
  if (!isLineNumber) refuse("line", `must be a whole number from 1, got ${values.line}`);
  refuseWrongBoundary(values.kind, values.boundary);
  refuseWrongResolution(values);

  const isEdit = items.some((item) => item.id === id);
  const isEditOfStatus = isEdit && changes.status !== undefined;
  if (isEditOfStatus && changes.status === "proposed") refuse("status", "cannot go back to proposed");
  if (isEditOfStatus && changes.status_reason === undefined) refuse("status_reason", "is required with every new status");
  if (values.status !== "proposed" && isBlank(values.status_reason)) refuse("status_reason", `must say why the finding is ${values.status}`);

  const changesAssessment = changes.status !== undefined || changes.gain !== undefined || changes.complexity !== undefined;
  if (isEdit && changesAssessment && values.status === "confirmed") refuseWrongAssessment(values);

  if (values.status !== "duplicate") return;
  const original = items.find((item) => item.id === values.duplicate_of && item.id !== id);
  if (original === undefined) {
    refuse("duplicate_of", `must be the id of another finding of the exploration, got ${JSON.stringify(values.duplicate_of)}`);
  }
  // Only when the link is set: the original may become a duplicate later, and a rank edit must stay possible then.
  const setsDuplicateLink = changes.status !== undefined || changes.duplicate_of !== undefined;
  if (setsDuplicateLink && original.status === "duplicate") {
    refuse("duplicate_of", `must name a finding that is not itself a duplicate, but ${original.id} is a duplicate of ${original.duplicate_of}`);
  }
}

export const EXPLORATION_RECORD = record("exploration", {
  describe: "One exploration of a repository",
  fields: EXPLORATION_FIELDS,
  validate: ({ values }) => refuseBlankRequired(EXPLORATION_FIELDS, values),
});

export const FINDING_RECORD = record("finding", {
  describe: "One finding of the exploration; list leaves out the resolved ones unless data holds all: true.",
  fields: FINDING_FIELDS,
  validate: validateFinding,
});

export type Exploration = Item<typeof EXPLORATION_RECORD.fields>;
export type Finding = Item<typeof FINDING_RECORD.fields>;

/** Whether `finding` needs a verdict: it is open, and proposed or a duplicate whose original among `findings` is rejected. */
export function isJudgementDue(finding: Finding, findings: readonly Finding[]): boolean {
  if (isResolved(finding, findings)) return false;
  if (finding.status !== "duplicate") return finding.status === "proposed";
  const original = findings.find(({ id }) => id === finding.duplicate_of);
  return original?.status === "rejected";
}
