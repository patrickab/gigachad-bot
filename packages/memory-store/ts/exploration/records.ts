/**
 * The records of the exploration plugin: an exploration is one run with a goal and a yardstick, a finding one entry in
 * it, proposed by a finder and settled by a judge.
 * - The descriptions are what agents read in the generated tool. It lists no options for a choice, so each choice's
 *   description names them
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

const EXPLORATION_FIELDS = {
  goal: text({ required: true, describe: "what the exploration is to find out" }),
  yardstick: text({ required: true, describe: "what a finding is measured against: when it is worth recording" }),
  repository: line({ required: true, describe: "the repository explored" }),
};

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
  duplicate_of: line({ describe: "the id of the finding it repeats, for status duplicate; that finding must not be a duplicate itself" }),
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

function validateFinding({ id, values, changes, items }: RecordWrite<typeof FINDING_FIELDS>): void {
  refuseBlankRequired(FINDING_FIELDS, values);
  const isLineNumber = Number.isInteger(values.line) && values.line >= 1;
  if (!isLineNumber) refuse("line", `must be a whole number from 1, got ${values.line}`);
  refuseWrongBoundary(values.kind, values.boundary);

  const isEdit = items.some((item) => item.id === id);
  const isEditOfStatus = isEdit && changes.status !== undefined;
  if (isEditOfStatus && changes.status === "proposed") refuse("status", "cannot go back to proposed");
  if (isEditOfStatus && changes.status_reason === undefined) refuse("status_reason", "is required with every new status");
  if (values.status !== "proposed" && isBlank(values.status_reason)) refuse("status_reason", `must say why the finding is ${values.status}`);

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
  describe: "One finding of the exploration",
  fields: FINDING_FIELDS,
  validate: validateFinding,
});

export type Exploration = Item<typeof EXPLORATION_RECORD.fields>;
export type Finding = Item<typeof FINDING_RECORD.fields>;
