/**
 * The repository's brainstorm: one store `<repo dir>/brainstorm` of seven Logs (idea, question, decision, plan, specification,
 * point, feedback), shared by every session of the repository, and the roles that see them. A plan's open points come back
 * from its plan stores as `point` records whose `from` is the plan record. The `feedback` Log only holds old records:
 * agents now report findings.
 * The role tables live here, not in memory-store's log: they name this repository's Logs, which the package cannot know
 * `from` is the only link of origin: every `from` id is checked to name a live record when written; a question is answered
 * while a live decision's `from` names it (`brainstorm-graph.ts` derives it), so nothing is kept in step by hand.
 * A plan's `after` holds the links between plans of old records: no role writes it and it links nothing.
 * A specification's `after` is the only home of its goal's links (contract wave-links): every write that sets it or
 * `plan_name` is refused when `linkFaults` finds a fault in the state the whole write ends in. A record stored before the
 * field existed stays without it when read, since only then its links are taken from its `from`: never fill in a default.
 * `withPlanRecordsLock` keeps a plan's start apart from writes of approvals and names, and from giving a goal a wave or
 * the start of one. A write of an approval or name takes it itself, so its holder must make none, only writes of other
 * fields (the start's `factory_plans` and `target`).
 * A plan's `target`, the branch its store in this repository lands on, is stored by the same write that approves it, so
 * that no start sees the approval without it; which branch that is, the caller of `approvingBrainstorm` says, since a
 * session's workspace is out of reach here.
 * A plan's specifications belong to it by name: the plan log's `edit` moves them with a new name, under that lock and
 * the specification log's; a name under which their links would be faulty is refused before either log is written.
 * `sessions` names the factory sessions a record belongs to, set on add (and by a plan's handover, `plan-approval.ts`): the writing session's own, else the union of
 * its `from` records'; absent on records older than the field until a session's edit adopts them. No role's schema shows
 * or writes it.
 * A plan's `commit_title` and `commit_body` are the message of the commit that lands it: the architect's hand-over and the
 * supervisor write them, also once the plan started, and the last write holds. A write leaves both filled or both empty.
 * Every field's description starts with its value format, so the role tools' help names it; a write whose field has the
 * wrong format is refused naming the field and one valid call, before memory-store's own check, which names neither.
 * Provides `withPlanRecordsLock`, `openBrainstorm`, `approvingBrainstorm`, `findBrainstorm`, `lookBrainstorm`, `itemsByPriority`, `brainstormStore`, the user's ops `USER_OPS`, the schema of a write's data `recordDataSchema`, the session marks `markBrainstormSession`/`brainstormSession`, every brainstorm opened on this machine `openedBrainstorms`, the check of a task's `from` ids `fromParam`, a record's owners `sessionsOf`, a plan's stores `storesOfPlan`; consumes memory-store's log primitive.
 */
import { existsSync, readFileSync } from "node:fs";
import { mkdir, readdir, writeFile } from "node:fs/promises";
import { basename, join } from "node:path";
import { COMMIT_TITLE_RULE, LANDING_BODY_RULE, type LandingCommit } from "agent-definitions/contracts";
import { obj, oneOf, opt } from "harness-bridge/schema";
import { choice, line, lines, Log, number, priority, record, Role, schema, text, type Field, type Item, type RecordType, type RecordWrite } from "memory-store";
import { BRAINSTORM_RECORDS, type BrainstormLog, type BrainstormLook, type BrainstormRecordName, FEEDBACK_KINDS } from "../answers.ts";
import { withLock } from "../base/lock.ts";
import { memoryStoreRoot } from "../base/store.ts";
import { factoryHome } from "../base/home.ts";
import { FactoryError, ifMissing, writeAtomic } from "../base/util.ts";
import { requireLandingCommit } from "../task/commitmsg.ts";
import { linkFaults } from "../wave-graph/goal-links.ts";

/** How a value of `field` is written, e.g. `an array of single-line strings`. */
function formatOf(field: Field): string {
  switch (field.kind) {
    case "line": return "a single-line string";
    case "text": return "a string, may span lines";
    case "number":
    case "priority": return "a number";
    case "choice": return `one of ${field.options!.map((option) => JSON.stringify(option)).join(", ")}`;
    case "lines": return "an array of single-line strings";
    case "boolean": return "true or false";
    case "json": return "any JSON value";
  }
}

/** A valid value of `field` in place of the refused `value`: a string sent for lines becomes its lines. */
function exampleOf(field: Field, value: unknown): unknown {
  switch (field.kind) {
    case "line": return "one line";
    case "text": return "some text";
    case "number":
    case "priority": return 1;
    case "choice": return field.options![0];
    case "lines": return typeof value === "string" ? value.split("\n").map((part) => part.trim()).filter((part) => part !== "") : ["first line", "second line"];
    case "boolean": return true;
    case "json": return null;
  }
}

function isValidValue(field: Field, value: unknown): boolean {
  try {
    field.check(value);
    return true;
  } catch {
    return false;
  }
}

/** A record whose every field's description starts with its value format. */
function formattedRecord<F extends Fields>(name: string, definition: { describe: string; fields: F } & Pick<RecordType<NoInfer<F>>, "validate" | "validateResult">): RecordType<F> {
  const describedFields = Object.fromEntries(
    Object.entries(definition.fields).map(([fieldName, field]) => [fieldName, { ...field, describe: [formatOf(field), field.describe].filter((part) => part !== "").join(": ") }]),
  ) as F;
  return record(name, { ...definition, fields: describedFields });
}

/** What a record comes from: its only link of origin. */
const fromField = () => lines({ describe: "ids of the ideas, questions, decisions, plans or specifications this record comes from" });
const sessionsField = () => lines({ describe: "origins of the factory sessions the record belongs to; only their turn diffs show it", editable: false });

/** The sessions a record's values name; none for a record older than the field. */
export function sessionsOf(values: Record<string, unknown> | undefined): string[] {
  return (values?.sessions as string[] | undefined) ?? [];
}

const ideaRecord = formattedRecord("idea", {
  describe: "An idea for the repository, before it is worked out; it stays when questions are added to it.",
  fields: {
    title: line({ describe: "the idea in one line" }),
    text: text({ describe: "what the idea is about" }),
    priority: priority({ describe: "ordering, higher first" }),
    parked: choice(["yes", "no"], { describe: "yes while the owner has set the idea aside", initial: "no" }),
    from: fromField(),
    sessions: sessionsField(),
  },
});

const questionRecord = formattedRecord("question", {
  describe: "A question raised by an idea; it is answered while a live decision's from names it.",
  fields: {
    title: line({ describe: "the question in one line" }),
    text: text({ describe: "what must be settled" }),
    from: fromField(),
    sessions: sessionsField(),
  },
});

const decisionRecord = formattedRecord("decision", {
  describe: "A decision taken; it answers the questions its from names. A changed decision is an edit of it, with a reason.",
  fields: {
    title: line({ describe: "the decision in one line" }),
    text: text({ describe: "what was decided and why" }),
    priority: priority({ describe: "ordering, higher first" }),
    from: fromField(),
    sessions: sessionsField(),
  },
});

/** The plan stores the plan record names, one per repository; none before its start was claimed. */
export const storesOfPlan = (plan: Record<string, unknown> | undefined): string[] => (plan?.factory_plans as string[] | undefined) ?? [];

/** Whether the plan record names a plan store: its start was claimed. */
export const isStartedPlan = (plan: Record<string, unknown> | undefined): boolean => storesOfPlan(plan).length > 0;

/** The stores a stopped plan (`plans.stop`) takes up again once approved. */
export const stoppedStores = (plan: Record<string, unknown> | undefined): string[] => (plan?.stopped_plans as string[] | undefined) ?? [];

/** The message of the commit that lands the plan; null while nobody wrote one. */
export function landingCommitOf(plan: Record<string, unknown> | undefined): LandingCommit | null {
  // A record older than the fields has neither.
  const title = (plan?.commit_title as string | undefined) ?? "";
  const body = (plan?.commit_body as string | undefined) ?? "";
  return title === "" && body === "" ? null : { title, body };
}

/**
 * Refuses a commit message no commit may carry, and a withdrawn approval or a new name of a plan that has started: its stores and waves are found by its name.
 * For the same reason no plan is renamed to the name of a started one, whose specifications it would join.
 * A parked plan is a draft set aside: a plan is never both parked and approved, nor parked once started.
 */
function validatePlanWrite({ id, values, changes, items }: Pick<RecordWrite, "id" | "values" | "changes" | "items">): void {
  const landingCommit = landingCommitOf(values);
  const isMessageWritten = "commit_title" in changes || "commit_body" in changes;
  if (isMessageWritten && landingCommit !== null) requireLandingCommit("commit", landingCommit);
  const current = items.find((plan) => plan.id === id);
  const isStarted = isStartedPlan(current);
  const isStop = (changes.factory_plans as string[] | undefined)?.length === 0;
  if (isStarted && changes.approved === "no" && !isStop) throw new FactoryError("refused", `${id} has started: its approval can no longer change`);
  const isRename = changes.plan_name !== undefined && changes.plan_name !== current?.plan_name;
  if (isStarted && isRename) throw new FactoryError("refused", `${id} has started: its name ${current?.plan_name} can no longer change, its stores and waves are found by it`);
  if (isRename && stoppedStores(current).length > 0) throw new FactoryError("refused", `${id} was stopped: its name ${current?.plan_name} can no longer change, its finished work is found by it`);
  const isNameOfStartedPlan = items.some((plan) => plan.plan_name === changes.plan_name && isStartedPlan(plan));
  if (current && isRename && isNameOfStartedPlan) throw new FactoryError("refused", `${id} can not be renamed to ${changes.plan_name}: a started plan has that name`);
  const isParking = changes.parked === "yes";
  if (isStarted && isParking) throw new FactoryError("refused", `${id} has started: it can no longer be parked; stop it first`);
  const isParkedAndApproved = values.parked === "yes" && values.approved === "yes";
  if (isParkedAndApproved && isParking) throw new FactoryError("refused", `${id} is approved: withdraw its approval (approved no) before parking it`);
  if (isParkedAndApproved) throw new FactoryError("refused", `${id} is parked: unpark it (parked no) before approving it`);
}

const planRecord = formattedRecord("plan", {
  describe: "A plan the specifications are sent to once approved.",
  validate: validatePlanWrite,
  fields: {
    plan_name: line({ describe: "the plan's name" }),
    after: lines({ describe: "links to other plans that old records hold; they link nothing", editable: false }),
    approved: choice(["yes", "no"], { describe: "yes once the user approved the plan" }),
    architect: choice(["yes", "no"], { describe: "yes: an architect writes the contracts between the plan's goals and links goals of all open plans. Say yes for several goals, shared interfaces or overlap with another open plan; no for one clear goal (a tiny change needs no plan: tasks.start). The owner's word wins. Give why, yes or no, as this write's reason", initial: "no" }),
    factory_plans: lines({ describe: "factory plan stores the approval created for this plan; only the approval writes it", editable: false }),
    stopped_plans: lines({ describe: "factory plan stores of the plan when it was stopped, which its next approval takes up again", editable: false }),
    commit_title: line({ describe: `the title of the commit that lands the plan, written together with commit_body, also once the plan started; the architect hands both over, without one the supervisor writes them. ${COMMIT_TITLE_RULE}` }),
    commit_body: text({ describe: `the text below commit_title. ${LANDING_BODY_RULE}` }),
    target: line({ describe: "the branch the plan's work in this repository starts from and lands on; stored with the approval, empty before", editable: false }),
    priority: priority({ describe: "ordering, higher first" }),
    parked: choice(["yes", "no"], { describe: "yes while the owner has set the unapproved plan aside", initial: "no" }),
    from: fromField(),
    sessions: sessionsField(),
  },
});

/** Refuses links of the goals `changedIds` that may not stand among all live `specifications`. */
function requireGoalLinks(specifications: readonly Item[], changedIds: ReadonlySet<string>): void {
  const faults = linkFaults(specifications, changedIds);
  if (faults.length > 0) throw new FactoryError("refused", `the links between specifications are refused: ${faults.join("; ")}`);
}

/** Judges the links of the goals whose `after` or `plan_name` a write set, as it leaves them; one it also removed has none. */
function validateSpecificationLinks({ changes, items }: { changes: readonly { id: string; data: Record<string, unknown> }[]; items: Item[] }): void {
  const liveIds = new Set(items.map((item) => item.id));
  const linkChanges = changes.filter(({ id, data }) => liveIds.has(id) && ("after" in data || "plan_name" in data));
  if (linkChanges.length > 0) requireGoalLinks(items, new Set(linkChanges.map((change) => change.id)));
}

const specificationRecord = formattedRecord("specification", {
  describe: "A goal of a plan: what is today, what must hold, and its limits; approving its plan declares its wave.",
  validateResult: validateSpecificationLinks,
  fields: {
    plan_name: line({ describe: "the plan the specification belongs to" }),
    after: lines({ describe: "the goals whose result it needs, also of other plans, one `<specification id>` or `<specification id>: <reason>` per line; an edit replaces the whole list" }),
    title: line({ describe: "the goal in one line, a conventional commit title (feat: ..., fix: ...): its wave's title" }),
    repo: line({ describe: "absolute path of the repository its wave is built in; empty: this brainstorm's repository", initial: "" }),
    today: lines({ describe: "how things are today" }),
    requirements: lines({ describe: "what must hold when done" }),
    constraints: lines({ describe: "limits the work must keep" }),
    estimate: text({ describe: "the supervisor's estimate of the work, free text; empty: none given" }),
    priority: priority({ describe: "ordering, higher first" }),
    from: lines({
      describe: "ids of the ideas, questions, decisions, plans or specifications this record comes from; what its wave waits for stands in after",
    }),
    sessions: sessionsField(),
  },
});

export const POINT_KINDS = ["minor", "handover", "risk", "contract_change"] as const;
export type PointKind = (typeof POINT_KINDS)[number];

const planFromField = () => lines({ describe: "the id of the plan record whose plan store it comes from" });

const pointRecord = formattedRecord("point", {
  describe: "Something a reviewer or coder noted in a merged wave of a plan that no round acted on",
  fields: {
    key: line({ required: true, describe: "8 hex chars computed from the point's content" }),
    kind: choice(POINT_KINDS),
    state: choice(["open", "closed", "dropped"]),
    text: text(),
    file: line(),
    line: number(),
    waveId: line(),
    wave: line(),
    task: line(),
    why: text({ describe: "why the minors task left it" }),
    from: planFromField(),
    sessions: sessionsField(),
  },
});

const feedbackRecord = formattedRecord("feedback", {
  describe: "What cost an agent of a plan's wave runtime or context",
  fields: { kind: choice(FEEDBACK_KINDS), what: text({ required: true }), cost: text(), suggestion: text(), task: line(), wave: line(), from: planFromField(), sessions: sessionsField() },
});

export type BrainstormRoleName = "user" | "supervisor";

type Fields = Record<string, Field>;
type Changes<F extends Fields> = Parameters<Log<F>["add"]>[0];

type LogOf = (name: BrainstormRecordName) => Log;

/**
 * A log whose `from` ids must name live brainstorm items, checked before anything is written. An add is stamped with
 * its `sessions`: `[origin]` for the log of a session, else the sessions of the records its `from` names. A session's
 * edit of a record without `sessions` makes the session its owner.
 */
class LinkedLog<F extends Fields> extends Log<F> {
  constructor(
    owner: RecordType<F>,
    file: string,
    schemas: ConstructorParameters<typeof Log<F>>[2],
    protected readonly logOf: LogOf,
    private readonly origin: string | null,
  ) {
    super(owner, file, schemas);
  }

  override async add(data: Changes<F>, by: string, reason?: string): Promise<Item<F>> {
    this.requireFormats(data, { op: "add" });
    const linkedItems = await this.requireLinkedItems(data);
    const sessions = this.origin === null ? [...new Set(linkedItems.flatMap(sessionsOf))] : [this.origin];
    return super.add({ ...data, ...(await this.derivedFields(data, undefined)), sessions } as Changes<F>, by, reason);
  }

  override async edit(id: string, changes: Changes<F>, by: string, based_on_seq: number, reason?: string): Promise<Item<F>> {
    this.requireFormats(changes, { op: "edit", id, based_on_seq });
    await this.requireLinkedItems(changes);
    const item = await this.get(id);
    const storedChanges = { ...changes, ...(await this.derivedFields(changes, item)), ...this.adoption(item) };
    return super.edit(id, storedChanges as Changes<F>, by, based_on_seq, reason);
  }

  /** The fields the log itself stores with a write of `changes` to `item`, undefined on add. */
  protected async derivedFields(_changes: Changes<F>, _item: Item | undefined): Promise<Record<string, unknown>> {
    return {};
  }

  /** The fields by which this log's session becomes the owner of an edited record that has none. */
  protected adoption(item: Item | undefined): { sessions?: string[] } {
    const isAdopted = this.origin !== null && sessionsOf(item).length === 0;
    return isAdopted ? { sessions: [this.origin!] } : {};
  }

  /** Refuses a value of the wrong format, naming its field and the call with every such value made valid; unknown fields are left to `Log`. */
  private requireFormats(values: Changes<F>, call: { op: "add" | "edit"; id?: string; based_on_seq?: number }): void {
    const fields: Fields = this.record.fields;
    const malformed = Object.entries(values as Record<string, unknown>).filter(([name, value]) => fields[name] !== undefined && !isValidValue(fields[name], value));
    if (malformed.length === 0) return;
    const validValues = Object.fromEntries(malformed.map(([name, value]) => [name, exampleOf(fields[name]!, value)]));
    const validCall = { record: this.record.name, ...call, data: { ...values, ...validValues } };
    const [name, value] = malformed[0]!;
    throw new FactoryError("invalid", `${this.record.name} field ${name} must be ${formatOf(fields[name]!)}, got ${JSON.stringify(value)}; a valid call: ${JSON.stringify(validCall)}`);
  }

  private async requireLinkedItems(values: Changes<F>): Promise<Item[]> {
    const fromIds = (values as { from?: string[] }).from ?? [];
    const linkedItems: Item[] = [];
    for (const fromId of fromIds) linkedItems.push(await this.requireLiveItem(fromId));
    return linkedItems;
  }

  private async requireLiveItem(id: string): Promise<Item> {
    const recordName = id.slice(0, id.lastIndexOf("-"));
    const isBrainstormRecord = (BRAINSTORM_RECORDS as readonly string[]).includes(recordName);
    if (!isBrainstormRecord) throw new FactoryError("invalid", `${this.record.name} from names ${id}, which is no brainstorm record`);
    const item = (await this.logOf(recordName as BrainstormRecordName).state()).find((live) => live.id === id);
    if (!item) throw new FactoryError("invalid", `${this.record.name} from names ${id}, which is no ${recordName} of this brainstorm`);
    return item;
  }
}

/** The branch a plan approved now lands on; `""` leaves it to the plan's start. */
export type ApprovalTarget = () => Promise<string>;

/**
 * The log of the plan records: a write of an approval or a name waits for a plan's start, and a start for it.
 * A new name moves the plan's specifications before the lock is released, so no start sees the plan without them, and
 * is refused when their links may not stand under it.
 * Plan names are not unique: while a started plan has the old name too, the specifications stay with it.
 */
class PlanLog extends LinkedLog<typeof planRecord.fields> {
  constructor(
    file: string,
    logOf: LogOf,
    origin: string | null,
    private readonly repo: string,
    private readonly approvalTarget: ApprovalTarget | null,
  ) {
    super(planRecord, file, roleSchemas(planRecord), logOf, origin);
  }

  override add(...write: Parameters<LinkedLog<typeof planRecord.fields>["add"]>) {
    return withPlanRecordsLock(this.repo, () => super.add(...write));
  }

  override edit(...write: Parameters<LinkedLog<typeof planRecord.fields>["edit"]>) {
    const [id, changes] = write;
    const setsStartCondition = "approved" in changes || "plan_name" in changes;
    if (!setsStartCondition) return super.edit(...write);
    return withPlanRecordsLock(this.repo, async () => {
      const plans = await this.state();
      const oldName = plans.find((plan) => plan.id === id)?.plan_name;
      const isRename = changes.plan_name !== undefined && changes.plan_name !== oldName;
      const isOldNameStarted = plans.some((plan) => plan.plan_name === oldName && isStartedPlan(plan));
      const movesSpecifications = isRename && oldName !== undefined && !isOldNameStarted;
      return movesSpecifications ? this.renameWithSpecifications(oldName, write) : super.edit(...write);
    });
  }

  /** The `target` stored with an approval of a plan that has not started. */
  protected override async derivedFields(changes: Changes<typeof planRecord.fields>, plan: Item | undefined): Promise<{ target?: string }> {
    // A stopped plan goes on in its stores, which keep their target.
    const isApproval = changes.approved === "yes" && !isStartedPlan(plan) && stoppedStores(plan).length === 0;
    return isApproval && this.approvalTarget !== null ? { target: await this.approvalTarget() } : {};
  }

  /**
   * Runs `write`, which renames the plan `oldName`, and moves every specification of it in one append.
   * The plan is written under the specification log's lock, after the moved links were judged: a refusal of either
   * write leaves both logs as they were.
   */
  private async renameWithSpecifications(oldName: string, write: Parameters<LinkedLog<typeof planRecord.fields>["edit"]>): Promise<Item<typeof planRecord.fields>> {
    const [, { plan_name: newName }, by, , reason] = write;
    let renamedPlan: Item<typeof planRecord.fields>;
    await this.logOf("specification").appendWith(async ({ items }) => {
      const movedIds = new Set(items.filter((specification) => specification.plan_name === oldName).map((specification) => specification.id));
      const itemsAfterMove = items.map((specification) => (movedIds.has(specification.id) ? { ...specification, plan_name: newName } : specification));
      requireGoalLinks(itemsAfterMove, movedIds);
      renamedPlan = await super.edit(...write);
      return items
        .filter((specification) => movedIds.has(specification.id))
        .map((specification) => ({ op: "edit", id: specification.id, data: { plan_name: newName, ...this.adoption(specification) }, reason }));
    }, by);
    return renamedPlan!;
  }
}

export type Brainstorm = {
  repo: string;
  store: string;
  logs: {
    idea: Log<typeof ideaRecord.fields>;
    question: Log<typeof questionRecord.fields>;
    decision: Log<typeof decisionRecord.fields>;
    plan: Log<typeof planRecord.fields>;
    specification: Log<typeof specificationRecord.fields>;
    point: Log<typeof pointRecord.fields>;
    feedback: Log<typeof feedbackRecord.fields>;
  };
  /** The log of `name`, typed without its record's fields. */
  log(name: BrainstormRecordName): Log;
  role(name: BrainstormRoleName): Role;
};

const SUPERVISOR_OPS: ("add" | "edit" | "list")[] = ["add", "edit", "list"];
export const USER_OPS: ("add" | "edit" | "purge")[] = ["add", "edit", "purge"];

/** The schema of a write's `data`: the plan record's choices named by value, every other field left to its log. */
export function recordDataSchema(description: string) {
  const { architect, approved, parked } = planRecord.fields;
  const planChoices = {
    architect: opt(oneOf(architect.options!)),
    approved: opt(oneOf(approved.options!)),
    parked: opt(oneOf(parked.options!)),
  };
  // Stated, not only left out: a schema with `properties` and no `additionalProperties` reads as closed to the frontend's params check.
  return { ...obj(planChoices, { open: true, description }), additionalProperties: true };
}

/** One schema per role that sees the record, every field but `sessions` in the record's order. */
function roleSchemas(owner: RecordType) {
  const fields = Object.values(owner.fields).filter((field) => field !== owner.fields.sessions);
  return {
    supervisor: schema({ fields, ops: SUPERVISOR_OPS }),
    user: schema({ fields, ops: USER_OPS }),
  };
}

export function brainstormStore(repo: string): string {
  return `${basename(repo)}/brainstorm`;
}

const runDirectory = (repo: string): string => join(memoryStoreRoot(), brainstormStore(repo), "run");

/**
 * Runs `run` while no other process starts a plan of `repo`'s brainstorm, writes a plan's approval or name, or gives one
 * of its goals a wave or the start of one.
 * - Not reentrant; never waited for while holding a wave's log lock
 * - An aborted `signal` ends the wait with `busy`
 */
export function withPlanRecordsLock<T>(repo: string, run: () => Promise<T>, signal?: AbortSignal): Promise<T> {
  return withLock(join(runDirectory(repo), "plan-records.lock"), `the plans of ${brainstormStore(repo)} are being changed or started`, Infinity, run, signal);
}

const brainstorms = new Map<string, Brainstorm>();

export function brainstormOf(repo: string, origin: string | null): Brainstorm {
  const key = JSON.stringify([repo, origin]);
  const known = brainstorms.get(key);
  if (known) return known;
  const brainstorm = createBrainstorm(repo, origin, null);
  brainstorms.set(key, brainstorm);
  return brainstorm;
}

/** The brainstorm of `repo` as the session `origin` writes it, an approval storing `approvalTarget`'s branch with the plan. */
export function approvingBrainstorm(repo: string, origin: string, approvalTarget: ApprovalTarget): Brainstorm {
  return createBrainstorm(repo, origin, approvalTarget);
}

function createBrainstorm(repo: string, origin: string | null, approvalTarget: ApprovalTarget | null): Brainstorm {
  const fileOf = (name: BrainstormRecordName): string => join(runDirectory(repo), `${name}.jsonl`);
  // SAFETY: logOf callers use only the record-independent Log API, never record fields
  const logOf: LogOf = (name) => logs[name] as unknown as Log;
  const linkedLog = <F extends Fields>(owner: RecordType<F>) => new LinkedLog(owner, fileOf(owner.name as BrainstormRecordName), roleSchemas(owner), logOf, origin);
  const logs: Brainstorm["logs"] = {
    idea: linkedLog(ideaRecord),
    question: linkedLog(questionRecord),
    decision: linkedLog(decisionRecord),
    plan: new PlanLog(fileOf("plan"), logOf, origin, repo, approvalTarget),
    specification: linkedLog(specificationRecord),
    point: linkedLog(pointRecord),
    feedback: linkedLog(feedbackRecord),
  };
  const brainstorm: Brainstorm = {
    repo,
    store: brainstormStore(repo),
    logs,
    log: logOf,
    role(name) {
      return new Role(name, BRAINSTORM_RECORDS.map((recordName) => [brainstorm.log(recordName), name]));
    },
  };
  return brainstorm;
}

/** An empty file per repository whose brainstorm was opened, named by its URI-encoded path: a store's name holds only the last part of it. */
const openedDirectory = (): string => join(factoryHome(), "brainstorms");

/** The brainstorm of `repo` (its primary checkout), its store created when missing; with `origin`, each add is stamped as that session's. */
export async function openBrainstorm(repo: string, origin?: string): Promise<Brainstorm> {
  await mkdir(runDirectory(repo), { recursive: true });
  await mkdir(openedDirectory(), { recursive: true });
  await writeFile(join(openedDirectory(), encodeURIComponent(repo)), "");
  return brainstormOf(repo, origin ?? null);
}

/** The brainstorm of `repo`, or null when it has no brainstorm store. */
export function findBrainstorm(repo: string): Brainstorm | null {
  return existsSync(runDirectory(repo)) ? brainstormOf(repo, null) : null;
}

/** The brainstorm of `repo`; `not_found` when it has no brainstorm store. */
export function requireBrainstorm(repo: string): Brainstorm {
  if (findBrainstorm(repo) === null) throw new FactoryError("not_found", `${repo} has no brainstorm store`);
  return brainstormOf(repo, null);
}

/** `seqs`: each log's last seq when the session opened the brainstorm; absent in marks written before it was stored. */
export type BrainstormMark = { repo: string; store: string; seqs?: Record<BrainstormRecordName, number> };

const marksDirectory = (): string => join(factoryHome(), "brainstorm-sessions");

/** The mark of a factory session: keyed by origin, so it survives reloads and branches of the session. */
function markPath(origin: string): string {
  if (origin === "" || origin === "." || origin === "..") throw new FactoryError("invalid", `"${origin}" is no session id`);
  return join(marksDirectory(), `${encodeURIComponent(origin)}.json`);
}

/** Make `origin` a factory session of the brainstorm of `repo`, with each log's last seq as its baseline; a later call overwrites: a session works with the brainstorm it opened last. */
export async function markBrainstormSession(origin: string, repo: string): Promise<BrainstormMark & { seqs: Record<BrainstormRecordName, number> }> {
  const { logs } = await lookBrainstorm(await openBrainstorm(repo));
  const seqs = Object.fromEntries(BRAINSTORM_RECORDS.map((name) => [name, logs[name].seq])) as Record<BrainstormRecordName, number>;
  const mark = { repo, store: brainstormStore(repo), seqs };
  await writeAtomic(markPath(origin), JSON.stringify(mark));
  return mark;
}

/** The brainstorm `origin` opened, null for an ordinary session. */
export function brainstormSession(origin: string): BrainstormMark | null {
  const path = markPath(origin);
  if (!existsSync(path)) return null;
  try {
    return JSON.parse(readFileSync(path, "utf8")) as BrainstormMark;
  } catch (error) {
    throw new FactoryError("invalid", `the brainstorm session mark ${path} is corrupt: ${(error as Error).message}`);
  }
}

/** Every brainstorm opened on this machine that still has its store. One opened last by an older release, which kept no record of it, is found through the session marks. */
export async function openedBrainstorms(): Promise<Brainstorm[]> {
  const openedRepos = (await ifMissing(readdir(openedDirectory()), [])).map(decodeURIComponent);
  const markFiles = (await ifMissing(readdir(marksDirectory()), [])).filter((name) => name.endsWith(".json"));
  const marks = markFiles.map((name) => brainstormSession(decodeURIComponent(name.slice(0, -".json".length))));
  const repos = new Set([...openedRepos, ...marks.flatMap((mark) => mark?.repo ?? [])]);
  return [...repos].flatMap((repo) => findBrainstorm(repo) ?? []);
}

/** The log's live items, highest priority first (stable, so equal priorities keep add order). */
export async function itemsByPriority<F extends Fields>(log: Log<F>): Promise<Item<F>[]> {
  const priorityField = Object.values(log.record.fields).find((field) => field.kind === "priority");
  const items = await log.state();
  if (!priorityField) return items;
  const priorityOf = (item: Item<F>) => item[priorityField.name] as number;
  return items.toSorted((first, second) => priorityOf(second) - priorityOf(first));
}

async function logView(log: Log): Promise<BrainstormLog> {
  return { seq: await log.lastSeq(), items: await itemsByPriority(log) };
}

/** Every log of the brainstorm as the user sees it. */
export async function lookBrainstorm(brainstorm: Brainstorm): Promise<BrainstormLook> {
  const views = await Promise.all(BRAINSTORM_RECORDS.map((name) => logView(brainstorm.log(name))));
  const logs = Object.fromEntries(BRAINSTORM_RECORDS.map((name, index) => [name, views[index]])) as Record<BrainstormRecordName, BrainstormLog>;
  return { repo: brainstorm.repo, store: brainstorm.store, logs };
}

/** The brainstorm of the session's mark; null for an ordinary session or a brainstorm without store (never creates one). */
export async function sessionBrainstormLook(origin: string): Promise<BrainstormLook | null> {
  const mark = brainstormSession(origin);
  if (!mark) return null;
  const brainstorm = findBrainstorm(mark.repo);
  return brainstorm ? lookBrainstorm(brainstorm) : null;
}

/** The checked `from` ids: each a live idea or decision of the brainstorm the caller's session has open (else the task repo's); undefined when absent or empty. */
export async function fromParam(repo: string, value: string[] | undefined, origin: string | null): Promise<string[] | undefined> {
  if (value === undefined || value.length === 0) return undefined;
  if (value.some((id) => id === "")) throw new FactoryError("invalid", "from must be an array of non-empty strings");
  const brainstormRepo = (origin === null ? null : brainstormSession(origin)?.repo) ?? repo;
  const brainstorm = findBrainstorm(brainstormRepo);
  const known = new Set<string>();
  for (const name of ["idea", "decision"] as const) {
    for (const item of brainstorm === null ? [] : await brainstorm.logs[name].state()) known.add(item.id);
  }
  const unknown = value.filter((id) => !known.has(id));
  if (unknown.length > 0) throw new FactoryError("invalid", `from names no idea or decision of the brainstorm of ${brainstormRepo}: ${unknown.join(", ")}`);
  return value;
}
