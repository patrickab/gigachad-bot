/**
 * The repository's brainstorm inside a factory session: a Pi session that holds no task and whose origin (session id) is
 * marked by `brainstorm.open` (`brainstormSession` of src/plan/brainstorm.ts, a file under the factory home). Once marked, the session gets
 * the supervisor's brainstorm tool, whose adds are stamped with this session (`sessions`), and each user turn carries the
 * changes since the last one to the records whose `sessions` names this session: the user's as id, op and each changed
 * field's one-line excerpt, the supervisor's as one line each (id, op, field names), the factory's as counts per own plan.
 * Other sessions' records and records without `sessions` never show; the tool's explicit reads still see every record.
 * The supervisor's writes are told by their author in the log, not by tool results on the branch: codemode calls the tool
 * from a script, so its results are codemode's. `by` cannot tell supervisor sessions apart: all of them write as
 * `supervisor`. The seqs read so far live in the session branch, so a reload keeps them: the `details.logs` of its last
 * `brainstorm-diff` message.
 * The tool's help names each field's format from the record schemas (src/plan/brainstorm.ts); its `data` description
 * restates the one supervisors got wrong: lines fields are arrays, and how a specification's `after` names the goals it needs.
 * Its help and `id`/`data` descriptions say how to read: list is an index, list with id one full record, list with data {plan_name} one plan's index.
 * Write answers are memory-store's one line `<op> <id> seq <n>`; a plan's start outcome is appended as a second text,
 * then one text per removed link whose code still lands with the plan. A write that changed links is acted on at once
 * (`withLinksChanged` of src/plan/link-changes.ts).
 * A thread bound as supervisor gets the same tool (`supervisorBrainstormTool`) from the supervisor's agent tool table
 * (`agent-tools.ts`); a supervisor's Pi session registers it itself
 * (`pi/supervisor-session.ts`); its digest (`threadSupervisorDigest`) is built on `supervisorDiffs` without the thread's own
 * writes (it sees their results), and the seqs told go to its supervisor binding's `seen` (the mark's baseline before).
 * By `by` alone, another supervisor session's write to the thread's record is hidden too.
 * `sessionBrainstorm` is the brainstorm as a session writes it, for the tool and for `brainstorm.call`: an approval
 * stores the branch the session's workspace lands on. The session is found by its id (its supervisor binding), never by
 * the call's working directory: the backend runs the command line elsewhere. A session without a binding, such as a Pi
 * in a terminal, counts as one without a workspace.
 */
import { realpath } from "node:fs/promises";
import { fenced } from "../views/cards.ts";
import { BRAINSTORM_DIFF, card, type FactoryCard } from "../base/card.ts";
import { BRAINSTORM_RECORDS, type BrainstormRecordName } from "../answers.ts";
import { approvingBrainstorm, brainstormSession, markBrainstormSession, openBrainstorm, recordDataSchema, sessionsOf, type Brainstorm, type BrainstormRoleName } from "../plan/brainstorm.ts";
import { withLinksChanged } from "../plan/link-changes.ts";
import { approvalPlanName, requireSpecificationEditable, startApprovedPlan } from "../plan/plan-approval.ts";
import { supervisorOf } from "../plan/plan-supervisors.ts";
import { checkedOutBranch } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { errorText, FactoryError, ifMissing, writeAtomic } from "../base/util.ts";
import { workspaceOfRoot } from "../workspace/workspace-turns.ts";
import { readSupervisorBinding, supervisorBindingPath } from "../agents/tool-server.ts";
import type { Action, Item, Schema } from "memory-store";

export { BRAINSTORM_DIFF };
export const BRAINSTORM_TOOL = "brainstorm";

export type BranchEntry = { type: string; customType?: string; details?: unknown; message?: unknown };
type LogRange = { from_seq: number; to_seq: number };
type TurnDiffDetails = { repo: string; logs: Record<string, LogRange>; card: FactoryCard };

const DATA_DESCRIPTION =
  'field values, each in the format its field names in the description; a lines field (today, requirements, constraints, from, after) is an array of single-line strings, e.g. {"today": ["first line", "second line"]}, never one string. A specification\'s after names the specifications whose result it needs, also of other plans, one line "<specification id>" or "<specification id>: <reason>" each, e.g. {"after": ["specification-12: needs its API"]}; an edit replaces the whole list. Its from says only where it comes from and orders nothing. With list, the field values narrow the index, e.g. {"plan_name": "<plan>"} for one plan\'s items';
const ID_DESCRIPTION = "the item edit acts on; with list, the one item to show in full";
const READING_NOTE =
  'Reading: list answers an index (id, seq and one-line fields per item); list with id answers that one record in full; list with data {"plan_name": "<plan>"} narrows the index to one plan\'s items.';

const DIFF_HEADING = "The changes to this session's brainstorm records since your last turn (the user's edits through the views; your own writes as one line each):";
const THREAD_DIGEST_HEADING =
  "The changes to this session's brainstorm records since your last factory or brainstorm call (the user's edits through the views):";
const FACTORY_COUNTS_HEADING = "# the factory's writes per plan (read them with the brainstorm tool's list)";

/** The `by` of actions shown one line each; every other `by` is the factory's, shown as counts. */
const LINE_AUTHORS: ReadonlySet<string> = new Set<BrainstormRoleName>(["user", "supervisor"]);
/** The most characters of a field the user changed shown in the digest. */
const EXCERPT_CHARS = 300;

/** Names the supervisor of the started plan `planName` when it is not `origin`, which approved it; else empty. */
async function otherOwnerText(brainstorm: Brainstorm, planName: string, origin: string): Promise<string> {
  const plan = (await brainstorm.logs.plan.state()).find((item) => item.plan_name === planName);
  const supervisor = plan && supervisorOf(plan);
  return supervisor && supervisor !== origin ? `; session ${supervisor} supervises the plan` : "";
}

/** The outcome text of a plan's start after a write. */
function startOutcome(planName: string, { declared, updated, waiting }: Awaited<ReturnType<typeof startApprovedPlan>>): string {
  return `plan ${planName}: declared waves ${declared.join(", ") || "none"}; goals changed ${updated.join(", ") || "none"}; specifications waiting ${waiting.join(", ") || "none"}`;
}

/** The branch the workspace of session `origin` lands on; null without a workspace of `repo`. */
async function workspaceTarget(repo: string, origin: string): Promise<string | null> {
  const binding = await readSupervisorBinding(origin);
  if (binding === null) return null;
  const root = await ifMissing(realpath(binding.workspace), null);
  const workspace = root === null ? undefined : await workspaceOfRoot(root);
  return workspace?.repo === repo ? workspace.target : null;
}

/** The branch a plan of `repo` that session `origin` approves lands on: its workspace's, else the one checked out in `repo`. */
async function approvalTarget(repo: string, origin: string): Promise<string> {
  const target = await workspaceTarget(repo, origin);
  if (target !== null) return target;
  try {
    return await checkedOutBranch(runCommand, repo);
  } catch (error) {
    // Without a branch checked out the approval stays written, and the plan's start names what is missing.
    if (error instanceof FactoryError && error.code === "refused") return "";
    throw error;
  }
}

/** The brainstorm of `repo` as session `origin` writes it: a plan it approves lands where the session's work does. */
export function sessionBrainstorm(repo: string, origin: string): Brainstorm {
  return approvingBrainstorm(repo, origin, () => approvalTarget(repo, origin));
}

/** The supervisor's brainstorm tool of `brainstorm` for session `origin`, with its plan approval. */
export function supervisorBrainstormTool({ repo }: Brainstorm, origin: string): BrainstormTool {
  const brainstorm = sessionBrainstorm(repo, origin);
  return withApproval(brainstorm, origin, brainstorm.role("supervisor").tool(BRAINSTORM_TOOL));
}

export type BrainstormTool = ReturnType<ReturnType<Brainstorm["role"]>["tool"]>;
type ToolParams = { record: string; op: string; id?: string; data?: Record<string, unknown> };

/**
 * The tool plus `startApprovedPlan` after a successful add or edit of a plan or specification, its outcome appended to
 * the text, then what follows from changed links; an edit of a specification its wave does not allow is refused before
 * anything is written.
 */
function withApproval(brainstorm: Brainstorm, origin: string, tool: BrainstormTool): BrainstormTool {
  const { parameters } = tool;
  const writeAndStart = async (...args: Parameters<BrainstormTool["execute"]>) => {
    const { record, op, id, data } = args[1] as ToolParams;
    const answer = await tool.execute(...args);
    const isPlanWrite = (op === "add" || op === "edit") && (BRAINSTORM_RECORDS as readonly string[]).includes(record);
    if (answer.isError || !isPlanWrite) return answer;
    const written = op === "add" ? { plan_name: data?.plan_name } : (await brainstorm.log(record as BrainstormRecordName).state()).find((item) => item.id === id);
    const planName = approvalPlanName(record, (written ?? null) as Item | null);
    if (planName === undefined) return answer;
    const outcome = await startApprovedPlan(brainstorm.repo, planName, { origin }).then(
      async (start) => `${startOutcome(planName, start)}${await otherOwnerText(brainstorm, planName, origin)}`,
      (error: unknown) => `plan ${planName} did not start (the item stays written): ${errorText(error)}`,
    );
    return { ...answer, content: [...answer.content, { type: "text" as const, text: outcome }] };
  };
  return {
    ...tool,
    description: `${tool.description}\n${READING_NOTE}`,
    parameters: {
      ...parameters,
      properties: { ...parameters.properties, id: { type: "string", description: ID_DESCRIPTION }, data: recordDataSchema(DATA_DESCRIPTION) },
    },
    async execute(...args: Parameters<BrainstormTool["execute"]>) {
      const { record, op, id, data } = args[1] as ToolParams;
      if (record === "specification" && op === "edit" && id !== undefined) {
        const refusal = await requireSpecificationEditable(brainstorm, id, data).then(() => null, (error: unknown) => errorText(error));
        if (refusal !== null) return { content: [{ type: "text" as const, text: refusal }], details: undefined, isError: true };
      }
      const { answer, notes } = await withLinksChanged(brainstorm, { origin }, () => writeAndStart(...args));
      return { ...answer, content: [...answer.content, ...notes.map((text) => ({ type: "text" as const, text }))] };
    },
  };
}

/** Per log, the to_seq of the latest diff message on the branch that holds that log, over the mark's baseline. */
function seenSeqs(repo: string, baseline: Record<string, number>, branch: Iterable<BranchEntry>): Record<string, number> {
  const seen: Record<string, number> = { ...baseline };
  for (const entry of branch) {
    const details = entry.details as TurnDiffDetails | undefined;
    if (entry.type !== "custom_message" || entry.customType !== BRAINSTORM_DIFF || details?.repo !== repo) continue;
    for (const [log, range] of Object.entries(details.logs)) seen[log] = range.to_seq;
  }
  return seen;
}

/** One line for a supervisor's write: the supervisor already holds its values. */
function supervisorWriteLine(action: Action): string {
  const fieldNames = Object.keys(action.data ?? {}).join(", ");
  return `seq ${action.seq} ${action.op} ${action.id} by you${fieldNames === "" ? "" : `: ${fieldNames}`}`;
}

/** A field value on one line, cut at `EXCERPT_CHARS`: a long multi-line text would flood every turn. */
function excerpt(value: unknown): string {
  const text = Array.isArray(value) ? value.join(" / ") : typeof value === "string" ? value : String(JSON.stringify(value));
  const oneLine = text.replace(/\s+/g, " ").trim();
  return oneLine.length > EXCERPT_CHARS ? `${oneLine.slice(0, EXCERPT_CHARS)}…` : oneLine;
}

/** The schema's diff line of a user's write, each changed field shown as its excerpt. */
function userWriteLine(shown: Schema, action: Action): string {
  const data = action.data === undefined ? undefined : Object.fromEntries(Object.entries(action.data).map(([field, value]) => [field, excerpt(value)]));
  return shown.diff([{ ...action, data }]);
}

function diffCard(logs: Record<string, LogRange>, text: string): FactoryCard {
  const names = Object.entries(logs).map(([log, range]) => {
    const added = range.to_seq - range.from_seq;
    return added > 0 ? `${log}.supervisor +${added}` : `${log}.supervisor`;
  });
  return card("brainstorm", "quiet", `changes: ${names.join(", ")}`, { text: fenced(text) });
}

function diffMessage(repo: string, logs: Record<string, LogRange>, text: string) {
  const details: TurnDiffDetails = { repo, logs, card: diffCard(logs, text) };
  return { customType: BRAINSTORM_DIFF, content: `${DIFF_HEADING}\n\n${text}`, display: true, details };
}

/**
 * The supervisor's view of each brainstorm log's changes since the seqs `seen` to the records of session `origin`, with
 * the seq range read per log; the range spans every action, so other records' changes are passed over for good.
 * `showsOwnWrites`: the supervisor's writes as one line each, else not at all.
 */
export async function supervisorDiffs(
  brainstorm: Brainstorm,
  origin: string,
  seen: Record<string, number>,
  showsOwnWrites: boolean,
): Promise<{ text: string; logs: Record<string, LogRange> }> {
  const logs: Record<string, LogRange> = {};
  const parts: string[] = [];
  const sessionPlans = (await brainstorm.logs.plan.state()).filter((plan) => sessionsOf(plan).includes(origin));
  const planRecords = new Map(sessionPlans.map((plan) => [plan.id, plan]));
  const countsByPlan = new Map<string, Map<BrainstormRecordName, Set<string>>>();
  for (const name of BRAINSTORM_RECORDS) {
    const log = brainstorm.log(name);
    const fromSeq = seen[name];
    const history = await log.since(0);
    // A record's sessions are set on its add, by the edit that adopts it or by a plan's handover; read from the log, they outlive a remove.
    const sessionsById = new Map(history.filter((action) => action.data?.sessions !== undefined).map((action) => [action.id, sessionsOf(action.data)]));
    const isSessionRecord = (action: Action) => sessionsById.get(action.id)?.includes(origin) ?? false;
    const changes = history.filter((action) => action.seq > fromSeq);
    logs[name] = { from_seq: fromSeq, to_seq: Math.max(fromSeq, ...changes.map((action) => action.seq)) };
    const actions = changes.filter(isSessionRecord);
    const shown = log.schema("supervisor");
    const lineActions = actions.filter((action) => LINE_AUTHORS.has(action.by) && (showsOwnWrites || action.by !== "supervisor"));
    const lines = lineActions.map((action) => (action.by === "supervisor" ? supervisorWriteLine(action) : userWriteLine(shown, action))).filter((line) => line !== "");
    if (lines.length > 0) parts.push(`# ${name}\n${lines.join("\n")}`);
    const factoryActions = actions.filter((action) => !LINE_AUTHORS.has(action.by));
    if (factoryActions.length === 0) continue;
    const liveItems = new Map((await log.state()).map((item) => [item.id, item as Item]));
    for (const action of factoryActions) {
      const item = liveItems.get(action.id!);
      if (item === undefined) continue;
      const planId = planRecords.has(item.id) ? item.id : ((item.from ?? []) as string[]).find((id) => planRecords.has(id));
      if (planId === undefined) continue;
      const counts = countsByPlan.get(planId) ?? new Map<BrainstormRecordName, Set<string>>();
      countsByPlan.set(planId, counts);
      counts.set(name, (counts.get(name) ?? new Set()).add(item.id));
    }
  }
  if (countsByPlan.size > 0) {
    const lines = [...countsByPlan].map(([planId, counts]) => {
      const tallies = BRAINSTORM_RECORDS.filter((name) => counts.has(name)).map((name) => `${name} ${counts.get(name)!.size}`);
      return `- ${planRecords.get(planId)!.plan_name}: ${tallies.join(", ")}`;
    });
    parts.push([FACTORY_COUNTS_HEADING, ...lines].join("\n"));
  }
  return { text: parts.join("\n\n"), logs };
}

/** The marked brainstorm's turn diff for its supervisor. */
export async function brainstormDiffMessage(origin: string, branch: Iterable<BranchEntry>) {
  const mark = brainstormSession(origin);
  if (mark === null) return undefined;
  // A mark from before baselines were stored: its first turn sets the baseline and sends no history.
  if (mark.seqs === undefined) {
    await markBrainstormSession(origin, mark.repo);
    return undefined;
  }
  const brainstorm = await openBrainstorm(mark.repo);
  const diff = await supervisorDiffs(brainstorm, origin, seenSeqs(mark.repo, mark.seqs, branch), true);
  if (diff.text === "") return undefined;
  return diffMessage(mark.repo, diff.logs, diff.text);
}

/**
 * What changed in the brainstorm records of the bound supervisor thread `session` since it was last told; null when
 * nothing did, or the session is unbound or opened no brainstorm. `tell` records the seqs read as the binding's `seen`.
 */
export async function threadSupervisorDigest(session: string): Promise<{ text: string; tell(): Promise<void> } | null> {
  const binding = await readSupervisorBinding(session);
  const mark = brainstormSession(session);
  if (binding === null || mark === null) return null;
  // A thread's mark is written by today's `brainstorm.open`, which always stores the baseline.
  const baseline = binding.seen ?? mark.seqs!;
  const diff = await supervisorDiffs(await openBrainstorm(mark.repo), session, baseline, false);
  const seen = Object.fromEntries(Object.entries(diff.logs).map(([log, range]) => [log, range.to_seq]));
  const recordSeen = async () => {
    // Re-read: a binding revoked meanwhile stays gone.
    const current = await readSupervisorBinding(session);
    if (current !== null) await writeAtomic(supervisorBindingPath(session), JSON.stringify({ ...current, seen }));
  };
  if (diff.text === "") {
    // Skip the actions that showed nothing, so a later read scans only new ones.
    const isBehind = Object.entries(seen).some(([log, seq]) => seq !== (baseline as Record<string, number>)[log]);
    if (isBehind) await recordSeen();
    return null;
  }
  return {
    text: `${THREAD_DIGEST_HEADING}\n\n${diff.text}`,
    tell: recordSeen,
  };
}
