/**
 * `bun scout-runner.ts <scout dir>`: one scout's detached runner (`scouts.ts` spawns it).
 * - Waits while `SCOUT_LIMIT` scouts of its caller run, then runs the scout in a reading folder at the snapshot of its caller's
 *   folder, or at the commit its request named (`scoutSnapshotRef`, deleted on the way out; `withRoleSlot`, `runRoleChild`):
 *   read-only tools, a read-only `git` and the map tools (`context-map.ts`)
 * - The scout runs as its declaration's role: the role table picks its tools and the parts of its brief. One that judges findings
 *   (its named contract is `finding_outcomes`) writes nothing: it is offered neither `map_write` nor `report_finding` nor told of them (`withheldTools`)
 * - Its main runs through `runJob` (`base/job.ts`): a thrown error records `failed`, the snapshot ref is deleted, then the job module gives the lock up
 * - The brief is the first message itself and holds whole each overview the scout may write; `prompt.md` keeps it for the record; the scout's fixed prompt is its system
 *   prompt (its definition and protocol, `compose`)
 * - A report form of its caller's (`params.form`) stands in the brief beside the budget, which then bounds the length alone
 * - Its run facts carry its caller's wave (a task caller's: the task record's, null once the task is gone) and the
 *   declaration's plan
 * - `report.md` is the report plus, without a report form, a MEMORY section built from the written log (`writtenPaths`),
 *   not from the model; the report is what the thread hands over with `submit_report`, and a run that changed its folder hands over none
 * - The `answer` of a named contract comes with that call and is kept as given in `answer.json`
 */
import { writeFile } from "node:fs/promises";
import { join } from "node:path";
import { compose } from "./context-launcher.ts";
import { deliveredUses, taskMap } from "./context-map.ts";
import { recordMapUse, type MapUseTarget } from "./map-use.ts";
import { SCOUT_FORM_REPORT_BUDGETS, SCOUT_MEMORY_SECTION, SCOUT_REPORT_BUDGETS } from "./prompts.ts";
import type { SubagentType } from "./subagents.ts";
import { callerKey, type AgentCaller } from "./agent-runs.ts";
import { readTask } from "../task/tasks.ts";
import { composedPrompt, runRoleChild, withRoleSlot, type ComposedPrompt, type RoleRun } from "./role-child.ts";
import { FINAL_SCOUT_STATES } from "../answers.ts";
import { isAtNamedCommit, readScout, recordScoutState, reportContract, runningScouts, SCOUT_LIMIT, scoutAnswerPath, scoutJob, scoutSnapshotRef, scoutsDir, writtenPaths, type ScoutDeclaration, type ScoutParams, type ScoutReport } from "./scouts.ts";
import { git } from "../base/git.ts";
import { runJob } from "../base/job.ts";
import { withLock } from "../base/lock.ts";
import { runCommand } from "../base/run.ts";
import { errorText, FactoryError } from "../base/util.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { FINDING_OUTCOMES, SUBMIT_REPORT } from "agent-definitions/contracts";

const POLL_MS = 1_000;

/** A map entry as the scout reads it: a directory or file path, the root by name. */
const mapEntryName = (path: string) => path || "(the root)";

/** The role the scout runs as; a stored one whose role no longer runs is refused. */
function scoutRole({ role }: ScoutDeclaration): SubagentType {
  if (role === "explainer") throw new FactoryError("refused", `the role ${role} no longer runs`);
  return role;
}

/** The factory tools of its role the scout is not offered. */
function withheldTools({ answerContract }: ScoutDeclaration): readonly string[] {
  const isJudgingFindings = answerContract === FINDING_OUTCOMES.name;
  return isJudgingFindings ? ["map_write", "report_finding"] : [];
}

/** What the brief says of the report: its budget and, where the caller named one, its form. */
function reportBudget({ length, form }: ScoutParams): string {
  if (form === undefined) return SCOUT_REPORT_BUDGETS[length];
  return `${SCOUT_FORM_REPORT_BUDGETS[length]}\n\n## Report form\n\nThe report is exactly in this form:\n\n${form}`;
}

/**
 * The scout's brief: the parts of the declaration that its role's first message names, filled with the map of the directories it may write (the index of
 * directories and their reduced views at its declaration's commit, an overview it may write whole), concern, numbered questions and the report
 * budget of its length with the caller's report form; and the map views it delivered.
 */
export async function scoutBrief(declaration: ScoutDeclaration, root: string): Promise<ComposedPrompt & { delivered: MapUseTarget[] }> {
  const { writes } = declaration.params;
  const questions = declaration.params.questions.map((question, index) => `${index + 1}. ${question}`).join("\n");
  const overviews = writes.length === 0 ? "no overview" : `only the overviews of: ${writes.map(mapEntryName).join(", ")}`;
  const paths = (await isAtNamedCommit(root, declaration.id))
    ? `You write the notes your concern asks for and ${overviews}. Your folder holds commit ${declaration.commit}; your map tools read and write the map at it.`
    : `You write the note of every file you read, wherever it lies, and ${overviews}. Your folder holds your caller's folder as it is, with its uncommitted and new files; your map tools read and write the map at commit ${declaration.commit}, which may lack files git does not track there.`;
  const map = await taskMap(root, writes, declaration.commit, writes);
  const inputs = { ...map.inputs, paths, concern: declaration.concern, questions, budget: reportBudget(declaration.params) };
  return { ...composedPrompt(await compose(scoutRole(declaration), { root, withheldTools: withheldTools(declaration), ...inputs })), delivered: map.delivered };
}

/** The report's MEMORY section: each map entry of the scout's written log once; empty when it wrote none. */
async function memorySection(dir: string): Promise<string> {
  const paths = await writtenPaths(dir);
  if (paths.length === 0) return "";
  const entries = paths.map((path) => `- ${mapEntryName(path)}`);
  return `\n\n${SCOUT_MEMORY_SECTION}\n${entries.join("\n")}`;
}

/** Why a run that left no report failed. */
function failureReason({ end, edited, handOver }: RoleRun): string {
  if (end.kind !== "settled") return end.error ?? `the scout's run ended ${end.kind}`;
  if (edited.length > 0) return `the scout changed its folder (${edited.join(", ")})`;
  if (handOver.kind === "refused") return `the scout's ${SUBMIT_REPORT.name} was refused: ${handOver.reason}`;
  return `the scout ended without ${SUBMIT_REPORT.name}`;
}

async function finalState(dir: string): Promise<boolean> {
  return FINAL_SCOUT_STATES.includes((await readScout(dir)).fold.state);
}

/** Waits for a free slot of the caller (`SCOUT_LIMIT`), then records `running`. False when the scout ended meanwhile. */
async function takeSlot(dir: string, declaration: ScoutDeclaration): Promise<boolean> {
  const lock = join(scoutsDir(), callerKey(declaration.caller), "queue.lock");
  for (;;) {
    const taken = await withLock(lock, "the scout queue is busy", Infinity, async () => {
      if (await finalState(dir)) return false;
      if ((await runningScouts(declaration.caller)) >= SCOUT_LIMIT) return undefined;
      await recordScoutState(dir, "running");
      return true;
    });
    if (taken !== undefined) return taken;
    await Bun.sleep(POLL_MS);
  }
}

/** The wave a caller works for; null when none, also for a removed task. */
async function callerWave({ kind, id }: AgentCaller): Promise<string | null> {
  if (kind === "wave") return id;
  if (kind !== "task" || id === null) return null;
  return readTask(id).then((task) => task.wave, () => null);
}

async function main(dir: string): Promise<void> {
  const { declaration } = await readScout(dir);
  const role = scoutRole(declaration);
  let isStopping = false;
  process.on("SIGTERM", () => (isStopping = true));
  if (!(await takeSlot(dir, declaration))) return;

  const snapshot = await git(runCommand, declaration.repo, ["rev-parse", scoutSnapshotRef(declaration.id)]);
  const facts = { wave: await callerWave(declaration.caller), plan: declaration.plan };
  const values: Record<string, string> = {
    [AGENT_VALUE.scoutId]: declaration.id,
    [AGENT_VALUE.scoutDir]: dir,
    [AGENT_VALUE.scoutMapStore]: declaration.mapStore,
    [AGENT_VALUE.scoutCommit]: declaration.commit,
  };
  if (declaration.plan !== null) values[AGENT_VALUE.scoutPlan] = declaration.plan;
  const run = await withRoleSlot(
    { repo: declaration.repo, commit: snapshot, owner: { kind: "scout", id: declaration.id }, child: declaration.caller.kind !== "session", cancelled: () => isStopping },
    async (slot) => {
      const brief = await scoutBrief(declaration, slot.dir);
      const sessionId = crypto.randomUUID();
      await writeFile(join(dir, "prompt.md"), brief.text);
      await recordMapUse(declaration.plan, deliveredUses(brief.delivered, { role, session: sessionId, run: declaration.id }));
      return runRoleChild(role, {
        slot,
        dir: join(dir, "session"),
        sessionId,
        agentRole: role,
        withheldTools: withheldTools(declaration),
        handle: `scout:${declaration.id}`,
        caller: declaration.caller,
        agent: declaration.agent,
        rolePrompt: undefined,
        prompt: brief.text,
        promptParts: brief.parts,
        facts,
        values,
        handOver: { contract: reportContract(declaration.answerContract), expect: "required" },
        log: (text) => console.error(text),
        cancelled: () => isStopping,
      });
    },
  );
  if (await finalState(dir)) return;
  if (isStopping || run === null || run.end.kind === "cancelled") {
    await recordScoutState(dir, "cancelled");
    return;
  }
  if (run.end.kind !== "settled" || run.handOver.kind !== "accepted") {
    await recordScoutState(dir, "failed", failureReason(run));
    return;
  }
  const { report, answer } = run.handOver.value as ScoutReport;
  if (answer !== undefined) await writeFile(scoutAnswerPath(dir), JSON.stringify(answer));
  const appended = declaration.params.form === undefined ? await memorySection(dir) : "";
  await writeFile(join(dir, "report.md"), `${report.trim()}${appended}\n`);
  await recordScoutState(dir, "done");
}

if (import.meta.main) {
  const dir = process.argv[2];
  await runJob(scoutJob, dir, async () => {
    try {
      await main(dir);
    } catch (error) {
      await recordScoutState(dir, "failed", errorText(error)).catch(() => undefined);
      throw error;
    } finally {
      const { declaration } = await readScout(dir);
      // Deleting a ref that is already gone succeeds.
      await git(runCommand, declaration.repo, ["update-ref", "-d", scoutSnapshotRef(declaration.id)]);
    }
  });
}
