/**
 * The factory's side of the tool `report_finding`: which categories an agent has and where its report comes from. The
 * tool's text and checks are `memory-store/report-finding`, the log of a repository's findings `memory-store/exploration`.
 * - Serves the agent tool table (`actions/agent-tools.ts`) and a task's own Pi session (`pi/task-session.ts`)
 * - An agent's work (task, wave, plan) comes from its agent values, a scout's from its caller; any of them may be missing
 * - The chat of a finding is the one its plan came from: the plan's `origin`, else the first session of its plan record
 * - A thread of an older release has no categories in its record, also after a resume: it has the factory's defaults,
 *   in the listing and in the check of its calls
 * - A call of the old tool `feedback` (`feedback.ts`) has no evidence and need not fit the repository's categories, so
 *   it is stored as an import of its own
 * - Every stored report wakes the repository's explainer (`agents/explainers.ts`). The agent waits for that start alone,
 *   and a failure of it goes to the factory's tool failures, never to the agent: its report is stored
 */
import type { Schema } from "harness-bridge/schema";
import { importFindings, reportAnswer, reportFinding, type ReportSource } from "memory-store/exploration";
import { headCommit, repoStoreName } from "memory-store/repo-map";
import { checkedReport, findingCategories, reportFindingSpec, type FindingCategories } from "memory-store/report-finding";
import { wakeExplainers } from "../agents/explainers.ts";
import { readScout } from "../agents/scouts.ts";
import { readThreadRecord, type ThreadRecord } from "../agents/tool-server.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { primaryCheckout } from "../base/git.ts";
import { appendToolFailure } from "../base/run-facts.ts";
import { runCommand } from "../base/run.ts";
import { errorText, FactoryError } from "../base/util.ts";
import { readTask, type TaskRecord } from "../task/tasks.ts";
import { sessionsOf } from "./brainstorm.ts";
import { feedbackFinding, storePlanRecord, type FeedbackParams } from "./feedback.ts";
import { readPlanState } from "./plan-state.ts";

/** The factory work an agent does; a missing or empty field: none. `plan`: the plan store's name. */
export interface AgentWork {
  task?: string | null;
  wave?: string | null;
  plan?: string | null;
}

/** Who reports: `session` is the thread's id, `cwd` its folder. */
export interface FindingReporter {
  session: string;
  role: string;
  cwd: string;
  categories: FindingCategories;
  work: AgentWork;
}

/** The tool as an agent with `categories` is shown it. */
export function reportFindingTool(categories: FindingCategories) {
  const { name, description, parameters } = reportFindingSpec(categories);
  return {
    name,
    label: "Report finding",
    description,
    promptSnippet: "Report something you noticed while working that is worth acting on",
    parameters: parameters as Schema,
  };
}

const categoriesOf = (record: ThreadRecord | null): FindingCategories => record?.findingCategories ?? findingCategories({ isFactoryAgent: true });

/** The categories the thread `session` was launched with. */
export async function threadFindingCategories(session: string): Promise<FindingCategories> {
  return categoriesOf(await readThreadRecord(session));
}

/** Stores the report of the engine thread `session`; answers the text for the agent. */
export async function reportThreadFinding(input: Record<string, unknown>, session: string, cwd: string): Promise<string> {
  const record = await requireThreadRecord(session);
  return reportAgentFinding(input, { session, role: record.role, cwd, categories: categoriesOf(record), work: await workOf(record.values) });
}

/** Stores a call of the old tool `feedback` of the engine thread `session`; answers the text for the agent. */
export async function reportThreadFeedback(feedback: FeedbackParams, session: string, cwd: string): Promise<string> {
  if (feedback.what.trim() === "") throw new FactoryError("invalid", "what must not be empty");
  const { role, values } = await requireThreadRecord(session);
  const work = await workOf(values);
  if (!work.task && !work.wave) throw new FactoryError("refused", "this session holds no task");

  const source = await reportSource({ session, role, cwd, work });
  const { chat = "", task = "", wave = "", plan = "" } = source;
  // An id no brainstorm record and no other call has.
  const imported = { ...source, ...feedbackFinding(feedback), imported_from: `feedback-call/${crypto.randomUUID()}`, date: new Date().toISOString(), chat, task, wave, plan };
  await importFindings(await repoStoreName(cwd), [imported]);
  return "Feedback recorded.";
}

async function requireThreadRecord(session: string): Promise<ThreadRecord> {
  const record = await readThreadRecord(session);
  if (record === null) throw new FactoryError("refused", `no factory thread record for session ${session}`);
  return record;
}

/** Stores the report of a factory agent in its repository's log; answers the text for the agent. */
export async function reportAgentFinding(input: Record<string, unknown>, reporter: FindingReporter): Promise<string> {
  const report = checkedReport(input, reporter.categories);
  const source = await reportSource(reporter);
  const outcome = await reportFinding(await repoStoreName(reporter.cwd), report, source);
  await wakeExplainerOf(reporter.cwd);
  return reportAnswer(outcome);
}

/** Lets the explainer of `cwd`'s repository look for waiting findings; never throws. */
async function wakeExplainerOf(cwd: string): Promise<void> {
  try {
    await wakeExplainers((await primaryCheckout(runCommand, cwd)).primary);
  } catch (error) {
    const failure = { tool: "explainers", action: "wake", error: errorText(error), agent: "" };
    await appendToolFailure(null, failure, "factory").catch((logError: unknown) => {
      console.error("factory: recording a failure to wake the explainer failed", error, logError);
    });
  }
}

async function reportSource({ session, role, cwd, work }: Omit<FindingReporter, "categories">): Promise<ReportSource> {
  return {
    session,
    chat: work.plan ? await planChat(work.plan) : undefined,
    task: work.task ?? undefined,
    wave: work.wave ?? undefined,
    plan: work.plan ?? undefined,
    commit: await headCommit(cwd),
    by: role,
  };
}

export const taskWork = ({ id, wave, plan }: TaskRecord): AgentWork => ({ task: id, wave, plan });

/** The work of the agent holding the agent values `values`. */
async function workOf(values: Record<string, string>): Promise<AgentWork> {
  const task = values[AGENT_VALUE.taskId];
  if (task) return taskWork(await readTask(task));
  const scoutDir = values[AGENT_VALUE.scoutDir];
  if (scoutDir) return scoutWork(scoutDir);
  return {
    task: values[AGENT_VALUE.reviewTask],
    wave: values[AGENT_VALUE.reviewWave] ?? values[AGENT_VALUE.orchestratorWave],
    plan: values[AGENT_VALUE.reviewPlan] ?? values[AGENT_VALUE.orchestratorPlan] ?? values[AGENT_VALUE.architectPlan],
  };
}

/** The work of the scout's caller. */
async function scoutWork(scoutDir: string): Promise<AgentWork> {
  const { caller, plan } = (await readScout(scoutDir)).declaration;
  if (caller.kind === "task" && caller.id !== null) return { ...taskWork(await readTask(caller.id)), plan };
  return { wave: caller.kind === "wave" ? caller.id : null, plan };
}

/** The chat the plan of the store `plan` came from; undefined when the store is no plan or its records name none. */
export async function planChat(plan: string): Promise<string | undefined> {
  const planState = await readPlanState(plan);
  if (planState === null) return undefined;
  if (planState.origin !== null) return planState.origin;
  const brainstormPlan = await storePlanRecord(plan);
  return sessionsOf(brainstormPlan?.record)[0];
}
