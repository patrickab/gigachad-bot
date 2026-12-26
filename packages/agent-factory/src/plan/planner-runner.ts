/**
 * `bun planner-runner.ts <primary checkout>`: the planner's detached runner, the main of its job (`plannerJob`,
 * `src/base/job.ts`): `startPlanner` spawns it holding the lock, `runJob` gives it up at exit.
 * - Hands the run what lies above plan: the graph as the agent's own `graph.get` shows it and the waiting messages
 * - However the agent ended, the changed plans are told (`notify/planner-report.ts`) before the run's end is recorded:
 *   a run that reads done or failed has told them, or logged why not
 * - The messages of the brief are taken last and only after a done run: a runner that dies before leaves them waiting
 */
import { callFactoryTool } from "../actions/factory-tool.ts";
import { runJob } from "../base/job.ts";
import { errorText } from "../base/util.ts";
import { plannerInbox, takePlannerMessages, type PlanMessage } from "../notify/plan-messages.ts";
import { reportPlannerChanges } from "../notify/planner-report.ts";
import { plannerJob, readPlannerRun, recordPlannerEnd, runPlannerAgent, type PlannerEnd, type PlannerRun } from "./planner.ts";

const log = (text: string): void => console.error(text);

/** A message with the plan record id an answer goes to. */
function messageText({ at, from, text }: PlanMessage): string {
  const isFromPlan = from.kind !== "planner" && from.plan !== null;
  const sender = isFromPlan ? `the ${from.kind} of ${from.plan}` : `a ${from.kind} without a plan, who cannot be answered`;
  return `### From ${sender} (${at})\n\n${text}`;
}

/** Runs the agent; answers its end and the messages that are done with. */
async function runAgent(run: PlannerRun): Promise<{ end: PlannerEnd; readMessageIds: string[] }> {
  try {
    const inbox = await plannerInbox(run.repo);
    const graph = await callFactoryTool({ action: "graph.get", repo: run.repo }, "planner", { cwd: run.repo });
    const briefing = { openGraph: graph.text, messages: inbox.map(messageText).join("\n\n") };
    const result = await runPlannerAgent(run, briefing, log);
    return { end: { state: "done", result }, readMessageIds: inbox.map((message) => message.id) };
  } catch (error) {
    return { end: { state: "failed", error: errorText(error) }, readMessageIds: [] };
  }
}

export async function runPlannerJob(repo: string): Promise<void> {
  const run = await readPlannerRun(repo);
  if (run === null || run.endedAt !== null) return;

  const { end, readMessageIds } = await runAgent(run);
  await reportPlannerChanges(repo, run.id, log).catch((error: unknown) => log(`planner run ${run.id}: the changed plans were not told: ${errorText(error)}`));
  await recordPlannerEnd(repo, run.id, end);
  await takePlannerMessages(repo, readMessageIds);
}

if (import.meta.main) {
  const repo = process.argv[2]!;
  await runJob(plannerJob, repo, () => runPlannerJob(repo));
}
