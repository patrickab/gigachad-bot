/**
 * `bun planner-runner.ts <primary checkout>`: the planner's detached runner, the main of its job (`plannerJob`,
 * `src/base/job.ts`): `startPlanner` spawns it holding the lock, `runJob` gives it up at exit.
 * - Hands the run what lies above plan: the graph as the agent's own `graph.get` shows it and the pool messages waiting
 *   for the repository's planner; a run that cannot fetch them fails
 * - However the agent ended, the changed plans are told (`notify/planner-report.ts`) before the run's end is recorded:
 *   a run that reads done or failed has told them, or logged why not
 * - The messages of the brief are confirmed only after a done run, whose end records their ids: a failed run leaves them
 *   waiting, and the next run confirms those a runner that died after the end did not
 */
import type { MessageId } from "harness-bridge/message-pools";
import { callFactoryTool } from "../actions/factory-tool.ts";
import { confirmMessages, pendingMessages } from "../agents/message-client.ts";
import type { PendingMessage } from "../agents/message-host.ts";
import { postAddress } from "../agents/messages.ts";
import { runJob } from "../base/job.ts";
import { errorText } from "../base/util.ts";
import { reportPlannerChanges } from "../notify/planner-report.ts";
import { messageIdsOfDoneRuns, plannerJob, readPlannerRun, recordPlannerEnd, runPlannerAgent, type PlannerEnd, type PlannerRun } from "./planner.ts";

const log = (text: string): void => console.error(text);

const plannerPost = (repo: string) => postAddress({ role: "planner", repo });

/** The waiting messages no done run has read; those one has read lost their runner before the confirm: confirmed now. */
async function unreadMessages(repo: string): Promise<PendingMessage[]> {
  const [pending, readIds] = await Promise.all([pendingMessages(plannerPost(repo)), messageIdsOfDoneRuns(repo)]);
  const isRead = ({ message }: PendingMessage): boolean => readIds.has(message.id);
  const readAlready = pending.filter(isRead).map(({ message }): MessageId => message.id);
  await confirmMessages(plannerPost(repo), readAlready);
  return pending.filter((each) => !isRead(each));
}

async function runAgent(run: PlannerRun): Promise<PlannerEnd> {
  try {
    const unread = await unreadMessages(run.repo);
    const graph = await callFactoryTool({ action: "graph.get", repo: run.repo }, "planner", { cwd: run.repo });
    const briefing = { openGraph: graph.text, messages: unread.map(({ text }) => text).join("\n\n") };
    const result = await runPlannerAgent(run, briefing, log);
    return { state: "done", result, messageIds: unread.map(({ message }) => message.id) };
  } catch (error) {
    return { state: "failed", error: errorText(error) };
  }
}

export async function runPlannerJob(repo: string): Promise<void> {
  const run = await readPlannerRun(repo);
  if (run === null || run.endedAt !== null) return;

  const end = await runAgent(run);
  await reportPlannerChanges(repo, run.id, log).catch((error: unknown) => log(`planner run ${run.id}: the changed plans were not told: ${errorText(error)}`));
  await recordPlannerEnd(repo, run.id, end);
  if (end.state === "done") await confirmMessages(plannerPost(repo), end.messageIds ?? []);
}

if (import.meta.main) {
  const repo = process.argv[2]!;
  await runJob(plannerJob, repo, () => runPlannerJob(repo));
}
