/**
 * The optional planner of a repository (contract planner-run): a read-only child (`runRoleChild`, role `planner`) that
 * turns the dependencies between open plans into few links, through `graph.apply`, and hands over its result with the
 * contract `PLANNER_DONE`. A run without that ends failed.
 * - Nothing waits for it: no approval, wave or landing reads this module
 * - One detached job per repository (`plannerJob`, id: the primary checkout); its lock is what makes it one run at a
 *   time. `startPlanner` writes the run's record while it holds the lock, then `planner-runner.ts` does the work
 * - A dead runner leaves its agent's thread at work in the engine: the next start revokes and interrupts it first, so
 *   that two planners never change the graph at once
 * - A run's id is its record's, the agent value `plannerRun` and the one its graph changes carry
 *   (`notify/planner-report.ts` finds them by it): all three stay the same
 * - Records: `<factory home>/planner/<repository URI-encoded>/`: `log.jsonl` (runs and their ends), one directory per
 *   run (its fresh session, with the run's id, and `brief.md`), `lock` and `runner.log`. A run without an end whose runner died reads
 *   `interrupted`
 * - Every append to a log rewrites the empty marker `planner/<repository URI-encoded>.changed`: the notifier watches
 *   `plannersDir()` alone, so one watch hears every repository
 * - The graph's text and the waiting messages come from the runner: they are read by modules above plan
 */
import { PLANNER_DONE, type PlannerDone } from "agent-definitions/contracts";
import { randomUUID } from "node:crypto";
import { mkdir, readdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { EngineError, type Engine, type SessionId } from "harness-bridge";
import type { MessageId } from "harness-bridge/message-pools";
import { Log, record } from "memory-store";
import { sessionThread } from "../agents/agent-runs.ts";
import { checkOf } from "../agents/hand-over.ts";
import { compose } from "../agents/context-launcher.ts";
import { goalMap } from "../agents/context-map.ts";
import { composedPrompt, runRoleChild, withRoleSlot, type ComposedPrompt, type RoleRun } from "../agents/role-child.ts";
import { endLeftRun } from "../agents/thread-launch.ts";
import { revokeThread } from "../agents/tool-server.ts";
import type { AgentLaunch, PlanSpecification } from "../answers.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { loadSettings } from "../base/config.ts";
import { agentEngine } from "../base/engine.ts";
import { checkedOutBranch, git } from "../base/git.ts";
import { factoryHome } from "../base/home.ts";
import { readJob, startJob, type Job, type JobKind } from "../base/job.ts";
import { runCommand } from "../base/run.ts";
import { resolveSettings, roleTier } from "../base/settings.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { FactoryError, ifMissing, isBusy } from "../base/util.ts";
import { requireBrainstorm, type Brainstorm } from "./brainstorm.ts";
import { readGraph } from "./graph.ts";
import { specificationMarkdown } from "./plan-store.ts";

const FEWEST_PLANS = 2;

type AskedPlan = { id: string; name: string };

export type PlannerRun = {
  id: string;
  /** The primary checkout of the brainstorm's repository. */
  repo: string;
  /** The plan records it was asked about. */
  plans: AskedPlan[];
  request: string | null;
  /** The session that started it; null from the command line. */
  origin: string | null;
  startedAt: string;
  endedAt: string | null;
  /** `interrupted`: its process died without an end. */
  state: "running" | "done" | "failed" | "interrupted";
  error: string | null;
  result: PlannerDone | null;
};

/** `messageIds`: the pool messages a done run's brief held; missing in an end of an older release. */
export type PlannerEnd = { state: "done"; result: PlannerDone; messageIds?: MessageId[] } | { state: "failed"; error: string };
type PlannerEvent =
  | ({ kind: "run" } & Pick<PlannerRun, "id" | "plans" | "request" | "origin">)
  | ({ kind: "end"; id: string } & PlannerEnd);
type StoredPlannerEvent = PlannerEvent & { at: string };
type RunEvent = Extract<StoredPlannerEvent, { kind: "run" }>;
type EndEvent = Extract<StoredPlannerEvent, { kind: "end" }>;

export const plannersDir = (): string => join(factoryHome(), "planner");
const plannerDir = (repo: string): string => join(plannersDir(), encodeURIComponent(repo));

const plannerEvent = record("planner_run", { describe: "a planner run's start and end", fields: {} });
const plannerLog = (repo: string) => new Log(plannerEvent, join(plannerDir(repo), "log.jsonl"), {});

export async function appendPlannerEvent(repo: string, event: PlannerEvent): Promise<void> {
  await plannerLog(repo).event(event, "factory");
  // The event is recorded: a marker that cannot be written only delays its notice to the notifier's slow look.
  await writeFile(`${plannerDir(repo)}.changed`, "").catch(() => undefined);
}

async function readPlannerEvents(repo: string): Promise<StoredPlannerEvent[]> {
  const actions = await plannerLog(repo).since(0);
  return actions.map(({ at, data }) => ({ at, ...data }) as StoredPlannerEvent);
}

/** The latest run and its end; undefined where there is none. */
function latestRun(events: readonly StoredPlannerEvent[]): { run: RunEvent | undefined; end: EndEvent | undefined } {
  const run = events.findLast((event): event is RunEvent => event.kind === "run");
  const end = events.find((event): event is EndEvent => event.kind === "end" && event.id === run?.id);
  return { run, end };
}

/** The planner of a repository as a detached job; its id is the primary checkout. */
export const plannerJob: JobKind<StoredPlannerEvent[]> = {
  name: "planner",
  runner: join(import.meta.dirname, "planner-runner.ts"),
  files: (repo) => ({ lock: join(plannerDir(repo), "lock"), log: join(plannerDir(repo), "runner.log") }),
  ids: async () => {
    const entries = await ifMissing(readdir(plannersDir(), { withFileTypes: true }), []);
    return entries.filter((entry) => entry.isDirectory()).map((entry) => decodeURIComponent(entry.name));
  },
  read: readPlannerEvents,
  ended: (events) => latestRun(events).end !== undefined,
  origin: (events) => latestRun(events).run?.origin ?? null,
};

/** Every run of the job's repository, oldest first. Only the latest can be at work: a run starts once the process before it is gone. */
function plannerRuns({ id: repo, record: events, state: jobState }: Job<StoredPlannerEvent[]>): PlannerRun[] {
  const runs = events.filter((event): event is RunEvent => event.kind === "run");
  return runs.map((run, index) => {
    const { id, plans, request, origin, at: startedAt } = run;
    const end = events.find((event): event is EndEvent => event.kind === "end" && event.id === id);
    const isAtWork = index === runs.length - 1 && jobState === "running";
    return {
      id,
      repo,
      plans,
      request,
      origin,
      startedAt,
      endedAt: end?.at ?? null,
      state: end?.state ?? (isAtWork ? "running" : "interrupted"),
      error: end?.state === "failed" ? end.error : null,
      result: end?.state === "done" ? end.result : null,
    };
  });
}

/** The latest planner run of the repository; null before its first. */
export async function readPlannerRun(repo: string): Promise<PlannerRun | null> {
  return plannerRuns(await readJob(plannerJob, repo)).at(-1) ?? null;
}

/** Ids of the pool messages the done runs of the repository have read. */
export async function messageIdsOfDoneRuns(repo: string): Promise<Set<MessageId>> {
  const events = await readPlannerEvents(repo);
  return new Set(events.flatMap((event) => (event.kind === "end" && event.state === "done" ? (event.messageIds ?? []) : [])));
}

/** Every run `origin` started, in any repository; a repository whose records do not read is skipped. */
export async function plannerRunsOf(origin: string): Promise<PlannerRun[]> {
  // Not `jobsOf`: a job's origin is that of its latest run alone.
  const repos = await plannerJob.ids();
  const jobs = await Promise.all(repos.map((repo) => readJob(plannerJob, repo).catch(() => undefined)));
  const runs = jobs.flatMap((job) => (job === undefined ? [] : plannerRuns(job)));
  return runs.filter((run) => run.origin === origin);
}

/** The open plans `named` by name or record id, each once; all open plans without `named`. */
async function askedPlans(brainstorm: Brainstorm, named: readonly string[] | undefined): Promise<AskedPlan[]> {
  const openPlans = (await readGraph(brainstorm)).plans.map(({ id, name }) => ({ id, name }));
  if (named === undefined) return openPlans;

  const planRecords = await brainstorm.logs.plan.state();
  const openPlanNamed = (name: string): AskedPlan => {
    const planById = openPlans.find((plan) => plan.id === name);
    if (planById !== undefined) return planById;
    const [plan, ...namesakes] = openPlans.filter((each) => each.name === name);
    if (namesakes.length > 0) throw new FactoryError("refused", `several open plans are named ${name}: ${[plan!, ...namesakes].map(({ id }) => id).join(", ")}; name one by its id`);
    if (plan !== undefined) return plan;
    const isKnown = planRecords.some((record) => record.id === name || record.plan_name === name);
    if (isKnown) throw new FactoryError("refused", `plan ${name} is not open: it landed, was cancelled or is parked`);
    throw new FactoryError("not_found", `no plan ${name} in the brainstorm of ${brainstorm.repo}`);
  };
  return [...new Map(named.map(openPlanNamed).map((plan) => [plan.id, plan])).values()];
}

/** Interrupts a left thread; one the engine no longer has is at rest. */
async function interruptLeftThread(engine: Engine, thread: SessionId): Promise<void> {
  try {
    await endLeftRun(engine, thread);
  } catch (error) {
    if (!(error instanceof EngineError && error.code === "not_found")) throw error;
  }
}

/** Ends the agent a dead runner left on the latest run. Only under the job's lock: a run without an end is then dead. */
async function endInterruptedRun(repo: string): Promise<void> {
  const { run, end } = latestRun(await readPlannerEvents(repo));
  if (run === undefined || end !== undefined) return;
  const thread = await sessionThread({ dir: join(plannerDir(repo), run.id), id: run.id });
  if (thread === null) return;
  // Revoked first: from here on it can change nothing.
  await revokeThread(thread);
  await interruptLeftThread(await agentEngine(console.error), thread);
}

/** `plans`: names or record ids; undefined: all open plans. */
export type PlannerRequest = { repo: string; plans: readonly string[] | undefined; request: string | null; origin: string | null };

/** Starts a planner run in the background; `busy` while one runs in the repository. */
export async function startPlanner({ repo, plans: named, request, origin }: PlannerRequest, env: RunnerEnv = process.env): Promise<PlannerRun> {
  const plans = await askedPlans(requireBrainstorm(repo), named);
  if (plans.length < FEWEST_PLANS) throw new FactoryError("invalid", `the planner needs at least ${FEWEST_PLANS} open plans, got ${plans.length}: there is nothing between fewer`);

  const id = randomUUID();
  const declare = async () => {
    await endInterruptedRun(repo);
    await appendPlannerEvent(repo, { kind: "run", id, plans, request, origin });
  };
  const discard = () => recordPlannerEnd(repo, id, { state: "failed", error: "the planner's process did not start" });
  try {
    await startJob(plannerJob, repo, { env, cwd: import.meta.dirname, declare, discard });
  } catch (error) {
    if (!isBusy(error)) throw error;
    const running = await readPlannerRun(repo);
    throw new FactoryError("busy", `the planner of ${repo} is at work: run ${running?.id ?? "just starting"}`);
  }
  return (await readPlannerRun(repo))!;
}

export function recordPlannerEnd(repo: string, id: string, end: PlannerEnd): Promise<void> {
  return appendPlannerEvent(repo, { kind: "end", id, ...end });
}

/** The parts of the brief that the runner reads; `messages` is empty when none waits. */
export type PlannerBriefing = { openGraph: string; messages: string };

/** The specifications of the asked plans in full, plan by plan. */
async function goalTexts({ repo, plans }: PlannerRun): Promise<string> {
  const specifications = await requireBrainstorm(repo).logs.specification.state();
  const planTexts = plans.map(({ id, name }) => {
    const goals = specifications.filter((specification) => specification.plan_name === name);
    const texts = goals.map((goal) => specificationMarkdown(goal as typeof goal & PlanSpecification));
    return [`## Plan ${name} (${id})`, ...(texts.length === 0 ? ["(no goals)"] : texts)].join("\n\n");
  });
  return planTexts.join("\n\n");
}

async function plannerBrief(run: PlannerRun, { openGraph, messages }: PlannerBriefing, worktree: string): Promise<ComposedPrompt> {
  // Without a goal: the index alone, no directory's view.
  const map = await goalMap(worktree, "");
  const askedPlanNames = run.plans.map(({ id, name }) => `${name} (${id})`).join(", ");
  const context = await compose("planner", {
    root: worktree,
    ...map.inputs,
    openGraph,
    goalTexts: await goalTexts(run),
    messages,
    header: `# Planning the links between open plans\n\nYou are asked about the plans ${askedPlanNames}. The code is in ${worktree} (the target branch, read only).`,
    request: run.request ?? undefined,
    instruction: `Set the links of the asked plans right with graph.apply, then hand over your result with ${PLANNER_DONE.name}.`,
  });
  return composedPrompt(context);
}

/** What the agent handed over; throws why there is nothing. */
function plannerResult(childRun: RoleRun | null): PlannerDone {
  if (childRun === null) throw new FactoryError("failed", "the planner got no reading folder");
  const { end, edited, handOver } = childRun;
  if (end.kind !== "settled") throw new FactoryError("failed", `the planner's run ended ${end.kind}: ${end.error}`);
  if (edited.length > 0) throw new FactoryError("failed", `the planner changed its worktree (${edited.join(", ")})`);
  if (handOver.kind === "missing") throw new FactoryError("failed", `the planner ended without ${PLANNER_DONE.name}`);
  if (handOver.kind === "refused") throw new FactoryError("failed", `the planner's ${PLANNER_DONE.name} was refused: ${handOver.reason}`);
  return handOver.value as PlannerDone;
}

/** Each id in `goals` is a specification of the repository's brainstorm. */
export const checkPlannerDone = checkOf(PLANNER_DONE, async ({ goal_conflicts }, { values }) => {
  if (goal_conflicts.length === 0) return;
  const specifications = await requireBrainstorm(values[AGENT_VALUE.plannerRepo]!).logs.specification.state();
  const knownIds = new Set(specifications.map(({ id }) => id));
  const unknownGoals = goal_conflicts.flatMap(({ goals }, conflictIndex) =>
    goals.flatMap((goal, goalIndex) => (knownIds.has(goal) ? [] : [`goal_conflicts.${conflictIndex}.goals.${goalIndex}: ${goal} is no specification of the repository's brainstorm`])),
  );
  if (unknownGoals.length > 0) throw new FactoryError("invalid", unknownGoals.join("; "));
});

/** Runs the agent of `run` in a reading folder at the tip of the target branch; throws when it does not end done. */
export async function runPlannerAgent(run: PlannerRun, briefing: PlannerBriefing, log: (text: string) => void): Promise<PlannerDone> {
  const { id, repo } = run;
  const dir = join(plannerDir(repo), id);
  await mkdir(dir, { recursive: true });
  const target = await checkedOutBranch(runCommand, repo);
  const tip = await git(runCommand, repo, ["rev-parse", `refs/heads/${target}^{commit}`]);
  // DECISION GATE: Planner tier and thinking: factory, from the repo's `architect` role tier, as it has no setting of its own; thinking fixed at medium
  const settings = resolveSettings([await loadSettings(repo)]);
  const tier = roleTier(settings, "architect");
  const agent: AgentLaunch = { tier, model: settings.models[tier], thinking: "medium" };
  const values = { [AGENT_VALUE.plannerRun]: id, [AGENT_VALUE.plannerRepo]: repo };

  const isCancelled = () => false;
  const slotRequest = { repo, commit: tip, owner: { kind: "planner" as const, id }, child: false, cancelled: isCancelled };
  const childRun = await withRoleSlot(slotRequest, async (slot) => {
    const briefFile = join(dir, "brief.md");
    const brief = await plannerBrief(run, briefing, slot.dir);
    await writeFile(briefFile, brief.text);
    return await runRoleChild("planner", {
      slot,
      dir,
      sessionId: id,
      agentRole: "planner",
      handle: `planner:${id}`,
      caller: { kind: "planner", id: repo },
      agent,
      rolePrompt: undefined,
      prompt: `The open plans need your planning: your brief is in ${briefFile}, read it with the read tool.`,
      promptParts: brief.parts,
      values,
      log,
      cancelled: isCancelled,
      handOver: { contract: PLANNER_DONE, expect: "required", check: checkPlannerDone },
    });
  });
  return plannerResult(childRun);
}
