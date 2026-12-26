/**
 * The planner namespace (contract planner-run): `planner.start` runs the optional planner of a repository in the
 * background and `planner.get` shows its latest run, over `plan/planner.ts`.
 * - The start does its work in the current release (`startInRelease`): this process may run an older one
 * - `origin` is the calling session, never a parameter; the command line gives none
 * - That session is told a run's end as one notice (`plannerNotice`); its text is what the agent reads, kept whole
 */
import { basename } from "node:path";
import { arr, opt, str } from "harness-bridge/schema";
import { action, namespace, primaryOf, REPO } from "./action.ts";
import { card } from "../base/card.ts";
import { notice } from "../views/cards.ts";
import type { Notice } from "../notify/notify.ts";
import { startInRelease } from "../base/release-call.ts";
import { currentFactoryRoot } from "../base/release-roots.ts";
import { short } from "../base/util.ts";
import { requireBrainstorm } from "../plan/brainstorm.ts";
import { readPlannerRun, startPlanner, type PlannerRun } from "../plan/planner.ts";

const RUN = "{id, repo, plans: {id, name}[], request, origin, startedAt, endedAt, state: running | done | failed | interrupted, error, result: {summary, proposals, goal_conflicts: {goals, conflict}[]} | null}";

function runCard({ run }: { run: PlannerRun | null }) {
  if (run === null) return card("plan", "quiet", "the planner has not run yet");
  const { id, repo, plans, request, state, error, result } = run;
  const rows = [
    { label: "plans", text: plans.map((plan) => `${plan.name} (${plan.id})`).join(", ") },
    ...(request === null ? [] : [{ label: "request", text: request }]),
    ...(error === null ? [] : [{ label: "error", text: error }]),
    ...(result?.proposals ?? []).map((text) => ({ label: "proposal", text })),
    ...(result?.goal_conflicts ?? []).map(({ goals, conflict }) => ({ label: "goal conflict", text: `${goals.join(", ")}: ${conflict}` })),
  ];
  return card("plan", "quiet", `planner of ${basename(repo)}: ${state}`, { id: short(id), state, rows, text: result?.summary });
}

const ENDINGS = { done: "is done", failed: "failed", interrupted: "was interrupted" };

/** What the starting session reads of an ended run, line by line. */
function endReport({ state, error, result }: PlannerRun): string[] {
  if (state === "interrupted") return ["Its process died without an end: the plans it changed may not have been told."];
  if (result === null) return [error ?? "no error was recorded"];
  const { summary, proposals, goal_conflicts } = result;
  const conflicts = goal_conflicts.map(({ goals, conflict }) => `goal conflict (${goals.join(", ")}): ${conflict}`);
  const ownerLine = conflicts.length === 0 ? [] : ["Goal conflicts are the owner's to decide: put them to the owner."];
  return [summary, ...proposals.map((proposal) => `proposal: ${proposal}`), ...conflicts, ...ownerLine];
}

/** The notice of an ended run, to the session that started it; none while it runs. */
function plannerNotice(run: PlannerRun): Notice[] {
  const { id, repo, origin, state, result } = run;
  if (origin === null || state === "running") return [];
  const title = `the planner of ${basename(repo)} ${ENDINGS[state]}`;
  const needsAnswer = result === null || result.goal_conflicts.length > 0;
  const build = () => card("plan", needsAnswer ? "attention" : "quiet", title, { id: short(id), state, text: endReport(run).join("\n") });
  return [{ ...notice(`planner:${id}`, origin, title, build, { withText: true, details: `planner.get repo=${repo}` }), needsAnswer }];
}

export const PLANNER = namespace({
  name: "planner",
  actions: {
    "planner.start": action({
      summary: "Let the planner reduce the links between the goals of open plans",
      help: [
        "- An agent that reads the graph, the goals and the code, unlinks, links and moves goals that have not started, and tells the supervisor of each plan it changed. It runs in the background; `planner.get` shows it",
        "- Worth calling when several open plans link to or block each other; never a step every plan needs",
        "- Optional: nothing starts it by itself and no plan or wave waits for it",
        "- The calling session is told its end as one notice: no need to poll",
        `- Answers \`{run}\` at once: \`${RUN}\``,
        "- Refused:",
        "  - busy: a run is at work in the repository; the message names it",
        "  - not_found: an unknown plan, or a repository without a brainstorm",
        "  - refused: a plan that landed, was cancelled or is parked; a name several open plans have",
        "  - invalid: fewer than two plans, as there is nothing between them",
      ].join("\n"),
      params: {
        repo: opt(REPO),
        plans: opt(arr(str(), { description: "The names or record ids of the open plans to look at. Default: all open plans" })),
        request: opt(str({ description: "What the planner should look at in particular" })),
      },
      mutates: true,
      run: async (params, context) =>
        startInRelease(await currentFactoryRoot(), "planner.start", params, context, async () => {
          const repo = await primaryOf(params.repo ?? ".", context.cwd);
          const { plans, request = null } = params;
          return { run: await startPlanner({ repo, plans, request, origin: context.origin ?? null }, context.env) };
        }),
      view: runCard,
    }),
    "planner.get": action({
      summary: "Show the latest planner run of a repository",
      help: [
        `- Answers \`{run}\`, null before the first run: \`${RUN}\``,
        "- interrupted: its process died without an end; the next start is free. What it changed in the graph stays",
        "- Refused (not_found) when the repository has no brainstorm",
      ].join("\n"),
      params: { repo: opt(REPO) },
      mutates: false,
      run: async (params, context) => {
        const { repo } = requireBrainstorm(await primaryOf(params.repo ?? ".", context.cwd));
        return { run: await readPlannerRun(repo) };
      },
      view: runCard,
    }),
  },
  toolBlurb: '"planner.start" sends an agent over the links between open plans, worth it when several of them link to or block each other, never a step every plan needs; it changes the links itself, and a notice tells you its end and what it could not do.',
  notices: (items) => (items as readonly PlannerRun[]).flatMap(plannerNotice),
});
