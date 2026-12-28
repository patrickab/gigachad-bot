/**
 * The waves namespace: every `waves.*` action over the wave's steps (`wave-declare.ts`, `wave-update.ts`,
 * `wave-retry.ts`, `wave-cancel.ts`, `wave-remove.ts`, `wave-message.ts`); the answers of `views/wave-answers.ts`.
 * - `waves.start` parses the tag and the primary repo; it and `waves.update` hand the wave steps the plan's (`WAVE_PLAN_STEPS`)
 * - A wave `waves.start` declares for goals takes its cross-repository dependencies as the approval's waves do
 *   (`dependenciesByHand`)
 * - `waves.retry` hands `retryWave` the plan's (`WAVE_RETRY_STEPS`): a plan's wave syncs the plan's target
 *   into the plan's central branch before anything else, and a conflict no fix wave works on blocks the wave
 * - Both do their work in the current release (`startInRelease`, contract release-starts): this process may run an older one
 */
import { arr, bool, oneOf, opt, str } from "harness-bridge/schema";
import { action, namespace, primaryOf, REPO, TAG, tagParam, WAVE_ID, WAVE_TASK_ITEM } from "./action.ts";
import { THINKING_LEVELS, WAVES_LIST_FULL_PARTS, WAVES_LIST_SHORT_PARTS, type WavesListAnswer, type WavesListPartsAnswer, type WorkGraph } from "../answers.ts";
import { decision, waveCard, waveState, waveTableCard } from "../views/cards.ts";
import { standingText } from "../views/plan-answer.ts";
import { card, type CardRow } from "../base/card.ts";
import { orchestratorQuestionCause, waveCause } from "../notify/decisions.ts";
import { dependenciesByHand } from "../plan/plan-startable.ts";
import { WAVE_PLAN_STEPS, WAVE_RETRY_STEPS } from "../plan/plan-store.ts";
import { startInRelease } from "../base/release-call.ts";
import { currentFactoryRoot } from "../base/release-roots.ts";
import { settingsSchema } from "../base/settings.ts";
import { FactoryError, nonEmpty, plural, short } from "../base/util.ts";
import { waveFinal } from "../wave/wave-record.ts";
import { addWaveTasks, declareWave } from "../wave/wave-declare.ts";
import { cancelWave } from "../wave/wave-cancel.ts";
import { messageOrchestrator } from "../wave/wave-message.ts";
import { removeWaveWithTasks } from "../wave/wave-remove.ts";
import { findWave } from "../wave/wave-store.ts";
import { waveTable } from "../wave/wave-table.ts";
import { retryWave } from "../wave/wave-retry.ts";
import { updateWave } from "../wave/wave-update.ts";
import { listWaveAnswer, waveDetail } from "../views/wave-answers.ts";

/** A row per plan of `work` that waits, may start, runs or is stuck; landed and cancelled ones as a count, drafts and parked ones left out. */
function planRows({ nodes }: WorkGraph): CardRow[] {
  const plans = nodes.filter((node) => node.kind === "plan" && node.state !== "draft" && node.state !== "parked");
  const ongoing = plans.filter(({ state }) => state !== "done" && state !== "cancelled");
  const finalCount = plans.length - ongoing.length;
  return [
    ...ongoing.map((plan) => ({ label: `plan ${plan.title}`, text: `${plan.id}  ${standingText(plan)}` })),
    ...(finalCount > 0 ? [{ label: "landed or cancelled plans", text: `${finalCount}, not shown` }] : []),
  ];
}

export const WAVES = namespace({
  name: "waves",
  actions: {
    "waves.start": action({
      summary: "Declare a wave: tasks, a goal its orchestrator works out, or both, on one new central branch off the target, reviewed and merged once",
      help: "- Central branch: `<target>-<tag with / as ->`, cut off the target (a plan's central branch when plan is set, else the checked-out branch)\n- Needs tasks, a goal or both; each task starts once the tasks it names in after are done\n- With goal: the wave starts orchestrating; its orchestrator reads the code, writes contracts and the tasks beyond those given\n- With after: queued; its central branch is cut off the target once every wave in after is built (its tasks merged into its own central branch); the branches of those not yet merged are merged into it before its tasks start, and what they change later follows; a conflict between them is its first task. It is reviewed and merges once they all merged\n- after is for a wave without specifications: one that serves goals waits for the goals theirs link to, also of other plans, and its links are changed with graph.apply, never here\n- Without after on a tip not known green: starts at once while its gate proof runs; its tasks start once the proof passed; a failing proof blocks it (`gates`) until waves.retry\n- With plan and without after: the plan's target is brought into the plan's central branch first (fast-forward or one merge commit), so the wave branches off and proves that tip\n- Settings (rounds, models) are resolved once from the repository's over overrides and kept by the wave\n- Answers `{wave}`: the wave's view, stage queued or started\n- Refused (invalid): empty tag or title; a title not conventional; neither goal nor request; neither tasks nor goal; goal, specifications or contracts without plan; invalid tasks; a branch name git rejects\n- Refused: specifications whose goals link to a goal of another repository that has not merged: the wave takes its commit when declared\n- Refused: after with specifications; a repository not registered; a missing model; tasks whose files overlap with no after path between them; the branch exists and is not a cancelled wave's; merging the plan's target into the plan's central branch conflicts and no fix wave of the plan works on that (merge it in a temporary worktree, as the error describes)",
      params: {
        repo: REPO,
        tag: { ...TAG, description: "Its tasks carry it" },
        title: str({ description: "Conventional commit form" }),
        request: opt(str({ description: "An extra instruction for the wave's reviewer beside the goal. Needed without a goal" })),
        tasks: opt(arr(WAVE_TASK_ITEM, { description: "With a goal: the tasks the wave starts with" })),
        goal: opt(str({ description: "Instead of or beside tasks; the orchestrator decides the tasks and their order. Needs plan" })),
        specifications: opt(arr(str(), { description: "Ids of the plan's specifications the wave serves, a link only. Needs plan" })),
        thinking: opt(oneOf(THINKING_LEVELS, { description: "The orchestrator's; default medium" })),
        plan: opt(str({ description: "The plan the wave works from" })),
        after: opt(arr(str(), { description: "By tag (the newest not cancelled) or id, same repository and target" })),
        contracts: opt(arr(str(), { description: "The coders work by them; core is added when it exists. Needs plan" })),
        overrides: opt(settingsSchema("wave")),
      },
      mutates: true,
      run: async (params, context) =>
        startInRelease(await currentFactoryRoot(), "waves.start", params, context, async () => {
          const { cwd, env, origin } = context;
          tagParam("waves.start", params.tag);
          const repo = await primaryOf(params.repo, cwd);
          const { plan, specifications } = params;
          const dependencies = plan && specifications?.length ? await dependenciesByHand(plan, specifications) : undefined;
          return declareWave({ ...params, repo, dependencies }, { cwd, env, origin }, WAVE_PLAN_STEPS);
        }),
      view: (result) => waveCard(result.wave, `${result.wave.stage === "queued" ? "declared" : "started"} wave ${result.wave.tag}`),
    }),
    "waves.add": action({
      summary: "Add tasks to a wave",
      help: "- after may name the wave's existing keys\n- A blocked or reviewing wave builds again\n- Pending tasks that can never start (a task they wait for was cancelled or removed) are dropped: they count as cancelled\n- Answers `{wave}`\n- Refused: a merged or cancelled wave; invalid tasks or a missing model; overlapping files as for waves.start",
      params: {
        id: WAVE_ID,
        tasks: arr(WAVE_TASK_ITEM, { description: "As for waves.start" }),
      },
      mutates: true,
      repair: true,
      run: (params, { env }) => addWaveTasks(params.id, params.tasks, env),
      // A decision only when it answers a rejection or a block: `actionView` makes it one with the key it answers.
      view: (result, params) => {
        const text = params.tasks.map((task) => `- **${task.key}**: ${task.title}`).join("\n");
        return { ...decision(waveCard(result.wave, ""), `added ${plural(params.tasks.length, "task")} to wave ${result.wave.tag}`, text), kind: "action" };
      },
      decides: (params) => waveCause(params.id, ["blocked"]),
    }),
    "waves.get": action({
      summary: "Show one wave with its tasks and agents",
      help: "- Answers `{wave, agents, unknown}`\n  - wave: declaration, stage, contracts, tasks (request as markdown, files, state, usage), counts, task reviews, reviews, merge, findings ({id, category, impact, title, task} of each finding reported for the wave), usage (its agents' runs summed)\n  - agents: AgentRow each (its run: origin, plan, wave id, task, time, usage; tag, its recorded launch); its id is the contexts.get handle\n  - unknown: `{kind, id, why}` of each agent whose usage is unknown (its session file or task record gone); cost and time in dollars and ms, unrounded, null when unknown\n- Refused (not_found): no wave matches id",
      params: { id: WAVE_ID },
      mutates: false,
      run: (params) => waveDetail(params.id),
      view: (result) => {
        const built = waveCard(result.wave, `wave ${result.wave.tag}`);
        const taskIds = new Map(result.wave.tasks.map((task) => [task.key, short(task.id)]));
        return { ...built, tasks: built.tasks?.map((task) => ({ ...task, id: taskIds.get(task.key) })) };
      },
    }),
    "waves.table": action({
      summary: "Show a wave's table: one row per agent with its tokens, tools, time, cost and role figures, the sums by role and the wave's flow",
      help: "- A merged or cancelled wave answers the table kept when it ended; any other is computed now\n- Text: the agents as CSV, one line per agent (per tool columns tool_<name>_calls, tool_<name>_out_tokens, tool_<name>_in_tokens; empty cells for a tool it never called), then the sums by role; the flow and the note on estimated figures as rows\n- An orchestrator's call reads its own wave whatever it passes\n- Answers the WaveTable `{wave, tag, plan, at, rows, byRole, flow, estimated}`; costs in dollars and times in ms, unrounded, null when unknown\n- Refused (not_found): no wave matches wave",
      params: { wave: WAVE_ID },
      mutates: false,
      run: async (params) => waveTable((await findWave(params.wave)).declaration.id),
      view: (result) => waveTableCard(result),
    }),
    "waves.list": action({
      summary: "List waves with their orchestrators, plans' agents, factory tree and agents table",
      help: "- Default: the open waves and those whose last write, once ended, is within 24 hours; `all: true` the whole history\n- Filters repo, tag, origin, open combine; plan: every wave of that plan, ended or not; id: that one wave\n- With origin also the plans whose architect the session gave a turn, the session's agents outside its waves, and its brainstorm\n- With origin the header's cost and the agents' totals cover the session's whole history whatever the window: its ended waves outside the listing by their kept record, the plans of every one of its waves' stores, its tasks outside waves. id, plan, tag, repo narrow them\n- Header: cost the session's cost; perTask over the done tasks of the newest ≤10 ended plans (window `{kind: \"plans\", n: 10}`, plans and tasks their counts): cost and time the means of the tasks' own, allInCost the plans' whole cost over them, throughput the plans' durations over them\n- Agents: rows one window (`{kind: \"listed\", ms}` the last 24 hours, `{kind: \"all\"}` with all): every agent of the listed waves, plus each plan agent and agent outside a wave that is active or started within it; foot the rows by type; totals the session's runs by type, their costs summing to header.cost\n- Costs in dollars and times in ms, unrounded; null when unknown, and tree.unknown names each agent `{kind, id, why}` whose usage is unknown, each ended wave whose kept record could not be computed, and each wave whose log this release cannot read: it is left out of the answer (with brainstorm null when it belongs to one of the brainstorm's plans)\n- Tree groups: now (work at it or waiting for a ruling), plans (brainstorm, open plans by plan name, open waves without a plan), history (ended plans, waves and tasks)\n- Answers `{version, waves, orchestrators, plans, tree: {header: {active, cost, perTask: {window, plans, tasks, cost, allInCost, time, throughput}}, now, plans, history, unknown}, agents: {rows, window, foot, totals}, brainstormRef: {repo, store} | null, brainstorm: {repo, store, logs, graph: {nodes, roots}, work: {nodes}} | null, workspaces}`; version: the answer's shape version, raised on a break (absent counts as 1), the nested brainstorm carries brainstorm.get's; brainstormRef and brainstorm are null without origin or for an ordinary session; brief: true leaves brainstorm null and its row out of tree.plans, brainstorm.get answers it; workspaces: the open workspaces of repo (every open one without repo), each a row of the tree's now\n- With parts answers `{version}` and only the parts named, each as in the full answer, any other absent and not computed. Beside the full answer's keys: waveRows (each of waves with only its id, tag, repo, title, stage, reason, running, interrupted, attention, counts, origin (the session that declared it, null without one), createdAt, usage (as a whole wave's), endedAt (when it merged, else its last review's time; null before both) and tasks `{id, state}[]`), activeAgents (the active ones of agents.rows), cost (tree.header.cost). tree without brief computes the brainstorm for its row. No tree, no tree.unknown: a part does not say which wave could not be read\n- The text lists the open waves and, with origin and without brief, the brainstorm's plans that wait, may start, run or are stuck, with why; finished waves and plans only as counts; with parts only what waves and brainstorm hold\n- Refused (invalid): an empty origin, an invalid tag or an unknown part; (not_found) an unknown id",
      params: {
        repo: opt(str({ description: "Only this repository's waves" })),
        tag: opt(str({ description: "Only the waves under this tag" })),
        origin: opt(str({ description: "Only the waves this session declared" })),
        open: opt(bool({ description: "true: only the waves not merged or cancelled" })),
        id: opt(str({ description: "Only this wave: its id, a unique prefix of it or its tag (the newest not cancelled)" })),
        plan: opt(str({ description: "Only this plan store's waves, ended or not" })),
        all: opt(bool({ description: "true: also the waves last written more than 24 hours ago" })),
        brief: opt(bool({ description: "true: only name the session's brainstorm (brainstormRef), without its content: several times faster on a long session" })),
        parts: opt(arr(oneOf([...WAVES_LIST_FULL_PARTS, ...WAVES_LIST_SHORT_PARTS]), { description: "Only these parts of the answer; default every part of the full one" })),
      },
      mutates: false,
      run: async (params, { cwd }) => {
        const tag = tagParam("waves.list", params.tag);
        const repo = params.repo === undefined ? undefined : await primaryOf(params.repo, cwd);
        const origin = params.origin === undefined ? undefined : nonEmpty(params.origin)?.trim();
        if (params.origin !== undefined && origin === undefined) throw new FactoryError("invalid", "waves.list: origin must be a non-empty session id");
        // SAFETY: complete without `parts`, as the callers typed by it call; one that passes `parts` reads what it named.
        return (await listWaveAnswer({ ...params, repo, tag, origin, plan: nonEmpty(params.plan) })) as WavesListAnswer;
      },
      // The finished ones as a count: a long history must not fill an agent's context.
      view: (result) => {
        const { version: _version, ...parts }: WavesListPartsAnswer = result;
        const { waves = [], brainstorm = null } = parts;
        const open = waves.filter((wave) => !waveFinal(wave.stage));
        const waveCount = waves.length === 0 ? "no waves" : plural(waves.length, "wave");
        return card("action", "quiet", parts.waves === undefined ? `waves.list: ${Object.keys(parts).join(", ")}` : waveCount, {
          rows: [
            ...open.map((wave) => ({ label: wave.tag, text: `${waveState(wave)}  ${wave.counts.done}/${wave.counts.total}  ${short(wave.id)}  ${wave.title}` })),
            ...(open.length < waves.length ? [{ label: "merged or cancelled", text: `${waves.length - open.length}, not shown` }] : []),
            ...(brainstorm === null ? [] : planRows(brainstorm.work)),
          ],
        });
      },
    }),
    "waves.retry": action({
      summary: "Run a blocked or interrupted wave again, a plan's wave after merging the plan's target into the plan's central branch",
      help: "- A plan's wave: the plan's target is brought into the plan's central branch first (fast-forward or one merge commit); a conflict no fix wave of the plan works on blocks the wave (conflict) until the target is merged in a temporary worktree, as the conflict's text describes, and nothing more of the retry runs\n- Blocked with tasks not started or not finished: builds again; blocked otherwise: review and merge again, from bringing in the target; blocked before its start: queued again; an orchestrator that ended without orchestration: its turn runs again\n- Blocked by a failed or interrupted gate proof: its central branch moves to the target's tip, that tip is proven again, then it builds\n- Interrupted: resumes from its log\n- Also retries each interrupted task of the wave; a task's refusal keeps no other from its retry\n- Answers `{wave, commit, retried: task ids, refused: {id, why}[]}`; commit: the tip of the wave's target it works from\n- Refused: the wave is neither blocked nor interrupted",
      params: { id: WAVE_ID },
      mutates: true,
      run: async (params, context) => startInRelease(await currentFactoryRoot(), "waves.retry", params, context, () => retryWave(params.id, context.env, WAVE_RETRY_STEPS)),
      view: (result) => {
        const lines = [`- from ${result.wave.target} at ${short(result.commit)}`, ...result.retried.map((id) => `- retried task ${short(id)}`), ...result.refused.map((task) => `- refused task ${short(task.id)}: ${task.why}`)];
        return decision(waveCard(result.wave, ""), `retried wave ${result.wave.tag}`, lines.join("\n"));
      },
      decides: (params) => waveCause(params.id),
    }),
    "waves.cancel": action({
      summary: "Stop a wave and cancel its unfinished tasks",
      help: "- Stops its runner; its central branch stays\n- The waves linked to it, also of other plans, are not cancelled: they keep their work and wait, and the supervisor of each is told once. A new wave for its goal lets them go on, or removing the link does\n- Answers `{wave}`\n- Refused: the wave is merged or cancelled already\n- Failed: cancelled, but cleaning up its tasks or central branch failed; the error names what to do by hand",
      params: { id: WAVE_ID },
      mutates: true,
      run: (params, { env }) => cancelWave(params.id, env),
      view: (result) => decision(waveCard(result.wave, ""), `cancelled wave ${result.wave.tag}`),
      decides: (params) => waveCause(params.id),
    }),
    "waves.remove": action({
      summary: "Delete a wave's record and its tasks",
      help: "- Tasks are removed as tasks.remove does; one with uncommitted work only with force\n- Its central branch is deleted only when the wave is merged, or never started and empty, and no open wave holds it\n- Answers `{removed: id}`\n- Refused: the wave has a runner (cancel it; right after it ended, try again shortly); one of its tasks is not removable; a wave without goals comes after it (cancel or remove that first); a goal of a plan that has not landed links to its goal (remove that link first)",
      params: { id: WAVE_ID, force: opt(bool({ description: "Also drop its tasks' commits their target lacks and uncommitted changes" })) },
      mutates: true,
      run: (params) => removeWaveWithTasks(params.id, params.force === true),
      view: (result) => card("action", "quiet", `removed wave ${short(result.removed)}`, { id: short(result.removed) }),
    }),
    "waves.message": action({
      summary: "Send a message to a wave's orchestrator: an answer to its question, or unasked",
      help: "- An answer to the orchestrator's open question, or a message of the owner, starts a turn of a building or orchestrating wave (an orchestrating wave without a task waits for this answer)\n- A session's message that answers no question starts no turn: the orchestrator reads it with its next one. So does the orchestrator of a wave in any other stage; what it has not read when the wave ends comes back to its sender\n- A requirement that changes what the wave builds is waves.update with goal\n- Answers `{wave, question, author}`: question is the orchestrator's open question it answers, null when none was open; author is `owner` or `supervisor`, the latter with a calling session\n- Refused: empty text; a wave declared with tasks (no orchestrator); a merged or cancelled wave; a question somebody else answered a moment earlier",
      params: {
        id: WAVE_ID,
        text: str({ description: "The message" }),
      },
      mutates: true,
      run: (params, { origin }) => messageOrchestrator(params.id, params.text, origin),
      view: (result, params) => {
        const startsTurn = result.author === "owner" || result.question !== null;
        return decision(waveCard(result.wave, ""), `message to the orchestrator of wave ${result.wave.tag}`, params.text, [
          { label: "read", text: startsTurn ? "building, orchestrating: a turn at once; else the orchestrator's next turn" : "in the orchestrator's running turn, else with its next one" },
        ]);
      },
      decides: (params) => orchestratorQuestionCause(params.id),
    }),
    "waves.update": action({
      summary: "Change a wave's title, reviewer request, goal, specifications or the waves it waits for",
      help: [
        "- Give at least one of title, request, goal, specifications, after; all go into one `update` event, only the fields that differ",
        "- `request`: an extra instruction for the wave's reviewer beside its goal; a review that already runs keeps the text it started with",
        "- `goal`: whole new requirements of an orchestrated wave; a started wave returns to `orchestrating` and its orchestrator writes or changes the tasks; coders learn of it only through the orchestrator",
        "- `specifications`: replaces the ids of the plan's specifications the wave serves (`[]`: none); a link only, no turn, no stage change",
        "- `after`: replaces the waves it waits for (`[]`: none); it then starts on the target's tip once they are built, as in waves.start. Only for a wave without specifications: the links of goals are changed with graph.apply",
        "- A changed goal or order pokes the runner; title, request and specifications poke nothing",
        "- Answers `{wave, changed}`",
        "- Refused: the wave is merged or cancelled; goal for a wave declared with tasks (no orchestrator) or one reviewing, merging, merged or cancelled (declare a new wave); specifications for a wave without a plan or ids the plan lacks; after once a task started or for a wave that serves goals",
      ].join("\n"),
      params: {
        id: WAVE_ID,
        title: opt(str()),
        request: opt(str({ description: "An extra instruction for the wave's reviewer beside its goal" })),
        goal: opt(str({ description: "The new goal, whole" })),
        specifications: opt(arr(str(), { description: "Replace the specification ids; []: none" })),
        after: opt(arr(str(), { description: "Tags or ids of waves, replacing the old; []: none" })),
      },
      mutates: true,
      run: (params, { env }) => updateWave(params, env, WAVE_PLAN_STEPS),
      view: (result, params) =>
        decision(waveCard(result.wave, ""), result.changed ? `updated wave ${result.wave.tag}` : `wave ${result.wave.tag}: nothing changed`, params.request, [
          ...(params.title === undefined ? [] : [{ label: "title", text: params.title }]),
          ...(params.goal === undefined ? [] : [{ label: "goal", text: "changed: the orchestrator takes a turn" }]),
          ...(params.specifications === undefined ? [] : [{ label: "specifications", text: (result.wave.specifications ?? []).join(", ") || "none" }]),
          ...(params.after === undefined ? [] : [{ label: "after", text: result.wave.after.map(short).join(", ") || "none" }]),
        ]),
      decides: (params) => waveCause(params.id),
    }),
  },
  toolBlurb: "A wave's after names waves it waits for, one with specifications waits by their links instead; a task's after names keys of its wave.",
});
