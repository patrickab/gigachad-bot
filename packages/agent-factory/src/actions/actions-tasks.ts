/**
 * The tasks namespace: every `tasks.*` action over the task's steps (`task-steps.ts`, `wave/wave-task-steps.ts`), the
 * change of a wave's task (`wave-update.ts`) and the supervisor's completion signal `tasks.wait` (`wave-wait.ts`).
 * - `tasks.get`, `tasks.diff`, `tasks.retry`, `tasks.cancel` and `tasks.message` name their task by `id`, or by `wave` and its `key` or `id` (`namedTaskId`)
 * - `tasks.get`, `tasks.diff` and `tasks.timeline` also take a task's key alone as `id` (`findTaskToRead`)
 * - `tasks.message` to a wave's pending task waits in its coder's pool until it starts (`queueMessage`)
 * - `tasks.message` and `tasks.retry`'s message are said by the call's speaker (`speakerOf`)
 * - `tasks.start` checks its params here; `startLoneTask` checks its models and target and launches it
 * - `tasks.start` and `tasks.retry` do their work in the release the task's runner starts from (`startInRelease`, contract
 *   release-starts); a retry's message goes from here, since the other release's CLI would send it as the supervisor's
 * - The large `views/wave-answers.ts` is loaded only for the brief of a pending task: every listing is a process of its own
 * - A session file is parsed again only when it changed (`sessionSummary`)
 * - `tasks.wait`'s text names a refused landing of a watched workspace; its `attention` does not, as that would end a
 *   wait whose tasks still run
 */
import { COMMIT_TITLE_RULE, reads } from "agent-definitions/contracts";
import { arr, bool, int, oneOf, opt, type Static, str } from "harness-bridge/schema";
import { action, ID, namespace, primaryOf, QUESTION_ID, REPO, TAG, TAG_FILTER, tagParam, TASK_REVIEW, WAIT_TIMEOUT_MS } from "./action.ts";
import { newPathRows } from "../agents/reads.ts";
import { TASK_ROLES, THINKING_LEVELS, TIERS, type ListedTask, type TaskListRow, type TaskView } from "../answers.ts";
import type { listedTasksSchema, removedTaskSchema, taskDiffBaseSchema, taskLocationSchema } from "../answer-schemas.ts";
import { decision, proofCard, taskCard, taskState, waveCard, waveState, workspaceCard } from "../views/cards.ts";
import { card } from "../base/card.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { requireCommitTitle } from "../task/commitmsg.ts";
import { taskCause, taskMessageCause, waveCause } from "../notify/decisions.ts";
import { startInRelease } from "../base/release-call.ts";
import { currentFactoryRoot, taskFactoryRoot } from "../base/release-roots.ts";
import { settingsSchema, TASK_TIERS, WAVE_TIERS } from "../base/settings.ts";
import { isFinal } from "../task/state.ts";
import { TASK_BODY_PROPERTIES } from "../task/task-shape.ts";
import { ANSWER_MAX_BYTES, diffPage, textPage } from "../task/diff-pages.ts";
import { DIFF_STARTS, taskDiff } from "../task/task-steps.ts";
import { briefText, messageBlocks, type MessageBlock } from "../detail-text.ts";
import { currentTasks, taskTimeline, tasksIn } from "../task/task-views.ts";
import { fromParam } from "../plan/brainstorm.ts";
import {
  cancelCheckedTask,
  cancelPendingWaveTask,
  findTask,
  findTaskOrPending,
  findTaskToRead,
  isPending,
  messageTask,
  namedTaskId,
  queueMessage,
  removeTask,
  requireStarted,
  retryTask,
  speakerOf,
  startLoneTask,
} from "../wave/wave-task-steps.ts";
import { FactoryError, nonEmpty, plural, short } from "../base/util.ts";
import { findWave, listReadableWaves } from "../wave/wave-store.ts";
import { updateTask } from "../wave/wave-update.ts";
import { listedTasks, taskView } from "../wave/wave-views.ts";
import { isWorkspaceRunning, waitForTasks, watchedIds, watchedNothing, watchedTag, watchedWave, type WatchedWorkspaces } from "../wave/wave-wait.ts";
import { findWorkspace, workspacesDir } from "../workspace/workspaces.ts";
import { readWorkspace } from "../workspace/workspace-land.ts";

/** A text param that must not be empty. */
function requiredText(action: string, key: string, value: string): string {
  const text = nonEmpty(value);
  if (text === undefined) throw new FactoryError("invalid", `${action} needs a ${key} that is not empty`);
  return text;
}

/** The workspaces `ids` name (exact ids resolved once); reading one resumes its interrupted land or review first. */
async function watchedWorkspaces(ids: string[], env: RunnerEnv): Promise<WatchedWorkspaces> {
  const exactIds = await Promise.all(ids.map(async (id) => (await findWorkspace(id)).id));
  return { ids: exactIds, read: (id) => readWorkspace(id, env), dir: workspacesDir() };
}

/** A listed task cut to what a row of a listing shows. */
function taskRow({ id, repo, title, role, createdAt, wave, origin, state, round, reason, at, question, running, interrupted, usage, merged, actions, agents }: ListedTask): TaskListRow {
  const coder = agents === null ? null : { tier: agents.coder.tier, model: agents.coder.model };
  return { id, repo, title, role, createdAt, wave, origin, state, round, reason, at, question, running, interrupted, usage, merged, actions, agents: coder === null ? null : { coder } };
}

const TASK_BY_KEY = {
  wave: opt(str({ description: "With key, or with id: the task of that wave whose key or id it is" })),
  key: opt(str({ description: "A task's key in its wave" })),
};

const READ_ID = str({ description: "The task's id, the start of it, or its key" });

/** The parts of a task `tasks.get` reads besides its card. */
const TASK_PARTS = ["brief", "messages", "checks", "files"] as const;
type TaskPart = (typeof TASK_PARTS)[number];
/** What `tasks.get` answers with `part`: its text, short enough for one tool answer. */
type TaskPartText = { id: string; part: TaskPart; text: string };

/** The newest of `blocks` that one answer holds, oldest first; what is left out or cut is named with the round that reads it. */
function newestBlocks(blocks: readonly MessageBlock[]): string {
  if (blocks.length === 0) return "none";
  const kept: string[] = [];
  let left = ANSWER_MAX_BYTES - 500;
  for (const { text } of blocks.toReversed()) {
    const size = Buffer.byteLength(text) + 10;
    if (size > left) break;
    kept.unshift(text);
    left -= size;
  }
  const older = blocks.slice(0, blocks.length - kept.length);
  // The newest alone is too long: its round answers it whole, in pages
  if (kept.length === 0) return `The newest is too long for this answer: read round ${older.at(-1)!.round} with \`round\``;
  const rounds = [...new Set(older.map((block) => block.round))];
  const leftOut = older.length === 0 ? [] : [`[${older.length} older left out, of ${plural(rounds.length, "round")} ${rounds.join(", ")}: read one with \`round\`]`];
  return [...leftOut, ...kept].join(BLOCK_GAP);
}

const BLOCK_GAP = "\n\n---\n\n";
const roundBlocks = (blocks: readonly MessageBlock[], round: number): string =>
  blocks.filter((block) => block.round === round).map((block) => block.text).join(BLOCK_GAP) || `none in round ${round}`;

async function taskPart(found: Awaited<ReturnType<typeof findTaskToRead>>, part: TaskPart, { round, page }: { round?: number; page?: number }): Promise<TaskPartText> {
  const paged = (text: string) => textPage(text, page, "page");
  if (isPending(found)) {
    if (part !== "brief") throw new FactoryError("refused", `task ${short(found.id)} (${found.key}) has not started, so it has only its brief`);
    const { waveDetail } = await import("../views/wave-answers.ts");
    const pending = (await waveDetail(found.wave)).wave.tasks.find((task) => task.key === found.key);
    return { id: found.id, part, text: paged(pending?.request ?? "") };
  }
  if (part === "files") return { id: found.id, part, text: paged(filesText((await taskDiff(found)).files)) };
  const { entries } = await taskTimeline(found, 0);
  if (part === "brief") return { id: found.id, part, text: paged(briefText(entries)) };
  const isCheck = (block: MessageBlock) => block.kind === "gate" || block.kind === "review";
  const blocks = messageBlocks(entries, found.role ?? "coder").filter((block) => isCheck(block) === (part === "checks"));
  if (round !== undefined) return { id: found.id, part, text: paged(roundBlocks(blocks, round)) };
  if (page !== undefined) throw new FactoryError("invalid", `tasks.get: \`page\` of ${part} needs \`round\``);
  return { id: found.id, part, text: newestBlocks(blocks) };
}

/** The most files `tasks.diff` lists: more would pass what one tool answer holds. */
const DIFF_FILES_SHOWN = 100;

type FileCount = { path: string; added: number; removed: number };

function countsText(files: readonly FileCount[]): string {
  const sum = (key: "added" | "removed") => files.reduce((total, file) => total + file[key], 0);
  return `${plural(files.length, "file")}  +${sum("added")} -${sum("removed")}`;
}

function filesText(files: readonly FileCount[]): string {
  if (files.length === 0) return "no changes";
  return [countsText(files), ...files.map((file) => `+${file.added} -${file.removed}  ${file.path}`)].join("\n");
}

export const TASKS = namespace({
  name: "tasks",
  actions: {
    "tasks.list": action({
      summary: "List the current tasks, of every repository or one",
      help: [
        "- Default: the unfinished tasks, those of the waves waves.list shows by default (open, or ended within 24 hours) and those outside waves that ended within 7 days; `all: true` the whole history",
        "- repo: only that repository's tasks; tag: only tasks under that tag",
        "- Answers {tasks: TaskView[] without lastMessage, review, minors, notes, rounds}: tasks.get answers those",
        "- rows: true: the same tasks, each only with the fields a list shows (TaskListRow)",
      ].join("\n"),
      params: {
        repo: opt(str({ description: "Only its tasks" })),
        tag: opt(TAG_FILTER),
        all: opt(bool({ description: "The whole history, not only the current tasks" })),
        rows: opt(bool({ description: "true: only the fields a list shows of each task" })),
      },
      mutates: false,
      run: async (params, { cwd }): Promise<{ tasks: (TaskListRow & Partial<Pick<ListedTask, "tag">>)[] }> => {
        const tag = tagParam("tasks.list", params.tag);
        const repo = params.repo === undefined ? undefined : await primaryOf(params.repo, cwd);
        const records = await tasksIn(repo, tag);
        const listed = async (): Promise<ListedTask[]> => {
          if (params.all) return listedTasks(records);
          const { waves } = await listReadableWaves({ repo });
          const listedWaveIds = new Set(waves.map(({ fold }) => fold.id));
          return listedTasks(await currentTasks(records, listedWaveIds), waves);
        };
        const tasks = await listed();
        return { tasks: params.rows ? tasks.map(taskRow) : tasks } satisfies Static<typeof listedTasksSchema>;
      },
      // The finished ones as a count: a long history must not fill an agent's context.
      view: (result) => {
        const open = result.tasks.filter((task) => task.state === null || !isFinal(task.state));
        return card("action", "quiet", result.tasks.length === 0 ? "no tasks" : plural(result.tasks.length, "task"), {
          rows: [
            ...open.map((task) => ({ label: short(task.id), text: [taskState(task), task.tag, task.title].filter(Boolean).join("  ") })),
            ...(open.length < result.tasks.length ? [{ label: "finished", text: `${result.tasks.length - open.length}, not shown` }] : []),
          ],
        });
      },
    }),
    "tasks.get": action({
      summary: "Show one task",
      help: ["- Answers the task's TaskView: state, round, the agents (tier, model, thinking) each round ran with, their contexts.get handles (contextHandles), the actions it takes now", "- Name the task by `id` (its id, the start of it, or its key), or by `wave` and its `key`", "- part: answers {id, part, text} instead: brief (its request, also before it started), messages (said to and by its agent), checks (failed gates and rejecting reviews), files (changed files with line counts; tasks.diff reads the code)", "- round: only that round's messages or checks; without it the newest that fit, naming the rounds left out", "- page: a long part comes in pages, its last line names those left", "- Refused: not_found for an unknown name, invalid for one that fits several tasks, naming each"].join("\n"),
      params: {
        id: opt(READ_ID),
        ...TASK_BY_KEY,
        part: opt(oneOf(TASK_PARTS, { description: "Read this part of the task instead of its summary" })),
        round: opt(int({ minimum: 1, description: "Only this round's messages or checks" })),
        page: opt(int({ minimum: 1, description: "Which page of a long part; default 1" })),
      },
      mutates: false,
      run: async (params): Promise<TaskView | TaskPartText> => {
        const found = await findTaskToRead(await namedTaskId(params, "tasks.get"));
        if (params.part !== undefined) return taskPart(found, params.part, params);
        return (await taskView(requireStarted(found))) satisfies Static<typeof taskLocationSchema>;
      },
      view: (result) => {
        if ("part" in result) return card("action", "quiet", `${result.part} of task ${short(result.id)}`, { text: result.text });
        const built = taskCard(result, `task ${short(result.id)}`);
        const rows = built.rows ?? [];
        return { ...built, rows: [...rows.slice(0, -1), { label: "more", text: `part: ${TASK_PARTS.join(" | ")}` }, ...rows.slice(-1)] };
      },
    }),
    "tasks.timeline": action({
      summary: "Read a task's session as entries",
      help: ["- `id`: the task's id, the start of it, or its key", "- Poll with since = the last answer's next; default 0, from the start", "- Answers {entries, next}", "- Refused when since > 0 and the task has no session file yet"].join("\n"),
      params: { id: READ_ID, since: opt(int({ minimum: 0, description: "The cursor an earlier answer returned as next" })) },
      mutates: false,
      run: async (params) => taskTimeline(requireStarted(await findTaskToRead(params.id)), params.since ?? 0),
    }),
    "tasks.diff": action({
      summary: "List the files a task changed, or read their code with paths or part",
      help: ["- Answers {base: the commit the diff starts at, diff: the patch, paths, files: {path, added, removed}[]}; an agent reads the file list, with paths or part one part of the patch", "- Name the task by `id` (its id, the start of it, or its key), or by `wave` and its `key`", "- A merged task: its merge commit. Any other: its worktree with uncommitted work, without one its branch", "- A task stacked on unmerged predecessors is compared with its stack commit: their changes are not in its diff", "- Refused when the task has not started yet or its branch does not exist"].join("\n"),
      params: {
        id: opt(READ_ID),
        ...TASK_BY_KEY,
        since: opt(oneOf(DIFF_STARTS, { description: "Compare with the target branch (default) or the commit the task started on; a merged task always shows its merge commit" })),
        paths: opt(arr(str(), { description: "Read the patch of only these files or directories" })),
        part: opt(int({ minimum: 1, description: "Read this part of the patch; a long one has several" })),
      },
      mutates: false,
      run: async (params) => {
        const { paths, part } = params;
        const task = requireStarted(await findTaskToRead(await namedTaskId(params, "tasks.diff")));
        const diff = (await taskDiff(task, params.since)) satisfies Static<typeof taskDiffBaseSchema>;
        const page = paths === undefined && part === undefined ? undefined : diffPage({ paths: diff.paths, patch: diff.diff }, { paths, part });
        return page === undefined ? diff : { ...diff, page };
      },
      view: (result: Awaited<ReturnType<typeof taskDiff>> & { page?: string }) => {
        if (result.files.length === 0) return card("action", "quiet", "no changes");
        if (result.page !== undefined) return card("action", "quiet", "diff", { text: result.page });
        const shown = result.files.slice(0, DIFF_FILES_SHOWN);
        const left = result.files.length - shown.length;
        const more = left === 0 ? [] : [{ label: "more", text: `${plural(left, "file")}: tasks.get with part: files lists all` }];
        return card("action", "quiet", countsText(result.files), { rows: [...shown.map((file) => ({ label: `+${file.added} -${file.removed}`, text: file.path })), ...more] });
      },
    }),
    "tasks.start": action({
      summary: "Start a task on its own branch, run in a pi-slot",
      help: [
        "- Branches off the branch checked out in the current directory; answers the task's TaskView once its runner is spawned",
        "- title and request must not be empty",
        `- tier by role: ${TASK_ROLES.map((role) => `${role} ${TASK_TIERS[role].join("|")}`).join("; ")}; default the last of coder's`,
        "  - mini for plain, local edits (a key, a label, a style value, a docs line); small when the change needs judgement",
        "- role: documenter for documentation, prompts, skills and pure writing; coder (default) for code",
        "- Runs in the fast lane: a reduced prompt, no review, no gates in its rounds; merged on `gates` and `task_gates` (the tests its change reaches), red ones or a conflict go back to it",
        "- overrides: settings over the repository's stored ones, checked against the task settings",
        "- from: ids of ideas or decisions of the repo's brainstorm; tag default: the system user; thinking default: medium",
        "- Refused when the target branch is an open wave's central branch (give the work to the wave with waves.add), or a tier's model is unavailable",
      ].join("\n"),
      params: {
        repo: REPO,
        title: str({ description: COMMIT_TITLE_RULE }),
        request: str({ description: "The full, self-contained task for the task's agent" }),
        overrides: opt({ ...settingsSchema("task"), description: "Task settings over the repository's stored ones" }),
        tag: opt({ ...TAG, description: `${String(TAG.description)}. Default: the system user` }),
        role: opt(oneOf(TASK_ROLES, { description: "The agent's role; default coder" })),
        from: opt(arr(str(), { description: "Brainstorm ids this task comes from" })),
        tier: opt(oneOf(TIERS, { description: "The agent's tier, allowed per role; default the last coder tier" })),
        thinking: opt(oneOf(THINKING_LEVELS, { description: "Default medium" })),
      },
      mutates: true,
      run: async (params, context) =>
        startInRelease(await currentFactoryRoot(), "tasks.start", params, context, async () => {
          const { cwd, signal, env, origin } = context;
          const title = requiredText("tasks.start", "title", params.title);
          requireCommitTitle("tasks.start: title", title);
          const request = requiredText("tasks.start", "request", params.request);
          const { role, tier, thinking } = params;
          const tag = tagParam("tasks.start", params.tag);
          const overrides = params.overrides ?? {};
          const repo = await primaryOf(params.repo, cwd);
          const from = await fromParam(repo, params.from, origin ?? null);
          return startLoneTask({ repo, title, request, overrides, cwd, role, from, tier, thinking, tag, origin: origin ?? null, signal, env });
        }),
      view: (result) => taskCard(result, `started task ${short(result.id)}`),
    }),
    "tasks.retry": action({
      summary: "Run another round of a blocked, cancelled or interrupted task",
      help: [
        "- Answers the task's TaskView once its runner runs",
        "- Name the task by `id` or by `wave` and `key`, exactly one way",
        "- message: sent to the task after the retry, as tasks.message sends it",
        "- Refused in any other state, or when its wave has left building; busy while its runner is still ending",
        "- Failed when its runner does not start; the error names the release and the cause",
      ].join("\n"),
      params: { id: opt(ID), ...TASK_BY_KEY, message: opt(str({ description: "Sent to the task after the retry" })) },
      mutates: true,
      run: async (params, context) => {
        const { env, sender, origin } = context;
        const record = await findTask(await namedTaskId(params, "tasks.retry"));
        const message = params.message === undefined ? undefined : requiredText("tasks.retry", "message", params.message);
        const retried = await startInRelease(await taskFactoryRoot(record.wave), "tasks.retry", { id: record.id }, context, async () => {
          await retryTask(record, env);
          return taskView(record);
        });
        if (message === undefined) return retried;
        await messageTask(record, message, env, speakerOf(sender, origin));
        return taskView(record);
      },
      view: (result) => decision(taskCard(result, ""), `retried task ${short(result.id)}`),
      decides: async (params) => taskCause(await namedTaskId(params, "tasks.retry")),
    }),
    "tasks.cancel": action({
      summary: "Stop a task",
      help: [
        "- Name the task by `id` or by `wave` and `key`, exactly one way",
        "- Answers the task's TaskView",
        "- A wave's pending task: dropped, it counts as cancelled; the tasks whose after names it wait for what it waited for instead, the wave runner poked. Answers `{wave, key, waited}`: waited, the keys of those tasks",
        "- Refused when the task is in a final state already; a pending task also when its wave is merged or cancelled, or it started meanwhile (cancel it again once it runs)",
      ].join("\n"),
      params: { id: opt(ID), ...TASK_BY_KEY },
      mutates: true,
      run: async (params, { env }) => {
        const record = await findTaskOrPending(await namedTaskId(params, "tasks.cancel"));
        if (isPending(record)) return cancelPendingWaveTask(record, env);
        await cancelCheckedTask(record, env);
        return taskView(record);
      },
      view: (result) => {
        if (!("key" in result)) return decision(taskCard(result, ""), `cancelled task ${short(result.id)}`);
        const waited = result.waited.length === 0 ? undefined : `tasks that waited for it, now for what it waited for: ${result.waited.join(", ")}`;
        return decision(waveCard(result.wave, ""), `cancelled task ${result.key} of wave ${result.wave.tag}`, waited);
      },
      decides: async (params) => taskCause(await namedTaskId(params, "tasks.cancel")),
    }),
    "tasks.remove": action({
      summary: "Delete a task's branch and record",
      help: [
        "- Without force, refuses when it would drop commits its target lacks or uncommitted changes",
        "- Answers {removed: the task id, dropped: what force dropped, or null}",
        "- Refused while it runs (cancel first), waits for an answer, or is done in a wave not yet merged or cancelled (waves.remove removes it with its wave)",
      ].join("\n"),
      params: { id: ID, force: opt(bool({ description: "Also drop commits its target branch lacks and uncommitted changes" })) },
      mutates: true,
      run: async (params) => (await removeTask(await findTask(params.id), params.force === true)) satisfies Static<typeof removedTaskSchema>,
      view: (result) => card("action", "quiet", `removed task ${short(result.removed)}`, { id: short(result.removed), rows: result.dropped ? [{ label: "dropped", text: result.dropped }] : [] }),
    }),
    "tasks.message": action({
      summary: "Send a task a message",
      help: [
        "- A resting task runs new rounds with it; a done task outside a wave too, merged as a new commit",
        "- A task in waiting_answer gets it as the answer to its question (same round); a running coder gets it as a follow-up",
        "- `question` names another open question of the coder than the one it waits with; the answer to it does not end the wait",
        "- A wave's task that has not started: the message is queued and delivered once it starts. Answers `{wave, key, queued}`",
        "- Name the task by `id` or by `wave` and `key`, exactly one way",
        "- Answers the task's TaskView",
        "- Refused while it merges, when it is done in a wave (more work is waves.add), when its wave has left building (but an answer to its question), or when `question` is not open",
      ].join("\n"),
      params: { id: opt(ID), ...TASK_BY_KEY, text: str({ description: "The message, not empty" }), question: QUESTION_ID },
      mutates: true,
      run: async (params, { env, sender, origin }) => {
        const found = await findTaskOrPending(await namedTaskId(params, "tasks.message"));
        const text = requiredText("tasks.message", "text", params.text);
        const speaker = speakerOf(sender, origin);
        if (isPending(found)) {
          if (params.question !== undefined) throw new FactoryError("refused", `task ${found.key} has not started: it has no open question`);
          return queueMessage(found, text, env, speaker);
        }
        await messageTask(found, text, env, speaker, params.question);
        return taskView(found);
      },
      // A decision only when it answers a question or a block: `actionView` makes it one with the key it answers.
      view: (result, params) => {
        // Not from `waveCard`: it lists every task of the wave.
        if ("queued" in result) return card("action", "quiet", `queued for task ${result.key} of wave ${result.wave.tag}, delivered once it starts`, { tag: result.wave.tag, id: short(result.wave.id), text: params.text });
        return { ...decision(taskCard(result, ""), `sent to task ${short(result.id)}`, params.text), kind: "action" };
      },
      decides: async (params) => taskMessageCause(await namedTaskId(params, "tasks.message"), params.question),
    }),
    "tasks.wait": action({
      summary: "Wait until the watched tasks and waves rest or one needs attention, or the timeout passes",
      help: [
        "- A task or wave started from a Pi session reports back on its own; elsewhere block on tasks.wait instead of polling",
        "- Give at most one of ids, tag and wave, and `workspaces` alone or beside it; ids may also name gate proofs",
        "- A workspace rests when it is neither landing nor reviewing; its view (`lastLand`, `review`) is in `workspaces`. A land or review interrupted by a restart starts again first",
        "- A task rests with no runner in waiting_answer, blocked, done or cancelled, or interrupted; it needs attention resting and not done (a cancelled task of a watched wave left the wave and needs none)",
        "- A wave rests merged or cancelled; it needs attention blocked, interrupted, or building but standing still (nothing of it runs or can start and nobody was asked) once its orchestrator, if it has one, was told. One queued behind a cancelled wave waits and needs none",
        "  - A queued wave that can still start keeps the wait going; its tasks resting while it builds, reviews or merges is not the end",
        "- Answers {tasks, waves, proofs, workspaces, attention: ids needing attention, timedOut}; proofs and workspaces only when watched",
        "- Refused (invalid) without one of ids, tag, wave and workspaces, or with more than one of ids, tag and wave; not_found for an unknown id, wave or workspace",
      ].join("\n"),
      params: {
        ids: opt(arr(str({ minLength: 1 }), { description: "Watch these tasks (ids or unique prefixes)" })),
        tag: opt({ ...TAG_FILTER, description: "Watch the tasks and waves under this tag, those started during the wait too" }),
        wave: opt(str({ description: "Watch this wave and its tasks" })),
        workspaces: opt(arr(str({ minLength: 1 }), { description: "Watch these workspaces (ids or unique prefixes) until none lands or reviews" })),
        timeoutMs: opt(int({ minimum: WAIT_TIMEOUT_MS.minimum, maximum: WAIT_TIMEOUT_MS.maximum, description: `How long to wait in ms. Default: ${WAIT_TIMEOUT_MS.default}` })),
      },
      mutates: false,
      run: async (params, { signal, env }) => {
        const tag = tagParam("tasks.wait", params.tag);
        const { ids, wave } = params;
        const taskWatches = [ids, tag, wave].filter((given) => given !== undefined).length;
        if (taskWatches > 1 || (taskWatches === 0 && params.workspaces === undefined)) throw new FactoryError("invalid", "tasks.wait needs one of ids, tag and wave, or workspaces, and at most one of ids, tag and wave");
        const timeoutMs = params.timeoutMs ?? WAIT_TIMEOUT_MS.default;
        const workspaces = params.workspaces === undefined ? undefined : await watchedWorkspaces(params.workspaces, env ?? process.env);
        const watched = ids !== undefined ? await watchedIds(ids) : wave !== undefined ? watchedWave((await findWave(wave)).declaration.id) : tag !== undefined ? watchedTag(tag) : watchedNothing;
        return waitForTasks(watched, timeoutMs, signal, workspaces);
      },
      // One row per watched subject, then the cards of those that need attention and of the resting workspaces: the agent reads them in full.
      view: (result, params) => {
        const wanted = new Set(result.attention);
        const proofs = result.proofs ?? [];
        const workspaces = result.workspaces ?? [];
        const restingWorkspaces = workspaces.filter((workspace) => !isWorkspaceRunning(workspace));
        const refusedLandings = restingWorkspaces.filter((workspace) => workspace.lastLand?.ok === false).length;
        const shownWaves = new Set(result.waves.map((wave) => wave.id));
        const rows = [
          ...workspaces.map((workspace) => ({ label: `workspace ${short(workspace.id)}`, text: `${workspace.state}  ${workspace.title}` })),
          ...result.waves.map((wave) => ({ label: `wave ${short(wave.id)}`, text: `${waveState(wave)}  ${wave.counts.done}/${wave.counts.total}  ${wave.tag}` })),
          ...result.tasks.filter((task) => task.wave === null || !shownWaves.has(task.wave)).map((task) => ({ label: `task ${short(task.id)}`, text: `${taskState(task)}  ${task.title}` })),
          ...proofs.map((proof) => ({ label: `proof ${short(proof.id)}`, text: `${proof.interrupted ? "interrupted" : proof.state}  ${proof.branch}` })),
        ];
        const timeout = params.timeoutMs ?? WAIT_TIMEOUT_MS.default;
        const title = result.timedOut ? `the wait timed out after ${Math.round(timeout / 1000)} s` : wanted.size > 0 ? `${wanted.size} need${wanted.size === 1 ? "s" : ""} a ruling` : refusedLandings > 0 ? `${plural(refusedLandings, "landing")} refused` : rows.length === 0 ? "nothing to wait for" : "everything rests";
        return [
          card("action", wanted.size > 0 || refusedLandings > 0 ? "attention" : "quiet", title, { rows }),
          ...result.waves.filter((wave) => wanted.has(wave.id)).map((wave) => waveCard(wave, `wave ${wave.tag}`, "attention")),
          ...result.tasks.filter((task) => wanted.has(task.id)).map((task) => taskCard(task, `task ${short(task.id)}`, "attention")),
          ...proofs.filter((proof) => wanted.has(proof.id)).map((proof) => proofCard(proof, `the gates of ${proof.branch}`, "attention")),
          ...restingWorkspaces.map((workspace) => workspaceCard(workspace, `workspace ${short(workspace.id)}`)),
        ];
      },
    }),
    "tasks.update": action({
      summary: "Change a task of a wave: a pending one's title, after, files, reads, model, review or body, a started one's body",
      help: [
        "- Name the task by `id` (waves.get shows it) or by `wave` and `key`, exactly one way",
        "- Give at least one of title, after, files, reads, model, review or a body field; each given field replaces that field whole",
        "- Body: `request` for a text task; `change`, `contracts`, `tests` for a structured one; a field of the other kind is invalid",
        "- `after`: keys of the same wave; a cycle is invalid. `model`: a tier, checked against the wave's overrides",
        "- `files`: the repository paths the task changes (a directory ends in /); `reads`: what else its coder should know, never the same path in both; both as in waves.add",
        "- An `after` or `files` that leaves two open tasks sharing a file without an order is refused",
        "- Pending task: one `update` event, the wave runner poked (a new `after` may let it start)",
        "- Started task: only body fields, while its wave is orchestrating or building and the task is not done, cancelled or merging; its coder is sent the changed parts of its text, old and new. The orchestrator is not told",
        "- Answers `{wave, key, changed, told, newPaths, request?}`: `told` when a coder was sent the change; `request` is the task's markdown after the change, when its body changed; `newPaths` names the given paths in files and reads that the wave's central branch lacks, never refused",
        "- Refused: the wave is merged or cancelled; the task was dropped; title, after, files, reads, model or review of a started task (add a task with waves.add); a task of no wave (use tasks.message); a started task in another wave stage or task state",
      ].join("\n"),
      params: {
        id: opt({ ...ID, description: "The task, pending ones too; or name it by wave and key" }),
        ...TASK_BY_KEY,
        title: opt(str({ description: COMMIT_TITLE_RULE })),
        ...TASK_BODY_PROPERTIES,
        after: opt(arr(str(), { description: "Keys of the same wave" })),
        files: opt(arr(str(), { description: "Repository paths the task changes; a directory ends in /. What else its coder should know goes in reads, never the same path in both" })),
        reads: opt(reads),
        model: opt(oneOf(WAVE_TIERS, { description: "The tier a task's coder runs on" })),
        review: opt(bool({ description: TASK_REVIEW })),
      },
      mutates: true,
      repair: true,
      run: (params, { env }) => updateTask(params, env),
      view: (result, params) => {
        const newPaths = newPathRows(result.newPaths);
        if (!result.changed) return decision(waveCard(result.wave, ""), `task ${result.key}: nothing changed`, undefined, newPaths);
        const rows = [
          ...(params.title !== undefined ? [{ label: "title", text: params.title }] : []),
          ...(params.after !== undefined ? [{ label: "after", text: params.after.join(", ") || "none" }] : []),
          ...(params.files !== undefined ? [{ label: "files", text: params.files.join(", ") || "none" }] : []),
          ...(params.reads !== undefined ? [{ label: "reads", text: params.reads.map(({ path }) => path).join(", ") || "none" }] : []),
          ...(params.model !== undefined ? [{ label: "model", text: params.model }] : []),
          ...(params.review !== undefined ? [{ label: "review", text: params.review ? "before it merges" : "none of its own" }] : []),
          ...(result.told ? [{ label: "coder", text: "told the changed parts" }] : []),
          ...newPaths,
        ];
        return decision(waveCard(result.wave, ""), `updated task ${result.key} of wave ${result.wave.tag}`, result.request, rows);
      },
      // An action naming its task neither way is refused by its run: that its cause could not be read is then ignored (`callFactoryTool`).
      decides: (params) => (params.id === undefined ? waveCause(params.wave ?? "") : taskCause(params.id)),
    }),
  },
});
