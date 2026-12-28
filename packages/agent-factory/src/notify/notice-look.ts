/**
 * The notifier's look (`lookNotices`, `notices.pending`): what is due to a Pi session claimed and answered with what
 * the plugin draws and watches.
 * - Every answered notice was claimed here (`claimSendings`, one compare-and-append): a key reaches one session once,
 *   across sessions, processes and restarts
 * - Each comes with the ids of its `sendings` (a folded line's: of all notices it stands for), by which the plugin gives
 *   back what it could not deliver (`notices.release`)
 * - A look that claims interrupted work answers those retries only: the plugin retries each and looks again
 * - What only the plugin process knows comes in the request: the records it skips (final and delivered)
 * - Informing wave and task notices older than `lastTurnAt` come folded, one line per plan, before the others
 * - Each wave carries when its last notice was sent (`noticedAt`, from `notified.jsonl`): its next shows what changed since
 * - Blocks of one cause are grouped among the notices not delivered yet (`groupBlockedTasks`); a held group comes in a
 *   later look, at `lookAgainAt` at the latest: the end of its window changes no file
 * - `watch` names where the writer of every other notice leaves a change. A source read here whose writer changes nothing
 *   in those folders needs a marker there: no look comes along by chance. The command facts behind a repeated test
 *   (`dueStuckTests`) have none: like an agent gone silent it is heard at the notifier's next regular look
 * - The folders all sessions share are named only for a session with work of its own (`hasOwnWork`): any other would look
 *   at every change of work that is not its own
 * - The tree's input is built only for a session that draws it (`hasTree`): it takes much of a look's CPU
 *   and nearly all of its answer.
 *   Notices, retries and shared folders never depend on it; only the watch of the brainstorm does, whose edits the tree shows
 * - A plan with a wave this release cannot read counts as not landed: its failed landing is told, the look goes on
 * - A scout whose view cannot be read stays open work until its runner is gone; then its end is told with the reason
 * - A planner run is told to the session that started it, from the planner's own job records (`plannerRunsOf`)
 * - Pool messages come first among the notices, each with the `claim` of its own (`supervisor-inbox.ts`) instead of
 *   sendings. When they cannot be fetched the look goes on without them and says why (`messagesFailure`)
 */
import { basename, join } from "node:path";
import { callerKey } from "../agents/agent-runs.ts";
import { notice as buildNotice } from "../views/cards.ts";
import { card } from "../base/card.ts";
import { messageMarksDir } from "../base/home.ts";
import { proofsDir, proofsOf } from "../central-worktree/central.ts";
import { landHooksDir, landHooksOf } from "../task/land-hook.ts";
import { claimSendings, readDelivered, type Claimed, type Sending } from "./notified.ts";
import { foldedNotices, groupBlockedTasks, heldBlocksUntil, isFoldable, messageNotice, openWork, peerNotices, pendingNotices, reportsStuckTests, scoutNoticeKey, undeliveredNotices, unreadableScoutNotice, type NamespaceNotices, type Notice, type NoticeWave } from "./notify.ts";
import { claimMessages, type Deliverer } from "./supervisor-inbox.ts";
import { architectsDir } from "../plan/architect.ts";
import { brainstormSession, findBrainstorm } from "../plan/brainstorm.ts";
import { isPlanLanded } from "../plan/plan-store.ts";
import { plannerRunsOf, plannersDir } from "../plan/planner.ts";
import { architectNoticePlans, sessionPlanViews } from "../plan/plan-views.ts";
import { scoutDirs, scoutLockPath, scoutsDir, scoutView, type ScoutView } from "../agents/scouts.ts";
import { lockHeld } from "../base/lock.ts";
import { isFinal } from "../task/state.ts";
import { memoryStoreRoot } from "../base/store.ts";
import { readCommands } from "../base/run-facts.ts";
import { stuckTests, type StuckTest } from "../pool/test-streaks.ts";
import type { TaskView } from "../answers.ts";
import { tasksDir } from "../task/tasks.ts";
import { errorText, short, unlessRemoved } from "../base/util.ts";
import type { TreeInput } from "../views/view-rows.ts";
import { waveFinal } from "../wave/wave-record.ts";
import { sessionWaveFolds, UnreadableWave, wavesDir } from "../wave/wave-store.ts";
import { noticeInputs } from "../views/tree-input.ts";

/**
 * A notice as a look answers it: `sendings` are the ids of the claims `notices.release` undoes. `claim`: set for a pool
 * message only, the claim `notices.delivered` or `notices.release` takes; its key is unique to the message.
 */
export type ClaimedNotice = Notice & { sendings: string[]; claim?: string };

/** Interrupted work a look claimed a retry for; `notice` is sent once the retry is made. */
type Retry = { action: "waves.retry" | "tasks.retry"; id: string; notice: ClaimedNotice };

/** What a session's look reads from the plugin process. */
export type LookRequest = {
  origin: string;
  repo: string | null;
  lastTurnAt: string | null;
  /** Whether the session draws the tree. */
  hasTree: boolean;
  /** Who delivers what is answered; absent: it takes no pool messages. */
  deliverer?: Deliverer;
  skip: { tasks: ReadonlySet<string>; waves: ReadonlySet<string>; peers: ReadonlySet<string>; scouts: ReadonlySet<string> };
};

/**
 * `notices.pending`'s answer.
 * - `notices`: claimed, in sending order, pool messages first; the last starts a turn when one of them needs an answer
 * - `messagesFailure`: why the session's pool messages could not be fetched; null: they were
 * - `tree`: null for a session that does not draw it
 * - `tasks`: the tasks read, `isFinal` as read; `settled`: the waves final and delivered (read now or skipped and still
 *   in the listing's scope; one that left it comes as its kept fold in the tree) and the peers' tasks final when read
 * - `scouts`: `open` not reported yet, `reported` delivered by now
 * - `watch`: the dirs to watch besides the open scouts'. The shared ones (`tasksDir()` among them) are in `dirs` only when
 *   this look read work of the session's own; records in `skip` do not count, so a caller keeps the dirs it once was named
 * - `lookAgainAt`: when a held notice is due without a file changing; null: none is held
 * - `hasOpenWork`: work this session is the origin of may still bring a notice, a running land hook included
 */
type NoticeLook = {
  retries: Retry[];
  notices: ClaimedNotice[];
  messagesFailure: string | null;
  tree: TreeInput | null;
  tasks: { id: string; sessionPath: string | null; isFinal: boolean }[];
  settled: { waves: string[]; peers: string[] };
  scouts: { open: { id: string; dir: string }[]; reported: string[] };
  watch: { dirs: string[]; brainstorm: string | null };
  lookAgainAt: string | null;
  hasOpenWork: boolean;
};

const isTaskFinal = (task: TaskView) => task.state !== null && isFinal(task.state);

/** `isPlanLanded`, false while a wave of the plan is unreadable: one such wave must not cost the session its other notices. */
async function isKnownLanded(store: string): Promise<boolean> {
  try {
    return await isPlanLanded(store);
  } catch (error) {
    if (error instanceof UnreadableWave) return false;
    throw error;
  }
}

/** The stores of the plans whose waves hold a failed-landing note and that are known to have landed since. */
async function landedPlansOf(waves: readonly NoticeWave[]): Promise<string[]> {
  const failed = waves.filter(({ events }) => events.some((event) => event.kind === "note" && (event as { by?: string }).by === "plan_failed"));
  const stores = [...new Set(failed.flatMap(({ view }) => (view.plan === null ? [] : [view.plan])))];
  const landed = await Promise.all(stores.map((store) => isKnownLanded(store)));
  return stores.filter((_store, index) => landed[index]);
}

/** The due reports of tests repeated by the tasks whose supervisor hears of them; the facts of each wave are read once. */
async function dueStuckTests(tasks: readonly TaskView[], waves: readonly NoticeWave[]): Promise<StuckTest[]> {
  const orchestrated = new Set<string | null>(waves.filter(({ view }) => view.goal !== undefined).map(({ view }) => view.id));
  const reporting = tasks.filter((task) => reportsStuckTests(task, orchestrated.has(task.wave)));
  const commands = await Promise.all([...new Set(reporting.map((task) => task.wave))].map((wave) => readCommands(wave)));
  return stuckTests(commands.flat());
}

/** When a notice of each wave was last sent (epoch ms), by wave id: its keys are `wave:<id>:...`. */
function waveNoticeTimes(delivered: ReadonlyMap<string, Sending>): Map<string, number> {
  const times = new Map<string, number>();
  for (const [key, sending] of delivered) {
    const [kind, waveId] = key.split(":");
    if (kind === "wave") times.set(waveId, Math.max(times.get(waveId) ?? 0, sending.last));
  }
  return times;
}

/** The interrupted waves and tasks of this look whose one retry this call claimed. */
async function claimRetries(origin: string, tasks: readonly TaskView[], waves: readonly NoticeWave[]): Promise<Retry[]> {
  const interruptedWaves = waves.filter((wave) => wave.view.interrupted);
  // `waves.retry` retries the interrupted tasks of its wave.
  const waveIds = new Set(interruptedWaves.map((wave) => wave.view.id));
  const interruptedTasks = tasks.filter((task) => task.interrupted && !(task.wave !== null && waveIds.has(task.wave)));
  const retries = [
    ...interruptedWaves.map((wave) => ({ action: "waves.retry" as const, id: wave.view.id, name: `wave ${wave.view.tag}` })),
    ...interruptedTasks.map((task) => ({ action: "tasks.retry" as const, id: task.id, name: `task ${short(task.id)}` })),
  ];
  const drafts = retries.map(({ action: retryAction, id, name }) => {
    const title = `${name} was interrupted; retried once`;
    return { key: `retry:${id}`, retry: { action: retryAction, id, notice: buildNotice(`retry:${id}`, origin, title, () => card("action", "quiet", title)) } };
  });
  return (await claimSendings(drafts)).map(({ notice: { retry }, sendings }) => ({ ...retry, notice: { ...retry.notice, sendings } }));
}

/** The folded lines of the `claimed` notices, each with the sendings of all notices it stands for. */
function foldedClaims(origin: string, claimed: readonly Claimed<Notice>[]): ClaimedNotice[] {
  const byPlan = Map.groupBy(claimed, ({ notice }) => notice.plan ?? null);
  return [...byPlan.values()].flatMap((claims) => {
    const lines = foldedNotices(origin, claims.map(({ notice }) => notice));
    return lines.map((line) => ({ ...line, sendings: claims.flatMap(({ sendings }) => sendings) }));
  });
}

/** A scout not reported yet: its view, or why that cannot be read. */
type OpenScout = { id: string; dir: string } & ({ view: ScoutView } | { failure: string; isRunning: boolean });

/** The scout in `dir`, null without a record. */
async function openScout(dir: string): Promise<OpenScout | null> {
  const id = basename(dir);
  try {
    const view = await unlessRemoved(scoutView(dir));
    return view && { id, dir, view };
  } catch (error) {
    // The lock, not the record, which may be what cannot be read: a runner gives it up once it wrote its end.
    return { id, dir, failure: errorText(error), isRunning: await lockHeld(scoutLockPath(dir)) };
  }
}

/** The origin's scouts not skipped; `reported` those whose report was delivered already. */
async function scoutsOf(origin: string, skip: ReadonlySet<string>, delivered: ReadonlyMap<string, Sending>): Promise<{ open: OpenScout[]; reported: string[] }> {
  const open: OpenScout[] = [];
  const reported: string[] = [];
  for (const dir of await scoutDirs({ kind: "session", id: origin })) {
    const id = basename(dir);
    if (skip.has(id)) continue;
    if (delivered.has(scoutNoticeKey(id))) {
      reported.push(id);
      continue;
    }
    const scout = await openScout(dir);
    if (scout !== null) open.push(scout);
  }
  return { open, reported };
}

/** The pool messages waiting for `origin`, claimed; or why they could not be fetched, which is no "none". */
async function claimedMessages(origin: string, deliverer: Deliverer | undefined): Promise<Pick<NoticeLook, "notices" | "messagesFailure">> {
  if (deliverer === undefined) return { notices: [], messagesFailure: null };
  try {
    const messages = await claimMessages(origin, deliverer);
    return { notices: messages.map((message) => ({ ...messageNotice(message, origin), sendings: [], claim: message.claim })), messagesFailure: null };
  } catch (error) {
    return { notices: [], messagesFailure: errorText(error) };
  }
}

/** The dirs a change of any session's work is written to. */
const sharedDirs = () => [tasksDir(), wavesDir(), proofsDir(), landHooksDir(), architectsDir(), plannersDir()];

function hasBrainstorm(origin: string): boolean {
  const mark = brainstormSession(origin);
  return mark !== null && findBrainstorm(mark.repo) !== null;
}

/** Whether the session declared a wave that ended, however long ago. */
async function hasEndedWave(origin: string): Promise<boolean> {
  const { folds } = await sessionWaveFolds(origin);
  return folds.some((fold) => waveFinal(fold.stage));
}

/** `notices.pending`: what is due to a session claimed, with what the plugin draws and watches. */
export async function lookNotices(request: LookRequest, namespaceNotices: NamespaceNotices): Promise<NoticeLook> {
  const { origin, skip } = request;
  const { tasks, waves, tree, settled, peers } = await noticeInputs(origin, skip, request.repo, request.hasTree);
  const brainstorm = tree?.brainstorm ?? null;
  const ownScoutsDir = join(scoutsDir(), callerKey({ kind: "session", id: origin }));
  const watchFor = (hasOwnWork: boolean) => ({
    dirs: [ownScoutsDir, messageMarksDir(), ...(hasOwnWork ? sharedDirs() : [])],
    brainstorm: brainstorm === null ? null : join(memoryStoreRoot(), brainstorm.store, "run"),
  });
  const taskFiles = tasks.map((task) => ({ id: task.id, sessionPath: task.sessionPath, isFinal: isTaskFinal(task) }));
  // Every look, not only the first: work interrupted while the session runs is retried too.
  const retries = await claimRetries(origin, tasks, waves);
  if (retries.length > 0) {
    return { retries, notices: [], messagesFailure: null, tree, tasks: taskFiles, settled: { waves: [], peers: [] }, scouts: { open: [], reported: [] }, watch: watchFor(true), lookAgainAt: null, hasOpenWork: true };
  }
  const landedPlans = await landedPlansOf(waves);
  const delivered = await readDelivered();
  const noticeTimes = waveNoticeTimes(delivered);
  const noticedWaves: NoticeWave[] = waves.map((wave) => {
    const noticedAt = noticeTimes.get(wave.view.id);
    return noticedAt === undefined ? wave : { ...wave, noticedAt };
  });
  const scouts = await scoutsOf(origin, skip.scouts, delivered);
  const architectPlans = tree?.plans ?? (await sessionPlanViews(origin));
  const open = openWork(tasks, waves);
  const landHooks = await landHooksOf(origin);
  const looked = { scouts: scouts.open.flatMap((scout) => ("view" in scout ? [scout.view] : [])), gates: await proofsOf(origin), plans: landHooks.ended, brainstorm: architectNoticePlans(architectPlans, origin), landedPlans, stuckTests: await dueStuckTests(tasks, waves), planner: await plannerRunsOf(origin) };
  const ownWork = [tasks, waves, settled, architectPlans, scouts.open, scouts.reported, looked.gates, looked.plans, looked.planner];
  const hasOwnWork = ownWork.some((items) => items.length > 0) || landHooks.isRunning || hasBrainstorm(origin) || (await hasEndedWave(origin));
  const unreadableScouts = scouts.open.flatMap((scout) => ("failure" in scout && !scout.isRunning ? [unreadableScoutNotice(scout.id, scout.dir, scout.failure, origin)] : []));
  // First: a look's last message starts its turn, a peer note never does.
  const all = [...peerNotices(origin, open, waves, peers), ...pendingNotices(tasks, noticedWaves, looked, origin, namespaceNotices), ...unreadableScouts];
  const undelivered = undeliveredNotices(all, delivered);
  const now = Date.now();
  const heldUntil = heldBlocksUntil(undelivered, tasks, now);
  const claimed = await claimSendings(groupBlockedTasks(undelivered, tasks, now));
  // Only this session's claims are folded: a racing session's are its own to deliver.
  const folded = claimed.filter(({ notice }) => isFoldable(notice, request.lastTurnAt));
  const complete = claimed.filter((claim) => !folded.includes(claim)).map(({ notice, sendings }) => ({ ...notice, sendings }));
  const keys = new Set(all.map((notice) => notice.key));
  // Claimed here or by a racing session: delivered either way.
  const newlyReported = scouts.open.filter((scout) => keys.has(scoutNoticeKey(scout.id))).map((scout) => scout.id);
  // The last step that can fail: a look that fails leaves no message claimed.
  const messages = await claimedMessages(origin, request.deliverer);
  const isOwn = (work: { origin: string | null }) => work.origin === origin;
  const hasOpenWork =
    messages.messagesFailure !== null ||
    openWork(tasks.filter(isOwn), waves.filter((wave) => isOwn(wave.view))).length > 0 ||
    scouts.open.length > newlyReported.length ||
    looked.gates.some((proof) => proof.running) ||
    looked.planner.some((run) => run.state === "running") ||
    landHooks.isRunning ||
    looked.brainstorm.some((plan) => plan.architect?.turns.at(-1)?.state === "running");
  const finalWaves = waves.filter((wave) => waveFinal(wave.view.stage)).map((wave) => wave.view.id);

  return {
    retries: [],
    notices: [...messages.notices, ...foldedClaims(origin, folded), ...complete],
    messagesFailure: messages.messagesFailure,
    tree,
    tasks: taskFiles,
    settled: { waves: [...finalWaves, ...settled], peers: peers.tasks.filter(isTaskFinal).map((task) => task.id) },
    scouts: { open: scouts.open.map(({ id, dir }) => ({ id, dir })), reported: [...scouts.reported, ...newlyReported] },
    watch: watchFor(hasOwnWork),
    lookAgainAt: heldUntil === null ? null : new Date(heldUntil).toISOString(),
    hasOpenWork,
  };
}
