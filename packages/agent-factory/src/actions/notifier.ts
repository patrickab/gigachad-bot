/**
 * Delivery of notifications into the Pi session that started a task or declared a wave, and into every supervisor
 * session of a repository for its plans' waves declared without origin (contract supervisor-notice-routing).
 * A look is one `notices.pending` call through the CLI child (`factoryCall`, `actions-notices.ts`): the core decides
 * and claims, this plugin watches files, sends what it is answered and feeds the widget (`onWaves`).
 * Without `onWaves` no look builds the tree's input
 * - Looks whenever the watched files change, at the time a look names for a notice it held back (`lookAgainAt`) and once
 *   more `RETRY_MS` after a look or delivery that failed. A slow look (`FALLBACK_MS`) is the safety net for what changes
 *   no file: a runner that died, an agent gone silent. Looks never overlap
 * - The folders all sessions share are watched from the first look on that names them (`watch.dirs`): it read work of this
 *   session's own. Until then the slow look and one look after each factory call of this session (`onFactoryCallEnd`) find
 *   it; once watched they stay so
 * - No transcript is watched: a task is heard through its marker `<task id>.changed` in the tasks dir (contract
 *   task-records) and the removal of its lock there, all that a runner of an older release writes. The marker of a task
 *   that is not this origin's starts no look
 * - A dir watched from now on makes another look follow: what was written between the look's read and the watch is read
 * - What only this process knows goes into each call: the final records it skips, the scouts a tool call waits for
 *   (`skipScout`)
 * - A final, delivered task or wave is skipped only while its file (session file, wave log) is unchanged since a stamp
 *   taken before the read that found it final: a later write (a plan's landing note) makes the next look read it again
 * - A look's notices start one turn at most: only its last message starts one, when any of them needs an answer
 * - A look claims nothing while `canDeliver` says no: the notices are the session's other deliverer's
 * - A look that claimed retries of interrupted work makes them (`waves.retry`, `tasks.retry`) and looks again; a
 *   failed retry is not repeated, the work's interruption is reported
 * - What a look claimed and could not deliver (`send` threw or rejected, or the notifier was stopped meanwhile) is given
 *   back (`notices.release`): due again at the next look, which therefore skips nothing on account of the failed one
 * - A pool message has a claim in this notifier's name. Its `send` can last as long as a tool call of the session, so no
 *   look waits for it: looks go on, but claim no other message until it ended and its claim is recorded. An own claim a
 *   failed look left behind is claimed anew by the next one
 * - A retry that was made keeps its claim, or it would be made again. Its notice is sent right after it; one that could
 *   not be delivered waits here, in memory only, for the next look: it is never told when the notifier stops before that
 */
import { randomUUID } from "node:crypto";
import { mkdirSync, watch, type FSWatcher } from "node:fs";
import { factoryCall, onFactoryCallEnd } from "./factory-call.ts";
import type { ActionResult } from "./namespaces.ts";
import type { ClaimedNotice } from "../notify/notice-look.ts";
import { messageMark, messageMarksDir } from "../notify/supervisor-inbox.ts";
import { tasksDir } from "../task/tasks.ts";
import type { TreeInput, TreeWave } from "../views/view-rows.ts";
import { fileStamp } from "../base/util.ts";
import { wavePath } from "../wave/wave-store.ts";

export interface NotifierOptions {
  /** This Pi session's id: notices of this origin only, and of the origin-less plan waves of `repo`. */
  origin: string;
  /** The primary checkout of the session's cwd; absent: outside a repository. */
  repo?: string;
  /**
   * `text` is the agent's (the notice's brief); `notice` holds its key, card and whole text for the transcript.
   * - Called for all notices of a look synchronously, one after another
   * - A notice with a `claim` is a pool message. It can come again after a failure or a crash, where its `key` tells
   *   its repeat, and it is delivered only once the promise resolves, for which no look waits
   * - A throw or a rejected promise: the notice was not delivered and is due again; the look waits for the promises
   */
  send: (text: string, notice: ClaimedNotice, startsTurn: boolean) => void | Promise<void>;
  /** Checked on every look: a session that became a task's own delivers nothing. */
  isTaskSession: () => boolean;
  /** Every failure of a look, a retry or a delivery; the notifier goes on. It must not throw. */
  onError: (error: unknown) => void;
  /** After every look: the tree's input `noticeInputs` built, as `waves.list {origin}` builds it. Only for a session that draws it: it makes every look dearer. */
  onWaves?: (input: TreeInput) => void;
  /** Asked before each look: false leaves the notices to the session's other deliverer. */
  canDeliver?: () => Promise<boolean>;
  /** After every look that made no retries, its notices sent: whether work this origin started may still bring one. */
  onOpenWork?: (hasOpenWork: boolean) => void;
  /** A scout whose report a tool call is waiting for: the call delivers it. */
  skipScout?: (id: string) => boolean;
  /** The time of the session's last assistant message before this start; null: none, nothing is folded. */
  lastTurnAt: string | null;
  /** From a heard change to its look; a change meanwhile starts it anew. Only tests set it. */
  debounceMs?: number;
  /** How long `stop` waits for a running look. Only tests set it. */
  stopWaitMs?: number;
}

export interface Notifier {
  /** Looks now and resolves when the look (and any it made follow) has ended. */
  look(): Promise<void>;
  /**
   * Sends nothing from now on; resolves when a running look has ended and given back what it claimed, after
   * `stopWaitMs` at the latest: a stuck look must not keep its process from ending.
   */
  stop(): Promise<void>;
}

const DEBOUNCE_MS = 500;
const FALLBACK_MS = 60_000;
/** A second failure in a row waits for the slow look: each try costs a child process and lines in the log of sendings. */
const RETRY_MS = 10_000;
/** The end of a task's marker file, after its id. */
const CHANGED_SUFFIX = ".changed";
/** A look's calls have no time limit of their own; a look still running after this loses its claims if the process ends. */
const STOP_WAIT_MS = 5_000;
/** `.log` files are runners' output, written all the time: no record changes there. */
function relevant(name: string | Buffer | null): boolean {
  return name === null || !String(name).endsWith(".log");
}

type NoticeLook = ActionResult<"notices.pending">;
/** A notice and the promise of its delivery. */
type SentNotice = { notice: ClaimedNotice; sending: Promise<void> };

const claimsOf = (notices: readonly ClaimedNotice[]): string[] => notices.flatMap((notice) => notice.claim ?? []);

export function startNotifier(options: NotifierOptions): Notifier {
  const { origin, repo, send, onError, lastTurnAt, debounceMs = DEBOUNCE_MS, stopWaitMs = STOP_WAIT_MS } = options;
  let stopped = false;
  let running: Promise<void> | undefined;
  let again = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let plannedLook: ReturnType<typeof setTimeout> | undefined;
  /** When the notice the last look held back is due (epoch ms). */
  let heldUntil: number | null = null;
  /** Whether the last look, or a delivery of it, failed. */
  let hasFailed = false;
  const watchers = new Map<string, FSWatcher>();
  /** This origin's tasks: only their markers start a look. */
  let ownTaskIds = new Set<string>();
  /** The other tasks whose markers were heard since the running look began: one it finds to be this origin's is read again. */
  const unknownTaskIds = new Set<string>();
  /** This origin's finished tasks whose notices are delivered, by id: their session file as it was before the read that found them final. */
  const finishedTasks = new Map<string, { path: string; stamp: string | null }>();
  /** The session file of every task of this origin read so far, by id: stamped before the next read. */
  const sessionPaths = new Map<string, string>();
  /** This origin's waves in the listing's scope that are final and delivered, by id: their log as it was before the read that found them final; for a tree, their look as last read stands in for a fresh one. */
  const finishedWaves = new Map<string, { wave: TreeWave | undefined; stamp: string | null }>();
  /** The waves the last look found settled but not yet skipped: stamped before the next read. */
  let settledWavesRead = new Set<string>();
  /** This origin's scouts whose report is delivered: never read again. */
  const reportedScouts = new Set<string>();
  /** The directory of each of this origin's scouts watched, by id. */
  const scoutDirs = new Map<string, string>();
  /** Other sessions' tasks that were final when read: their merge is judged, never read again. */
  const settledPeers = new Set<string>();
  /** The claims of undelivered notices, kept until a `notices.release` took them. */
  let undeliveredSendings: string[] = [];
  /** Pool messages sent whose delivery is still open or not recorded yet; it never rejects. */
  let messagesUnderWay: Promise<void> | undefined;
  /** Whether a look claimed no messages because others were under way. */
  let hasPassedMessages = false;
  /** Whether the last delivery of messages failed: a second failure in a row waits for the slow look. */
  let haveMessagesFailed = false;
  /** The claims of undelivered pool messages, kept until a `notices.release` took them. */
  let undeliveredClaims: string[] = [];
  /** The claims of delivered pool messages, kept until a `notices.delivered` took them. */
  let deliveredClaims: string[] = [];
  /** This process outlives the calls of a look, whose child processes do not. */
  const deliverer = { notifier: randomUUID(), pid: process.pid };
  /** The notices of retries that were made, not delivered yet. */
  let untoldRetries: ClaimedNotice[] = [];
  /** Watches `dir` unless it is watched already; a new watch makes another look follow. */
  const watchDir = (dir: string, filter: (name: string | Buffer | null) => boolean): void => {
    if (stopped || watchers.has(dir)) return;
    try {
      mkdirSync(dir, { recursive: true });
      const watcher = watch(dir, (_event, name) => {
        if (filter(name)) schedule();
      });
      watcher.on("error", () => undefined);
      watcher.unref?.();
      watchers.set(dir, watcher);
      again = true;
    } catch (error) {
      onError(error);
    }
  };

  const isTaskNews = (name: string | Buffer | null): boolean => {
    const file = String(name);
    if (!file.endsWith(CHANGED_SUFFIX)) return relevant(name);
    const taskId = file.slice(0, -CHANGED_SUFFIX.length);
    if (ownTaskIds.has(taskId)) return true;
    unknownTaskIds.add(taskId);
    return false;
  };

  const isOwnMessageMark = (name: string | Buffer | null): boolean => name === null || String(name) === messageMark(origin);

  /** What of `dir`, one of a look's `watch.dirs`, starts a look. */
  const newsFilterOf = (dir: string) => {
    if (dir === tasksDir()) return isTaskNews;
    return dir === messageMarksDir() ? isOwnMessageMark : relevant;
  };

  const unwatch = (dir: string | undefined) => {
    if (dir === undefined) return;
    watchers.get(dir)?.close();
    watchers.delete(dir);
  };

  /** Makes the claimed retries, each told before the next is made; a failed one is not tried again: the next look reports it. */
  const retry = async (retries: NoticeLook["retries"]) => {
    for (const { action, id, notice } of retries) {
      if (stopped) {
        undeliveredSendings.push(...notice.sendings);
        continue;
      }
      try {
        await factoryCall(action, { id }, { cwd: process.cwd(), origin });
      } catch (error) {
        onError(error);
        continue;
      }
      untoldRetries.push(...(await deliver([notice])));
    }
  };

  /** Sends `notices` and answers the undelivered ones, all when stopped; what becomes of pool messages is followed apart: only the last starts a turn, when one of them needs an answer. */
  const deliver = async (notices: readonly ClaimedNotice[]): Promise<ClaimedNotice[]> => {
    if (stopped) return [...notices];
    const startsTurn = notices.some((notice) => notice.needsAnswer || notice.startsTurn);
    const sent = notices.map((notice, index) => ({ notice, sending: (async () => send(notice.brief, notice, startsTurn && index === notices.length - 1))() }));
    const messages = sent.filter(({ notice }) => notice.claim !== undefined);
    if (messages.length > 0) followMessages(messages);

    const undelivered = await undeliveredOf(sent.filter(({ notice }) => notice.claim === undefined));
    if (undelivered.length > 0) hasFailed = true;
    return undelivered;
  };

  /** Waits for `sent`, reports each error once and answers the notices that were not delivered. */
  const undeliveredOf = async (sent: readonly SentNotice[]): Promise<ClaimedNotice[]> => {
    const outcomes = await Promise.allSettled(sent.map(({ sending }) => sending));
    // One failed wake fails all of its notices with the same error.
    const errors = new Set(outcomes.flatMap((outcome) => (outcome.status === "rejected" ? [outcome.reason as unknown] : [])));
    if (!stopped) errors.forEach((error) => onError(error));
    return sent.flatMap(({ notice }, index) => (outcomes[index].status === "rejected" ? [notice] : []));
  };

  /** Records the outcome of `sent` once it is known, then has the messages looked for that came meanwhile. */
  const followMessages = (sent: readonly SentNotice[]) => {
    const settle = async () => {
      const undelivered = await undeliveredOf(sent);
      undeliveredClaims.push(...claimsOf(undelivered));
      deliveredClaims.push(...claimsOf(sent.map(({ notice }) => notice).filter((notice) => !undelivered.includes(notice))));
      await settleMessageClaims();
      return undelivered.length === 0;
    };
    messagesUnderWay = settle()
      .catch((error: unknown) => {
        onError(error);
        return false;
      })
      .then((areDelivered) => {
        messagesUnderWay = undefined;
        if (stopped) return;
        const isRetryDue = !areDelivered && !haveMessagesFailed;
        haveMessagesFailed = !areDelivered;
        if (areDelivered || hasPassedMessages) void look();
        // After a running look, whose end sets the one timer anew.
        else if (isRetryDue) void Promise.resolve(running).then(() => planLook(true));
      });
  };

  /** Gives back the claims of undelivered notices; after a failure the next look tries again before it reads. */
  const releaseUndelivered = async () => {
    if (undeliveredSendings.length === 0) return;
    await factoryCall("notices.release", { sendings: undeliveredSendings }, { cwd: process.cwd(), origin });
    undeliveredSendings = [];
  };

  /** The same for pool messages, whose deliveries it records first. Never while some are under way: they do it themselves. */
  const settleMessageClaims = async () => {
    if (deliveredClaims.length > 0) {
      await factoryCall("notices.delivered", { claims: deliveredClaims }, { cwd: process.cwd(), origin });
      deliveredClaims = [];
    }
    if (undeliveredClaims.length === 0) return;
    await factoryCall("notices.release", { sendings: [], claims: undeliveredClaims }, { cwd: process.cwd(), origin });
    undeliveredClaims = [];
  };

  const once = async () => {
    if (stopped || options.isTaskSession()) return;
    // A window that ended is this look's to judge: should the look fail, `RETRY_MS` brings the next one.
    if (heldUntil !== null && heldUntil <= Date.now()) heldUntil = null;
    await releaseUndelivered();
    const canClaimMessages = messagesUnderWay === undefined;
    hasPassedMessages = !canClaimMessages;
    if (canClaimMessages) await settleMessageClaims();
    if (options.canDeliver !== undefined && !(await options.canDeliver())) return;
    untoldRetries = await deliver(untoldRetries);
    unknownTaskIds.clear();
    const skippedTasks = new Set<string>();
    for (const [id, seen] of finishedTasks) {
      if (fileStamp(seen.path) === seen.stamp) skippedTasks.add(id);
      else finishedTasks.delete(id);
    }
    for (const [id, seen] of finishedWaves) if (fileStamp(wavePath(id)) !== seen.stamp) finishedWaves.delete(id);
    // Stamped before the read: a write between the read and a stamp taken after it would never be read.
    const before = new Map([...sessionPaths].filter(([id]) => !skippedTasks.has(id)).map(([id, path]) => [id, { path, stamp: fileStamp(path) }]));
    const wavesBefore = new Map([...settledWavesRead].filter((id) => !finishedWaves.has(id)).map((id) => [id, fileStamp(wavePath(id))]));
    const skip = { tasks: [...skippedTasks], waves: [...finishedWaves.keys()], peers: [...settledPeers], scouts: [...reportedScouts, ...[...scoutDirs.keys()].filter((id) => options.skipScout?.(id))] };
    const params = { origin, repo, skip, tree: options.onWaves !== undefined, ...(canClaimMessages ? { deliverer } : {}), ...(lastTurnAt === null ? {} : { lastTurnAt }) };
    const look = await factoryCall("notices.pending", params, { cwd: process.cwd(), origin });
    heldUntil = look.lookAgainAt === null ? null : Date.parse(look.lookAgainAt);
    for (const dir of look.watch.dirs) watchDir(dir, newsFilterOf(dir));
    ownTaskIds = new Set([...look.tasks.map((task) => task.id), ...finishedTasks.keys()]);
    if ([...unknownTaskIds].some((id) => ownTaskIds.has(id))) again = true;
    for (const task of look.tasks) if (task.sessionPath !== null) sessionPaths.set(task.id, task.sessionPath);
    // A user's edit of the brainstorm from another view shows at the next look at once.
    if (look.watch.brainstorm !== null) watchDir(look.watch.brainstorm, (name) => name === null || String(name).endsWith(".jsonl"));
    if (look.retries.length > 0) {
      await retry(look.retries);
      await releaseUndelivered();
      again = true; // the retried work is read afresh
      return;
    }
    const undelivered = await deliver(look.notices);
    undeliveredSendings = undelivered.flatMap((notice) => notice.sendings);
    await releaseUndelivered();
    // Only a stopped notifier answers messages here: it sent none.
    undeliveredClaims.push(...claimsOf(undelivered));
    if (messagesUnderWay === undefined) await settleMessageClaims();
    if (stopped) return;
    if (look.messagesFailure !== null) {
      hasFailed = true;
      onError(new Error(`messages could not be fetched: ${look.messagesFailure}`));
    }
    const isDelivered = undelivered.length === 0;
    for (const scout of look.scouts.open) {
      scoutDirs.set(scout.id, scout.dir);
      watchDir(scout.dir, (name) => name === null || String(name) !== "runner.log");
    }
    // Every notice of this look is delivered now (by this session or a racing one): the final ones need no look again.
    if (isDelivered) {
      for (const id of look.settled.peers) settledPeers.add(id);
      for (const id of look.scouts.reported) {
        reportedScouts.add(id);
        unwatch(scoutDirs.get(id));
        scoutDirs.delete(id);
      }
      for (const task of look.tasks) {
        const seen = before.get(task.id);
        // Final when read, the file stamped before that read: a task first read here is read once more first.
        if (seen !== undefined && seen.path === task.sessionPath && task.isFinal) finishedTasks.set(task.id, seen);
      }
    }
    // Kept only while in the look's scope (`settled`): a final wave that left it comes as its kept fold.
    const settledWaves = new Set(look.settled.waves);
    for (const id of finishedWaves.keys()) if (!settledWaves.has(id)) finishedWaves.delete(id);
    const treeWaves = new Map(look.tree?.waves.map((wave) => [wave.view.id, wave]));
    for (const id of settledWaves) {
      const stamp = wavesBefore.get(id);
      // As for tasks: a wave first found settled here is read once more first.
      if (isDelivered && stamp !== undefined) finishedWaves.set(id, { wave: treeWaves.get(id), stamp });
    }
    settledWavesRead = settledWaves;
    // What is held back or undelivered is still to be told, whatever the work's state.
    options.onOpenWork?.(look.hasOpenWork || !isDelivered || heldUntil !== null || untoldRetries.length > 0 || messagesUnderWay !== undefined);
    if (look.tree === null) return;
    const finishedLooks = [...finishedWaves.values()].flatMap((seen) => seen.wave ?? []);
    options.onWaves?.({ ...look.tree, waves: [...look.tree.waves.filter((wave) => !finishedWaves.has(wave.view.id)), ...finishedLooks] });
  };

  /** Sets the one timer of the next look that no file starts: a held notice's time or, after a first failure, a retry. */
  const planLook = (isRetryDue: boolean) => {
    clearTimeout(plannedLook);
    if (stopped) return;
    const times = [...(heldUntil === null ? [] : [heldUntil]), ...(isRetryDue ? [Date.now() + RETRY_MS] : [])];
    if (times.length === 0) return;
    plannedLook = setTimeout(() => void look(), Math.max(0, Math.min(...times) - Date.now()));
    plannedLook.unref?.();
  };

  const look = (): Promise<void> => {
    if (running) {
      again = true;
      return running;
    }
    running = (async () => {
      const hadFailed = hasFailed;
      do {
        again = false;
        hasFailed = false;
        await once().catch((error: unknown) => {
          hasFailed = true;
          onError(error);
        });
      } while (again && !stopped);
      planLook(hasFailed && !hadFailed);
    })().finally(() => {
      running = undefined;
    });
    return running;
  };

  function schedule() {
    if (stopped) return;
    clearTimeout(timer);
    timer = setTimeout(() => void look(), debounceMs);
    timer.unref?.();
  }

  const isWatchingSharedDirs = () => watchers.has(tasksDir());
  const unsubscribeCallEnd = onFactoryCallEnd((caller) => {
    if (caller === origin && !isWatchingSharedDirs()) schedule();
  });
  const fallback = setInterval(() => void look(), FALLBACK_MS);
  fallback.unref?.();
  void look();

  return {
    look,
    async stop() {
      stopped = true;
      unsubscribeCallEnd();
      clearTimeout(timer);
      clearTimeout(plannedLook);
      clearInterval(fallback);
      for (const watcher of watchers.values()) watcher.close();
      watchers.clear();
      if (running === undefined && messagesUnderWay === undefined) return;
      const waitEnd = Promise.withResolvers<void>();
      const waitTimer = setTimeout(waitEnd.resolve, stopWaitMs);
      const ended = Promise.resolve(running).then(() => messagesUnderWay);
      await Promise.race([ended, waitEnd.promise]);
      clearTimeout(waitTimer);
    },
  };
}
