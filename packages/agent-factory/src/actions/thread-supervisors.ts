/**
 * Delivery of factory notices to engine threads from outside their Pi process: one notifier (`notifier.ts`) per file
 * of a directory, started when the file appears and stopped when it goes. A file rewritten in place keeps its notifier.
 * - `startThreadSupervisors` (contract supervisor-delivery, Notice delivery): the supervisor bindings. A look's
 *   notices become ONE wake: the agent gets their briefs whole, the transcript shows one line of at most
 *   `MAX_WAKE_LINE_CHARS`. A refused wake rejects for each of its notices, so the notifier reports the error once,
 *   gives their claims back and a later look wakes with them again
 * - A pool message is a wake of its own with its `key`, by which the engine adds it once: any failure is repeated
 * - `startEngineSessionDelivery`: the delivery records, of sessions whose Pi process or landing runner delivers
 *   while it runs. A look claims only while that process is gone, no binding exists and the engine knows the session.
 *   Claims of notices are given back only after a `conflict`, where the engine added nothing: after any other failure it
 *   may have.
 *   A record goes once nothing of the session is open or the engine lost the session
 * - `startMessageReactions`: what waiting pool messages set off (contract pool-inboxes); it delivers none itself
 *   - For a supervisor: its open notifiers look at once, and a session nobody looks for gets a delivery record. An open
 *     session is left `MESSAGE_GRACE_MS` to take the message itself: a terminal's Pi keeps no record, and the engine
 *     cannot always tell that it is open. Nor does one get a record while a live process delivers any message to it: a
 *     message queued behind a running tool call keeps the later ones waiting unclaimed (`isBeingDeliveredTo`)
 *   - For an orchestrator: its wave is poked while it can take a turn, and the runner fetches the message
 *   - For a coder: its live runner is signalled, a task at rest that a message takes up gets a runner
 *     (`wave/coder-delivery.ts`)
 *   - `arrived` is only a hint. The look at the start and every `MESSAGE_LOOK_INTERVAL_MS` finds the same messages in
 *     the pools
 * - A look sends its notices synchronously one after another: they are collected and delivered once in a microtask,
 *   which asks for a turn only when the notifier starts one with any of them
 * - The notices of a look are claimed by `notices.pending`, so by one look, whoever else looks
 * - A thread draws no waves widget: its notifier gets no `onWaves`, so its looks build no tree
 * Works with the tool server process, which owns the binding files (`agents/tool-server.ts`), the wake and the engine.
 */
import { mkdirSync, watch } from "node:fs";
import { readdir } from "node:fs/promises";
import { basename } from "node:path";
import { EngineError, type Engine, type SessionId } from "harness-bridge";
import type { PoolMessage, PostAddress } from "harness-bridge/message-pools";
import type { WakeContext } from "harness-bridge/tools";
import { pendingMessages } from "../agents/message-client.ts";
import { parsePost } from "../agents/messages.ts";
import { deliveryRecordsDir, dropDeliveryRecord, ensureDeliveryRecord, readDeliveryRecord, readSupervisorBinding, supervisorBindingsDir, TOOL_SERVER_NAME } from "../agents/tool-server.ts";
import { primaryCheckout } from "../base/git.ts";
import { procAlive } from "../base/lock.ts";
import { runCommand } from "../base/run.ts";
import { errorText, unlessRemoved } from "../base/util.ts";
import { isBeingDeliveredTo, markMessageFor, sessionOfPost, waitingPosts } from "../notify/supervisor-inbox.ts";
import { deliverToCoderPost } from "../wave/coder-delivery.ts";
import { pokeWave, readWave } from "../wave/wave-store.ts";
import { startNotifier, type Notifier, type NotifierOptions } from "./notifier.ts";

const MAX_WAKE_LINE_CHARS = 500;
const SESSION_FILE_SUFFIX = ".json";
/** From the last arrived message, or the start, to the look at who waits for one. */
const MESSAGE_GRACE_MS = 5_000;
/** Finds what no arrival tells: another supervisor, a record dropped while a message waited, an arrival that was lost. */
const MESSAGE_LOOK_INTERVAL_MS = 60_000;

export interface ThreadSupervisorsOptions {
  /** `context.key`: given for a pool message only. A repeated wake with the key of an earlier one adds nothing to the session. */
  wake(session: string, context: WakeContext): Promise<void>;
  onError(error: unknown): void;
}

export interface EngineSessionDeliveryOptions {
  engine: Pick<Engine, "getSession" | "injectContext">;
  onError(error: unknown): void;
}

export interface MessageReactionsOptions {
  onError(error: unknown): void;
  /** Only tests set it. */
  graceMs?: number;
}

export interface MessageReactions {
  /** To be called for each stored message to a post; it returns at once and never throws. */
  arrived(message: PoolMessage): void;
  stop(): Promise<void>;
}

/** What the tool server's process adds to a wake it gives the engine itself. */
const wakeOrigin = { outcome: "info", source: { kind: "toolServer", server: TOOL_SERVER_NAME } } as const;

/** The briefs for the transcript: one line of at most `MAX_WAKE_LINE_CHARS`. */
function wakeLine(briefs: readonly string[]): string {
  const line = briefs.map((brief) => brief.replace(/\s+/g, " ").trim()).join(" | ");
  if (line.length <= MAX_WAKE_LINE_CHARS) return line;
  const ending = `… (${briefs.length} notices: the factory tool shows them)`;
  return line.slice(0, MAX_WAKE_LINE_CHARS - ending.length) + ending;
}

/** What git says of a folder that neither is a repository nor lies in one. */
const OUTSIDE_REPOSITORY = "not a git repository (or any";

/** The primary checkout of `workspace`; undefined outside a repository, and after another failure, which `onError` is told. */
async function repositoryOf(workspace: string, onError: (error: unknown) => void): Promise<string | undefined> {
  try {
    return (await primaryCheckout(runCommand, workspace)).primary;
  } catch (error) {
    const reason = errorText(error);
    const isOutside = reason.includes(OUTSIDE_REPOSITORY);
    if (!isOutside) onError(new Error(`the repository of ${workspace} is unknown, its plans' waves without a declaring session give no notice: ${reason}`, { cause: error }));
    return undefined;
  }
}

/**
 * A notifier's `send` that hands what one look answered to `wake`: each pool message by itself, one after another, so
 * that none overtakes one that failed; then its notices together, starting a turn when one of them does. Each notice
 * gets the promise of the wake it is in.
 */
function collected(wake: (context: WakeContext) => Promise<void>): NotifierOptions["send"] {
  let look: { briefs: string[]; startsTurn: boolean; noticesTold: Promise<void> | undefined; messagesTold: Promise<void> } | undefined;
  const beginLook = () => {
    // The notifier sends synchronously, so what it sends before the next microtask is of one look.
    queueMicrotask(() => (look = undefined));
    return { briefs: [], startsTurn: false, noticesTold: undefined, messagesTold: Promise.resolve() };
  };
  return (brief, notice, startsTurn) => {
    look ??= beginLook();
    const current = look;
    if (notice.claim !== undefined) {
      const context = { key: notice.key, text: brief, summary: wakeLine([notice.card.title]), react: true };
      current.messagesTold = current.messagesTold.then(() => wake(context));
      return current.messagesTold;
    }
    current.briefs.push(brief);
    current.startsTurn ||= startsTurn;
    current.noticesTold ??= Promise.resolve().then(() => wake({ text: current.briefs.join("\n\n"), summary: wakeLine(current.briefs), react: current.startsTurn }));
    return current.noticesTold;
  };
}

/**
 * Keeps one notifier per `<session>.json` in `directory`. `optionsFor` answers a session's notifier, null when its file
 * went meanwhile. `stop` resolves when every notifier's `stop` has: their running looks deliver or give back what they
 * claimed, in bounded time.
 */
function serveSessionFiles(
  directory: string,
  optionsFor: (session: string) => Promise<NotifierOptions | null>,
  onError: (error: unknown) => void,
): { stop(): Promise<void> } {
  const notifiers = new Map<string, Notifier>();
  let stopped = false;
  let reconciling = Promise.resolve();

  /** Starts a notifier for every file without one and stops those whose file is gone. */
  const reconcile = async () => {
    if (stopped) return;
    const names = await readdir(directory);
    const sessions = new Set(names.filter((name) => name.endsWith(SESSION_FILE_SUFFIX)).map((name) => basename(name, SESSION_FILE_SUFFIX)));
    for (const [session, notifier] of notifiers) {
      if (sessions.has(session)) continue;
      // Waited for: a binding that comes back starts a notifier that finds the claims given back.
      await notifier.stop();
      // Deleted only now: a `stop` of all meanwhile waits for this notifier too.
      notifiers.delete(session);
    }
    for (const session of sessions) {
      if (notifiers.has(session)) continue;
      const options = await optionsFor(session);
      if (stopped) return;
      if (options !== null) notifiers.set(session, startNotifier(options));
    }
  };

  // Reconciles never overlap: a removal seen while a start is pending is applied by the next one.
  const schedule = () => {
    reconciling = reconciling.then(reconcile).catch(onError);
  };

  mkdirSync(directory, { recursive: true });
  const watcher = watch(directory, schedule);
  watcher.on("error", onError);
  schedule();

  return {
    async stop() {
      stopped = true;
      watcher.close();
      const running = [...notifiers.values()];
      notifiers.clear();
      await Promise.all(running.map((notifier) => notifier.stop()));
    },
  };
}

export function startThreadSupervisors({ wake, onError }: ThreadSupervisorsOptions): { stop(): Promise<void> } {
  const optionsFor = async (session: string): Promise<NotifierOptions | null> => {
    const binding = await readSupervisorBinding(session);
    if (binding === null) return null;
    const send = collected((context) => wake(session, context));
    return { origin: session, repo: await repositoryOf(binding.workspace, onError), send, onError, lastTurnAt: null };
  };
  return serveSessionFiles(supervisorBindingsDir(), optionsFor, onError);
}

/** Has the runner of a wave whose orchestrator can take a turn fetch its messages. A wave in another stage fetches them once it is back in one. */
async function wakeOrchestrator(id: string): Promise<void> {
  const wave = await unlessRemoved(readWave(id));
  const canTakeTurn = wave?.fold.stage === "orchestrating" || wave?.fold.stage === "building";
  if (canTakeTurn) await pokeWave(id);
}

/** `stop` waits for a running look. */
export function startMessageReactions({ onError, graceMs = MESSAGE_GRACE_MS }: MessageReactionsOptions): MessageReactions {
  let isStopped = false;
  let looking = Promise.resolve();
  let timer: ReturnType<typeof setTimeout> | undefined;

  const serve = async ({ address, post }: Awaited<ReturnType<typeof waitingPosts>>[number]) => {
    if (post.role === "supervisor") {
      const session = await sessionOfPost(post);
      const isUnserved = session !== null && !(await isBeingDeliveredTo(session));
      if (isUnserved) await ensureDeliveryRecord(session);
    }
    if (post.role === "orchestrator") {
      // Asked first: the pools send back what waits for an ended wave only once somebody asks for it.
      const isWaiting = (await pendingMessages(address)).some(({ isLateReturn }) => !isLateReturn);
      if (isWaiting) await wakeOrchestrator(post.wave);
    }
    if (post.role === "coder") await deliverToCoderPost(address, post);
  };
  const look = async () => {
    for (const waiting of await waitingPosts()) await serve(waiting).catch(onError);
  };
  const scheduleLook = () => {
    if (isStopped) return;
    clearTimeout(timer);
    timer = setTimeout(() => (looking = looking.then(look).catch(onError)), graceMs);
  };

  const react = async (message: PoolMessage) => {
    const post = parsePost(message.to);
    if (post?.role === "supervisor") {
      const session = await sessionOfPost(post);
      if (session !== null) await markMessageFor(session);
    }
    if (post?.role === "orchestrator") await wakeOrchestrator(post.wave);
    if (post?.role === "coder") await deliverToCoderPost(message.to as PostAddress, post);
  };

  const repeat = setInterval(scheduleLook, MESSAGE_LOOK_INTERVAL_MS);
  scheduleLook();

  return {
    arrived(message) {
      react(message).catch(onError);
      scheduleLook();
    },
    async stop() {
      isStopped = true;
      clearInterval(repeat);
      clearTimeout(timer);
      await looking;
    },
  };
}

export function startEngineSessionDelivery({ engine, onError }: EngineSessionDeliveryOptions): { stop(): Promise<void> } {
  /** Whether the notices are this process's to deliver, and the engine can take them now. */
  const canDeliver = async (session: string): Promise<boolean> => {
    const record = await readDeliveryRecord(session);
    if (record === null || (await procAlive(record.pid, record.start))) return false;
    if ((await readSupervisorBinding(session)) !== null) return false;
    try {
      await engine.getSession(session as SessionId);
      return true;
    } catch (error) {
      if (!(error instanceof EngineError && error.code === "not_found")) throw error;
      await dropDeliveryRecord(session);
      return false;
    }
  };

  /** Rejects where a repeat tells nothing twice: with a `key`, or for a `conflict` (another program has the session open). */
  const wake = async (session: string, context: WakeContext): Promise<void> => {
    try {
      await engine.injectContext(session as SessionId, { ...context, ...wakeOrigin });
    } catch (error) {
      const isRepeatable = context.key !== undefined || (error instanceof EngineError && error.code === "conflict");
      if (isRepeatable) throw error;
      onError(error);
    }
  };

  // No `repo`: the origin-less plan waves of a repository stay with the supervisors that are open in it.
  const optionsFor = async (session: string): Promise<NotifierOptions> => ({
    origin: session,
    send: collected((context) => wake(session, context)),
    canDeliver: () => canDeliver(session),
    onOpenWork: (hasOpenWork) => {
      if (!hasOpenWork) dropDeliveryRecord(session).catch(onError);
    },
    onError,
    lastTurnAt: null,
  });
  return serveSessionFiles(deliveryRecordsDir(), optionsFor, onError);
}
