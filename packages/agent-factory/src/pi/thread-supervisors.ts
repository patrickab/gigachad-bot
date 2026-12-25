/**
<<<<<<< 7abb0ca97e66861c0fe322ae7eaa724ebb9f1d1c
 * Delivery of factory notices to engine threads from outside their Pi process: one notifier (`notifier.ts`) per file
 * of a directory, started when the file appears and stopped when it goes. A file rewritten in place keeps its notifier.
 * - `startThreadSupervisors` (contract supervisor-delivery, Notice delivery): the supervisor bindings. A look's
 *   notices become ONE wake line of at most `MAX_WAKE_LINE_CHARS`: their briefs flattened; a cut line says how many
 *   notices it holds and where they are. A failed wake goes to `onError` and is not retried
 * - `startEngineSessionDelivery`: the delivery records, of sessions that deliver to themselves while their Pi process
 *   runs. A look claims only while that process is gone, no binding exists and the engine knows the session; what it
 *   claimed is delivered in any case. A record goes once nothing of the session is open or the engine lost the session
 * - A look sends its notices synchronously one after another: they are collected and delivered once in a microtask
 * - The notices of a look are claimed by `notices.pending`, so exactly once, whoever else looks
 * Works with the tool server process, which owns the binding files (`agents/tool-server.ts`), the wake and the engine.
=======
 * Delivery of factory notices to thread supervisors (contract supervisor-delivery, Notice delivery): one notifier
 * (`notifier.ts`) per supervisor binding file, started when the file appears and stopped when it goes.
 * - The notices a look delivers (claimed by `notices.pending`, so by one look) become ONE wake: the agent gets their
 *   briefs whole, the transcript shows one line of at most `MAX_WAKE_LINE_CHARS`. It asks for a turn only when the
 *   notifier starts one with any of them
 * - A look sends its notices synchronously one after another: they are collected and delivered once in a microtask
 * - `send` answers the wake's promise: a refused wake rejects it for each of its notices, so the notifier reports the
 *   error once, gives their claims back and a later look wakes with them again
 * - A thread draws no waves widget: its notifier gets no `onWaves`, so its looks build no tree
 * - A binding file rewritten in place (the digest's `seen`) keeps its notifier
 * Works with the tool server process, which owns the binding files (`agents/tool-server.ts`) and the wake.
>>>>>>> cc1da16fef5ab2ff1b9f3251efc6d5b0b6f0a7f7
 */
import { mkdirSync, watch } from "node:fs";
import { readdir } from "node:fs/promises";
import { basename } from "node:path";
<<<<<<< 7abb0ca97e66861c0fe322ae7eaa724ebb9f1d1c
import { EngineError, type Engine, type SessionId } from "harness-bridge";
import { deliveryRecordsDir, dropDeliveryRecord, readDeliveryRecord, readSupervisorBinding, supervisorBindingsDir, TOOL_SERVER_NAME } from "../agents/tool-server.ts";
=======
import type { WakeContext } from "harness-bridge/tools";
import { readSupervisorBinding, supervisorBindingsDir } from "../agents/tool-server.ts";
>>>>>>> cc1da16fef5ab2ff1b9f3251efc6d5b0b6f0a7f7
import { primaryCheckout } from "../base/git.ts";
import { procAlive } from "../base/lock.ts";
import { runCommand } from "../base/run.ts";
import { startNotifier, type Notifier, type NotifierOptions } from "./notifier.ts";

const MAX_WAKE_LINE_CHARS = 500;
const SESSION_FILE_SUFFIX = ".json";
/** Between two tries to deliver to a session the engine refuses as `conflict`: another program has it open. */
const CONFLICT_RETRY_MS = 60_000;

export interface ThreadSupervisorsOptions {
  wake(session: string, context: WakeContext): Promise<void>;
  onError(error: unknown): void;
}

<<<<<<< 7abb0ca97e66861c0fe322ae7eaa724ebb9f1d1c
export interface EngineSessionDeliveryOptions {
  engine: Pick<Engine, "getSession" | "injectContext">;
  onError(error: unknown): void;
}

/** The briefs as one line of at most `MAX_WAKE_LINE_CHARS`. */
=======
/** The briefs for the transcript: one line of at most `MAX_WAKE_LINE_CHARS`. */
>>>>>>> cc1da16fef5ab2ff1b9f3251efc6d5b0b6f0a7f7
function wakeLine(briefs: readonly string[]): string {
  const line = briefs.map((brief) => brief.replace(/\s+/g, " ").trim()).join(" | ");
  if (line.length <= MAX_WAKE_LINE_CHARS) return line;
  const ending = `… (${briefs.length} notices: the factory tool shows them)`;
  return line.slice(0, MAX_WAKE_LINE_CHARS - ending.length) + ending;
}

/** The primary checkout of `workspace`; undefined outside a repository. */
async function repositoryOf(workspace: string): Promise<string | undefined> {
  try {
    return (await primaryCheckout(runCommand, workspace)).primary;
  } catch {
    return undefined;
  }
}

<<<<<<< 7abb0ca97e66861c0fe322ae7eaa724ebb9f1d1c
/** A notifier's `send` that hands the notices of one look to `deliver` together; `startsTurn` when one of them does. */
function collected(deliver: (briefs: readonly string[], startsTurn: boolean) => void): NotifierOptions["send"] {
  let briefs: string[] = [];
  let isTurnDue = false;
  const flush = () => {
    const [look, startsTurn] = [briefs, isTurnDue];
    [briefs, isTurnDue] = [[], false];
    deliver(look, startsTurn);
  };
  return (brief, _notice, startsTurn) => {
    if (briefs.length === 0) queueMicrotask(flush);
    briefs.push(brief);
    isTurnDue ||= startsTurn;
  };
}

/**
 * Keeps one notifier per `<session>.json` in `directory`. `optionsFor` answers a session's notifier, null when its file
 * went meanwhile; `isServed` tells it whether the session's notifier still runs.
 */
function serveSessionFiles(
  directory: string,
  optionsFor: (session: string, isServed: () => boolean) => Promise<NotifierOptions | null>,
  onError: (error: unknown) => void,
): { stop(): void } {
=======
/**
 * A notifier's `send` that hands the notices of one look to `deliver` together; `startsTurn` when one of them does.
 * Each of them gets the promise of that one delivery.
 */
function collected(deliver: (briefs: readonly string[], startsTurn: boolean) => Promise<void>): NotifierOptions["send"] {
  let look: { briefs: string[]; startsTurn: boolean; delivered: Promise<void> } | undefined;
  const flush = () => {
    const { briefs, startsTurn } = look!;
    look = undefined;
    return deliver(briefs, startsTurn);
  };
  return (brief, _notice, startsTurn) => {
    look ??= { briefs: [], startsTurn: false, delivered: Promise.resolve().then(flush) };
    look.briefs.push(brief);
    look.startsTurn ||= startsTurn;
    return look.delivered;
  };
}

/** `stop` resolves when every notifier's `stop` has: their running looks deliver or give back what they claimed, in bounded time. */
export function startThreadSupervisors(options: ThreadSupervisorsOptions): { stop(): Promise<void> } {
  const { wake, onError } = options;
  const directory = supervisorBindingsDir();
>>>>>>> cc1da16fef5ab2ff1b9f3251efc6d5b0b6f0a7f7
  const notifiers = new Map<string, Notifier>();
  let stopped = false;
  let reconciling = Promise.resolve();

<<<<<<< 7abb0ca97e66861c0fe322ae7eaa724ebb9f1d1c
  /** Starts a notifier for every file without one and stops those whose file is gone. */
=======
  const startFor = async (session: string) => {
    const binding = await readSupervisorBinding(session);
    if (binding === null || stopped) return;
    const repo = await repositoryOf(binding.workspace);
    if (stopped) return;
    const send = collected((briefs, startsTurn) => wake(session, { text: briefs.join("\n\n"), summary: wakeLine(briefs), react: startsTurn }));
    notifiers.set(session, startNotifier({ origin: session, repo, send, isTaskSession: () => false, onError, lastTurnAt: null }));
  };

  /** Starts a notifier for every binding without one and stops those whose file is gone. */
>>>>>>> cc1da16fef5ab2ff1b9f3251efc6d5b0b6f0a7f7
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
      const options = await optionsFor(session, () => notifiers.has(session));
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

export function startThreadSupervisors({ wake, onError }: ThreadSupervisorsOptions): { stop(): void } {
  const optionsFor = async (session: string, isServed: () => boolean): Promise<NotifierOptions | null> => {
    const binding = await readSupervisorBinding(session);
    if (binding === null) return null;
    const send = collected((briefs) => {
      // A look in flight when the binding went: its notices are claimed, but nothing reaches a revoked session.
      if (isServed()) wake(session, wakeLine(briefs)).catch(onError);
    });
    return { origin: session, repo: await repositoryOf(binding.workspace), send, isTaskSession: () => false, onError, lastTurnAt: null };
  };
  return serveSessionFiles(supervisorBindingsDir(), optionsFor, onError);
}

export function startEngineSessionDelivery({ engine, onError }: EngineSessionDeliveryOptions): { stop(): void } {
  let stopped = false;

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

  /** Only a `conflict` is tried again: the engine added nothing then, after any other failure it may have. */
  const deliver = async (session: string, briefs: readonly string[], startsTurn: boolean): Promise<void> => {
    const context = {
      text: briefs.join("\n\n"),
      summary: wakeLine(briefs),
      outcome: "info",
      source: { kind: "toolServer", server: TOOL_SERVER_NAME },
      react: startsTurn,
    } as const;
    while (!stopped) {
      try {
        await engine.injectContext(session as SessionId, context);
        return;
      } catch (error) {
        onError(error);
        if (!(error instanceof EngineError && error.code === "conflict")) return;
        await Bun.sleep(CONFLICT_RETRY_MS);
      }
    }
  };

  // No `repo`: the origin-less plan waves of a repository stay with the supervisors that are open in it.
  const optionsFor = async (session: string): Promise<NotifierOptions> => ({
    origin: session,
    send: collected((briefs, startsTurn) => void deliver(session, briefs, startsTurn)),
    isTaskSession: () => false,
    canDeliver: () => canDeliver(session),
    onOpenWork: (hasOpenWork) => {
      if (!hasOpenWork) dropDeliveryRecord(session).catch(onError);
    },
    onError,
    lastTurnAt: null,
  });
  const delivery = serveSessionFiles(deliveryRecordsDir(), optionsFor, onError);
  return {
    stop() {
      stopped = true;
      delivery.stop();
    },
  };
}
