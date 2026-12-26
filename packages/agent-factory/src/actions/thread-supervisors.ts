/**
 * Delivery of factory notices to engine threads from outside their Pi process: one notifier (`notifier.ts`) per file
 * of a directory, started when the file appears and stopped when it goes. A file rewritten in place keeps its notifier.
 * - `startThreadSupervisors` (contract supervisor-delivery, Notice delivery): the supervisor bindings. A look's
 *   notices become ONE wake: the agent gets their briefs whole, the transcript shows one line of at most
 *   `MAX_WAKE_LINE_CHARS`. A refused wake rejects for each of its notices, so the notifier reports the error once,
 *   gives their claims back and a later look wakes with them again
 * - `startEngineSessionDelivery`: the delivery records, of sessions whose Pi process or landing runner delivers
 *   while it runs. A look claims only while that process is gone, no binding exists and the engine knows the session.
 *   Claims are given back only after a `conflict`, where the engine added nothing: after any other failure it may have.
 *   A record goes once nothing of the session is open or the engine lost the session
 * - `serveDueMessages`, part of it: a session nobody looks for gets a delivery record while a plan message is due to it
 *   (contract message-delivery). It delivers nothing itself. An open session is left `DUE_MESSAGE_GRACE_MS` to take the
 *   message through its own notifier: a terminal's Pi keeps no record, and the engine cannot always tell that it is open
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
import type { WakeContext } from "harness-bridge/tools";
import { deliveryRecordsDir, dropDeliveryRecord, ensureDeliveryRecord, readDeliveryRecord, readSupervisorBinding, supervisorBindingsDir, TOOL_SERVER_NAME } from "../agents/tool-server.ts";
import { primaryCheckout } from "../base/git.ts";
import { procAlive } from "../base/lock.ts";
import { runCommand } from "../base/run.ts";
import { readDelivered } from "../notify/notified.ts";
import { duePlanMessages, messagesDir } from "../notify/plan-messages.ts";
import { startNotifier, type Notifier, type NotifierOptions } from "./notifier.ts";

const MAX_WAKE_LINE_CHARS = 500;
const SESSION_FILE_SUFFIX = ".json";
/** From a change of the stored messages, or the start, to the check who looks for them. */
const DUE_MESSAGE_GRACE_MS = 5_000;
/** Finds what changes no message: a plan that went to another session, a record dropped while its message was due. */
const DUE_MESSAGE_REPEAT_MS = 60_000;

export interface ThreadSupervisorsOptions {
  wake(session: string, context: WakeContext): Promise<void>;
  onError(error: unknown): void;
}

export interface EngineSessionDeliveryOptions {
  engine: Pick<Engine, "getSession" | "injectContext">;
  onError(error: unknown): void;
  /** Only tests set it. */
  dueMessageGraceMs?: number;
}

/** The briefs for the transcript: one line of at most `MAX_WAKE_LINE_CHARS`. */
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
    const send = collected((briefs, startsTurn) => wake(session, { text: briefs.join("\n\n"), summary: wakeLine(briefs), react: startsTurn }));
    return { origin: session, repo: await repositoryOf(binding.workspace), send, isTaskSession: () => false, onError, lastTurnAt: null };
  };
  return serveSessionFiles(supervisorBindingsDir(), optionsFor, onError);
}

/** Keeps a binding or a delivery record for every session with a due plan message; `stop` waits for a running check. */
function serveDueMessages(graceMs: number, onError: (error: unknown) => void): { stop(): Promise<void> } {
  let checking = Promise.resolve();
  let timer: ReturnType<typeof setTimeout> | undefined;

  const ensureLookedFor = async () => {
    const due = await duePlanMessages(await readDelivered(), onError);
    const sessions = new Set(due.map(({ session }) => session));
    for (const session of sessions) await ensureDeliveryRecord(session);
  };
  const check = () => {
    checking = checking.then(ensureLookedFor).catch(onError);
  };
  const schedule = () => {
    clearTimeout(timer);
    timer = setTimeout(check, graceMs);
  };

  mkdirSync(messagesDir(), { recursive: true });
  const watcher = watch(messagesDir(), schedule);
  watcher.on("error", onError);
  const repeat = setInterval(check, DUE_MESSAGE_REPEAT_MS);
  schedule();

  return {
    async stop() {
      watcher.close();
      clearInterval(repeat);
      clearTimeout(timer);
      await checking;
    },
  };
}

export function startEngineSessionDelivery({ engine, onError, dueMessageGraceMs = DUE_MESSAGE_GRACE_MS }: EngineSessionDeliveryOptions): { stop(): Promise<void> } {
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

  /** Rejects only for a `conflict` (another program has the session open), so only then are the notices due again. */
  const deliver = async (session: string, briefs: readonly string[], startsTurn: boolean): Promise<void> => {
    const context = {
      text: briefs.join("\n\n"),
      summary: wakeLine(briefs),
      outcome: "info",
      source: { kind: "toolServer", server: TOOL_SERVER_NAME },
      react: startsTurn,
    } as const;
    try {
      await engine.injectContext(session as SessionId, context);
    } catch (error) {
      if (error instanceof EngineError && error.code === "conflict") throw error;
      onError(error);
    }
  };

  // No `repo`: the origin-less plan waves of a repository stay with the supervisors that are open in it.
  const optionsFor = async (session: string): Promise<NotifierOptions> => ({
    origin: session,
    send: collected((briefs, startsTurn) => deliver(session, briefs, startsTurn)),
    isTaskSession: () => false,
    canDeliver: () => canDeliver(session),
    onOpenWork: (hasOpenWork) => {
      if (!hasOpenWork) dropDeliveryRecord(session).catch(onError);
    },
    onError,
    lastTurnAt: null,
  });
  const sessionFiles = serveSessionFiles(deliveryRecordsDir(), optionsFor, onError);
  const dueMessages = serveDueMessages(dueMessageGraceMs, onError);
  return {
    async stop() {
      await Promise.all([dueMessages.stop(), sessionFiles.stop()]);
    },
  };
}
