/**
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
 */
import { mkdirSync, watch } from "node:fs";
import { readdir } from "node:fs/promises";
import { basename } from "node:path";
import type { WakeContext } from "harness-bridge/tools";
import { readSupervisorBinding, supervisorBindingsDir } from "../agents/tool-server.ts";
import { primaryCheckout } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { startNotifier, type Notifier, type NotifierOptions } from "./notifier.ts";

const MAX_WAKE_LINE_CHARS = 500;
const BINDING_SUFFIX = ".json";

export interface ThreadSupervisorsOptions {
  wake(session: string, context: WakeContext): Promise<void>;
  onError(error: unknown): void;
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

/** `stop` resolves when every notifier's `stop` has: their running looks deliver or give back what they claimed, in bounded time. */
export function startThreadSupervisors(options: ThreadSupervisorsOptions): { stop(): Promise<void> } {
  const { wake, onError } = options;
  const directory = supervisorBindingsDir();
  const notifiers = new Map<string, Notifier>();
  let stopped = false;
  let reconciling = Promise.resolve();

  const startFor = async (session: string) => {
    const binding = await readSupervisorBinding(session);
    if (binding === null || stopped) return;
    const repo = await repositoryOf(binding.workspace);
    if (stopped) return;
    const send = collected((briefs, startsTurn) => wake(session, { text: briefs.join("\n\n"), summary: wakeLine(briefs), react: startsTurn }));
    notifiers.set(session, startNotifier({ origin: session, repo, send, isTaskSession: () => false, onError, lastTurnAt: null }));
  };

  /** Starts a notifier for every binding without one and stops those whose file is gone. */
  const reconcile = async () => {
    if (stopped) return;
    const names = await readdir(directory);
    const sessions = new Set(names.filter((name) => name.endsWith(BINDING_SUFFIX)).map((name) => basename(name, BINDING_SUFFIX)));
    for (const [session, notifier] of notifiers) {
      if (sessions.has(session)) continue;
      // Waited for: a binding that comes back starts a notifier that finds the claims given back.
      await notifier.stop();
      // Deleted only now: a `stop` of all meanwhile waits for this notifier too.
      notifiers.delete(session);
    }
    for (const session of sessions) if (!notifiers.has(session)) await startFor(session);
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
