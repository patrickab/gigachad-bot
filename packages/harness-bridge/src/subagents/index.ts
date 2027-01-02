// Package entry `harness-bridge/subagents`: a session starts hidden sessions for one task each. They queue per parent,
// survive a restart of the host, and their reports reach the parent, which is woken once, by the last one.
import { randomUUID } from "node:crypto";
import { mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { type Engine, EngineError, type SessionId, type TurnId, type TurnResult } from "../contract";
import { errorText } from "../values";
import { reportMessage } from "./report";
import { isEnded, openSubagentStore } from "./store";
import type { NewSubagent, Subagent, SubagentId, Subagents } from "./types";

export type { NewSubagent, Subagent, SubagentId, SubagentRun, Subagents, SubagentState } from "./types";

export const RUNNING_LIMIT = 4;
const RETRY_INTERVAL_MS = 30_000;
/** The engine also answers `unavailable` for a run that can never start, e.g. read-only without bubblewrap. */
const START_ATTEMPTS = 3;
/** The engine may not be reachable now, which says nothing about the run. */
const PASSING_ERRORS: ReadonlySet<string> = new Set(["unavailable", "outdated", "client_outdated", "unauthorized"]);

export type SubagentEngine = Pick<
  Engine,
  "createSession" | "getSession" | "sendOnce" | "sentTurn" | "awaitTurn" | "transcript" | "moveSession" | "interrupt" | "injectContext" | "deleteSession"
>;

type Outcome = Pick<Subagent, "state" | "error" | "reportPath">;

function isPassing(error: unknown): error is EngineError {
  return error instanceof EngineError && PASSING_ERRORS.has(error.code);
}

/**
 * Opens the subagents of one store and goes on with those a closed or crashed host left unfinished.
 * - `statePath`: the store's file; `reportsDirectory`: where whole reports are written
 * - `hostName`: who the parent's transcript names as the source of a report
 * - Rejects when the store cannot be read or another process holds it
 */
export async function openSubagents(options: {
  engine: SubagentEngine;
  statePath: string;
  reportsDirectory: string;
  hostName: string;
  retryIntervalMs?: number;
}): Promise<Subagents> {
  const { engine, statePath, reportsDirectory, hostName, retryIntervalMs = RETRY_INTERVAL_MS } = options;
  const store = await openSubagentStore(statePath);
  await mkdir(reportsDirectory, { recursive: true });

  let isClosed = false;
  /** Those whose session or turn is under way here. */
  const followed = new Set<SubagentId>();
  /** Cancelled ones whose turn is being stopped here. */
  const beingStopped = new Set<SubagentId>();
  const beingRemoved = new Set<SubagentId>();
  const failedStarts = new Map<SubagentId, number>();
  const reportingParents = new Set<SessionId>();
  /** Resolved when the subagent ends; while a call waits, its report is the call's. */
  const waiting = new Map<SubagentId, Set<() => void>>();

  // Runs

  function startQueued(): void {
    if (isClosed) return;
    const runningCount = new Map<SessionId, number>();
    const unfinished = store.unfinished();
    for (const { parent, state } of unfinished) {
      if (state === "running") runningCount.set(parent, (runningCount.get(parent) ?? 0) + 1);
    }
    for (const subagent of unfinished) {
      if (subagent.state === "queued") {
        const count = runningCount.get(subagent.parent) ?? 0;
        if (count >= RUNNING_LIMIT) continue;
        runningCount.set(subagent.parent, count + 1);
        store.update({ ...subagent, state: "running" });
      }
      void follow(subagent.id);
    }
  }

  /** Runs a subagent to its end. Every step can be repeated, so a restart or an unreachable engine goes on here. */
  async function follow(id: SubagentId): Promise<void> {
    if (followed.has(id)) return;
    followed.add(id);
    let hasStarted = false;
    try {
      const session = await sessionOf(id);
      if (session === undefined) return;
      const { task } = store.find(id)!;
      const { turn } = await engine.sendOnce(session, { message: [{ type: "text", text: task }], key: id });
      hasStarted = true;
      // Cancelled meanwhile: stopped below
      if (isClosed || isEnded(store.find(id)!)) return;
      const result = await engine.awaitTurn(turn);
      const outcome = await outcomeOf(id, session, turn, result);
      if (!isClosed) end(id, outcome);
    } catch (error) {
      if (isClosed) return;
      const isRepeated = isPassing(error) && (hasStarted || (await mayStartAgain(id, error)));
      if (isClosed) return;
      if (isRepeated) console.error(`Subagent ${id} cannot be followed, which is repeated: ${errorText(error)}`);
      else end(id, { state: "failed", error: errorText(error) });
    } finally {
      followed.delete(id);
      if (!isClosed) {
        stopCancelled();
        removeForgotten();
      }
    }
  }

  function stopCancelled(): void {
    for (const { id } of store.stopping()) void stop(id);
  }

  /** Interrupts a cancelled subagent's turn and notes when it ended. What fails is repeated, also by a new opening. */
  async function stop(id: SubagentId): Promise<void> {
    if (beingStopped.has(id)) return;
    beingStopped.add(id);
    try {
      const { session } = store.find(id)!;
      const turn = session === undefined ? null : await engine.sentTurn(session, id);
      if (session !== undefined && turn !== null) {
        await engine.interrupt(session);
        await engine.awaitTurn(turn);
      } else if (followed.has(id)) {
        // Its start is under way, whose end stops it
        return;
      }
      if (!isClosed) store.markStopped(id);
    } catch (error) {
      if (isClosed) return;
      if (isPassing(error)) console.error(`Stopping the cancelled subagent ${id} failed and is repeated: ${errorText(error)}`);
      else store.markStopped(id);
    } finally {
      beingStopped.delete(id);
      if (!isClosed) removeForgotten();
    }
  }

  function removeForgotten(): void {
    for (const subagent of store.removable()) void remove(subagent);
  }

  /** Removes a deleted parent's subagent with its session and report. What fails is repeated, also by a new opening. */
  async function remove({ id, session }: Subagent): Promise<void> {
    // One still followed may yet write its report; its end comes back here
    if (followed.has(id) || beingRemoved.has(id)) return;
    beingRemoved.add(id);
    try {
      if (session !== undefined) await deleteSession(session);
      await rm(reportPathOf(id), { force: true });
      if (!isClosed) store.remove(id);
    } catch (error) {
      if (!isClosed) console.error(`Removing subagent ${id} of a deleted session failed and is repeated: ${errorText(error)}`);
    } finally {
      beingRemoved.delete(id);
    }
  }

  async function deleteSession(session: SessionId): Promise<void> {
    try {
      await engine.deleteSession(session);
    } catch (error) {
      const isGone = error instanceof EngineError && error.code === "not_found";
      if (!isGone) throw error;
    }
  }

  /** Whether a start that failed is tried again: without limit while the engine cannot be reached, else a few times. */
  async function mayStartAgain(id: SubagentId, error: EngineError): Promise<boolean> {
    if (error.code !== "unavailable" || !(await isEngineAnswering(store.find(id)!.parent))) return true;
    const failedCount = (failedStarts.get(id) ?? 0) + 1;
    failedStarts.set(id, failedCount);
    return failedCount < START_ATTEMPTS;
  }

  async function isEngineAnswering(session: SessionId): Promise<boolean> {
    return engine.getSession(session).then(
      () => true,
      (error: unknown) => !isPassing(error),
    );
  }

  /** Its session, created when it has none yet; undefined when it ended meanwhile. */
  async function sessionOf(id: SubagentId): Promise<SessionId | undefined> {
    const subagent = store.find(id)!;
    if (isEnded(subagent)) return undefined;
    if (subagent.session !== undefined) return subagent.session;
    const { isReadOnly, ...run } = store.runOf(id);
    const created = await engine.createSession({ ...run, title: subagent.title, visibility: "hidden" });
    // Before the session is stored, so that none is ever used without it
    if (isReadOnly) await engine.moveSession(created.id, run.workspace, { readOnly: true });
    if (isClosed) return undefined;
    if (store.update({ ...store.find(id)!, session: created.id })) return created.id;
    // Cancelled meanwhile: nothing else knows this session
    await deleteSession(created.id);
    return undefined;
  }

  async function outcomeOf(id: SubagentId, session: SessionId, turn: TurnId, result: TurnResult): Promise<Outcome> {
    if (result.status === "failed") return { state: "failed", error: result.message };
    if (result.status === "interrupted") return { state: "cancelled" };
    const report = await lastAnswer(session, turn);
    if (report === undefined) return { state: "failed", error: "It ended without a report" };
    const reportPath = reportPathOf(id);
    await writeFile(reportPath, report);
    return { state: "completed", reportPath };
  }

  function reportPathOf(id: SubagentId): string {
    return join(reportsDirectory, `${id}.md`);
  }

  async function lastAnswer(session: SessionId, turn: TurnId): Promise<string | undefined> {
    let answer: string | undefined;
    let page = await engine.transcript(session);
    while (true) {
      for (const item of page.items) {
        if (item.turn === turn && item.type === "assistant" && item.text.trim() !== "") answer = item.text;
      }
      if (page.nextCursor === null) return answer;
      page = await engine.transcript(session, { cursor: page.nextCursor });
    }
  }

  function end(id: SubagentId, outcome: Outcome, { isStopping } = { isStopping: false }): void {
    const subagent = store.find(id)!;
    failedStarts.delete(id);
    if (!store.update({ ...subagent, ...outcome, endedAt: new Date().toISOString() }, { isStopping })) return;
    for (const wake of waiting.get(id) ?? []) wake();
    startQueued();
    void report(subagent.parent);
  }

  // Reports

  /**
   * Gives `parent` its due reports, oldest first. Only the one that leaves nothing unfinished may start a turn, so the
   * parent is woken once and then holds them all.
   */
  async function report(parent: SessionId): Promise<void> {
    if (reportingParents.has(parent)) return;
    reportingParents.add(parent);
    try {
      while (!isClosed) {
        const due = store.unreported().filter((subagent) => subagent.parent === parent && !waiting.has(subagent.id));
        const [next] = due;
        if (next === undefined) return;
        const isLast = due.length === 1 && store.ofParent(parent).every(isEnded);
        await engine.injectContext(parent, {
          ...reportMessage(next, await reportText(next)),
          source: { kind: "toolServer", server: hostName },
          react: isLast,
          key: `subagent:${next.id}`,
        });
        if (!isClosed) store.markReported(next.id);
      }
    } catch (error) {
      if (isClosed) return;
      const isParentGone = error instanceof EngineError && error.code === "not_found";
      if (isParentGone) await forgetAll(parent);
      else console.error(`Reporting subagents to ${parent} failed and is repeated: ${errorText(error)}`);
    } finally {
      reportingParents.delete(parent);
    }
  }

  async function reportText({ reportPath }: Subagent): Promise<string> {
    return reportPath === undefined ? "" : readFile(reportPath, "utf8");
  }

  function reportAll(): void {
    for (const parent of new Set(store.unreported().map((subagent) => subagent.parent))) void report(parent);
  }

  // Ends by the parent or the user

  async function cancel(id: SubagentId, { isSilent = false } = {}): Promise<void> {
    const subagent = store.find(id);
    if (subagent === undefined || isEnded(subagent)) return;
    if (isSilent) store.markReported(id);
    end(id, { state: "cancelled" }, { isStopping: subagent.state === "running" });
    void stop(id);
  }

  async function cancelAll(parent: SessionId): Promise<void> {
    const subagents = store.ofParent(parent);
    for (const { id } of subagents) store.markReported(id);
    // Newest first, so that ending one starts no queued one
    for (const { id } of subagents.reverse()) await cancel(id, { isSilent: true });
  }

  async function forgetAll(parent: SessionId): Promise<void> {
    store.markForgotten(parent);
    await cancelAll(parent);
    removeForgotten();
  }

  function repeatWhatFailed(): void {
    startQueued();
    stopCancelled();
    removeForgotten();
    reportAll();
  }

  const retryTimer = setInterval(repeatWhatFailed, retryIntervalMs);
  // Not awaited: the host's engine may only take calls once the host has started
  repeatWhatFailed();

  return {
    start({ parent, title, task, run }: NewSubagent) {
      if (isClosed) throw new EngineError("unavailable", "The subagents are closed");
      const id = randomUUID() as string as SubagentId;
      store.add({ id, parent, title, task, model: run.model, state: "queued", createdAt: new Date().toISOString() }, run);
      startQueued();
      return store.find(id)!;
    },
    list: (parent) => store.ofParent(parent),
    find: (id) => store.find(id),
    busyParents() {
      const working = [...store.unfinished(), ...store.unreported(), ...store.stopping()];
      return [...new Set(working.map((subagent) => subagent.parent))];
    },
    async waitForReport(id, signal) {
      const ended = Promise.withResolvers<void>();
      const wakes = waiting.get(id) ?? new Set();
      waiting.set(id, wakes.add(ended.resolve));
      const stop = () => ended.resolve();
      signal.addEventListener("abort", stop, { once: true });
      try {
        const known = store.find(id);
        if (known === undefined) throw new EngineError("not_found", `Unknown subagent ${id}`);
        if (!isEnded(known) && !signal.aborted) await ended.promise;
        if (signal.aborted || isClosed) return undefined;
        const subagent = store.find(id)!;
        const { text } = reportMessage(subagent, await reportText(subagent));
        store.markReported(id);
        return text;
      } finally {
        signal.removeEventListener("abort", stop);
        wakes.delete(ended.resolve);
        if (wakes.size === 0) waiting.delete(id);
        const parent = isClosed ? undefined : store.find(id)?.parent;
        if (parent !== undefined) void report(parent);
      }
    },
    cancel,
    cancelAll,
    forgetAll,
    async close() {
      if (isClosed) return;
      isClosed = true;
      clearInterval(retryTimer);
      for (const wakes of waiting.values()) for (const wake of wakes) wake();
      store.close();
    },
  };
}
