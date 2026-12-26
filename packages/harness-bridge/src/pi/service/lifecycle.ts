// Operation group of a session's Pi process lifecycle (contract `pi-engine`, "Durability"): closing idle Pi processes,
// and recovering from a crash of a Pi process or of the service. Declares no capability.
// - Idle close: a session's Pi process with no running turn is closed `IDLE_PROCESS_CLOSE_MS` after it started or
//   its last turn ended, under the session's writer lock, through `LiveSession.close` (so every exit listener runs).
//   Nothing of the conversation lives in the process: the next turn starts a new one from the file and the session's
//   current setup. `lifecycle.closeIdleProcess` does the same on demand (the conformance subject's
//   `closeIdleProcess`); it refuses `conflict` / `running` while a turn runs. `closeProcessUnlessRunning` is the
//   close itself, also used by `setAgent.ts` so a changed setup does not wait out the idle window
// - Pi process crash: the exit listener drops the session's pending messages and raises an `error` notice, before
//   the live session ends the turn `TURN_LEFT_WITHOUT_END` (failed, in events, `awaitTurn` and the file's reading).
//   A process the live session ended to stop its turn is no crash
// - Service crash: every turn handed to a Pi process is recorded in `<stateDir>/running-turns.json` (written
//   synchronously before its marker is sent, removed as it ends). A service starting with entries there ends their
//   Pi processes left behind (still running with the session file in their argv), then appends the empty
//   `pending.updated`, `turn.ended` with the turn's result as its file reads, an `error` notice and
//   `session.updated`, before it answers any client. Held messages and unread injected context died with the stopped
//   service's memory: which ones waited is unknown, so the notice says that any unread message was lost
// Trap: a turn recorded whose marker never reached the file (crash right before it) gets no `turn.ended`: no
// `turn.started` named it. Works with `sessions.ts` (turn and live-session hooks, notices), `liveSession.ts` (exit)
// and `turnControl.ts` (pending messages); listed in `OPERATION_GROUPS` of `sessionMethods.ts`.
import { readFile } from "node:fs/promises";
import { join } from "node:path";

import { EngineError, type SessionId, type TurnId, type TurnResult } from "harness-bridge";

import { readFileUnlessMissingSync, writeFileByRenameSync } from "../files";
import { decodeTurnId, encodeTurnId } from "../ids";
import { TURN_LEFT_WITHOUT_END } from "../transcriptItems";
import type { LiveSession } from "./liveSession";
import type { ServiceApi } from "./server";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";
import type { TurnControl } from "./turnControl";

export const LIFECYCLE_METHODS = { closeIdleProcess: "lifecycle.closeIdleProcess" } as const;

/**
 * How long a session's Pi process stays open without a running turn: Pi's cache warming window
 * (`CACHE_WARMING_MAX_IDLE_AGE_MS` in Pi's packages/ai/src/cache-warming.ts), since Pi warms an idle session's prompt
 * cache only in its living process. The memory of resting processes (about 150 to 200 MB each) is accepted for it.
 */
export const IDLE_PROCESS_CLOSE_MS = 30 * 60_000;

const RUNNING_TURNS_FILE = "running-turns.json";
const LEFTOVER_PI_GRACE_MS = 1000;
const PROCESS_POLL_INTERVAL_MS = 25;
const PI_CRASHED_TEXT = "The Pi process of this session ended during the turn, so the turn failed and any message still waiting was dropped; send again to continue";
const SERVICE_CRASHED_TEXT = "The Pi service stopped during the turn, so the turn failed and any message the agent had not read yet was lost; send again to continue";

/** A turn handed to a Pi process: its id, that process and the session file it named. */
type RecordedTurn = { turn: TurnId; piPid: number | null; file: string };

const lifecycle: OperationGroup = {
  capabilities: [],
  methods: Object.values(LIFECYCLE_METHODS),
  register: async ({ service, sessions, turnControl }) => {
    const processes = new PiProcessLifecycle(service, sessions, turnControl);
    await processes.endTurnsOfStoppedService();
    service.registerMethod(LIFECYCLE_METHODS.closeIdleProcess, (input: { id: SessionId }) =>
      processes.closeIdleProcess(input.id),
    );
  },
};

export default lifecycle;

class PiProcessLifecycle {
  private readonly idleTimers = new Map<SessionId, ReturnType<typeof setTimeout>>();
  private readonly runningTurns: RunningTurnsRecord;

  constructor(
    private readonly api: ServiceApi,
    private readonly sessions: Sessions,
    private readonly turnControl: TurnControl,
  ) {
    this.runningTurns = new RunningTurnsRecord(join(api.stateDir, RUNNING_TURNS_FILE));
    sessions.onLiveSessionStarted((live) => {
      this.scheduleIdleClose(live.id);
      live.onExit(() => this.processExited(live));
    });
    sessions.onTurnStarting((id, turn, live) => {
      this.runningTurns.add(id, { turn: turn.id, piPid: live.pid ?? null, file: live.file });
    });
    sessions.onTurnEnded((id) => {
      this.runningTurns.remove(id);
      this.scheduleIdleClose(id);
    });
    sessions.onSessionDeleted((id) => {
      clearTimeout(this.idleTimers.get(id));
      this.idleTimers.delete(id);
      this.runningTurns.remove(id);
    });
    api.onStop(() => {
      for (const timer of this.idleTimers.values()) clearTimeout(timer);
    });
  }

  async closeIdleProcess(id: SessionId): Promise<void> {
    await this.sessions.getSession(id);
    if (this.sessions.runningTurnOf(id) !== undefined) {
      throw new EngineError("conflict", `Session ${id} is running a turn`, undefined, undefined, "running");
    }
    await closeProcessUnlessRunning(this.sessions, id);
  }

  /** Ends the turns a stopped service left running, as their files read; call it before clients are answered. */
  async endTurnsOfStoppedService(): Promise<void> {
    for (const [id, recorded] of this.runningTurns.entries()) {
      if (recorded.piPid !== null) await endLeftoverPi(recorded.piPid, recorded.file);
      this.turnControl.announcePending(id);
      const result = await this.storedResultOf(recorded.turn);
      if (result !== null) {
        this.api.appendEvent({ type: "turn.ended", session: id, at: new Date().toISOString(), turn: recorded.turn, result });
        this.sessions.addNotice(id, recorded.turn, "error", SERVICE_CRASHED_TEXT);
        await this.sessions.announceSession(id);
      }
      this.runningTurns.remove(id);
    }
  }

  /** The result of `turn` as its file reads; `null` when the file names no such turn or the session is gone. */
  private async storedResultOf(turn: TurnId): Promise<TurnResult | null> {
    try {
      const conversation = await this.sessions.conversationOf(decodeTurnId(turn).session);
      const stored = conversation.turns().find((candidate) => candidate.key === decodeTurnId(turn).key);
      return stored === undefined ? null : (stored.result ?? TURN_LEFT_WITHOUT_END);
    } catch (error) {
      if (error instanceof EngineError && error.code === "not_found") return null;
      throw error;
    }
  }

  private processExited(live: LiveSession): void {
    const turnKey = live.activeTurnKey;
    // A Pi the service ended to stop its turn did not crash, and what was sent after the stop stays pending
    if (turnKey === null || live.isEndedByStop) return;
    this.turnControl.dropPendingMessages(live.id);
    this.sessions.addNotice(live.id, encodeTurnId(live.id, turnKey), "error", PI_CRASHED_TEXT);
  }

  private scheduleIdleClose(id: SessionId): void {
    clearTimeout(this.idleTimers.get(id));
    const timer = setTimeout(() => {
      this.idleTimers.delete(id);
      closeProcessUnlessRunning(this.sessions, id).catch((error: unknown) =>
        console.error(`Pi session ${id}: idle close failed:`, error),
      );
    }, IDLE_PROCESS_CLOSE_MS);
    timer.unref();
    this.idleTimers.set(id, timer);
  }
}

/**
 * Closes the session's Pi process under its writer lock unless a turn runs; the next turn starts a new process from
 * the file and the stored setup. A turn that ends later schedules the next idle close.
 */
export function closeProcessUnlessRunning(sessions: Sessions, id: SessionId): Promise<void> {
  return sessions.withWriter(id, async () => {
    if (sessions.runningTurnOf(id) !== undefined) return;
    await sessions.liveSessionOf(id)?.close();
  });
}

/** The turns handed to a Pi process and not ended yet, per session, kept in a file that survives a service crash. */
class RunningTurnsRecord {
  private readonly turns: Map<SessionId, RecordedTurn>;

  constructor(private readonly file: string) {
    this.turns = new Map(Object.entries(readRecord(file)) as [SessionId, RecordedTurn][]);
  }

  entries(): [SessionId, RecordedTurn][] {
    return [...this.turns.entries()];
  }

  add(id: SessionId, turn: RecordedTurn): void {
    this.turns.set(id, turn);
    this.write();
  }

  remove(id: SessionId): void {
    if (this.turns.delete(id)) this.write();
  }

  /** Written synchronously by rename, so the record is on disk before the turn goes on. */
  private write(): void {
    writeFileByRenameSync(this.file, JSON.stringify(Object.fromEntries(this.turns)));
  }
}

function readRecord(file: string): Record<string, RecordedTurn> {
  const content = readFileUnlessMissingSync(file);
  if (content === undefined) return {};
  return JSON.parse(content) as Record<string, RecordedTurn>;
}

/**
 * Ends the process group of `pid` when it still runs Pi on `file` (a stopped service's Pi, orphaned): SIGTERM, then
 * SIGKILL after a grace period. A pid reused by another program is left alone.
 */
async function endLeftoverPi(pid: number, file: string): Promise<void> {
  if (!(await isRunningPiOn(pid, file))) return;
  signalGroup(pid, "SIGTERM");
  const deadline = Date.now() + LEFTOVER_PI_GRACE_MS;
  while (Date.now() < deadline) {
    if (!(await isRunningPiOn(pid, file))) return;
    await Bun.sleep(PROCESS_POLL_INTERVAL_MS);
  }
  signalGroup(pid, "SIGKILL");
}

async function isRunningPiOn(pid: number, file: string): Promise<boolean> {
  const commandLine = await readFile(`/proc/${pid}/cmdline`, "utf8").catch(() => "");
  return commandLine.split("\0").includes(file);
}

function signalGroup(pid: number, signal: NodeJS.Signals): void {
  try {
    process.kill(-pid, signal);
  } catch {
    // The group is already gone.
  }
}
