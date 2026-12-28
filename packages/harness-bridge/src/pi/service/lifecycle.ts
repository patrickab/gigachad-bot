// Closes idle Pi processes, and recovers from a crash of a Pi process or of the service: the turn it cut off ends
// as failed, with a notice.
import { readFile } from "node:fs/promises";
import { join } from "node:path";

import { EngineError, type SessionId, type TurnId, type TurnResult } from "harness-bridge";

import { readFileUnlessMissingSync, writeFileByRenameSync } from "../files";
import { decodeTurnId, encodeTurnId } from "../ids";
import { signalProcessGroup } from "../piProcess";
import { LIFECYCLE_METHODS, OPERATIONS, TURN_LEFT_WITHOUT_END } from "../wire/operations";
import type { LiveSession } from "./liveSession";
import type { ServiceApi } from "./server";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";
import type { TurnControl } from "./turnControl";

// Pi's `CACHE_WARMING_MAX_IDLE_AGE_MS`: it warms an idle session's prompt cache only while its process lives.
export const IDLE_PROCESS_CLOSE_MS = 30 * 60_000;

const RUNNING_TURNS_FILE = "running-turns.json";
const LEFTOVER_PI_GRACE_MS = 1000;
const PROCESS_POLL_INTERVAL_MS = 25;
const PI_CRASHED_TEXT = "The Pi process of this session ended during the turn, so the turn failed and any message still waiting was dropped; send again to continue";
const SERVICE_CRASHED_TEXT = "The Pi service stopped during the turn, so the turn failed and any message the agent had not read yet was lost; send again to continue";

type RecordedTurn = { turn: TurnId; piPid: number | null; file: string };

const lifecycle: OperationGroup = {
  ...OPERATIONS.lifecycle,
  register: async ({ service, sessions, turnControl }) => {
    const processes = new PiProcessLifecycle(service, sessions, turnControl);
    await processes.endTurnsOfStoppedService();
    service.registerMethod(LIFECYCLE_METHODS.closeIdleProcess, (input) => processes.closeIdleProcess(input.id));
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
  // A turn whose marker never reached the file gets no end event: no `turn.started` named it.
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

  /** `null` when the session file names no such turn or the session is gone. */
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

/** Takes the session's writer lock; the next turn starts a new process. */
export function closeProcessUnlessRunning(sessions: Sessions, id: SessionId): Promise<void> {
  return sessions.withWriter(id, async () => {
    if (sessions.runningTurnOf(id) !== undefined) return;
    await sessions.liveSessionOf(id)?.close();
  });
}

/** The turns not ended yet, per session, kept in a file that survives a service crash. */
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

  // Synchronous: the record must be on disk before the turn goes on.
  private write(): void {
    writeFileByRenameSync(this.file, JSON.stringify(Object.fromEntries(this.turns)));
  }
}

function readRecord(file: string): Record<string, RecordedTurn> {
  const content = readFileUnlessMissingSync(file);
  if (content === undefined) return {};
  return JSON.parse(content) as Record<string, RecordedTurn>;
}

/** Ends the process group of `pid` if it still runs on `file`, so a pid reused by another program is left alone. */
async function endLeftoverPi(pid: number, file: string): Promise<void> {
  if (!(await isRunningPiOn(pid, file))) return;
  signalProcessGroup(pid, "SIGTERM");
  const deadline = Date.now() + LEFTOVER_PI_GRACE_MS;
  while (Date.now() < deadline) {
    if (!(await isRunningPiOn(pid, file))) return;
    await Bun.sleep(PROCESS_POLL_INTERVAL_MS);
  }
  signalProcessGroup(pid, "SIGKILL");
}

async function isRunningPiOn(pid: number, file: string): Promise<boolean> {
  const commandLine = await readFile(`/proc/${pid}/cmdline`, "utf8").catch(() => "");
  return commandLine.split("\0").includes(file);
}
