// Closes idle Pi processes, and recovers from a crash of a Pi process or of the service: the turn it cut off ends
// as failed, with a notice. A turn that already has its result when the service starts ends with it, with the notice
// only if it failed.
import { readFile } from "node:fs/promises";
import { join } from "node:path";

import { EngineError, type SessionId, type TurnId, type TurnResult } from "harness-bridge";

import { readFileUnlessMissingSync, writeFileByRename } from "../../files";
import { decodeTurnId, encodeTurnId } from "../ids";
import { signalProcessGroup } from "../piProcess";
import { OPERATIONS, TURN_LEFT_WITHOUT_END } from "../wire/operations";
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
  },
};

export default lifecycle;

class PiProcessLifecycle {
  private readonly idleTimers = new Map<SessionId, ReturnType<typeof setTimeout>>();
  private readonly runningTurns: RunningTurnsRecord;
  private readonly turnRemovals = new Set<Promise<void>>();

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
    sessions.onTurnStarting((turn, live) =>
      this.runningTurns.add({ turn: turn.id, piPid: live.pid ?? null, file: live.file }),
    );
    sessions.onTurnEnded((id, turn, isEndStored) => {
      this.removeOnceEndIsStored(turn.id, isEndStored);
      this.scheduleIdleClose(id);
    });
    sessions.onSessionDeleted((id) => {
      clearTimeout(this.idleTimers.get(id));
      this.idleTimers.delete(id);
    });
    api.onStop(async () => {
      for (const timer of this.idleTimers.values()) clearTimeout(timer);
      await Promise.all(this.turnRemovals);
    });
  }

  /** Ends the turns a stopped service left running, as their files read; call it before clients are answered. */
  // A turn whose marker never reached the file gets no end event: no `turn.started` named it.
  async endTurnsOfStoppedService(): Promise<void> {
    for (const recorded of this.runningTurns.all()) {
      const id = decodeTurnId(recorded.turn).session;
      if (recorded.piPid !== null) await endLeftoverPi(recorded.piPid, recorded.file);
      const stored = await this.storedTurnOf(recorded.turn);
      // `session.deleted` stays the last event of a deleted session: any later one would recreate its log
      if (stored !== null) this.turnControl.announcePending(id);
      if (!stored) {
        this.removeOnceEndIsStored(recorded.turn, Promise.resolve(true));
      } else {
        const at = new Date().toISOString();
        const result = stored.result ?? TURN_LEFT_WITHOUT_END;
        const isEndStored = this.api.appendEvent({ type: "turn.ended", session: id, at, turn: recorded.turn, result });
        this.removeOnceEndIsStored(recorded.turn, isEndStored);
        // A notice on a turn that finished would make the user send and run it again. A stored failure is no finish:
        // the file holds it already while Pi waits to retry, with messages queued behind it
        const isFinished = stored.result !== undefined && stored.result.status !== "failed";
        if (!isFinished) this.sessions.addNotice(id, recorded.turn, "error", SERVICE_CRASHED_TEXT);
        await this.sessions.announceSession(id);
      }
    }
  }

  /** A turn whose end was not stored stays on record for the next service to end. */
  private removeOnceEndIsStored(turn: TurnId, isEndStored: Promise<boolean>): void {
    const removal = isEndStored
      .then((isStored) => (isStored ? this.runningTurns.remove(turn) : undefined))
      .catch((error: unknown) => console.error(`The ended turn ${turn} stays recorded as running:`, error))
      .finally(() => this.turnRemovals.delete(removal));
    this.turnRemovals.add(removal);
  }

  /** `undefined` when the session file names no such turn, `null` when the session is gone. */
  private async storedTurnOf(turn: TurnId): Promise<{ result?: TurnResult } | null | undefined> {
    try {
      const conversation = await this.sessions.conversationOf(decodeTurnId(turn).session);
      return conversation.turns().find((candidate) => candidate.key === decodeTurnId(turn).key);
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
      closeProcessUnlessRunning({ service: this.api, sessions: this.sessions }, id).catch((error: unknown) =>
        console.error(`Pi session ${id}: idle close failed:`, error),
      );
    }, IDLE_PROCESS_CLOSE_MS);
    timer.unref();
    this.idleTimers.set(id, timer);
  }
}

/** Takes the session's writer lock; the next turn starts a new process. */
export function closeProcessUnlessRunning(
  { service, sessions }: { service: ServiceApi; sessions: Sessions },
  id: SessionId,
): Promise<void> {
  return service.withSessionWriter(id, async () => {
    if (sessions.runningTurnOf(id) !== undefined) return;
    await sessions.liveSessionOf(id)?.close();
  });
}

/**
 * The turns whose end is not stored yet, kept in a file that survives a service crash. A session has several while the
 * ends of earlier ones are still being stored.
 */
class RunningTurnsRecord {
  private readonly turns: Map<TurnId, RecordedTurn>;
  private lastWrite: Promise<void> = Promise.resolve();
  /** Not begun yet, so it takes every change made until then. */
  private nextWrite: Promise<void> | null = null;

  constructor(private readonly file: string) {
    this.turns = new Map(Object.values(readRecord(file)).map((recorded) => [recorded.turn, recorded]));
  }

  all(): RecordedTurn[] {
    return [...this.turns.values()];
  }

  /** Resolves once the turn is on disk. */
  add(recorded: RecordedTurn): Promise<void> {
    this.turns.set(recorded.turn, recorded);
    return this.write();
  }

  /** Resolves once the turn is gone from the disk. */
  async remove(turn: TurnId): Promise<void> {
    if (this.turns.delete(turn)) await this.write();
  }

  private write(): Promise<void> {
    if (this.nextWrite !== null) return this.nextWrite;
    const write = this.lastWrite.then(() => {
      this.nextWrite = null;
      return writeFileByRename(this.file, JSON.stringify(Object.fromEntries(this.turns)));
    });
    this.nextWrite = write;
    this.lastWrite = write.catch((error: unknown) => console.error(`${this.file} could not be written:`, error));
    return write;
  }
}

/** By turn; a service of an earlier version wrote it by session. */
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
