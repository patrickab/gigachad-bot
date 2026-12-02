/**
 * Spare `coding` children: one started child per directory with a recent user session, handed to the next new
 * session there so it skips Pi's start (extension loading, ~7.5 s).
 *
 * - Consumes: the `Host` (session listing, `spawnSetup`, directory check), the profile marker (`profileOf`) and the
 *   supervisor's launch step (spawn, `get_state`, identify; no model, thinking, marker or registration)
 * - Provides: `Spares`, owned by `SupervisorHost`: `take` for a new coding session, `ensure` after one started,
 *   `sync` against the recent directories, `held`, `start`, `shutdown`
 *
 * A spare is kept apart from the live sessions: `/health`, the session list, eviction and attach never see it. An
 * unused spare writes no session file and no sidecar (Pi writes its file at the first assistant message).
 */
import { resolve } from "node:path";
import type { Host } from "../host/index.ts";
import { profileOf } from "../sidecar.ts";
import type { LiveSession } from "./session.ts";

/** A directory keeps its spare while one of its user sessions changed within this window. */
export const SPARE_WINDOW_MS = 24 * 60 * 60 * 1000;
export const SPARE_SYNC_INTERVAL_MS = 30 * 60 * 1000;

type Spare = {
  /** `Host.spawnSetup` of the directory when the spare started. */
  setup: string;
  ready: Promise<LiveSession | undefined>;
  /** The child once its launch succeeded. */
  session?: LiveSession;
};

/** Start a spare child in `cwd`, undefined when its launch failed. */
export type LaunchSpare = (cwd: string) => Promise<LiveSession | undefined>;

export class Spares {
  private readonly entries = new Map<string, Spare>();
  /** Directories whose spare computes its setup, before it has an entry. */
  private readonly preparing = new Set<string>();
  private timer: Timer | undefined;
  private syncing: Promise<void> | undefined;
  private isStarted = false;
  private isStopped = false;

  constructor(
    private readonly host: Host,
    private readonly launch: LaunchSpare,
  ) {}

  /** Fill the pool in the background, then keep it in step with the recent directories. */
  start(): void {
    if (this.isStarted || this.isStopped) return;
    this.isStarted = true;
    void this.sync().catch((error) => console.warn(`pi-host: spare sync failed: ${String(error)}`));
    this.timer = setInterval(
      () => void this.sync().catch((error) => console.warn(`pi-host: spare sync failed: ${String(error)}`)),
      SPARE_SYNC_INTERVAL_MS,
    );
    this.timer.unref();
  }

  /** Start a spare for each recent directory without one, one after another; close those of other directories. */
  sync(now = Date.now()): Promise<void> {
    this.syncing ??= this.syncOnce(now).finally(() => (this.syncing = undefined));
    return this.syncing;
  }

  /** The directory's spare, taken out of the pool; undefined when none is ready or it no longer fits the directory. */
  async take(cwd: string): Promise<LiveSession | undefined> {
    const spare = this.entries.get(cwd);
    if (!this.isStarted || !spare) return undefined;
    this.entries.delete(cwd);
    const session = await spare.ready;
    if (!session) return undefined;
    const isUsable = session.exitCode === undefined && !session.closing && spare.setup === (await this.host.spawnSetup(cwd));
    if (isUsable) return session;
    void session.close();
    return undefined;
  }

  /** Start the directory's next spare in the background unless one is held or launching. */
  ensure(cwd: string): void {
    if (!this.isStarted || this.isStopped) return;
    if (this.entries.has(cwd) || this.preparing.has(cwd)) return;
    void this.startSpare(cwd);
  }

  /** The ready spares. */
  held(): { cwd: string; sessionId: string }[] {
    return [...this.entries]
      .flatMap(([cwd, { session }]) => (session && session.exitCode === undefined ? [{ cwd, sessionId: session.sessionId }] : []));
  }

  /** Drop an exited child from the pool; true when it was a spare. */
  forget(session: LiveSession): boolean {
    for (const [cwd, spare] of this.entries) {
      if (spare.session !== session) continue;
      this.entries.delete(cwd);
      return true;
    }
    return false;
  }

  /** Stop the timer and every spare, a launching one once its launch settles. */
  shutdown(): void {
    this.isStopped = true;
    clearInterval(this.timer);
    for (const spare of this.entries.values()) spare.session?.terminate();
  }

  private async syncOnce(now: number): Promise<void> {
    const recent = await this.recentDirectories(now);
    for (const [cwd, spare] of this.entries) {
      if (recent.has(cwd)) continue;
      this.entries.delete(cwd);
      void spare.ready.then((session) => session?.close());
    }
    for (const cwd of recent) {
      if (this.isStopped) return;
      if (this.entries.has(cwd) || this.preparing.has(cwd)) continue;
      await this.startSpare(cwd);
    }
  }

  /** Directories of user `coding` sessions changed within `SPARE_WINDOW_MS` before `now` that still exist. */
  private async recentDirectories(now: number): Promise<Set<string>> {
    const directories = new Set<string>();
    for (const meta of await this.host.listSessions(null, false)) {
      const isRecent = now - Date.parse(meta.modifiedAt) < SPARE_WINDOW_MS;
      if (!isRecent || meta.factory || meta.waveReviewer) continue;
      const cwd = resolve(meta.cwd);
      if (directories.has(cwd)) continue;
      if ((await profileOf(this.host, meta.sessionPath)) !== "coding") continue;
      if (await this.host.isDirectory(cwd)) directories.add(cwd);
    }
    return directories;
  }

  /** Launch a spare in `cwd`; settles once it is ready or failed. A failure leaves no entry, the next sync retries. */
  private async startSpare(cwd: string): Promise<void> {
    this.preparing.add(cwd);
    let setup: string;
    try {
      setup = await this.host.spawnSetup(cwd);
    } catch (error) {
      console.warn(`pi-host: spare for ${cwd} not started: ${String(error)}`);
      return;
    } finally {
      this.preparing.delete(cwd);
    }
    if (this.isStopped) return;
    const spare: Spare = { setup, ready: this.launch(cwd) };
    this.entries.set(cwd, spare);
    const session = await spare.ready;
    const isCurrent = this.entries.get(cwd) === spare;
    if (!session) {
      if (isCurrent) this.entries.delete(cwd);
      return;
    }
    spare.session = session;
    if (this.isStopped) session.terminate();
    else if (isCurrent && session.exitCode !== undefined) this.entries.delete(cwd);
  }
}
