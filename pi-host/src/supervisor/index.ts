/**
 * Session supervisor: one `pi --mode rpc` child per live session, attach with replay, many clients, idle eviction.
 *
 * - Consumes: a `Host` (spawn, session lock, session metadata; Pi version checked at start, M13), Catalog's helpers
 * - Provides: `createSupervisor()`, the `Supervisor` HTTP rows (`GET /health` with live sessions, `POST /sessions`,
 *   `POST /sessions/:id/close`, `DELETE /sessions/:id`), the multiplexed `/ws` handler
 *   (M16, M18, resync M2), `GET|PUT /settings` and `resumeInterrupted()` (auto-resume, `resume.ts`) and `LiveSessions` (live status, closing an idle child before archive) for the catalog
 *
 * Liveness (M17): Pi exposes no liveness registry over RPC, so an extension with background work keeps its session
 * from idle eviction by setting a non-empty `setStatus` under key `session-liveness` and clearing it when done.
 */
import type { WebSocketHandler } from "bun";
import type { Host } from "../host/index.ts";
import { LocalHost } from "../host/local/index.ts";
import { isPinned } from "../sidecar.ts";
import { loadConfig, type SupervisorConfig } from "./config.ts";
import { SupervisorHost, type ResumeOutcome } from "./host.ts";
import type { ResumeState } from "./resume.ts";

export type SocketData = { clientId: string };

/** One live session in `GET /health`. */
export type LiveSessionHealth = { sessionId: string; sessionPath: string; running: boolean; attached: number; pinned: boolean };
export type Health = { ok: true; piVersion: string; sessions: LiveSessionHealth[] };

export type LiveStatus = { running: boolean; waiting: boolean; attached: number };

/** What the catalog needs to know about running sessions. */
export interface LiveSessions {
  /** Live status of a session file, undefined when no child holds it. */
  liveStatus(sessionPath: string): LiveStatus | undefined;
  /** Close the child holding a session file when nothing needs it now (no run, client, dialog or liveness status). True once no child holds it. */
  closeIfIdle(sessionPath: string): Promise<boolean>;
}

export interface Supervisor extends LiveSessions {
  /** The machine the sessions run on, shared with the catalog. */
  readonly host: Host;
  socketData(): SocketData;
  websocket: WebSocketHandler<SocketData>;
  handle(request: Request, url: URL): Promise<Response | undefined>;
  health(): Promise<Health>;
  shutdown(): Promise<void>;
  /** Resume the sessions a dead pi-host left mid-run, when the `autoResume` setting is on. Call once after start. */
  resumeInterrupted(): Promise<ResumeOutcome[]>;
  /** Keep a started `coding` child per recently used directory for its next new session (`spares.ts`). Call once after start. */
  startSpares(): void;
}

export type SupervisorOptions = Partial<SupervisorConfig> & {
  /** Machine seam (M23), a `LocalHost` over the config by default. */
  host?: Host;
  /** Pin lookup (M20), Catalog's sidecar by default. */
  isPinned?: (sessionPath: string) => Promise<boolean>;
  /** Active-run records and the `autoResume` setting. Without it nothing is recorded and `/settings` is not served. */
  resume?: ResumeState;
};

/** Start the supervisor on whatever Pi version the host has installed: Pi updates on its own schedule. */
export async function createSupervisor(options: SupervisorOptions = {}): Promise<Supervisor> {
  const { host: givenHost, isPinned: pinLookup, resume, ...overrides } = options;
  const config = { ...loadConfig(), ...overrides };
  const host = givenHost ?? new LocalHost(config);
  const version = await host.piVersion();
  return new SupervisorHost(config, version, pinLookup ?? ((sessionPath) => isPinned(host, sessionPath)), host, resume);
}
