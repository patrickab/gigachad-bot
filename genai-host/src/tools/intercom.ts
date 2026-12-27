// The pool behind the agent tool `intercom` (contract message-pools): every session may message every other one.
// harness-bridge's message pools own the tool, the messages and their delivery; here is who is in the pool.
// - Consumes: the engine's sessions, and the record of callers the engine did not know when they called (terminal Pis
//   without a session file, or with one elsewhere)
// - Provides: `openIntercom`, whose pools `host.ts` hands to the tool server; `knownSession`, the lookup both share
//
// Invariants:
// - A session's own id is its address; nobody is above anybody and nobody succeeds a session that is gone
// - Standing is wider than membership: an archived session is listed nowhere but still gets its messages and answers
// - Only the engine's `not_found` reads as gone. Any other failure rejects, or it would send messages back
// - The callers are remembered across restarts, or their undelivered messages would go back at each one. A session the
//   engine knows is taken off that record, or its deletion would go unnoticed
// - The engine's list covers thousands of sessions and is read for every message text, so simultaneous reads share one
// - Both state files lie in the directory the caller names; one that cannot be read rejects `openIntercom`
import { join } from "node:path";
import { EngineError, type Cursor, type Engine, type SessionId, type SessionSummary } from "harness-bridge";
import { openMessagePools, type MessagePools, type Pool, type PoolMember, type PoolOwner } from "harness-bridge/message-pools";
import { isRecord, jsonFileRecord, type JsonFileFormat, type JsonFileRecord } from "../json.ts";

export const INTERCOM_TOOL_NAME = "intercom";
const MESSAGES_FILE = "intercom-messages.sqlite";
const CALLERS_FILE = "intercom-callers.json";
const DAY_MS = 24 * 60 * 60 * 1000;
const RECENT_MS = DAY_MS;
const CALLER_RETENTION_MS = 30 * DAY_MS;

const POOL: Pool = { name: "sessions", purpose: "All agent sessions, each with its own work. Message one whose work touches yours." };
const MEMBER_ROLE = "agent session; contact it about its own work";

/** The ISO time of the last call of each session the engine did not know. */
type Callers = Map<SessionId, string>;

/** A session as the pool lists it. */
type Peer = { session: SessionId; title: string | null; detail: string; isRunning: boolean; lastActiveAt: string };

const CALLERS_FORMAT: JsonFileFormat<Callers> = {
  empty: () => new Map(),
  fromJson: (json, path) => {
    const isTime = (value: unknown) => typeof value === "string" && !Number.isNaN(Date.parse(value));
    const isCallersRecord = isRecord(json) && Object.values(json).every(isTime);
    if (!isCallersRecord) throw new Error(`${path} must hold the ISO time of each session's last call`);
    return new Map(Object.entries(json) as [SessionId, string][]);
  },
  toJson: (callers) => Object.fromEntries(callers),
};

/** Opens the pool of all sessions, with its messages and callers kept in `stateDirectory`. */
export async function openIntercom(engine: Engine, stateDirectory: string): Promise<MessagePools> {
  const callers = jsonFileRecord(join(stateDirectory, CALLERS_FILE), CALLERS_FORMAT);
  // Read before anything needs it, so that an unreadable record fails the start
  await callers.value();
  return openMessagePools({
    owner: sessionPoolOwner(engine, callers),
    engine,
    statePath: join(stateDirectory, MESSAGES_FILE),
    toolName: INTERCOM_TOOL_NAME,
  });
}

/** The engine's summary of `session`, undefined when it does not know the session. */
export async function knownSession(engine: Engine, session: SessionId): Promise<SessionSummary | undefined> {
  try {
    return await engine.getSession(session);
  } catch (error) {
    if (error instanceof EngineError && error.code === "not_found") return undefined;
    throw error;
  }
}

function sessionPoolOwner(engine: Engine, callers: JsonFileRecord<Callers>): PoolOwner {
  const readUnarchivedSessions = sharingSimultaneousReads(() => unarchivedSessions(engine));

  /** Takes sessions the engine knows off the record. */
  async function forgetCallers(sessions: SessionId[]): Promise<void> {
    const recorded = await callers.value();
    const toForget = sessions.filter((session) => recorded.has(session));
    if (toForget.length === 0) return;
    await callers.change((current) => toForget.forEach((session) => current.delete(session)));
  }

  async function rememberCaller(session: SessionId): Promise<void> {
    await callers.change((current) => {
      for (const [caller, lastCallAt] of current) {
        if (!isRemembered(lastCallAt)) current.delete(caller);
      }
      current.set(session, new Date().toISOString());
    });
  }

  async function terminalPeers(): Promise<Peer[]> {
    const remembered = [...(await callers.value())].filter(([, lastCallAt]) => isRemembered(lastCallAt));
    return remembered.map(([session, lastCallAt]) => terminalPeer(session, lastCallAt));
  }

  /** The viewer when neither the engine's list nor the record holds it, e.g. an archived session. */
  async function unlistedViewer(viewer: SessionId): Promise<Peer> {
    const known = await knownSession(engine, viewer);
    return known === undefined ? terminalPeer(viewer, new Date().toISOString()) : enginePeer(known);
  }

  return {
    // The tool asks for the caller's seats at each call, so this is where a caller shows up
    async seatsOf(session) {
      const isKnown = (await knownSession(engine, session)) !== undefined;
      if (isKnown) await forgetCallers([session]);
      else await rememberCaller(session);
      return [{ pool: POOL, address: session }];
    },

    async members(_pool, viewerAddress) {
      const viewer = viewerAddress as SessionId;
      const sessions = await readUnarchivedSessions();
      await forgetCallers(sessions.map((summary) => summary.id));
      const peers = [...sessions.map(enginePeer), ...(await terminalPeers())];
      const viewingPeer = peers.find((peer) => peer.session === viewer) ?? (await unlistedViewer(viewer));
      const others = peers.filter((peer) => peer.session !== viewer).sort(byRunningThenRecent);
      // The viewer leads, so that the tool's limit on listed members never cuts it off
      return [{ ...member(viewingPeer), isListedOnQueryOnly: false }, ...others.map(member)];
    },

    async standing(_pool, address) {
      const session = address as SessionId;
      const isKnown = (await knownSession(engine, session)) !== undefined;
      if (isKnown) {
        await forgetCallers([session]);
        return { state: "member" };
      }
      const lastCallAt = (await callers.value()).get(session);
      const isRememberedCaller = lastCallAt !== undefined && isRemembered(lastCallAt);
      return { state: isRememberedCaller ? "member" : "unknown" };
    },
  };
}

/** Answers calls made while a `read` is under way with that read. */
function sharingSimultaneousReads<T>(read: () => Promise<T>): () => Promise<T> {
  let underWay: Promise<T> | undefined;
  return () => {
    underWay ??= read().finally(() => {
      underWay = undefined;
    });
    return underWay;
  };
}

async function unarchivedSessions(engine: Engine): Promise<SessionSummary[]> {
  const summaries: SessionSummary[] = [];
  let cursor: Cursor | undefined;
  do {
    const page = await engine.list({ archived: false, ...(cursor ? { cursor } : {}) });
    summaries.push(...page.items);
    cursor = page.nextCursor ?? undefined;
  } while (cursor);
  return summaries;
}

function enginePeer({ id, title, workspace, status, updatedAt }: SessionSummary): Peer {
  return { session: id, title: title || null, detail: `${workspace}, ${status}`, isRunning: status === "running", lastActiveAt: updatedAt };
}

function terminalPeer(session: SessionId, lastCallAt: string): Peer {
  return { session, title: null, detail: "terminal session", isRunning: false, lastActiveAt: lastCallAt };
}

function member(peer: Peer): PoolMember {
  const isRecent = Date.now() - Date.parse(peer.lastActiveAt) < RECENT_MS;
  return {
    address: peer.session,
    name: peer.title,
    role: MEMBER_ROLE,
    detail: peer.detail,
    isAboveViewer: false,
    isListedOnQueryOnly: !peer.isRunning && !isRecent,
  };
}

function byRunningThenRecent(first: Peer, second: Peer): number {
  return Number(second.isRunning) - Number(first.isRunning) || second.lastActiveAt.localeCompare(first.lastActiveAt);
}

function isRemembered(lastCallAt: string): boolean {
  return Date.now() - Date.parse(lastCallAt) < CALLER_RETENTION_MS;
}
