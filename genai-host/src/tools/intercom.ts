/**
 * Opens the message pool in which every agent session may message every other one, also a terminal Pi the engine does not know.
 * A hidden session, e.g. a factory agent, is no member: it has no tool of this pool, its program's own pools reach it.
 */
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

type SessionLookup = Pick<Engine, "getSession">;
type SessionDirectory = Pick<Engine, "getSession" | "list">;

/** The ISO time of the last call of each session the engine did not know; kept on disk, or a restart would send their messages back. */
type Callers = Map<SessionId, string>;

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

/** Rejects when the state in `stateDirectory` cannot be read. */
export async function openIntercom(engine: SessionDirectory & Pick<Engine, "injectContext">, stateDirectory: string): Promise<MessagePools> {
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
export async function knownSession(engine: SessionLookup, session: SessionId): Promise<SessionSummary | undefined> {
  try {
    return await engine.getSession(session);
  } catch (error) {
    if (error instanceof EngineError && error.code === "not_found") return undefined;
    // Taken as gone, a failing engine would send a session's messages back
    throw error;
  }
}

function sessionPoolOwner(engine: SessionDirectory, callers: JsonFileRecord<Callers>): PoolOwner {
  const readUnarchivedSessions = sharingSimultaneousReads(() => unarchivedSessions(engine));

  /** Takes sessions the engine knows off the record, or their deletion would go unnoticed. */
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

    // An archived session is listed nowhere but still gets its messages and answers
    async standing(_pool, address) {
      const session = address as SessionId;
      const known = await knownSession(engine, session);
      if (known !== undefined) {
        await forgetCallers([session]);
        return { state: isHidden(known) ? "unknown" : "member" };
      }
      const lastCallAt = (await callers.value()).get(session);
      const isRememberedCaller = lastCallAt !== undefined && isRemembered(lastCallAt);
      return { state: isRememberedCaller ? "member" : "unknown" };
    },
  };
}

/** Answers calls made while a `read` is under way with that read: a listing covers thousands of sessions. */
function sharingSimultaneousReads<T>(read: () => Promise<T>): () => Promise<T> {
  let underWay: Promise<T> | undefined;
  return () => {
    underWay ??= read().finally(() => {
      underWay = undefined;
    });
    return underWay;
  };
}

async function unarchivedSessions(engine: Pick<Engine, "list">): Promise<SessionSummary[]> {
  const summaries: SessionSummary[] = [];
  let cursor: Cursor | undefined;
  do {
    const page = await engine.list({ archived: false, ...(cursor ? { cursor } : {}) });
    summaries.push(...page.items);
    cursor = page.nextCursor ?? undefined;
  } while (cursor);
  return summaries.filter((summary) => !isHidden(summary));
}

function isHidden({ visibility }: SessionSummary): boolean {
  return visibility === "hidden";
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
