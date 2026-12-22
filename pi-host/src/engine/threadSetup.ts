/**
 * Thread setup refresh: before an engine call that can start a role thread's agent process, the thread's stored agent
 * definition is rebuilt from its role's current file, the way `createSession` builds it, and stored when it differs.
 * Without it a thread kept the setup of the day it was created or imported.
 *
 * - Consumes: the tool server's bound-token state file (`tools/host.ts`, `{token, session, role, tools}` per token),
 *   whose tokens name a thread's role; the role builder (`roleDefinition.ts`); the fork's stored definitions
 *   (`forkDefinition.ts`); agent-factory's grants (`factoryGrants.ts`) for the tools of a thread's factory grant
 * - Provides: `createThreadSetup`, whose `refresh` the engine bridge (`index.ts`) awaits before such a call
 *
 * Invariants:
 * - A thread's role is the role of its gigachad token: the one its stored gigachad entry carries, else the last bound
 *   to it. A thread without a bound token is left untouched, and nothing scans all threads
 * - Harness and workspace are the thread's; its model, thinking, title and history are never touched
 * - The stored gigachad and factory MCP entries are kept as they are; only a server whose role tools differ from the
 *   thread's grant (or whose grant is unknown) gets a fresh grant, bound to the thread before the write and revoked
 *   when the write fails. Old tokens stay valid, so a running agent process keeps its tools
 * - An unchanged setup writes nothing: the stored body and with it the thread's prompt cache stay as they are
 * - `refresh` never rejects: a failure is logged in full and the thread gets one notice until a refresh succeeds;
 *   the caller goes on with the stored definition. Refreshes of one thread run one after another
 * - The fork reads the stored definition when it starts the thread's agent process, so a running process is not
 *   disturbed; the engine's in-memory copy (`contextBreakdown`, `fork`) is not updated by the write
 */
import { readFile } from "node:fs/promises";
import type { Engine, McpServer, SessionId } from "harness-bridge";
import type { ToolGrant, ToolServer } from "harness-bridge/tools";
import { isRecord } from "../json.ts";
import { FACTORY_SERVER, type FactoryGrants } from "./factoryGrants.ts";
import { forkDefinition, isSameForkDefinition, type ForkDefinitionStore } from "./forkDefinition.ts";
import { roleSetup } from "./roleDefinition.ts";

const SETUP_NOTICE = "This thread's setup could not be refreshed: it runs with its previous setup.";
const BEARER_PREFIX = "Bearer ";

export type ThreadSetupOptions = {
  toolServer: ToolServer;
  /** The tool server's bound-token state file. */
  tokenStatePath: string;
  definitions: ForkDefinitionStore;
  rolesDirectory: string;
  factoryGrants: FactoryGrants;
};

export type ThreadSetup = {
  /** Store the current setup of `session`'s role when it differs from the stored one; never rejects. */
  refresh(engine: Engine, session: SessionId): Promise<void>;
};

/** A token of the tool server's state file. */
type BoundToken = { token: string; session: string; role: string; tools: string[] };

export function createThreadSetup(options: ThreadSetupOptions): ThreadSetup {
  const queuedRefreshes = new Map<SessionId, Promise<void>>();
  const noticedSessions = new Set<SessionId>();

  async function refreshOrNotice(engine: Engine, session: SessionId): Promise<void> {
    try {
      await refreshDefinition(engine, session, options);
      noticedSessions.delete(session);
    } catch (error) {
      console.error(`pi-host: refreshing the setup of thread ${session} failed: ${error instanceof Error ? error.message : String(error)}`);
      if (noticedSessions.has(session)) return;
      noticedSessions.add(session);
      options.toolServer.notice(session, { level: "warning", text: SETUP_NOTICE });
    }
  }

  return {
    refresh(engine, session) {
      const previous = queuedRefreshes.get(session) ?? Promise.resolve();
      const refreshed = previous.then(() => refreshOrNotice(engine, session));
      queuedRefreshes.set(session, refreshed);
      void refreshed.then(() => {
        if (queuedRefreshes.get(session) === refreshed) queuedRefreshes.delete(session);
      });
      return refreshed;
    },
  };
}

async function refreshDefinition(engine: Engine, session: SessionId, options: ThreadSetupOptions): Promise<void> {
  const { toolServer, factoryGrants } = options;
  const sessionTokens = (await readBoundTokens(options.tokenStatePath)).filter((bound) => bound.session === session);
  if (sessionTokens.length === 0) return;
  const stored = await options.definitions.read(session);
  const storedGigachadEntry = stored?.mcpServers.find((entry) => entry.name === toolServer.name);
  const storedFactoryEntry = stored?.mcpServers.find((entry) => entry.name === FACTORY_SERVER);
  const storedToken = sessionTokens.find((bound) => bound.token === bearerToken(storedGigachadEntry));
  const role = (storedToken ?? sessionTokens.at(-1)!).role;

  const thread = await engine.getSession(session);
  const setup = await roleSetup(role, { harness: thread.harness, workspace: thread.workspace }, options.rolesDirectory, toolServer);
  const storedFactoryTools = storedFactoryEntry && (await factoryGrants.boundTools(storedFactoryEntry));
  const isGigachadGrantCurrent = storedToken !== undefined && isSameToolSet(storedToken.tools, setup.gigachadTools);
  const isFactoryGrantCurrent = storedFactoryTools !== undefined && isSameToolSet(storedFactoryTools, setup.factoryTools);

  const freshGrants: ToolGrant[] = [];
  /** The MCP entry of a fresh grant `issue` answers, bound to the thread. */
  async function freshEntry(issue: () => ToolGrant | Promise<ToolGrant>): Promise<McpServer> {
    const grant = await issue();
    freshGrants.push(grant);
    await grant.bind(session);
    return grant.mcpServer;
  }
  try {
    // The factory grant first, as for a new thread: its CLI call may fail
    const factoryTools = setup.factoryTools;
    const factoryEntry =
      factoryTools === undefined
        ? undefined
        : isFactoryGrantCurrent
          ? storedFactoryEntry
          : await freshEntry(() => factoryGrants.issue({ role, tools: factoryTools }));
    const gigachadTools = setup.gigachadTools;
    const gigachadEntry =
      gigachadTools === undefined
        ? undefined
        : isGigachadGrantCurrent
          ? storedGigachadEntry
          : await freshEntry(() => toolServer.issue({ role, tools: gigachadTools }));
    const grantEntries = [gigachadEntry, factoryEntry].filter((entry) => entry !== undefined);
    const agent = { ...setup.agent, mcpServers: [...setup.agent.mcpServers, ...grantEntries] };
    const body = await forkDefinition(thread.harness, agent);
    if (stored !== undefined && isSameForkDefinition(stored, body)) return;
    await options.definitions.write(session, body);
  } catch (error) {
    await Promise.allSettled(freshGrants.map((grant) => grant.revoke()));
    throw error;
  }
}

/** Whether a grant on `granted` serves exactly the tools a role lists; a role listing none needs no grant. */
function isSameToolSet(granted: readonly string[], listed: readonly string[] | undefined): boolean {
  if (listed === undefined) return true;
  const grantedTools = new Set(granted);
  const listedTools = new Set(listed);
  return grantedTools.size === listedTools.size && [...listedTools].every((tool) => grantedTools.has(tool));
}

function bearerToken(entry: McpServer | undefined): string | undefined {
  const authorization = entry && "url" in entry ? entry.headers?.Authorization : undefined;
  return authorization?.startsWith(BEARER_PREFIX) ? authorization.slice(BEARER_PREFIX.length) : undefined;
}

/** The tool server's bound tokens; a missing state file holds none. */
async function readBoundTokens(statePath: string): Promise<BoundToken[]> {
  let content: string;
  try {
    content = await readFile(statePath, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return [];
    throw error;
  }
  const parsed: unknown = JSON.parse(content);
  if (!Array.isArray(parsed) || !parsed.every(isBoundToken)) throw new Error(`${statePath} is no list of bound tokens`);
  return parsed;
}

function isBoundToken(value: unknown): value is BoundToken {
  if (!isRecord(value)) return false;
  const isToolList = Array.isArray(value.tools) && value.tools.every((tool) => typeof tool === "string");
  return typeof value.token === "string" && typeof value.session === "string" && typeof value.role === "string" && isToolList;
}
