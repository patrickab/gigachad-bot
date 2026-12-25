/**
 * Threads' grants on agent-factory's tool server (contract thread-supervisor, sections 1 and 3), held through the
 * `factory` CLI: issue, bind to the new session, revoke by grant or by session.
 *
 * - Consumes: the CLI `factory grants.issue | grants.bind | grants.revoke '<json>' --call`, resolved anew per call like
 *   the backend's `src/lib/factory_cli.py` (env `AGENT_FACTORY_CLI`, else `factory` on PATH); it answers one JSON line
 *   `{result}` or `{error: {code, message}}`
 * - Provides: `createFactoryGrants`, used by the place builder (`roleDefinition.ts`) to issue a place's factory grant, by
 *   the turn-start refresh (`threadSetup.ts`) to give a thread its bound grant again, and by the engine bridge
 *   (`index.ts`) to revoke a deleted thread's; `callFactoryCli`, the default CLI runner
 *
 * Invariants:
 * - A CLI that cannot start, times out, answers no JSON or refuses `failed` (or any code but `invalid`) is an
 *   `EngineError("unavailable")`; `invalid` is `invalid_input`
 * - Each grant bound here is recorded with its session, its tools and its MCP entry, token included: the CLI cannot
 *   tell a grant's tools, and the refresh replaces a thread's whole definition (`Engine.setAgent`) without reading it
 *   back from the engine, so this record is the only place the entry lives. A grant recorded before entries were
 *   kept has none: its thread gets one fresh grant at its next config change, the old one stays valid
 * - Supervisor threads with an alias (contract factory-pi-engine): a thread whose Pi session id differs from its thread
 *   id (a moved thread) binds with `engineSession` and records it; a grant of such a thread recorded without it is
 *   not its latest bound one, so the refresh binds a new grant. A thread whose ids are equal binds and records as before
 * - The token never reaches a log or an error message
 * - Only sessions with a recorded grant are revoked on deletion: other threads never run the CLI. A deleted thread's
 *   grants stay recorded, marked `isThreadDeleted`, until their revocation succeeded; the next deletion of a granted
 *   thread tries them again
 * - The record persists
 *   in `statePath` (a `jsonFileRecord` of `../json.ts`); without one it lives in memory and a restart forgets it.
 *   The record belongs beside the tool server's `tool-server.json` (`server.ts`), since each genai-host (development,
 *   production) has its own tool state dir and grants
 */
import { EngineError, type McpServer, type SessionId } from "harness-bridge";
import type { ToolGrant } from "harness-bridge/tools";
import { isRecord, jsonFileRecord, type JsonFileRecord } from "../json.ts";

/** The server name a role lists under `serverTools` for agent-factory's tool server, and its MCP entry's name. */
export const FACTORY_SERVER = "factory";

/** The file name of genai-host's record of the factory grants it bound, kept in the tool server's state dir. */
export const FACTORY_GRANTS_FILE = "factory-grants.json";

/** A grants call can block a thread start, so a hung CLI must not hold it for long. */
const FACTORY_CALL_TIMEOUT_MS = 30_000;

/** Runs one factory action and answers its `result`; a refusal or broken CLI throws an `EngineError`. */
export type FactoryCli = (action: string, params: Record<string, unknown>) => Promise<unknown>;

/**
 * A thread's tool grant, bound with `engineSession`, the engine's id of the thread (default `session`). A gigachad
 * `ToolGrant` is one too: its tool server needs no engine id and ignores it.
 */
export type ThreadGrant = Omit<ToolGrant, "bind"> & { bind(session: SessionId, engineSession?: SessionId): Promise<void> };

export type FactoryGrants = {
  /** Issue a grant for `role` on `tools`; bind it to the new session or revoke it. */
  issue(request: { role: string; tools: readonly string[] }): Promise<ThreadGrant>;
  /**
   * The MCP entry and tools of the grant last bound to `session` served by `engineSession` (default `session`);
   * undefined when none with its entry is recorded.
   */
  latestBound(session: SessionId, engineSession?: SessionId): Promise<{ mcpServer: McpServer; tools: readonly string[] } | undefined>;
  /**
   * Revoke the grants of a deleted `session` if one is recorded, then those whose revocation failed at an earlier
   * deletion; a failure is logged and leaves them recorded for the next one, the deletion stands.
   */
  revokeSession(session: SessionId): Promise<void>;
};

/**
 * A factory grant bound to a session. `mcpServer` holds its token, so the refresh can hand the thread the same grant
 * again; absent in grants recorded before entries were kept. `engineSession` only when it differs from `session`.
 * `isThreadDeleted` only once the thread was deleted: the grant is still to be revoked.
 */
type BoundGrant = {
  grant: string;
  session: SessionId;
  engineSession?: SessionId;
  tools: string[];
  mcpServer?: McpServer;
  isThreadDeleted?: true;
};

/** Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one). */
export function createFactoryGrants(runCli: FactoryCli = callFactoryCli, statePath?: string): FactoryGrants {
  const record = boundGrantRecord(statePath);
  const keepOnly = (isKept: (bound: BoundGrant) => boolean) =>
    record.change((grants) => grants.splice(0, grants.length, ...grants.filter(isKept)));
  return {
    async issue(request) {
      const tools = [...request.tools];
      const result = await runCli("grants.issue", { role: request.role, tools });
      const { grant, mcpServer } = issuedGrant(result);
      return {
        mcpServer,
        async bind(session, engineSession) {
          const isServedElsewhere = engineSession !== undefined && engineSession !== session;
          const served = isServedElsewhere ? { engineSession } : {};
          await runCli("grants.bind", { grant, session, ...served });
          await record.change((grants) => grants.push({ grant, session, ...served, tools, mcpServer }));
        },
        async revoke() {
          await runCli("grants.revoke", { grant });
          // The CLI drops only an unbound grant by its id: a deleted thread's is still to be revoked by session
          await keepOnly((bound) => bound.grant !== grant || bound.isThreadDeleted === true);
        },
      };
    },
    async latestBound(session, engineSession = session) {
      const isCurrent = (grant: BoundGrant) =>
        grant.session === session && (grant.engineSession ?? grant.session) === engineSession && grant.mcpServer !== undefined;
      const bound = (await record.value()).findLast(isCurrent);
      return bound && { mcpServer: bound.mcpServer!, tools: bound.tools };
    },
    async revokeSession(session) {
      const deletedGrants = (await record.value()).filter((bound) => bound.session === session);
      if (deletedGrants.length === 0) return;
      try {
        await record.change(() => deletedGrants.forEach((bound) => (bound.isThreadDeleted = true)));
        const deletedSessions = (await record.value()).filter((bound) => bound.isThreadDeleted).map((bound) => bound.session);
        // This thread first, and the first failure ends the round: a hanging CLI holds a deletion for one timeout only
        for (const deleted of new Set([session, ...deletedSessions])) {
          await runCli("grants.revoke", { session: deleted });
          await keepOnly((bound) => bound.session !== deleted);
        }
      } catch (error) {
        console.warn(`deleted ${session}: factory grants.revoke failed, tried again at the next deletion`, error);
      }
    },
  };
}

/** The bound grants, read from `statePath` on first use and written whole after each change; in memory without one. */
function boundGrantRecord(statePath: string | undefined): JsonFileRecord<BoundGrant[]> {
  return jsonFileRecord(statePath, {
    empty: () => [],
    fromJson(json, path) {
      if (!Array.isArray(json) || !json.every(isBoundGrant)) throw new Error(`${path} is no list of bound factory grants`);
      return json;
    },
    toJson: (grants) => grants,
  });
}

function isBoundGrant(value: unknown): value is BoundGrant {
  if (!isRecord(value)) return false;
  const isToolList = Array.isArray(value.tools) && value.tools.every((tool) => typeof tool === "string");
  const isEntryValid = value.mcpServer === undefined || isMcpEntry(value.mcpServer);
  const isEngineSessionValid = value.engineSession === undefined || typeof value.engineSession === "string";
  return typeof value.grant === "string" && typeof value.session === "string" && isToolList && isEntryValid && isEngineSessionValid;
}

function isMcpEntry(value: unknown): boolean {
  return isRecord(value) && typeof value.name === "string" && typeof value.url === "string";
}

/** `grants.issue`'s result, checked: the grant id and the HTTP MCP entry the thread gets. */
function issuedGrant(result: unknown): { grant: string; mcpServer: McpServer } {
  const mcpServer = isRecord(result) ? result.mcpServer : undefined;
  if (!isRecord(result) || typeof result.grant !== "string" || !isMcpEntry(mcpServer)) {
    // The answer may hold the token: name its fields, never its values
    const fields = isRecord(result) ? Object.keys(result).join(", ") : typeof result;
    throw new EngineError("unavailable", `factory grants.issue answered no {grant, mcpServer}, only: ${fields}`);
  }
  return { grant: result.grant, mcpServer: mcpServer as McpServer };
}

/** Run `factory <action> '<params>' --call` and answer its `result`. */
export async function callFactoryCli(action: string, params: Record<string, unknown>): Promise<unknown> {
  const command = process.env.AGENT_FACTORY_CLI || "factory";
  let child: Bun.Subprocess<"ignore", "pipe", "pipe">;
  try {
    child = Bun.spawn([command, action, JSON.stringify(params), "--call"], {
      stdin: "ignore",
      stdout: "pipe",
      stderr: "pipe",
      timeout: FACTORY_CALL_TIMEOUT_MS,
    });
  } catch (error) {
    throw new EngineError("unavailable", `the factory CLI cannot start (${command}): ${String(error)}`);
  }
  const [stdout, stderr, exitCode] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited]);
  const answer = parsedAnswer(stdout);
  if (isRecord(answer) && isRecord(answer.error)) {
    const { code, message } = answer.error;
    const engineCode = code === "invalid" ? "invalid_input" : "unavailable";
    throw new EngineError(engineCode, `factory ${action} refused ${String(code)}: ${String(message)}`);
  }
  if (exitCode !== 0 || !isRecord(answer) || !("result" in answer)) {
    const lastStderrLine = stderr.trim().split("\n").at(-1) ?? "";
    throw new EngineError("unavailable", `factory ${action} exited ${exitCode} without a result: ${lastStderrLine}`);
  }
  return answer.result;
}

/** The CLI's one JSON line, undefined when stdout holds none. */
function parsedAnswer(stdout: string): unknown {
  try {
    return JSON.parse(stdout);
  } catch {
    return undefined;
  }
}
