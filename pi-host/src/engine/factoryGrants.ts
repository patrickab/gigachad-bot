/**
 * Threads' grants on agent-factory's tool server (contract thread-supervisor, sections 1 and 3), held through the
 * `factory` CLI: issue, bind to the new session, revoke by grant or by session.
 *
 * - Consumes: the CLI `factory grants.issue | grants.bind | grants.revoke '<json>' --call`, resolved anew per call like
 *   the backend's `src/lib/factory_cli.py` (env `AGENT_FACTORY_CLI`, else `factory` on PATH); it answers one JSON line
 *   `{result}` or `{error: {code, message}}`
 * - Provides: `createFactoryGrants`, used by the place builder (`roleDefinition.ts`) to issue a place's factory grant, by
 *   the turn-start refresh (`threadSetup.ts`) to give a thread its bound grant again, and by the engine bridge
 *   (`index.ts`) to revoke a deleted thread's; `callFactoryCli`, the default CLI runner; `writeAtomically`, also used
 *   for the refresh's config version file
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
 * - Only sessions with a recorded grant are revoked on deletion: other threads never run the CLI. The record persists
 *   in `statePath` (written whole, temp file and rename); without one it lives in memory and a restart forgets it.
 *   The record belongs beside the tool server's `tool-server.json` (`server.ts`), since each pi-host (development,
 *   production) has its own tool state dir and grants
 */
import { randomBytes } from "node:crypto";
import { readFile, rename, writeFile } from "node:fs/promises";
import { EngineError, type McpServer, type SessionId } from "harness-bridge";
import type { ToolGrant } from "harness-bridge/tools";
import { isRecord } from "../json.ts";

/** The server name a role lists under `serverTools` for agent-factory's tool server, and its MCP entry's name. */
export const FACTORY_SERVER = "factory";

/** The file name of pi-host's record of the factory grants it bound, kept in the tool server's state dir. */
export const FACTORY_GRANTS_FILE = "factory-grants.json";
const STATE_FILE_MODE = 0o600;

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
  /** Revoke the grants of a deleted `session` if one is recorded; a failure is logged, the deletion stands. */
  revokeSession(session: SessionId): Promise<void>;
};

/**
 * A factory grant bound to a session. `mcpServer` holds its token, so the refresh can hand the thread the same grant
 * again; absent in grants recorded before entries were kept. `engineSession` only when it differs from `session`.
 */
type BoundGrant = { grant: string; session: SessionId; engineSession?: SessionId; tools: string[]; mcpServer?: McpServer };

type BoundGrantRecord = {
  grants(): Promise<BoundGrant[]>;
  change(update: (grants: readonly BoundGrant[]) => BoundGrant[]): Promise<void>;
};

/** Factory grants over `runCli`, recording each bound grant in `statePath` (in memory without one). */
export function createFactoryGrants(runCli: FactoryCli = callFactoryCli, statePath?: string): FactoryGrants {
  const record = boundGrantRecord(statePath);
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
          await record.change((grants) => [...grants, { grant, session, ...served, tools, mcpServer }]);
        },
        async revoke() {
          await runCli("grants.revoke", { grant });
          await record.change((grants) => grants.filter((bound) => bound.grant !== grant));
        },
      };
    },
    async latestBound(session, engineSession = session) {
      const isCurrent = (grant: BoundGrant) =>
        grant.session === session && (grant.engineSession ?? grant.session) === engineSession && grant.mcpServer !== undefined;
      const bound = (await record.grants()).findLast(isCurrent);
      return bound && { mcpServer: bound.mcpServer!, tools: bound.tools };
    },
    async revokeSession(session) {
      const isGranted = (await record.grants()).some((bound) => bound.session === session);
      if (!isGranted) return;
      try {
        await record.change((grants) => grants.filter((bound) => bound.session !== session));
        await runCli("grants.revoke", { session });
      } catch (error) {
        console.warn(`deleted ${session}: factory grants.revoke failed`, error);
      }
    },
  };
}

/** The bound grants, read from `statePath` on first use and written whole after each change; writes run in order. */
function boundGrantRecord(statePath: string | undefined): BoundGrantRecord {
  let loaded: Promise<BoundGrant[]> | undefined;
  let pendingWrite: Promise<void> = Promise.resolve();
  const grants = (): Promise<BoundGrant[]> => (loaded ??= statePath ? readBoundGrants(statePath) : Promise.resolve([]));
  return {
    grants,
    async change(update) {
      const current = await grants();
      current.splice(0, current.length, ...update(current));
      if (statePath === undefined) return;
      const content = JSON.stringify(current, null, 2);
      const write = pendingWrite.then(() => writeAtomically(statePath, content));
      pendingWrite = write.catch(() => undefined);
      await write;
    },
  };
}

async function readBoundGrants(statePath: string): Promise<BoundGrant[]> {
  let content: string;
  try {
    content = await readFile(statePath, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return [];
    throw error;
  }
  const parsed: unknown = JSON.parse(content);
  if (!Array.isArray(parsed) || !parsed.every(isBoundGrant)) throw new Error(`${statePath} is no list of bound factory grants`);
  return parsed;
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

/** Write `content` to `path` whole (temp file, then rename) and readable by its owner only. */
export async function writeAtomically(path: string, content: string): Promise<void> {
  const temporaryPath = `${path}.${randomBytes(4).toString("hex")}.tmp`;
  await writeFile(temporaryPath, content, { mode: STATE_FILE_MODE });
  await rename(temporaryPath, path);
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
