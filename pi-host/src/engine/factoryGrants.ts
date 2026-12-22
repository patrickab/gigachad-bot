/**
 * Threads' grants on agent-factory's tool server (contract thread-supervisor, sections 1 and 3), held through the
 * `factory` CLI: issue, bind to the new session, revoke by grant or by session.
 *
 * - Consumes: the CLI `factory grants.issue | grants.bind | grants.revoke '<json>' --call`, resolved anew per call like
 *   the backend's `src/lib/factory_cli.py` (env `AGENT_FACTORY_CLI`, else `factory` on PATH); it answers one JSON line
 *   `{result}` or `{error: {code, message}}`
 * - Provides: `createFactoryGrants`, used by the place builder (`roleDefinition.ts`) to issue a place's factory grant, by
 *   the turn-start refresh (`threadSetup.ts`) to learn a thread's granted tools, and by the engine bridge
 *   (`index.ts`) to revoke a deleted thread's; `callFactoryCli`, the default CLI runner; `writeAtomically`, also used
 *   for the refresh's config version file
 *
 * Invariants:
 * - A CLI that cannot start, times out, answers no JSON or refuses `failed` (or any code but `invalid`) is an
 *   `EngineError("unavailable")`; `invalid` is `invalid_input`
 * - Each grant bound here is recorded with its session, its tools and a hash of its MCP entry (never the token): the
 *   CLI cannot tell a grant's tools, so a grant bound before this record existed has unknown tools
 * - Only sessions with a recorded grant are revoked on deletion: other threads never run the CLI. The record persists
 *   in `statePath` (written whole, temp file and rename); without one it lives in memory and a restart forgets it.
 *   The record belongs beside the tool server's `tool-server.json` (`server.ts`), since each pi-host (development,
 *   production) has its own tool state dir and grants
 */
import { createHash, randomBytes } from "node:crypto";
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

export type FactoryGrants = {
  /** Issue a grant for `role` on `tools`; bind it to the new session or revoke it, as with a `ToolGrant`. */
  issue(request: { role: string; tools: readonly string[] }): Promise<ToolGrant>;
  /** The tools of the recorded grant whose MCP entry is `mcpServer`; undefined when none is recorded. */
  boundTools(mcpServer: McpServer): Promise<readonly string[] | undefined>;
  /** Revoke the grants of a deleted `session` if one is recorded; a failure is logged, the deletion stands. */
  revokeSession(session: SessionId): Promise<void>;
};

/** A factory grant bound to a session; `entry` identifies its MCP entry without holding its token. */
type BoundGrant = { grant: string; session: SessionId; entry: string; tools: string[] };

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
        async bind(session) {
          await runCli("grants.bind", { grant, session });
          await record.change((grants) => [...grants, { grant, session, entry: entryKey(mcpServer), tools }]);
        },
        async revoke() {
          await runCli("grants.revoke", { grant });
          await record.change((grants) => grants.filter((bound) => bound.grant !== grant));
        },
      };
    },
    async boundTools(mcpServer) {
      const entry = entryKey(mcpServer);
      return (await record.grants()).find((bound) => bound.entry === entry)?.tools;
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
  return typeof value.grant === "string" && typeof value.session === "string" && typeof value.entry === "string" && isToolList;
}

/** Write `content` to `path` whole (temp file, then rename) and readable by its owner only. */
export async function writeAtomically(path: string, content: string): Promise<void> {
  const temporaryPath = `${path}.${randomBytes(4).toString("hex")}.tmp`;
  await writeFile(temporaryPath, content, { mode: STATE_FILE_MODE });
  await rename(temporaryPath, path);
}

/** A hash naming an MCP entry: equal for the issued entry and the fork's stored copy of it, whatever their key order. */
function entryKey(mcpServer: McpServer): string {
  const target = "url" in mcpServer ? [mcpServer.url, Object.entries(mcpServer.headers ?? {}).sort()] : [mcpServer.command, mcpServer.args];
  return createHash("sha256").update(JSON.stringify(target)).digest("hex");
}

/** `grants.issue`'s result, checked: the grant id and the HTTP MCP entry the thread gets. */
function issuedGrant(result: unknown): { grant: string; mcpServer: McpServer } {
  const mcpServer = isRecord(result) ? result.mcpServer : undefined;
  const isMcpEntry = isRecord(mcpServer) && typeof mcpServer.name === "string" && typeof mcpServer.url === "string";
  if (!isRecord(result) || typeof result.grant !== "string" || !isMcpEntry) {
    throw new EngineError("unavailable", `factory grants.issue answered no {grant, mcpServer}: ${JSON.stringify(result)}`);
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
