/**
 * Threads' grants on agent-factory's tool server (contract thread-supervisor, sections 1 and 3), held through the
 * `factory` CLI: issue, bind to the new session, revoke by grant or by session.
 *
 * - Consumes: the CLI `factory grants.issue | grants.bind | grants.revoke '<json>' --call`, resolved anew per call like
 *   the backend's `src/lib/factory_cli.py` (env `AGENT_FACTORY_CLI`, else `factory` on PATH); it answers one JSON line
 *   `{result}` or `{error: {code, message}}`
 * - Provides: `createFactoryGrants`, used by the role builder (`roleDefinition.ts`) to issue a role's factory grant and
 *   by the engine bridge (`index.ts`) to revoke a deleted thread's; `callFactoryCli`, the default CLI runner
 *
 * Invariants:
 * - A CLI that cannot start, times out, answers no JSON or refuses `failed` (or any code but `invalid`) is an
 *   `EngineError("unavailable")`; `invalid` is `invalid_input`
 * - Only sessions this process bound a factory grant to are revoked on deletion: other threads never run the CLI. The
 *   set lives in memory, so a pi-host restart forgets it and such a thread's grant outlives its deletion unused
 */
import { EngineError, type McpServer, type SessionId } from "harness-bridge";
import type { ToolGrant } from "harness-bridge/tools";
import { isRecord } from "../json.ts";

/** The server name a role lists under `serverTools` for agent-factory's tool server. */
export const FACTORY_SERVER = "factory";

/** A grants call can block a thread start, so a hung CLI must not hold it for long. */
const FACTORY_CALL_TIMEOUT_MS = 30_000;

/** Runs one factory action and answers its `result`; a refusal or broken CLI throws an `EngineError`. */
export type FactoryCli = (action: string, params: Record<string, unknown>) => Promise<unknown>;

export type FactoryGrants = {
  /** Issue a grant for `role` on `tools`; bind it to the new session or revoke it, as with a `ToolGrant`. */
  issue(request: { role: string; tools: readonly string[] }): Promise<ToolGrant>;
  /** Revoke the grant of a deleted `session` if this process bound one; a failure is logged, the deletion stands. */
  revokeSession(session: SessionId): Promise<void>;
};

/** Factory grants over `runCli`, remembering each session a grant was bound to. */
export function createFactoryGrants(runCli: FactoryCli = callFactoryCli): FactoryGrants {
  const grantedSessions = new Set<SessionId>();
  return {
    async issue(request) {
      const result = await runCli("grants.issue", { role: request.role, tools: [...request.tools] });
      const { grant, mcpServer } = issuedGrant(result);
      return {
        mcpServer,
        async bind(session) {
          await runCli("grants.bind", { grant, session });
          grantedSessions.add(session);
        },
        async revoke() {
          await runCli("grants.revoke", { grant });
        },
      };
    },
    async revokeSession(session) {
      if (!grantedSessions.delete(session)) return;
      try {
        await runCli("grants.revoke", { session });
      } catch (error) {
        console.warn(`deleted ${session}: factory grants.revoke failed`, error);
      }
    },
  };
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
