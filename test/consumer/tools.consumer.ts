// Consumer type-check fixture, checked by `bun run types` only (never run).
// Imports from `harness-bridge` and `harness-bridge/tools` alone, the way a consumer does: defines a tool that uses
// its context, creates a server with fixed tokens and a state path, issues a grant and binds it to a session, and
// passes the server to `runRole` as `toolServers`.
import { runRole, type Engine, type McpServer, type Role, type RoleRun, type SessionId } from "harness-bridge";
import { createToolServer, type Tool, type ToolGrant, type ToolResult, type ToolServer } from "harness-bridge/tools";

const awaitReview: Tool = {
  name: "await_review",
  description: "Waits for the review and wakes the session when it lands.",
  inputSchema: { type: "object", properties: { task: { type: "string" } }, required: ["task"] },
  async call(input, context): Promise<ToolResult> {
    if (context.signal.aborted) return { text: "aborted", isError: true };
    void context.wake(`review of ${String(input.task)} requested by ${context.role}`);
    return { text: `waiting for session ${context.session}` };
  },
};

export async function startTools(engine: Engine, session: SessionId): Promise<McpServer> {
  const server: ToolServer = await createToolServer({
    name: "factory",
    engine,
    tools: [awaitReview],
    fixedTokens: [{ token: "a".repeat(64), role: "terminal", tools: ["await_review"] }],
    statePath: "/var/lib/consumer/tool-tokens.json",
  });
  const grant: ToolGrant = server.issue({ role: "coder", tools: ["await_review"] });
  await grant.bind(session);
  await server.wake(session, "started");
  return grant.mcpServer;
}

export async function runWithTools(engine: Engine, role: Role, server: ToolServer): Promise<RoleRun<unknown>> {
  return runRole(engine, role, { workspace: "/work", task: "build it", toolServers: [server] });
}
