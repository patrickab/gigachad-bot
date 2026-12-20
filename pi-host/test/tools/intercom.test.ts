/** The `intercom` tool (contract gigachad-tool-server) through the MCP endpoint: two sessions share one tool instance. */
import { afterEach, describe, expect, test } from "bun:test";
import type { SessionId } from "harness-bridge";
import { intercomTools } from "../../src/tools/intercom";
import type { KnownSession } from "../../src/tools/deps";
import { fakeToolDeps, startToolServer, type FakeToolDeps, type TestToolServer } from "../support/toolServer";

const ALPHA = "session-alpha" as SessionId;
const BETA = "session-beta" as SessionId;
const TERMINAL = "terminal-pi" as SessionId;

const ENGINE_SESSIONS: KnownSession[] = [
  { session: ALPHA, title: "planner", workspace: "/work/alpha", status: "running" },
  { session: BETA, title: "worker", workspace: "/work/beta", status: "idle" },
];

const servers: TestToolServer[] = [];

afterEach(async () => {
  await Promise.all(servers.splice(0).map((server) => server.close()));
});

type Wake = FakeToolDeps["wakes"][number];

/** One intercom instance reached by `sessions`, each through its own server; `nextWake` resolves on the next wake. */
async function startIntercom(...sessions: SessionId[]) {
  let onWake: (wake: Wake) => void = () => {};
  const deps = fakeToolDeps({
    listSessions: async () => ENGINE_SESSIONS,
    wake: async (session, line) => {
      deps.wakes.push({ session, line });
      onWake({ session, line });
    },
  });
  const tools = intercomTools(deps);
  const clients = await Promise.all(sessions.map((session) => startToolServer({ tools, session })));
  servers.push(...clients);
  const nextWake = () => new Promise<Wake>((resolve) => (onWake = resolve));
  return { deps, clients, nextWake };
}

describe("intercom", () => {
  test("list shows the engine's sessions and terminal sessions that called the tool", async () => {
    const { clients: [alpha, terminal] } = await startIntercom(ALPHA, TERMINAL);
    await terminal!.callTool("intercom", { action: "list" });

    const listed = await alpha!.callTool("intercom", { action: "list" });

    expect(listed.isError).toBe(false);
    expect(listed.text).toContain(`planner (${ALPHA})`);
    expect(listed.text).toContain(`worker (${BETA})`);
    expect(listed.text).toContain(TERMINAL);
  });

  test("send wakes the recipient with the message", async () => {
    const { deps, clients: [alpha] } = await startIntercom(ALPHA);

    const sent = await alpha!.callTool("intercom", { action: "send", to: "worker", message: "Check the null case" });

    expect(sent.isError).toBe(false);
    expect(deps.wakes).toHaveLength(1);
    expect(deps.wakes[0]!.session).toBe(BETA);
    expect(deps.wakes[0]!.line).toContain("Check the null case");
  });

  test("a message too long for the wake line is read through the tool", async () => {
    const { deps, clients: [alpha, beta] } = await startIntercom(ALPHA, BETA);
    const longMessage = "x".repeat(2000);

    await alpha!.callTool("intercom", { action: "send", to: BETA, message: longMessage });
    const wakeLine = deps.wakes[0]!.line;
    const messageId = /messageId: "([^"]+)"/.exec(wakeLine)?.[1];

    expect(wakeLine.length).toBeLessThanOrEqual(500);
    expect(wakeLine).not.toContain(longMessage);
    expect(messageId).toBeDefined();
    const read = await beta!.callTool("intercom", { action: "read", messageId: messageId! });
    expect(read.isError).toBe(false);
    expect(read.text).toContain(longMessage);
  });

  test("ask returns the recipient's reply", async () => {
    const { clients: [alpha, beta], nextWake } = await startIntercom(ALPHA, BETA);
    const askWake = nextWake();

    const asked = alpha!.callTool("intercom", { action: "ask", to: "worker", message: "Which port?" });
    expect((await askWake).session).toBe(BETA);
    const replied = await beta!.callTool("intercom", { action: "reply", message: "Port 8320" });

    expect(replied.isError).toBe(false);
    const answer = await asked;
    expect(answer.isError).toBe(false);
    expect(answer.text).toContain("Port 8320");
  });

  test("ask without a reply times out and leaves nothing to reply to", async () => {
    const { clients: [alpha, beta] } = await startIntercom(ALPHA, BETA);

    const answer = await alpha!.callTool("intercom", { action: "ask", to: BETA, message: "Anyone?", timeoutSeconds: 0.05 });

    expect(answer.isError).toBe(true);
    const lateReply = await beta!.callTool("intercom", { action: "reply", message: "Too late" });
    expect(lateReply.isError).toBe(true);
  });
});
