/** The `intercom` tool (contract gigachad-tool-server) through the MCP endpoint: two sessions share one tool instance. */
import { afterEach, describe, expect, test } from "bun:test";
import type { SessionId } from "harness-bridge";
import { intercomTools } from "../../src/tools/intercom";
import type { KnownSession } from "../../src/tools/deps";
import { fakeToolDeps, startToolServer, type TestToolServer } from "../support/toolServer";

const ALPHA = "session-alpha" as SessionId;
const BETA = "session-beta" as SessionId;
const TERMINAL = "terminal-pi" as SessionId;

const NOW = new Date().toISOString();
const LONG_AGO = "2020-01-01T00:00:00.000Z";

const ENGINE_SESSIONS: KnownSession[] = [
  { session: ALPHA, title: "planner", workspace: "/work/alpha", status: "running", updatedAt: NOW },
  { session: BETA, title: "worker", workspace: "/work/beta", status: "idle", updatedAt: NOW },
];

const servers: TestToolServer[] = [];

afterEach(async () => {
  await Promise.all(servers.splice(0).map((server) => server.close()));
});

/** One intercom instance reached by `sessions`, each through its own server. */
async function startIntercom(...sessions: SessionId[]) {
  return startIntercomAmong(ENGINE_SESSIONS, ...sessions);
}

async function startIntercomAmong(engineSessions: KnownSession[], ...sessions: SessionId[]) {
  const deps = fakeToolDeps({
    listSessions: async () => engineSessions,
    sessionWorkspace: async (session) => engineSessions.find((known) => known.session === session)?.workspace,
  });
  const tools = intercomTools(deps);
  const clients = await Promise.all(sessions.map((session) => startToolServer({ tools, session })));
  servers.push(...clients);
  return { deps, clients };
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

  test("list leaves out old idle sessions, which a query finds and send still reaches", async () => {
    const oldIdle: KnownSession = { session: "old-idle" as SessionId, title: "Archive work", workspace: "/work/old", status: "idle", updatedAt: LONG_AGO };
    const oldRunning: KnownSession = { ...oldIdle, session: "old-running" as SessionId, title: "Long job", status: "running" };
    const { deps, clients: [alpha] } = await startIntercomAmong([...ENGINE_SESSIONS, oldIdle, oldRunning], ALPHA);

    const listed = await alpha!.callTool("intercom", { action: "list" });
    expect(listed.text).toContain("old-running");
    expect(listed.text).not.toContain("old-idle");
    expect(listed.text).toContain("1 more not shown");

    const found = await alpha!.callTool("intercom", { action: "list", query: "archive" });
    expect(found.text).toContain("old-idle");
    expect(found.text).not.toContain("old-running");

    await alpha!.callTool("intercom", { action: "send", to: "Archive work", message: "Hello" });
    expect(deps.wakes[0]!.session).toBe(oldIdle.session);
  });

  test("list is bounded and shows running sessions first", async () => {
    const idle = Array.from({ length: 50 }, (_, index): KnownSession => ({ session: `idle-${index}` as SessionId, title: null, workspace: "/work/many", status: "idle", updatedAt: NOW }));
    const { clients: [alpha] } = await startIntercomAmong([...idle, ...ENGINE_SESSIONS], ALPHA);

    const listed = (await alpha!.callTool("intercom", { action: "list" })).text.split("\n");
    expect(listed).toHaveLength(31);
    expect(listed[0]).toContain(ALPHA);
    expect(listed[30]).toContain("22 more not shown");

    const found = (await alpha!.callTool("intercom", { action: "list", query: "/work/many" })).text.split("\n");
    expect(found).toHaveLength(31);
    expect(found[30]).toContain("20 more match");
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

  test("ask returns once delivered and the reply wakes the asker", async () => {
    const { deps, clients: [alpha, beta] } = await startIntercom(ALPHA, BETA);

    const asked = await alpha!.callTool("intercom", { action: "ask", to: "worker", message: "Which port?" });
    expect(asked.isError).toBe(false);
    expect(deps.wakes.map((wake) => wake.session)).toEqual([BETA]);

    const replied = await beta!.callTool("intercom", { action: "reply", message: "Port 8320" });
    expect(replied.isError).toBe(false);
    expect(deps.wakes[1]!.session).toBe(ALPHA);
    expect(deps.wakes[1]!.line).toContain("Port 8320");

    const repliedAgain = await beta!.callTool("intercom", { action: "reply", message: "Port 1" });
    expect(repliedAgain.isError).toBe(true);
  });

  test("a reply too long for the wake line is read by the asker", async () => {
    const { deps, clients: [alpha, beta] } = await startIntercom(ALPHA, BETA);
    const longReply = "y".repeat(2000);
    await alpha!.callTool("intercom", { action: "ask", to: BETA, message: "Report?" });
    await beta!.callTool("intercom", { action: "reply", message: longReply });

    const messageId = /messageId: "([^"]+)"/.exec(deps.wakes[1]!.line)![1]!;
    const read = await alpha!.callTool("intercom", { action: "read", messageId });

    expect(read.text).toContain(longReply);
  });

  test("a reply that cannot be delivered is an error and can be sent again", async () => {
    let isAskerReachable = false;
    const { deps, clients: [alpha, beta] } = await startIntercom(ALPHA, BETA);
    const wake = deps.wake;
    deps.wake = async (session, line) => {
      if (session === ALPHA && !isAskerReachable) throw new Error("session is gone");
      await wake(session, line);
    };
    await alpha!.callTool("intercom", { action: "ask", to: BETA, message: "Anyone?" });

    const failed = await beta!.callTool("intercom", { action: "reply", message: "Here" });
    expect(failed.isError).toBe(true);
    expect(failed.text).toContain("session is gone");

    isAskerReachable = true;
    const delivered = await beta!.callTool("intercom", { action: "reply", message: "Here" });
    expect(delivered.isError).toBe(false);
  });

  test("a reply to a deleted asker is an error", async () => {
    const engineSessions = [...ENGINE_SESSIONS];
    const { deps, clients: [alpha, beta] } = await startIntercomAmong(engineSessions, ALPHA, BETA);
    await alpha!.callTool("intercom", { action: "ask", to: BETA, message: "Anyone?" });
    engineSessions.splice(0, 1);

    const failed = await beta!.callTool("intercom", { action: "reply", message: "Here" });

    expect(failed.isError).toBe(true);
    expect(failed.text).toContain("was deleted");
    expect(deps.wakes.map((wake) => wake.session)).toEqual([BETA]);
  });

  test("several open asks of one session are answered by their id", async () => {
    const { deps, clients: [alpha, beta] } = await startIntercom(ALPHA, BETA);
    await alpha!.callTool("intercom", { action: "ask", to: BETA, message: "First?" });
    await alpha!.callTool("intercom", { action: "ask", to: BETA, message: "Second?" });
    const secondId = /messageId: "([^"]+)"/.exec(deps.wakes[1]!.line)![1]!;

    const ambiguous = await beta!.callTool("intercom", { action: "reply", message: "Yes" });
    expect(ambiguous.isError).toBe(true);
    const replied = await beta!.callTool("intercom", { action: "reply", messageId: secondId, message: "Yes" });

    expect(replied.isError).toBe(false);
    expect(deps.wakes[2]!.line).toContain(secondId);
  });
});
