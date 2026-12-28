import { afterEach, describe, expect, test } from "bun:test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Json, SessionId } from "harness-bridge";
import type { MessagePools } from "harness-bridge/message-pools";
import { createToolServer } from "harness-bridge/tools";
import { INTERCOM_TOOL_NAME, openIntercom } from "../../src/tools/intercom";
import { connectSession, connectTerminal, fakeSession, FakeSessionEngine } from "../support/toolServer";
import { waitFor } from "./terminalHarness";

const ALPHA = "session-alpha" as SessionId;
const BETA = "session-beta" as SessionId;
const TERMINAL = "terminal-pi" as SessionId;
const FIXED_TOKEN = "terminal-token";
const DAY_MS = 24 * 60 * 60 * 1000;

const cleanups: (() => Promise<unknown>)[] = [];

afterEach(async () => {
  for (const cleanup of cleanups.splice(0).reverse()) await cleanup();
});

const daysAgo = (count: number) => new Date(Date.now() - count * DAY_MS).toISOString();
const alphaAndBeta = () => [fakeSession(ALPHA, { title: "planner" }), fakeSession(BETA, { title: "worker" })];

type Call = (input: { [key: string]: Json }) => Promise<{ text: string; isError: boolean }>;
type Intercom = { pools: MessagePools; as(session: SessionId): Promise<Call>; asTerminal(session: SessionId): Promise<Call> };

/** The intercom over `engine`; `callers` is what an earlier run recorded of sessions the engine did not know. */
async function startIntercom(engine: FakeSessionEngine, callers?: { [session: string]: string }): Promise<Intercom> {
  const directory = await mkdtemp(join(tmpdir(), "intercom-"));
  cleanups.push(() => rm(directory, { recursive: true, force: true }));
  if (callers) await writeFile(join(directory, "intercom-callers.json"), JSON.stringify(callers));
  const pools = await openIntercom(engine.asEngine(), directory);
  cleanups.push(() => pools.close());
  const server = await createToolServer({
    name: "gigachad",
    engine: engine.asEngine(),
    tools: [pools.tool],
    fixedTokens: [{ token: FIXED_TOKEN, role: "supervisor", tools: [INTERCOM_TOOL_NAME] }],
    messagePools: pools,
  });
  cleanups.push(() => server.close());
  return {
    pools,
    async as(session) {
      const client = await connectSession(server, session);
      return (input) => client.callTool(INTERCOM_TOOL_NAME, input);
    },
    async asTerminal(session) {
      const client = await connectTerminal(server, FIXED_TOKEN, session);
      return (input) => client.callTool(INTERCOM_TOOL_NAME, input);
    },
  };
}

/** The ids of the listed sessions, in their order. */
async function listedSessions(call: Call, query?: string): Promise<string[]> {
  const { text } = await call({ action: "list", ...(query === undefined ? {} : { query }) });
  const memberLines = text.split("\n").filter((line) => line.startsWith("• "));
  return memberLines.map((line) => /^• (?:.*\()?([\w-]+)/.exec(line)![1]!);
}

const messageIdIn = (text: string) => /(?:Message|Question) (\S+)/.exec(text)![1]!;

/** The texts `session` was given, once there is one. */
function receivedBy(engine: FakeSessionEngine, session: SessionId): Promise<string[]> {
  return waitFor(`a message to ${session}`, () => (engine.textsTo(session).length > 0 ? engine.textsTo(session) : undefined));
}

/** Waits for a call the engine refuses after `cause`. */
async function untilEngineFails(engine: FakeSessionEngine, cause: () => unknown): Promise<void> {
  const countBefore = engine.failedCallCount;
  await cause();
  await waitFor("a failed engine call", () => engine.failedCallCount > countBefore || undefined);
}

describe("a listing", () => {
  test("shows the viewer, then running sessions, then those of the last 24 hours, with folder and state", async () => {
    const engine = new FakeSessionEngine(
      fakeSession("old-idle", { title: "Archive work", updatedAt: daysAgo(3) }),
      fakeSession("earlier", { updatedAt: daysAgo(0.5) }),
      fakeSession("latest"),
      fakeSession("old-running", { status: "running", updatedAt: daysAgo(3) }),
      fakeSession("archived", { archived: true }),
      fakeSession(ALPHA, { title: "planner", updatedAt: daysAgo(2) }),
    );
    const alpha = await (await startIntercom(engine)).as(ALPHA);

    expect(await listedSessions(alpha)).toEqual([ALPHA, "old-running", "latest", "earlier"]);
    expect((await alpha({ action: "list" })).text).toContain("/work/old-running, running");
    expect(await listedSessions(alpha, "archive work")).toEqual(["old-idle"]);
    expect(await listedSessions(alpha, "/work/archived")).toEqual([]);
  });

  test("keeps the viewer when more sessions run than it can show", async () => {
    const running = Array.from({ length: 40 }, (_, index) => fakeSession(`running-${index}`, { status: "running" }));
    const alpha = await (await startIntercom(new FakeSessionEngine(...running, ...alphaAndBeta()))).as(ALPHA);

    const listed = await listedSessions(alpha);
    expect(listed).toContain(ALPHA);
    expect(listed).toHaveLength(30);
  });

  test("shares one read of the engine's sessions with a listing made meanwhile", async () => {
    const fake = new FakeSessionEngine(...alphaAndBeta());
    const engine = fake.asEngine();
    const { list, getSession } = engine;
    const release = Promise.withResolvers<void>();
    let [listCount, lookupCount] = [0, 0];
    engine.list = async (options) => {
      listCount += 1;
      await release.promise;
      return list(options);
    };
    engine.getSession = async (id) => {
      lookupCount += 1;
      return getSession(id);
    };
    fake.asEngine = () => engine;
    const intercom = await startIntercom(fake);
    const [alpha, beta] = [await intercom.as(ALPHA), await intercom.as(BETA)];

    const listings = Promise.all([alpha({ action: "list" }), beta({ action: "list" })]);
    await waitFor("both calls to reach the owner", () => lookupCount === 2 || undefined);
    release.resolve();

    expect((await listings).map((listing) => listing.isError)).toEqual([false, false]);
    expect(listCount).toBe(1);
  });
});

describe("a message", () => {
  test.each(["Archive work", "old-id"])("reaches an old session named %s", async (to) => {
    const oldIdle = fakeSession("old-idle", { title: "Archive work", updatedAt: daysAgo(300) });
    const engine = new FakeSessionEngine(oldIdle, ...alphaAndBeta());
    const { as } = await startIntercom(engine);
    const alpha = await as(ALPHA);
    await as(oldIdle.id);

    expect((await alpha({ action: "send", to, message: "Still needed?" })).isError).toBe(false);

    const [text] = await receivedBy(engine, oldIdle.id);
    expect(text).toContain("Still needed?");
    expect(text).toContain(`planner (${ALPHA})`);
  });

  test("goes back to its sender when its recipient is deleted", async () => {
    const engine = new FakeSessionEngine(...alphaAndBeta());
    const { pools, as } = await startIntercom(engine);
    const alpha = await as(ALPHA);
    await as(BETA);
    engine.unreachable.add(BETA);
    await untilEngineFails(engine, () => alpha({ action: "send", to: BETA, message: "Check the null case" }));

    engine.sessions.delete(BETA);
    pools.standingChanged(BETA);

    const [returned] = await receivedBy(engine, ALPHA);
    expect(returned).toContain("Check the null case");
    expect(returned).toContain("never reached");
  });

  test("stays with its recipient while the engine fails", async () => {
    const engine = new FakeSessionEngine(...alphaAndBeta());
    const { pools, as } = await startIntercom(engine);
    const alpha = await as(ALPHA);
    await as(BETA);
    engine.unreachable.add(BETA);
    await untilEngineFails(engine, () => alpha({ action: "send", to: BETA, message: "Check the null case" }));

    engine.isDown = true;
    await untilEngineFails(engine, () => pools.standingChanged(BETA));
    engine.isDown = false;
    engine.unreachable.clear();
    pools.standingChanged(BETA);

    expect(await receivedBy(engine, BETA)).toEqual([expect.stringContaining("Check the null case")]);
    expect(engine.textsTo(ALPHA)).toEqual([]);
  });
});

describe("a hidden session, e.g. a factory agent", () => {
  const HIDDEN = "hidden-agent" as SessionId;
  const hiddenAgent = () => fakeSession(HIDDEN, { title: "architect", status: "running", visibility: "hidden" });

  test("is not listed, not even by query, and refused as recipient", async () => {
    const alpha = await (await startIntercom(new FakeSessionEngine(hiddenAgent(), ...alphaAndBeta()))).as(ALPHA);

    expect(await listedSessions(alpha)).not.toContain(HIDDEN);
    expect(await listedSessions(alpha, "architect")).toEqual([]);
    expect((await alpha({ action: "send", to: HIDDEN, message: "Hello" })).isError).toBe(true);
  });

  test("gives back what waited for it from before it was hidden", async () => {
    const engine = new FakeSessionEngine(...alphaAndBeta());
    const { pools, as } = await startIntercom(engine);
    const alpha = await as(ALPHA);
    await as(BETA);
    engine.unreachable.add(BETA);
    await untilEngineFails(engine, () => alpha({ action: "send", to: BETA, message: "Check the null case" }));

    engine.sessions.set(BETA, fakeSession(BETA, { visibility: "hidden" }));
    pools.standingChanged(BETA);

    expect((await receivedBy(engine, ALPHA))[0]).toContain("Check the null case");
  });
});

describe("a question", () => {
  test("needs a default, as nobody is above anybody", async () => {
    const alpha = await (await startIntercom(new FakeSessionEngine(...alphaAndBeta()))).as(ALPHA);
    expect((await alpha({ action: "ask", to: BETA, message: "Which port?" })).isError).toBe(true);
  });

  test("of a session archived since is answered by its id, once", async () => {
    const engine = new FakeSessionEngine(...alphaAndBeta());
    const intercom = await startIntercom(engine);
    const [alpha, beta] = [await intercom.as(ALPHA), await intercom.as(BETA)];
    const asked = await alpha({ action: "ask", to: "worker", message: "Which port?", default: "I take 80" });
    const answer = { action: "reply", messageId: messageIdIn(asked.text), message: "Port 8320" };
    engine.sessions.set(ALPHA, fakeSession(ALPHA, { archived: true }));

    expect((await beta(answer)).isError).toBe(false);
    expect((await receivedBy(engine, ALPHA))[0]).toContain("Port 8320");
    expect((await beta(answer)).isError).toBe(true);
  });
});

describe("a terminal session the engine does not know", () => {
  test("is listed and reachable once it called", async () => {
    const intercom = await startIntercom(new FakeSessionEngine(...alphaAndBeta()));
    const [alpha, terminal] = [await intercom.as(ALPHA), await intercom.asTerminal(TERMINAL)];
    expect(await listedSessions(alpha)).not.toContain(TERMINAL);

    await terminal({ action: "list" });

    expect(await listedSessions(alpha)).toContain(TERMINAL);
    const sent = await alpha({ action: "send", to: TERMINAL, message: "Done here" });
    expect((await terminal({ action: "read", messageId: messageIdIn(sent.text) })).text).toContain("Done here");
  });

  test("is found by query only after a day and forgotten 30 days after its last call", async () => {
    const callers = { "terminal-recent": daysAgo(0.5), "terminal-quiet": daysAgo(29), "terminal-gone": daysAgo(31) };
    const alpha = await (await startIntercom(new FakeSessionEngine(...alphaAndBeta()), callers)).as(ALPHA);

    expect(await listedSessions(alpha)).toEqual([ALPHA, BETA, "terminal-recent"]);
    expect(await listedSessions(alpha, "terminal")).toEqual(["terminal-recent", "terminal-quiet"]);
    expect((await alpha({ action: "send", to: "terminal-gone", message: "Hello" })).isError).toBe(true);
  });

  test("is gone when the engine came to know it and it was deleted", async () => {
    const engine = new FakeSessionEngine(...alphaAndBeta());
    const intercom = await startIntercom(engine);
    const [alpha, terminal] = [await intercom.as(ALPHA), await intercom.asTerminal(TERMINAL)];
    await terminal({ action: "list" });
    await alpha({ action: "send", to: TERMINAL, message: "Done here" });

    engine.sessions.set(TERMINAL, fakeSession(TERMINAL));
    expect(await listedSessions(alpha)).toContain(TERMINAL);
    engine.sessions.delete(TERMINAL);
    intercom.pools.standingChanged(TERMINAL);

    expect((await receivedBy(engine, ALPHA))[0]).toContain("Done here");
    expect(await listedSessions(alpha)).not.toContain(TERMINAL);
  });
});
