import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  awaitHandoff,
  EngineError,
  RoleRunError,
  runRole,
  type AgentDefinition,
  type HarnessId,
  type Json,
  type ModelId,
  type Role,
  type SessionId,
  type TurnResult,
} from "../../src/index";
import { loadRole } from "../../src/roles/loadRole";
import type { ToolGrant, ToolServer } from "../../src/tools/types";
import { FakeEngine, fakeHarness } from "../support/fakeEngine";

const PI = "pi" as HarnessId;
const CODEX = "codex" as HarnessId;
const HANDOFF_SCHEMA = { type: "object", properties: { summary: { type: "string" } }, required: ["summary"] };

const plainRole: Role<string> = {
  name: "coder",
  path: "/roles/coder.role.md",
  defaults: { harness: PI, model: "pi-model" as ModelId, thinking: "high" },
  hasHandoff: false,
  systemPrompt: "You write code.",
  tools: ["read", "edit"],
  mcpServers: [{ name: "memory", command: "memory-store", args: ["serve"] }],
  skills: [{ name: "review", path: "/skills/review" }],
  contextFiles: [{ root: "role", path: "/roles/guide.md" }],
  handoffSchema: null,
  harnessExtras: { [PI]: { extensions: ["factory"] } },
  serverTools: {},
};

const handoffRole = {
  ...plainRole,
  name: "reviewer",
  hasHandoff: true,
  handoffSchema: HANDOFF_SCHEMA,
} as Role<{ summary: string }>;

function engineWithAllCapabilities(): FakeEngine {
  return new FakeEngine([
    fakeHarness(PI, ["structuredOutput"]),
    fakeHarness(CODEX, ["structuredOutput"]),
  ]);
}

let workspace: string;
beforeEach(async () => {
  workspace = await mkdtemp(join(tmpdir(), "run-role-"));
});
afterEach(async () => {
  await rm(workspace, { recursive: true, force: true });
});

describe("the agent definition", () => {
  test("is identical across runs; per-run data travels only in the first turn", async () => {
    const engine = engineWithAllCapabilities();
    await runRole(engine, plainRole, { workspace, task: "first task" });
    await runRole(engine, plainRole, {
      workspace,
      task: "second task",
      briefing: "the briefing",
    });

    const [first, second] = engine.createSessionCalls;
    expect(second!.agent).toEqual(first!.agent);
    expect(JSON.stringify(first!.agent)).not.toContain("task");
    expect(first!.agent).toEqual({
      systemPrompt: "You write code.",
      tools: ["read", "edit"],
      mcpServers: [{ name: "memory", command: "memory-store", args: ["serve"] }],
      skills: [{ name: "review", path: "/skills/review" }],
      contextFiles: [{ path: "/roles/guide.md" }],
      extras: { extensions: ["factory"] },
    });
    expect(engine.sendCalls.map((call) => call.input)).toEqual([
      { message: [{ type: "text", text: "first task" }] },
      {
        message: [
          { type: "text", text: "the briefing" },
          { type: "text", text: "second task" },
        ],
      },
    ]);
  });

  test("run input overrides the role's harness, model and thinking", async () => {
    const engine = engineWithAllCapabilities();
    await runRole(engine, plainRole, { workspace, task: "t" });
    await runRole(engine, plainRole, {
      workspace,
      task: "t",
      harness: CODEX,
      model: "codex-model" as ModelId,
      thinking: "low",
      title: "a title",
    });

    const [defaults, overridden] = engine.createSessionCalls;
    expect(defaults).toMatchObject({ harness: PI, model: "pi-model", thinking: "high", workspace });
    expect(overridden).toMatchObject({ harness: CODEX, model: "codex-model", thinking: "low", title: "a title" });
  });

  test("run hooks reach createSession, and none are passed when left out", async () => {
    const engine = engineWithAllCapabilities();
    const hooks = { onRunEnd: () => ({ action: "done" as const }) };
    await runRole(engine, plainRole, { workspace, task: "t" });
    await runRole(engine, plainRole, { workspace, task: "t", hooks });

    const [without, withHooks] = engine.createSessionCalls;
    expect(without).not.toHaveProperty("hooks");
    expect(withHooks!.hooks).toBe(hooks);
  });

  test("adaptAgent gets the resolved definition with the tool server grants and its answer creates the session", async () => {
    const engine = engineWithAllCapabilities();
    const toolServer = fakeToolServer("factory", () => engine.sendCalls.length);
    const received: AgentDefinition[] = [];

    await runRole(engine, { ...plainRole, serverTools: { factory: ["wave"] } }, {
      workspace,
      task: "t",
      toolServers: [toolServer],
      adaptAgent: (agent) => {
        received.push(agent);
        return { ...agent, toolLimit: { except: ["bash"] } };
      },
    });

    expect(received[0]!.mcpServers.map((server) => server.name)).toEqual(["memory", "factory"]);
    expect(engine.createSessionCalls[0]!.agent).toEqual({ ...received[0]!, toolLimit: { except: ["bash"] } });
  });

  describe("per-harness blocks of the fixture role", () => {
    const fixtureContext = join(import.meta.dir, "fixtures", "gigachad", "context");
    const PI_BARE = "pi-bare" as HarnessId;
    const CLAUDE_BARE = "claude-bare" as HarnessId;

    // `ownContextFiles` is a function because `workspace` is created before each test.
    type HarnessBlockCase = { name: string; harness: HarnessId; ownContextFiles: () => string[]; extras?: Json };
    const cases: HarnessBlockCase[] = [
      {
        name: "pi-bare gets the global files, then its own, and its extras without contextFiles",
        harness: PI_BARE,
        ownContextFiles: () => [join(fixtureContext, "pi.md"), join(workspace, "PI.md")],
        extras: {
          extensions: ["/opt/pi/extensions/workbench.ts"],
          agentDirEntries: ["prompts", "themes/dark.json"],
          settingsKeys: ["theme", "compaction"],
        },
      },
      {
        name: "claude-bare gets the global files, then its own present ones, and no extras",
        harness: CLAUDE_BARE,
        ownContextFiles: () => [join(fixtureContext, "claude.md")],
      },
      { name: "a harness without a block gets the global files only", harness: CODEX, ownContextFiles: () => [] },
    ];

    test.each(cases)("$name", async ({ harness, ownContextFiles, extras }) => {
      await writeFile(join(workspace, "AGENTS.md"), "rules");
      await writeFile(join(workspace, "PI.md"), "pi rules");
      const role = await loadRole(join(import.meta.dir, "fixtures", "gigachad", "coding.role.md"));
      const engine = new FakeEngine([fakeHarness(PI_BARE), fakeHarness(CLAUDE_BARE), fakeHarness(CODEX)]);
      await runRole(engine, role, { workspace, task: "t", harness });

      const { agent } = engine.createSessionCalls[0]!;
      const globalContextFiles = [join(fixtureContext, "shared.md"), join(workspace, "AGENTS.md")];
      expect(agent.contextFiles).toEqual([...globalContextFiles, ...ownContextFiles()].map((path) => ({ path })));
      expect(agent.extras).toEqual(extras);
      expect(Object.hasOwn(agent, "extras")).toBe(extras !== undefined);
    });
  });

  test("a role with a handoff sends its schema as the turn's output schema", async () => {
    const engine = engineWithAllCapabilities();
    engine.scriptTurn({ result: { status: "completed", output: { summary: "ok" }, usage: null } });
    await runRole(engine, handoffRole, { workspace, task: "t" });

    expect(engine.sendCalls[0]!.input.outputSchema).toEqual(HANDOFF_SCHEMA);
  });
});

describe("the handoff", () => {
  test("is the turn's output for a role with a handoff schema", async () => {
    const engine = engineWithAllCapabilities();
    engine.scriptTurn({ result: { status: "completed", output: { summary: "done" }, usage: null } });
    const run = await runRole(engine, handoffRole, { workspace, task: "t" });

    expect(run.session.id).toBe(engine.sendCalls[0]!.session);
    expect(await run.handoff).toEqual({ summary: "done" });
  });

  test("is the turn's last assistant text for a role without a handoff, across transcript pages", async () => {
    const engine = engineWithAllCapabilities();
    engine.transcriptPageSize = 1;
    engine.scriptTurn({ result: { status: "completed", usage: null }, assistantTexts: ["draft", "middle", "final"] });
    const run = await runRole(engine, plainRole, { workspace, task: "t" });

    expect(await run.handoff).toBe("final");
  });

  test("is empty text when the turn has no assistant item", async () => {
    const engine = engineWithAllCapabilities();
    const run = await runRole(engine, plainRole, { workspace, task: "t" });

    expect(await run.handoff).toBe("");
  });

  const failingTurns: { result: TurnResult; code: RoleRunError["code"] }[] = [
    { result: { status: "interrupted" }, code: "interrupted" },
    { result: { status: "failed", reason: "error", message: "boom" }, code: "failed" },
    { result: { status: "failed", reason: "output_invalid", message: "bad output" }, code: "handoff_invalid" },
    { result: { status: "failed", reason: "output_missing", message: "no output" }, code: "handoff_invalid" },
  ];
  test.each(failingTurns)("a turn ending $result.status rejects RoleRunError $code", async ({ result, code }) => {
    const engine = engineWithAllCapabilities();
    engine.scriptTurn({ result });
    const run = await runRole(engine, handoffRole, { workspace, task: "t" });

    const error = await run.handoff.catch((rejection: unknown) => rejection);
    expect(error).toBeInstanceOf(RoleRunError);
    expect(error).toMatchObject({ code, session: run.session.id });
    if (result.status === "failed") expect((error as RoleRunError).message).toBe(result.message);
  });

  const ASKED_USAGE = { inputTokens: 4, outputTokens: 9, cacheReadTokens: 900, cacheWriteTokens: 0, costUsd: 0.01 };
  const invalidTurn: TurnResult = { status: "failed", reason: "output_invalid", message: "bad output" };

  test("a turn without a valid handoff is asked for it, its usage handed to the caller", async () => {
    const engine = engineWithAllCapabilities();
    engine.scriptTurn({ result: invalidTurn });
    engine.handoffResult = { status: "completed", output: { summary: "asked" }, usage: ASKED_USAGE };
    const usages: unknown[] = [];
    const run = await runRole(engine, handoffRole, { workspace, task: "t", onHandoffUsage: (usage) => void usages.push(usage) });

    expect(await run.handoff).toEqual({ summary: "asked" });
    expect(engine.handoffCalls).toEqual([{ session: run.session.id, input: { schema: HANDOFF_SCHEMA } }]);
    expect(usages).toEqual([ASKED_USAGE]);
  });

  test("a handoff not given when asked keeps the turn's failure, and a valid or broken turn is never asked", async () => {
    const engine = engineWithAllCapabilities();
    engine.handoffResult = { status: "failed", reason: "tool_call", message: "called bash", usage: ASKED_USAGE };
    const handoffOf = async (result: TurnResult) => {
      engine.scriptTurn({ result });
      return (await runRole(engine, handoffRole, { workspace, task: "t" })).handoff;
    };
    await expect(handoffOf(invalidTurn)).rejects.toMatchObject({ code: "handoff_invalid", message: "bad output" });
    expect(engine.handoffCalls).toHaveLength(1);

    await handoffOf({ status: "completed", output: { summary: "ok" }, usage: null });
    await expect(handoffOf({ status: "failed", reason: "error", message: "boom" })).rejects.toMatchObject({ code: "failed" });
    expect(engine.handoffCalls).toHaveLength(1);
  });

  const failedRequests = [
    { error: new EngineError("unavailable", "connection closed"), expected: expect.stringMatching(/bad output.*connection closed/) },
    { error: new EngineError("unsupported", "no handoff here", "handoff"), expected: "bad output" },
  ];
  test.each(failedRequests)("asking for it that fails with $error.code leaves the turn failed, saying why unless the harness cannot", async ({ error, expected }) => {
    const engine = engineWithAllCapabilities();
    engine.scriptTurn({ result: invalidTurn });
    engine.handoff = () => Promise.reject(error);
    const run = await runRole(engine, handoffRole, { workspace, task: "t" });

    await expect(run.handoff).rejects.toMatchObject({ code: "handoff_invalid", message: expected });
    const turn = await engine.send(run.session.id, { message: [] });
    engine.awaitTurn = async () => invalidTurn;
    expect(await awaitHandoff(engine, run.session.id, turn, HANDOFF_SCHEMA)).toEqual({ ...invalidTurn, message: expected });
  });

  test("an engine error while waiting rejects the handoff unchanged", async () => {
    const engine = engineWithAllCapabilities();
    const unavailable = new EngineError("unavailable", "connection closed");
    engine.scriptTurn({ result: { status: "completed", usage: null }, awaitError: unavailable });
    const run = await runRole(engine, plainRole, { workspace, task: "t" });

    await expect(run.handoff).rejects.toBe(unavailable);
  });

  test("a handoff rejected before the caller awaits it raises no unhandled rejection", async () => {
    const unhandled: unknown[] = [];
    const recordUnhandled = (reason: unknown) => unhandled.push(reason);
    process.on("unhandledRejection", recordUnhandled);
    try {
      const engine = engineWithAllCapabilities();
      engine.scriptTurn({ result: { status: "interrupted" } });
      const run = await runRole(engine, plainRole, { workspace, task: "t" });
      await Bun.sleep(20);

      expect(unhandled).toEqual([]);
      await expect(run.handoff).rejects.toBeInstanceOf(RoleRunError);
    } finally {
      process.off("unhandledRejection", recordUnhandled);
    }
  });
});

type FakeGrant = {
  server: string;
  tools: readonly string[];
  /** The session it was bound to and how many turns had been sent then. */
  binding: { session: SessionId; sendCountAtBind: number } | null;
  isRevoked: boolean;
};

/** `sendCount` is read when a grant is bound. */
function fakeToolServer(name: string, sendCount: () => number, issueError?: Error): ToolServer & { grants: FakeGrant[] } {
  const grants: FakeGrant[] = [];
  return {
    name,
    url: `http://127.0.0.1:1/${name}`,
    grants,
    issue({ tools }): ToolGrant {
      if (issueError !== undefined) throw issueError;
      const grant: FakeGrant = { server: name, tools, binding: null, isRevoked: false };
      grants.push(grant);
      return {
        mcpServer: { name, url: `http://127.0.0.1:1/${name}/mcp`, headers: { Authorization: `Bearer ${name}-token` } },
        bind: async (session) => {
          grant.binding = { session, sendCountAtBind: sendCount() };
        },
        revoke: async () => {
          grant.isRevoked = true;
        },
      };
    },
    revoke: async () => {},
    wake: async () => {},
    status: () => {},
    notice: () => {},
    close: async () => {},
  };
}

describe("tool servers", () => {
  const toolRole: Role<string> = { ...plainRole, serverTools: { factory: ["await_review"], memory: ["recall", "store"] } };

  function setUp(issueError?: Error) {
    const engine = engineWithAllCapabilities();
    const sendCount = () => engine.sendCalls.length;
    const memory = fakeToolServer("memory", sendCount);
    const factory = fakeToolServer("factory", sendCount, issueError);
    const unused = fakeToolServer("unused", sendCount);
    return { engine, memory, factory, unused, toolServers: [memory, unused, factory] };
  }

  test("the definition holds the role's MCP servers, then one grant entry per server in the order of the file", async () => {
    const { engine, memory, factory, unused, toolServers } = setUp();
    await runRole(engine, toolRole, { workspace, task: "t", toolServers });

    expect(engine.createSessionCalls[0]!.agent.mcpServers.map((server) => server.name)).toEqual(["memory", "factory", "memory"]);
    expect(engine.createSessionCalls[0]!.agent.mcpServers[1]).toEqual({
      name: "factory",
      url: "http://127.0.0.1:1/factory/mcp",
      headers: { Authorization: "Bearer factory-token" },
    });
    expect([...factory.grants, ...memory.grants].map(({ server, tools }) => ({ server, tools }))).toEqual([
      { server: "factory", tools: ["await_review"] },
      { server: "memory", tools: ["recall", "store"] },
    ]);
    expect(unused.grants).toEqual([]);
  });

  test("every grant is bound to the created session before the first send", async () => {
    const { engine, memory, factory, toolServers } = setUp();
    const run = await runRole(engine, toolRole, { workspace, task: "t", toolServers });

    const bindings = [...factory.grants, ...memory.grants].map((grant) => grant.binding);
    expect(bindings).toEqual([
      { session: run.session.id, sendCountAtBind: 0 },
      { session: run.session.id, sendCountAtBind: 0 },
    ]);
    expect(engine.sendCalls).toHaveLength(1);
  });

  test("a server missing from toolServers rejects invalid_input before any session", async () => {
    const { engine, memory } = setUp();
    const error = await runRole(engine, toolRole, { workspace, task: "t", toolServers: [memory] }).catch(
      (rejection: unknown) => rejection,
    );

    expect(error).toBeInstanceOf(EngineError);
    expect(error).toMatchObject({ code: "invalid_input" });
    expect((error as EngineError).message).toContain("factory");
    expect(engine.createSessionCalls).toEqual([]);
  });

  test("an issue that throws rejects runRole unchanged before any session", async () => {
    const unknownTool = new EngineError("invalid_input", "unknown tool await_review");
    const { engine, toolServers } = setUp(unknownTool);

    await expect(runRole(engine, toolRole, { workspace, task: "t", toolServers })).rejects.toBe(unknownTool);
    expect(engine.createSessionCalls).toEqual([]);
  });

  test("a rejecting createSession revokes every grant and passes its rejection on", async () => {
    const { engine, memory, factory, toolServers } = setUp();
    const unavailable = new EngineError("unavailable", "connection closed");
    engine.createSession = async () => {
      throw unavailable;
    };

    await expect(runRole(engine, toolRole, { workspace, task: "t", toolServers })).rejects.toBe(unavailable);
    const grants = [...factory.grants, ...memory.grants];
    expect(grants.map((grant) => grant.isRevoked)).toEqual([true, true]);
    expect(grants.map((grant) => grant.binding)).toEqual([null, null]);
  });

  const failingStarts: { name: string; breakStart: (setup: ReturnType<typeof setUp>, failure: Error) => void }[] = [
    {
      name: "bind",
      breakStart: ({ memory }, failure) => {
        const issue = memory.issue;
        memory.issue = (grant) => ({ ...issue(grant), bind: () => Promise.reject(failure) });
      },
    },
    {
      name: "bind whose server cannot revoke either",
      breakStart: ({ memory }, failure) => {
        const issue = memory.issue;
        memory.issue = (grant) => {
          const issued = issue(grant);
          const revoke = () => issued.revoke().then(() => Promise.reject(new Error("the state file is read-only")));
          return { ...issued, bind: () => Promise.reject(failure), revoke };
        };
      },
    },
    {
      name: "first send",
      breakStart: ({ engine }, failure) => {
        engine.send = () => Promise.reject(failure);
      },
    },
  ];
  test.each(failingStarts)("a rejecting $name revokes every grant and passes its rejection on", async ({ breakStart }) => {
    const setup = setUp();
    const failure = new EngineError("unavailable", "connection closed");
    breakStart(setup, failure);

    const run = runRole(setup.engine, toolRole, { workspace, task: "t", toolServers: setup.toolServers });

    await expect(run).rejects.toBe(failure);
    const grants = [...setup.factory.grants, ...setup.memory.grants];
    expect(grants.map((grant) => grant.isRevoked)).toEqual([true, true]);
    expect(setup.engine.sendCalls).toEqual([]);
  });

  test("a role without serverTools issues nothing", async () => {
    const { engine, memory, factory, unused, toolServers } = setUp();
    await runRole(engine, plainRole, { workspace, task: "t", toolServers });

    expect([...memory.grants, ...factory.grants, ...unused.grants]).toEqual([]);
    expect(engine.createSessionCalls[0]!.agent.mcpServers).toEqual([...plainRole.mcpServers]);
  });
});

describe("rejections before any session", () => {
  const refusedRuns: { name: string; role: Role<unknown>; code: string; capability?: string }[] = [
    { name: "an unknown harness", role: { ...plainRole, defaults: { ...plainRole.defaults, harness: "nope" as HarnessId } }, code: "invalid_input" },
    { name: "a handoff without structuredOutput", role: handoffRole, code: "unsupported", capability: "structuredOutput" },
  ];
  test.each(refusedRuns)("$name rejects $code", async ({ role, code, capability }) => {
    const engine = new FakeEngine([fakeHarness(PI)]);
    const run = runRole(engine, role, { workspace, task: "t" });

    const error = await run.catch((rejection: unknown) => rejection);
    expect(error).toBeInstanceOf(EngineError);
    expect(error).toMatchObject({ code, capability });
    expect(engine.createSessionCalls).toEqual([]);
  });

  test("a rejected send rejects runRole with the engine's error", async () => {
    const engine = engineWithAllCapabilities();
    const conflict = new EngineError("conflict", "busy");
    engine.send = async () => {
      throw conflict;
    };

    await expect(runRole(engine, plainRole, { workspace, task: "t" })).rejects.toBe(conflict);
  });
});
