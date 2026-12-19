// Tests `runRole` (contract `role-files`) against the in-memory fake engine, with `Role` values written as literals.
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  EngineError,
  RoleRunError,
  runRole,
  type HarnessId,
  type ModelId,
  type Role,
  type TurnResult,
} from "../../src/index";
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
};

// The cast only retypes the type-only handoff member the spread carries over from `plainRole`.
const handoffRole = {
  ...plainRole,
  name: "reviewer",
  hasHandoff: true,
  handoffSchema: HANDOFF_SCHEMA,
} as Role<{ summary: string }>;

function engineWithAllCapabilities(): FakeEngine {
  return new FakeEngine([
    fakeHarness(PI, ["structuredOutput", "contextInjection"]),
    fakeHarness(CODEX, ["structuredOutput", "contextInjection"]),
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
      context: [{ label: "notes", text: "per-run context" }],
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
        context: [{ label: "notes", text: "per-run context" }],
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

  test("a workspace context file becomes its absolute path and is left out when missing", async () => {
    await writeFile(join(workspace, "AGENTS.md"), "rules");
    const role: Role<string> = {
      ...plainRole,
      contextFiles: [
        { root: "workspace", path: "AGENTS.md" },
        { root: "role", path: "/roles/guide.md" },
        { root: "workspace", path: "missing.md" },
      ],
    };
    const engine = engineWithAllCapabilities();
    await runRole(engine, role, { workspace, task: "t" });

    expect(engine.createSessionCalls[0]!.agent.contextFiles).toEqual([
      { path: join(workspace, "AGENTS.md") },
      { path: "/roles/guide.md" },
    ]);
  });

  test("extras reach only the harness they are keyed by", async () => {
    const engine = engineWithAllCapabilities();
    await runRole(engine, plainRole, { workspace, task: "t", harness: CODEX });

    expect(engine.createSessionCalls[0]!.agent).not.toHaveProperty("extras");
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

describe("rejections before any session", () => {
  const refusedRuns: { name: string; role: Role<unknown>; context: boolean; code: string; capability?: string }[] = [
    { name: "an unknown harness", role: { ...plainRole, defaults: { ...plainRole.defaults, harness: "nope" as HarnessId } }, context: false, code: "invalid_input" },
    { name: "a handoff without structuredOutput", role: handoffRole, context: false, code: "unsupported", capability: "structuredOutput" },
    { name: "context without contextInjection", role: plainRole, context: true, code: "unsupported", capability: "contextInjection" },
  ];
  test.each(refusedRuns)("$name rejects $code", async ({ role, context, code, capability }) => {
    const engine = new FakeEngine([fakeHarness(PI)]);
    const run = runRole(engine, role, {
      workspace,
      task: "t",
      ...(context ? { context: [{ label: "notes", text: "x" }] } : {}),
    });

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
