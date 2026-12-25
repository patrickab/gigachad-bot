/**
 * Which runs use the Pi engine, on harness-bridge's fake native Pi: without `engine` nothing connects; `engine` connects
 * the engine for the tool server and transcripts, and it runs a turn; `agents: true` makes `thread` the configured way; a
 * failed connect is tried again.
 * Which way an agent takes: its session's, else its wave's, else the configured one.
 */
import { expect, test } from "bun:test";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { HarnessId, ModelId } from "harness-bridge";
import { FAKE_PI_REPLY_PREFIX } from "../../../harness-bridge/test/support/fakePi.ts";
import { recordSessionThread } from "../agents/agent-runs.ts";
import { agentWay } from "../agents/role-child.ts";
import { caseDir, fakePiEngine, useCoreFixture } from "../task/core-test-kit.ts";
import { createWave, declaredWay } from "../wave/wave-store.ts";
import { agentEngine, closeEngine, configuredWay, connectEngine, viewEngine, type AgentWay } from "./engine.ts";
import { agentConfigPath } from "./settings.ts";

useCoreFixture();

const ENGINE_TEST_TIMEOUT_MS = 60_000;
const EMPTY_AGENT = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };

/** A declared wave of `way`; absent: declared as before the field existed. */
async function declaredWave(way?: AgentWay): Promise<string> {
  const id = crypto.randomUUID();
  await createWave({ id, repo: caseDir, tag: id, plan: null, title: "feat: w", request: "r", branch: "main-w", target: "main", base: "c", origin: null, createdAt: new Date().toISOString(), overrides: { maxRounds: 1, models: {}, roles: {} }, ...(way === undefined ? {} : { way }) });
  return id;
}

/** A session that ran nothing yet, on Pi (its file holds a message) or as a thread. */
async function sessionThatRan(way: AgentWay | null) {
  const session = { dir: join(caseDir, crypto.randomUUID()), id: crypto.randomUUID() };
  mkdirSync(session.dir);
  // A thread task keeps a session file too, without messages.
  const entries = [{ type: "session" }, { type: way === "pi" ? "message" : "custom" }];
  writeFileSync(join(session.dir, `now_${session.id}.jsonl`), entries.map((entry) => `${JSON.stringify(entry)}\n`).join(""));
  if (way === "thread") await recordSessionThread(session, "thread-1" as never);
  return session;
}

test("an agent's way is its session's, else its wave's, else the configured one", async () => {
  const threadWave = await declaredWave("thread");
  const oldWave = await declaredWave();
  const fresh = await sessionThatRan(null);
  expect(configuredWay()).toBe("pi");

  expect(await agentWay(await sessionThatRan("pi"), await declaredWay(threadWave))).toBe("pi");
  expect(await agentWay(await sessionThatRan("thread"), await declaredWay(oldWave))).toBe("thread");
  expect(await agentWay(fresh, await declaredWay(threadWave))).toBe("thread");
  expect(await agentWay(fresh, null)).toBe("pi");

  writeFileSync(agentConfigPath(), "engine:\n  agents: true\n");
  expect(await agentWay(fresh, await declaredWay(oldWave))).toBe("pi");
  expect(await agentWay(fresh, null)).toBe("thread");
});

test("a thread agent fails without an engine instead of running on Pi", async () => {
  expect(agentEngine("thread", () => {})).rejects.toThrow("cannot be reached");
  expect(await agentEngine("pi", () => {})).toBeNull();
});

test(
  "a failed connect is not kept: a later call connects once the engine is there, and views get it at once",
  async () => {
    const stateFile = join(caseDir, "not-a-state-dir");
    writeFileSync(stateFile, "");
    writeFileSync(agentConfigPath(), Bun.YAML.stringify({ engine: { agents: false, stateDir: stateFile } }));
    expect(await connectEngine(() => {})).toBeNull();

    const pi = fakePiEngine(caseDir);
    try {
      writeFileSync(agentConfigPath(), pi.agentsYaml({ agents: true }));
      expect(await viewEngine()).toBeNull();
      expect(await connectEngine(() => {})).not.toBeNull();
      expect(await viewEngine()).not.toBeNull();
    } finally {
      await closeEngine();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "without engine nothing connects; with it the engine runs a turn, for a thread agent also with engine.agents false",
  async () => {
    expect(await connectEngine(() => {})).toBeNull();

    const pi = fakePiEngine(caseDir);
    try {
      writeFileSync(agentConfigPath(), pi.agentsYaml({ agents: false }));
      const engine = await connectEngine(() => {});
      expect(engine).not.toBeNull();
      expect(configuredWay()).toBe("pi");
      expect(await agentEngine("thread", () => {})).toBe(engine);
      const session = await engine!.createSession({ agent: EMPTY_AGENT, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace: caseDir });
      const result = await engine!.awaitTurn(await engine!.send(session.id, { message: [{ type: "text", text: "hello" }] }));
      expect(result.status).toBe("completed");
      const items = (await engine!.transcript(session.id)).items;
      expect(JSON.stringify(items)).toContain(`${FAKE_PI_REPLY_PREFIX}hello`);

      writeFileSync(agentConfigPath(), pi.agentsYaml({ agents: true }));
      expect(configuredWay()).toBe("thread");
    } finally {
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);
