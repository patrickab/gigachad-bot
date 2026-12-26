/**
 * The engine agents run on, on harness-bridge's fake native Pi: without the `engine` key the service already running at
 * `connectPi`'s default place, which is never started; with it the configured one; a failed connect is tried again.
 */
import { expect, test } from "bun:test";
import { existsSync, mkdirSync, symlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { HarnessId, ModelId } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";
import { stopService } from "../../../harness-bridge/src/pi/client.ts";
import { FAKE_PI_REPLY_PREFIX, fakePiNativeCommand } from "../../../harness-bridge/test/support/fakePi.ts";
import { fakePiEngine } from "./base-test-kit.ts";
import { caseDir, useCoreFixture } from "../task/core-test-kit.ts";
import { agentEngine, closeEngine, connectEngine, viewEngine } from "./engine.ts";
import { agentConfigPath } from "./settings.ts";

useCoreFixture();

const ENGINE_TEST_TIMEOUT_MS = 60_000;
const EMPTY_AGENT = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };

test(
  "without the engine key an agent runs on the service already running and none is started; without a service the launch fails with the reason",
  async () => {
    const stateDir = join(caseDir, "agent", "harness-bridge");
    await expect(agentEngine(() => {})).rejects.toThrow(/cannot be reached.*\(.+\)/);
    expect(existsSync(stateDir)).toBe(false);

    const owner = await connectPi({ piCommand: fakePiNativeCommand() });
    try {
      const engine = await agentEngine(() => {});
      const session = await engine.createSession({ agent: EMPTY_AGENT, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace: caseDir });
      const result = await engine.awaitTurn(await engine.send(session.id, { message: [{ type: "text", text: "hello" }] }));
      expect(result.status).toBe("completed");
      expect(JSON.stringify((await owner.transcript(session.id)).items)).toContain(`${FAKE_PI_REPLY_PREFIX}hello`);
    } finally {
      await closeEngine();
      await owner.close();
      await stopService(stateDir);
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a process of a harness-bridge session, whose agent dir only links the factory home, reaches the user's service",
  async () => {
    const userAgentDir = join(caseDir, "agent");
    const sessionAgentDir = join(caseDir, "launch", "agent");
    mkdirSync(sessionAgentDir, { recursive: true });
    symlinkSync(join(userAgentDir, "factory"), join(sessionAgentDir, "factory"));
    const owner = await connectPi({ agentDir: userAgentDir, piCommand: fakePiNativeCommand() });
    try {
      process.env.PI_CODING_AGENT_DIR = sessionAgentDir;
      await agentEngine(() => {});
    } finally {
      await closeEngine();
      await owner.close();
      await stopService(join(userAgentDir, "harness-bridge"));
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a failed connect is not kept: a later call connects once the engine is there, and views get it at once",
  async () => {
    const stateFile = join(caseDir, "not-a-state-dir");
    writeFileSync(stateFile, "");
    writeFileSync(agentConfigPath(), Bun.YAML.stringify({ engine: { stateDir: stateFile } }));
    expect(await connectEngine(() => {})).toBeNull();

    const pi = fakePiEngine(caseDir);
    try {
      writeFileSync(agentConfigPath(), pi.agentsYaml());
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
