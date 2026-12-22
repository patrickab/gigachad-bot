/**
 * Which runs use the Pi engine, on harness-bridge's fake native Pi: without `engine` nothing connects; `engine` connects
 * the engine for the tool server and transcripts while agents stay on Pi, and it runs a turn; `agents: true` also hands
 * agents the engine. The t3 keys `url` and `token` fail the settings read.
 */
import { expect, test } from "bun:test";
import { writeFileSync } from "node:fs";
import type { HarnessId, ModelId } from "harness-bridge";
import { FAKE_PI_REPLY_PREFIX } from "../../../harness-bridge/test/support/fakePi.ts";
import { caseDir, fakePiEngine, useCoreFixture } from "../task/core-test-kit.ts";
import { agentEngine, connectEngine } from "./engine.ts";
import { agentConfig, agentConfigPath } from "./settings.ts";

useCoreFixture();

const ENGINE_TEST_TIMEOUT_MS = 60_000;
const EMPTY_AGENT = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };

test("the t3 keys url and token fail the settings read, naming the keys that are valid", () => {
  for (const key of ["url: http://127.0.0.1:8310", "token: secret"]) {
    writeFileSync(agentConfigPath(), `engine:\n  agents: true\n  ${key}\n`);
    expect(() => agentConfig()).toThrow(/engine: (url|token) is no engine key; the keys are agents \(required\), agentDir, stateDir, piCommand/);
  }
});

test(
  "without engine nothing connects; with it the engine runs a turn, and agents get it only with engine.agents true",
  async () => {
    expect(await connectEngine(() => {})).toBeNull();

    const pi = fakePiEngine(caseDir);
    try {
      writeFileSync(agentConfigPath(), pi.agentsYaml({ agents: false }));
      const engine = await connectEngine(() => {});
      expect(engine).not.toBeNull();
      expect(await agentEngine(() => {})).toBeNull();
      const session = await engine!.createSession({ agent: EMPTY_AGENT, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace: caseDir });
      const result = await engine!.awaitTurn(await engine!.send(session.id, { message: [{ type: "text", text: "hello" }] }));
      expect(result.status).toBe("completed");
      const items = (await engine!.transcript(session.id)).items;
      expect(JSON.stringify(items)).toContain(`${FAKE_PI_REPLY_PREFIX}hello`);

      writeFileSync(agentConfigPath(), pi.agentsYaml({ agents: true }));
      expect(await agentEngine(() => {})).toBe(engine);
    } finally {
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);
