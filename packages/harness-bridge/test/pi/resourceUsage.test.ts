// `resourceUsage` of the Pi engine where no systemd scope can be started (the service finds no user manager): the
// session runs all the same and its figures are null. The counting itself is the conformance suite's.
import { afterAll, expect, test } from "bun:test";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { HarnessId, ModelId } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import { busyUntilAborted, FAKE_PI_MODEL, fakePiNativeCommand } from "../support/fakePi";

const root = await mkdtemp(join(tmpdir(), "pi-resource-usage-"));
const stateDir = join(root, "state");

afterAll(async () => {
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

test("without a user manager a session runs and its figures are null", async () => {
  const agentDir = join(root, "agent");
  const workspace = join(root, "workspace");
  await Promise.all([mkdir(agentDir), mkdir(workspace)]);
  const runtimeDirectory = process.env.XDG_RUNTIME_DIR;
  // The service inherits it from the client that starts it.
  process.env.XDG_RUNTIME_DIR = join(root, "no-runtime-directory");
  const engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() }).finally(() => {
    if (runtimeDirectory === undefined) delete process.env.XDG_RUNTIME_DIR;
    else process.env.XDG_RUNTIME_DIR = runtimeDirectory;
  });
  try {
    const session = await engine.createSession({
      agent: { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] },
      harness: "pi-bare" as HarnessId,
      model: `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId,
      workspace,
    });
    await engine.send(session.id, { message: [{ type: "text", text: busyUntilAborted() }] });

    expect(await engine.resourceUsage(session.id)).toEqual({
      since: expect.any(String),
      cpuUserMs: null,
      cpuSystemMs: null,
      memoryBytes: null,
      memoryPeakBytes: null,
      processes: null,
      processesPeak: null,
    });
    await engine.interrupt(session.id);
  } finally {
    await engine.close();
  }
});
