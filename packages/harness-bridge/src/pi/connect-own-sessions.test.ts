// `connectPi` with `sessionsDir` and `ownService`, on the fake Pi with throwaway folders: where sessions live, and that
// the service belongs to its client's process group. Never `~/.pi/agent`.
import { afterEach, beforeEach, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { AgentDefinition, Engine, HarnessId, ModelId } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { FAKE_PI_MODEL, fakePiNativeCommand } from "../../test/support/fakePi";
import { connectService, stopService } from "./client";

const AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;

let root: string;
let agentDir: string;
let sessionsDir: string;
let stateDir: string;
let engine: Engine | undefined;

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-own-sessions-"));
  agentDir = join(root, "agent");
  sessionsDir = join(root, "engine", "sessions");
  stateDir = join(root, "engine", "state");
  await mkdir(join(agentDir, "sessions"), { recursive: true });
});

afterEach(async () => {
  await engine?.close();
  engine = undefined;
  await stopService(stateDir);
  await rm(root, { recursive: true, force: true });
});

test("an engine with a sessions dir of its own lists and creates sessions there and none in the agent dir", async () => {
  const seededFolder = join(sessionsDir, "--work--");
  const header = { type: "session", version: 3, id: "seeded", timestamp: "2026-01-01T10:00:00.000Z", cwd: root };
  await mkdir(seededFolder, { recursive: true });
  await writeFile(join(seededFolder, "2026-01-01T10-00-00-000Z_seeded.jsonl"), `${JSON.stringify(header)}\n`);

  engine = await connectPi({ agentDir, sessionsDir, stateDir, piCommand: fakePiNativeCommand(), ownService: { environment: {} } });
  const created = await engine.createSession({ agent: AGENT, harness: "pi-bare" as HarnessId, model: MODEL, workspace: root });
  const listed = (await engine.list()).items.map((session) => String(session.id));
  const files = await readdir(sessionsDir, { recursive: true });

  expect(listed.sort()).toEqual([String(created.id), "seeded"].sort());
  expect(files.some((file) => file.endsWith(`_${created.id}.jsonl`))).toBe(true);
  expect(await readdir(join(agentDir, "sessions"))).toEqual([]);
  expect(existsSync(join(agentDir, "harness-bridge"))).toBe(false);
});

test("a client's own service runs in its process group with the environment it was given", async () => {
  const launch = { agentDir, sessionsDir, stateDir, piCommand: ["true"] };
  const client = await connectService(launch, { ownService: { environment: { OWN_SERVICE_PROBE: "given" } } });
  await client.close();
  const { pid } = client.service;

  expect(await processGroup(pid)).toBe(await processGroup(process.pid));
  expect(await readFile(`/proc/${pid}/environ`, "utf8")).toContain("OWN_SERVICE_PROBE=given");
});

test("a service serving another sessions dir is refused", async () => {
  const launch = { agentDir, sessionsDir, stateDir, piCommand: ["true"] };
  await (await connectService(launch)).close();

  await expect(connectPi({ agentDir, stateDir })).rejects.toMatchObject({ code: "invalid_input" });
});

test("a state dir inside the sessions dir is refused", async () => {
  const connecting = connectPi({ agentDir, sessionsDir, stateDir: join(sessionsDir, "state") });
  await expect(connecting).rejects.toMatchObject({ code: "invalid_input" });
});

async function processGroup(pid: number): Promise<number> {
  const stat = await readFile(`/proc/${pid}/stat`, "utf8");
  const [, , group] = stat.slice(stat.lastIndexOf(")") + 2).split(" ");
  return Number(group);
}
