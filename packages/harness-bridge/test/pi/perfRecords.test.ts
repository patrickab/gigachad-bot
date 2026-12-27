// What the Pi service records of its work (`perf`), on the fake Pi: calls with method and trace, the phases of a turn, the
// wait for the model's first output, the phases of a search without its text, and that no Pi process gets the variable
// that turns recording on. One service plays these scenarios; its records are read once it stopped, which writes the rest.
// The agents sample has a service of its own: the test waits for the sample, about 10 s after that service's start.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import type { AgentDefinition, Engine, HarnessId, ModelId, SessionId } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";
import { runWithTrace, type PerfRecord } from "perf";

import { stopService } from "../../src/pi/client";
import { FAKE_PI_MODEL, fakePiNativeCommand, fakePiPrompt, reply, streamedText, toolCall } from "../support/fakePi";
import { startQuietService } from "../support/quietService";

const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const SEARCHED_WORD = "zebracrossing";
const TURN_TRACE = "trace-of-the-turn";
const FOLLOW_UP_TRACE = "trace-of-the-follow-up";
const SEARCH_TRACE = "trace-of-the-search";
const FIRST_OUTPUT_MS = 300;
const NEVER_MS = 60_000;
const SETUP_TIMEOUT_MS = 60_000;
const SAMPLE_TIMEOUT_MS = 30_000;
const SAMPLE_POLL_MS = 200;
/** Keeps a fake tool running well past the first sample. */
const PARTIAL_OUTPUTS = Array<string>(100).fill("working");

let root: string;
let session: SessionId;
let stoppedSession: SessionId;
let perfLines: string[];
let records: PerfRecord[];
let piEnvironment: string;

beforeAll(async () => {
  root = await mkdtemp(join(tmpdir(), "pi-perf-records-"));
  const directories = { agentDir: join(root, "agent"), stateDir: join(root, "state") };
  const perfDir = join(root, "perf");
  const environmentFile = join(root, "pi-environment");
  await mkdir(directories.agentDir);
  await mkdir(join(root, "workspace"));
  const piCommand = ["sh", "-c", 'env > "$0"; exec "$@"', environmentFile, ...fakePiNativeCommand()];
  await startRecordingService({ ...directories, piCommand }, perfDir);

  const engine = await connectPi({ ...directories, piCommand });
  try {
    await playScenarios(engine);
  } finally {
    await engine.close();
    await stopService(directories.stateDir);
  }
  piEnvironment = await readFile(environmentFile, "utf8");
  perfLines = await rawLinesOf(perfDir);
  records = perfLines.map((line) => JSON.parse(line) as PerfRecord);
}, SETUP_TIMEOUT_MS);

afterAll(() => rm(root, { recursive: true, force: true }));

/** The service inherits this process's environment, which is as before once it runs. */
async function startRecordingService(service: Parameters<typeof startQuietService>[0], perfDir: string): Promise<void> {
  process.env.GIGACHAD_PERF_INSTANCE = "dev";
  process.env.GIGACHAD_PERF_DIR = perfDir;
  try {
    await startQuietService(service);
  } finally {
    delete process.env.GIGACHAD_PERF_INSTANCE;
    delete process.env.GIGACHAD_PERF_DIR;
  }
}

async function newSession(engine: Engine): Promise<SessionId> {
  const harness = "pi-bare" as HarnessId;
  return (await engine.createSession({ agent: EMPTY_AGENT, harness, model: MODEL, workspace: join(root, "workspace") })).id;
}

const messageOf = (text: string) => [{ type: "text" as const, text }];

async function playScenarios(engine: Engine): Promise<void> {
  session = await newSession(engine);
  const prompt = streamedText([SEARCHED_WORD, " answer"], { pauseMs: FIRST_OUTPUT_MS });
  await runWithTrace(TURN_TRACE, () => engine.send(session, { message: messageOf(prompt) }));
  const followUp = await runWithTrace(FOLLOW_UP_TRACE, () =>
    engine.send(session, { message: messageOf("and then"), delivery: "queue" }),
  );
  await engine.awaitTurn(followUp);
  const matches = await runWithTrace(SEARCH_TRACE, () => engine.search(SEARCHED_WORD));
  expect(matches).toHaveLength(1);

  stoppedSession = await newSession(engine);
  await engine.send(stoppedSession, { message: messageOf(streamedText(["never"], { pauseMs: NEVER_MS })) });
  await engine.interrupt(stoppedSession);
  await expect(engine.transcript("no-session" as SessionId)).rejects.toMatchObject({ code: "not_found" });
}

async function rawLinesOf(perfDir: string): Promise<string[]> {
  if (!existsSync(perfDir)) return [];
  const names = (await readdir(perfDir, { recursive: true })).filter((name) => name.endsWith(".jsonl"));
  const contents = await Promise.all(names.map((name) => readFile(join(perfDir, name), "utf8")));
  return contents.flatMap((content) => content.split("\n").filter(Boolean));
}

async function activityReached(engine: Engine, id: SessionId, kind: "tools" | "writing"): Promise<void> {
  for await (const event of engine.events({ session: id })) {
    if (event.type === "activity" && event.activity?.kind === kind) return;
  }
}

/** The agents of the first agents sample taken after now. */
async function nextSampledAgents(perfDir: string): Promise<unknown> {
  const since = new Date().toISOString();
  for (;;) {
    const written = (await rawLinesOf(perfDir)).map((line) => JSON.parse(line) as PerfRecord);
    const sample = written.find((record) => record.area === "sample.agents" && record.at > since);
    if (sample !== undefined) return sample.detail?.agents;
    await Bun.sleep(SAMPLE_POLL_MS);
  }
}

const phasesOf = (id: SessionId, trace?: string) =>
  records.filter((record) => record.detail?.thread === id && (trace === undefined || record.trace === trace));

test("a call's record has its method and the caller's trace", () => {
  const calls = records.filter((record) => record.area === "pi.call" && record.trace === TURN_TRACE);
  expect(calls).toEqual([expect.objectContaining({ name: "turns.send", outcome: "ok", ms: expect.any(Number) })]);
});

test("a call the service refuses is recorded as refused, one that waits for a turn not at all", () => {
  const calls = records.filter((record) => record.area === "pi.call");
  expect(calls.filter((call) => call.outcome !== "ok").map((call) => call.name)).toEqual(["sessions.transcript"]);
  expect(calls.find((call) => call.name === "sessions.transcript")?.outcome).toBe("refused");
  expect(calls.map((call) => call.name)).not.toContain("turns.await");
});

test("a turn records its phases once each in order with the thread id", () => {
  const phases = phasesOf(session, TURN_TRACE).map(({ area, name, outcome }) => `${area} ${name} ${outcome}`);
  expect(phases).toEqual([
    "session process_spawn ok",
    "session agent_ready ok",
    "session prompt_sent ok",
    "model.session first_output ok",
  ]);
});

test("a queued follow-up's phases carry the trace of its own send", () => {
  const phases = phasesOf(session, FOLLOW_UP_TRACE).map((record) => record.name);
  expect(phases).toEqual(["prompt_sent", "first_output"]);
});

test("the wait for the first output counts as model time only", () => {
  const [firstOutput] = phasesOf(session, TURN_TRACE).filter((record) => record.area === "model.session");
  expect(firstOutput?.ms).toBeGreaterThanOrEqual(FIRST_OUTPUT_MS * 0.9);
  const requests = records.filter((record) => record.area === "model.request" && record.trace === TURN_TRACE);
  expect(requests).toEqual([expect.objectContaining({ name: MODEL, outcome: "ok" })]);
});

test("a turn stopped before any output records the wait as cancelled", () => {
  const outputs = phasesOf(stoppedSession).filter((record) => record.name === "first_output");
  expect(outputs.map((record) => record.outcome)).toEqual(["cancelled"]);
});

test("a search records its phases without the searched text", () => {
  const phases = records.filter((record) => record.area === "search" && record.trace === SEARCH_TRACE);
  expect(phases.map(({ name, detail }) => ({ name, detail }))).toEqual([
    { name: "list", detail: { sessions: 1 } },
    { name: "scan", detail: { files: 1 } },
    { name: "parse", detail: { sessions: 1, matches: 1 } },
  ]);
  expect(perfLines.join("\n")).not.toContain(SEARCHED_WORD);
});

test(
  "an agents sample names the state of each session whose Pi process runs",
  async () => {
    const directories = { agentDir: join(root, "sampled-agent"), stateDir: join(root, "sampled-state") };
    const perfDir = join(root, "sampled-perf");
    await mkdir(directories.agentDir);
    const piCommand = fakePiNativeCommand();
    await startRecordingService({ ...directories, piCommand }, perfDir);
    const engine = await connectPi({ ...directories, piCommand });
    try {
      const [running, writing, idle, ended] = await Promise.all([1, 2, 3, 4].map(() => newSession(engine)));
      await engine.awaitTurn(await engine.send(ended!, { message: messageOf(reply("done")) }));
      // Its command line alone names the session's file, and so its id
      execFileSync("pkill", ["-f", ended!]);
      await engine.awaitTurn(await engine.send(idle!, { message: messageOf(reply("done")) }));
      const call = toolCall({ name: "bash", input: { command: "make" }, output: "", partialOutputs: PARTIAL_OUTPUTS });
      await engine.send(running!, { message: messageOf(fakePiPrompt(call)) });
      const heldText = streamedText(["half", "done"], { pauseMs: 0, heldBy: join(root, "never-released") });
      await engine.send(writing!, { message: messageOf(heldText) });
      await activityReached(engine, running!, "tools");
      await activityReached(engine, writing!, "writing");

      const agents = await nextSampledAgents(perfDir);

      expect(agents).toHaveLength(3);
      expect(agents).toEqual(
        expect.arrayContaining([
          { id: running, state: "tools" },
          { id: writing, state: "writing" },
          { id: idle, state: "idle" },
        ]),
      );
    } finally {
      await engine.close();
      await stopService(directories.stateDir);
    }
  },
  SAMPLE_TIMEOUT_MS,
);

test("a Pi process does not see the instance variable", () => {
  expect(piEnvironment).toContain("GIGACHAD_PERF_DIR=");
  expect(piEnvironment).not.toContain("GIGACHAD_PERF_INSTANCE");
});
