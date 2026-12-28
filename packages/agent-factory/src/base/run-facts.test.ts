/** The run-facts store (`run-facts.ts`): what is written comes back by wave and over all waves; each test has its own factory home. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { appendFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { readToolFailures } from "../agents/tool-failures.ts";
import type { MachineUsage } from "../answers.ts";
import { machineName, readRunFacts, recordRunFact, type PromptPart, type RunFactInput } from "./run-facts.ts";

let agentDir: string;
let savedAgentDir: string | undefined;

beforeEach(() => {
  savedAgentDir = process.env.PI_CODING_AGENT_DIR;
  agentDir = mkdtempSync(join(tmpdir(), "run-facts-"));
  process.env.PI_CODING_AGENT_DIR = agentDir;
});

afterEach(() => {
  process.env.PI_CODING_AGENT_DIR = savedAgentDir;
  rmSync(agentDir, { recursive: true, force: true });
});

const WAVE = "wave-a";
const OTHER_WAVE = "wave-b";
const PLAN = "plan-a";
const SESSION = "session-1";

const launch = (at: string, wave: string, session: string, parts: PromptPart[]): RunFactInput => ({
  fact: "launch", at, agent: `coder:${session}`, role: "coder", wave, plan: PLAN, model: "m", provider: "p", session, tier: "big", thinking: "high", release: "abc", parts,
});

const waveFacts = (wave: string): RunFactInput[] => [
  { fact: "wave", at: "2026-01-01T00:00:00Z", wave, plan: PLAN, repo: "/repo", base: "main" },
  { fact: "span", wave, kind: "agent", agent: "coder:x", startedAt: "2026-01-01T00:01:00Z", endedAt: "2026-01-01T00:02:00Z" },
  { fact: "gate", kind: "task", wave, plan: PLAN, task: "t", queuedAt: "2026-01-01T00:01:00Z", startedAt: "2026-01-01T00:01:01Z", endedAt: "2026-01-01T00:01:09Z", steps: [{ name: "types", durationMs: 8000, exit: 0 }], passed: true, tests: { run: 3, failed: 0 }, flaky: [] },
  { fact: "provider_event", at: "2026-01-01T00:01:30Z", agent: "coder:x", role: "coder", wave, plan: PLAN, model: "m", provider: "p", kind: "rate_limit", message: "429", latencyMs: null },
];

test("each fact comes back by its wave and with all, the plan's spec inputs with its wave", async () => {
  const specInputs: RunFactInput = { fact: "spec_inputs", plan: PLAN, at: "2026-01-01T00:00:00Z", repo: { sourceFiles: 2, sourceChars: 10, map: { unexplored: 1, stale: 0, check: 0, current: 1 } }, specifications: [{ id: "s1", requirements: 2, textChars: 40, estimate: null }] };
  const facts = [...waveFacts(WAVE), ...waveFacts(OTHER_WAVE), specInputs, launch("2026-01-01T00:00:10Z", WAVE, SESSION, [])];
  for (const fact of facts) await recordRunFact(fact);
  await recordRunFact({ fact: "context_change", at: "2026-01-01T00:05:00Z", session: SESSION, tool: "prune", beforeTokens: 100, afterTokens: 40 });

  const byWave = await readRunFacts({ wave: WAVE });
  expect(byWave.coveredWaves).toEqual([WAVE]);
  for (const list of [byWave.spans, byWave.gates, byWave.providerEvents, byWave.waves, byWave.launches]) {
    expect(list.map((fact) => fact.wave)).toEqual([WAVE]);
  }
  expect(byWave.specInputs.map((inputs) => inputs.plan)).toEqual([PLAN]);
  expect(byWave.contextChanges.map((change) => change.session)).toEqual([SESSION]);

  const all = await readRunFacts("all");
  expect(all.coveredWaves.sort()).toEqual([WAVE, OTHER_WAVE]);
  expect([all.spans, all.gates, all.providerEvents, all.waves].map((list) => list.length)).toEqual([2, 2, 2, 2]);
  expect([all.launches, all.specInputs, all.contextChanges].map((list) => list.length)).toEqual([1, 1, 1]);
});

test("spec inputs of a plan id with a slash come back with all and with its wave", async () => {
  const slashPlan = "repo/plan-a";
  await recordRunFact({ fact: "wave", at: "2026-01-01T00:00:00Z", wave: WAVE, plan: slashPlan, repo: "/repo", base: "main" });
  await recordRunFact({ fact: "spec_inputs", plan: slashPlan, at: "2026-01-01T00:00:00Z", repo: { sourceFiles: 1, sourceChars: 1, map: { unexplored: 0, stale: 0, check: 0, current: 1 } }, specifications: [] });

  expect((await readRunFacts("all")).specInputs.map((inputs) => inputs.plan)).toEqual([slashPlan]);
  expect((await readRunFacts({ wave: WAVE })).specInputs.map((inputs) => inputs.plan)).toEqual([slashPlan]);
});

test("a slot_wait span keeps its folders; a span line without the field reads as before", async () => {
  const span = { wave: WAVE, kind: "slot_wait" as const, agent: "reviewer:x", startedAt: "2026-01-01T00:01:00Z", endedAt: "2026-01-01T00:02:00Z" };
  const readingSpan = { ...span, folders: { inUse: 3, cap: 20 } };
  await recordRunFact({ fact: "span", ...readingSpan });
  await recordRunFact({ fact: "span", ...span });

  const machine = machineName();
  expect((await readRunFacts({ wave: WAVE })).spans).toStrictEqual([{ ...readingSpan, machine }, { ...span, machine }]);
});

test("a recorded orchestrator turn is read back for its wave and over all waves", async () => {
  const turn = {
    at: "2026-01-01T00:00:00Z", endedAt: "2026-01-01T00:01:00Z", wave: WAVE, plan: PLAN, session: SESSION,
    reason: "task_blocked" as const, outcome: "settled" as const, usage: { input: 1, output: 2, cacheRead: 3, cacheWrite: 4, cost: 0.5 }, acted: true,
  };
  await recordRunFact({ fact: "orchestrator_turn", ...turn });

  const recorded = [{ ...turn, machine: machineName() }];
  expect((await readRunFacts({ wave: WAVE })).orchestratorTurns).toStrictEqual(recorded);
  expect((await readRunFacts("all")).orchestratorTurns).toStrictEqual(recorded);
});

test("an empty store answers empty lists", async () => {
  const empty = { coveredWaves: [], launches: [], spans: [], gates: [], providerEvents: [], specInputs: [], waves: [], contextChanges: [], orchestratorTurns: [], handOvers: [], commands: [], agentReadings: [], machineSamples: [] };
  expect(await readRunFacts("all")).toEqual(empty);
  expect(await readRunFacts({ wave: WAVE })).toEqual(empty);
});

test("launch parts and prices join the latest launch of their session, chars summed per kind", async () => {
  await recordRunFact(launch("2026-01-01T00:00:00Z", WAVE, SESSION, [{ name: "role", kind: "systemPrompt", chars: 4 }]));
  await recordRunFact(launch("2026-01-01T01:00:00Z", WAVE, SESSION, [{ name: "role", kind: "systemPrompt", chars: 2 }, { name: "brief", kind: "brief", chars: 3 }]));
  await recordRunFact({ fact: "launch_parts", session: SESSION, at: "2026-01-01T01:00:05Z", parts: [{ name: "first", kind: "brief", chars: 5 }, { name: "map", kind: "map", chars: 1 }] });
  const prices = { input: 3, output: 15, cacheRead: 0.3, cacheWrite: 3.75 };
  await recordRunFact({ fact: "prices", session: SESSION, at: "2026-01-01T01:00:06Z", prices });

  const [first, latest] = (await readRunFacts({ wave: WAVE })).launches;
  expect(first.prices).toBeNull();
  expect(first.chars).toEqual({ systemPrompt: 4, brief: 0, map: 0, contracts: 0, other: 0 });
  expect(latest.prices).toEqual(prices);
  expect(latest.parts.map((part) => part.name)).toEqual(["role", "brief", "first", "map"]);
  expect(latest.chars).toEqual({ systemPrompt: 2, brief: 8, map: 1, contracts: 0, other: 0 });
});

const usage = (cpuUserMs: number): MachineUsage => ({ cpuUserMs, cpuSystemMs: 1, cpuStalledMs: null, memoryPeakBytes: 1024, pidsPeak: 2 });
const reading = (at: string, session: string, cpuUserMs: number): RunFactInput => ({ fact: "agent_usage", at, session, usage: usage(cpuUserMs) });
const command = (wave: string | null, name: string): RunFactInput => ({
  fact: "command", wave, plan: null, task: null, agent: null, use: "check", command: name, booking: null,
  startedAt: "2026-01-01T00:01:00.000Z", endedAt: "2026-01-01T00:02:00.000Z", exit: 0, limited: true, usage: usage(5),
});
const sample = (at: string): RunFactInput => ({ fact: "machine_sample", at, cpuStalledShare: 0.5, memoryStalledShare: null, memoryAvailableBytes: 1024, heavy: { cpuStalledShare: null, commands: 1 }, agents: null, recorderCpuMs: 3 });
const factFile = (...path: string[]) => join(agentDir, "factory", "run-facts", ...path);

test("commands, agent readings and samples come back, and no file the release before reads holds one", async () => {
  await recordRunFact(waveFacts(WAVE)[0]);
  await recordRunFact(launch("2026-01-01T00:00:00.000Z", WAVE, SESSION, []));
  const machineFacts = [command(WAVE, "types"), command(null, "probe"), reading("2026-01-01T00:01:00.000Z", SESSION, 7), reading("2026-01-01T00:01:00.000Z", "never-launched", 8), sample("2026-01-01T00:01:00.000Z")];
  for (const fact of machineFacts) await recordRunFact(fact);

  const samples = { from: "2026-01-01T00:00:00.000Z", to: "2026-01-02T00:00:00.000Z" };
  const byWave = await readRunFacts({ wave: WAVE }, { samples });
  const { fact: _command, ...waveCommand } = command(WAVE, "types");
  expect(byWave.commands).toEqual([{ ...waveCommand, machine: machineName() }] as typeof byWave.commands);
  expect(byWave.agentReadings).toEqual([{ at: "2026-01-01T00:01:00.000Z", session: SESSION, machine: machineName(), usage: usage(7) }]);
  const { fact: _sample, ...machineSample } = sample("2026-01-01T00:01:00.000Z");
  expect(byWave.machineSamples).toEqual([{ ...machineSample, machine: machineName() }] as typeof byWave.machineSamples);
  const all = await readRunFacts("all", { samples });
  expect([all.commands.map((fact) => fact.command), all.agentReadings.length, all.machineSamples.length]).toEqual([["types", "probe"], 2, 1]);

  const kindsBefore = readFileSync(factFile("waves", `${WAVE}.jsonl`), "utf8").trim().split("\n").map((stored) => JSON.parse(stored).fact);
  expect(kindsBefore).toEqual(["wave", "launch"]);
  expect([existsSync(factFile("unscoped.jsonl")), existsSync(factFile("plans"))]).toEqual([false, false]);
});

test("a line of an unknown kind is skipped, the facts around it are read", async () => {
  const [wave, span] = waveFacts(WAVE);
  await recordRunFact(wave);
  appendFileSync(factFile("waves", `${WAVE}.jsonl`), `${JSON.stringify({ fact: "from_a_later_release", at: "2026-01-01T00:00:30Z" })}\n`);
  await recordRunFact(span);
  const facts = await readRunFacts({ wave: WAVE });
  expect([facts.coveredWaves, facts.spans.length]).toEqual([[WAVE], 1]);
});

test("a fact is stored with this machine's name; a line without one reads as unknown", async () => {
  const [, span] = waveFacts(WAVE);
  await recordRunFact(span);
  appendFileSync(factFile("waves", `${WAVE}.jsonl`), `${JSON.stringify(span)}\n`);
  const { spans } = await readRunFacts({ wave: WAVE });
  expect(spans.map((stored) => stored.machine)).toEqual([machineName(), undefined]);
});

test("each launch of a session gets its own last reading, a launch without one null", async () => {
  await recordRunFact(launch("2026-01-01T00:00:00.000Z", WAVE, SESSION, []));
  await recordRunFact(launch("2026-01-01T01:00:00.000Z", WAVE, SESSION, []));
  await recordRunFact(launch("2026-01-01T01:00:00.000Z", WAVE, "session-2", []));
  await recordRunFact(reading("2026-01-01T00:20:00.000Z", SESSION, 20));
  await recordRunFact(reading("2026-01-01T00:10:00.000Z", SESSION, 10));
  await recordRunFact(reading("2026-01-01T01:10:00.000Z", SESSION, 3));
  await recordRunFact(reading("2026-01-01T01:20:00.000Z", SESSION, 4));

  const facts = await readRunFacts({ wave: WAVE });
  expect(facts.launches.map((stored) => stored.usage)).toEqual([usage(20), usage(4), null]);
  expect(facts.agentReadings.map((stored) => stored.usage.cpuUserMs)).toEqual([10, 20, 3, 4]);
});

test("samples are answered inside the asked window only, and none without one", async () => {
  const times = ["2026-01-01T23:59:59.000Z", "2026-01-02T00:00:00.000Z", "2026-01-03T12:00:00.000Z", "2026-01-04T00:00:00.000Z", "2026-01-05T00:00:00.000Z"];
  for (const at of times) await recordRunFact(sample(at));
  const asked = await readRunFacts({ wave: WAVE }, { samples: { from: times[1], to: times[3] } });
  expect(asked.machineSamples.map((stored) => stored.at)).toEqual([times[1], times[2]]);
  expect((await readRunFacts("all")).machineSamples).toEqual([]);
});

test("facts written before, with text hashes and merge lines, are still read", async () => {
  const hash = "0".repeat(64);
  const at = "2026-01-01T00:00:00Z";
  const stored = [
    { fact: "wave", at, wave: WAVE, plan: PLAN, repo: "/repo", base: "main", factoryYaml: hash },
    { fact: "launch", at, agent: "coder:x", role: "coder", wave: WAVE, plan: PLAN, session: SESSION, parts: [{ name: "role", kind: "systemPrompt", hash, chars: 4 }] },
    { fact: "launch_parts", at, session: SESSION, parts: [{ name: "first", kind: "brief", hash, chars: 5 }] },
    { fact: "merge", at, wave: WAVE, plan: PLAN, task: "t", taskId: "id", commit: "c0ffee", files: [{ path: "a.ts", added: 1, removed: null }] },
  ];
  mkdirSync(factFile("waves"), { recursive: true });
  mkdirSync(factFile("sessions"));
  writeFileSync(factFile("sessions", SESSION), WAVE);
  writeFileSync(factFile("waves", `${WAVE}.jsonl`), stored.map((line) => `${JSON.stringify(line)}\n`).join(""));

  const facts = await readRunFacts({ wave: WAVE });
  expect(facts.coveredWaves).toEqual([WAVE]);
  expect(facts.launches.map((read) => read.chars)).toEqual([{ systemPrompt: 4, brief: 5, map: 0, contracts: 0, other: 0 }]);
});

test("a write that cannot be stored does not throw and is a tool failure of the factory", async () => {
  mkdirSync(join(agentDir, "factory"), { recursive: true });
  writeFileSync(join(agentDir, "factory", "run-facts"), "not a folder");
  await recordRunFact(waveFacts(WAVE)[1]);
  const failures = await readToolFailures(null);
  expect(failures.map((failure) => [failure.role, failure.tool, failure.action])).toEqual([["factory", "run-facts", "span"]]);
});
