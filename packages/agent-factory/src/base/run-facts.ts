/**
 * The recorded run facts (contract run-facts): their types and enumerations, the one writer (`recordRunFact`,
 * `storeText`) and the one reader (`readRunFacts`, `readRecentCommands`, `readCommands`, `readPromptText`); also the tool-failure log's record and location,
 * which `agents/tool-failures.ts` builds on, so a failed write here can land in it.
 * - Store under `<factoryHome()>/run-facts/`, outside every session folder: `waves/<wave>.jsonl` (a wave's facts),
 *   `plans/<plan>.jsonl` (spec inputs), `unscoped.jsonl` (facts of no wave), `sessions/<session>` (the wave of a
 *   session's launch), `texts/<sha256>` (each text once), `machine/` (what commands, agents and the machine cost)
 * - `machine/` holds the kinds `command` and `agent_usage` (`waves/<wave>.jsonl`, `unscoped.jsonl`) and
 *   `machine_sample` (`samples/<UTC day>.jsonl`): the release before throws on a kind it does not know, so after a
 *   rollback it must never meet one in the files it reads
 * - Every fact is stamped with the machine it was written on; a line without `machine` reads as unknown
 * - Session-keyed facts (`launch_parts`, `prices`, `context_change`, `agent_usage`) go to the wave of the session's recorded launch,
 *   so a `{ wave }` read parses one wave file and one plan file; a session not launched yet goes to `unscoped.jsonl`
 *   and never joins: the writers must record `launch` before the agent process starts
 * - Append only: one line is one `appendFile` call with O_APPEND, so concurrent processes never interleave a line
 * - Writes never throw: a failure becomes a tool failure of the factory (`by` "factory") and the caller goes on
 */
import { createHash } from "node:crypto";
import { mkdir, readdir, readFile, appendFile, stat } from "node:fs/promises";
import { hostname } from "node:os";
import { dirname, join } from "node:path";
import { line, Log, record, text } from "memory-store";
import { CONTEXT_PART_KINDS, TASK_ROLES, type AgentType, type CommandFact, type ContextPartKind, type GateKind, type MachineSample, type MachineUsage, type MapCoverage, type ProviderEventKind, type Tier, type Usage, type UsageSubject, type WakeReason } from "../answers.ts";
import { factoryHome } from "./home.ts";
import { memoryStoreRoot } from "./store.ts";
import { errorText, ifMissing, jsonLines, readJsonl, writeAtomic } from "./util.ts";

/** agent: launch to exit; slot_wait: before a launch; review_wait: a round before its reviewer; answer_wait: on a question; landing: a wave's landing, gates excluded. */
export type SpanKind = "agent" | "slot_wait" | "review_wait" | "answer_wait" | "landing";

/** `machine`: `machineName` where the fact was written; absent: unknown, recorded before machines were named. */
type OnMachine = { machine?: string };

export type PromptPart = { name: string; kind: ContextPartKind; hash: string; chars: number };
export type TokenPrices = { input: number; output: number; cacheRead: number; cacheWrite: number };

export type LaunchFact = OnMachine & {
  at: string; agent: string; role: AgentType; wave: string | null; plan: string | null; model: string | null; provider: string | null; chars: Record<ContextPartKind, number>;
  session: string;
  tier: Tier | null; thinking: string | null;
  release: string | null;
  parts: PromptPart[];
  prices: TokenPrices | null;
  /** Its last `agent_usage` reading; null without one. */
  usage: MachineUsage | null;
};

/**
 * What an agent's processes used from the start of this launch of `session` until `at`; a later reading replaces it.
 * `firstRequestMs`: from the launch to the agent's first model request; null while it made none, absent in older readings.
 */
export type AgentReading = { at: string; session: string; machine: string; usage: MachineUsage; firstRequestMs?: number | null };

export type RuntimeSpan = OnMachine & {
  wave: string; kind: SpanKind; agent: string | null; startedAt: string; endedAt: string;
  /** On the `slot_wait` of a reading role: the reading folders in use (its own included) and the cap when it got its folder. */
  folders?: { inUse: number; cap: number };
};

export type GateFact = OnMachine & {
  kind: GateKind; wave: string | null; plan: string | null; task: string | null;
  queuedAt: string; startedAt: string; endedAt: string;
  steps: { name: string; durationMs: number; exit: number }[];
  passed: boolean;
  tests: { run: number; failed: number } | null;
  flaky: string[];
  /**
   * On a `merge_batch`: how many merges it tested together. A batch with `task` null and `wave` or `plan` set ran full
   * suites (a wave's or plan's landing), every other one task checks.
   */
  merges?: number;
};

export type ProviderEvent = OnMachine & { at: string; agent: string; role: AgentType; wave: string | null; plan: string | null; model: string | null; provider: string | null; kind: ProviderEventKind; message: string; latencyMs: number | null };

/** One launched turn of a wave's orchestrator, its changelog entry included. */
export type OrchestratorTurnFact = OnMachine & {
  /** When the turn was launched. */
  at: string;
  endedAt: string;
  wave: string; plan: string | null;
  session: string;
  reason: WakeReason;
  outcome: "settled" | "failed" | "cut_short";
  /** Of this turn alone, its cost included; null: unknown. */
  usage: Usage | null;
  /** Whether the turn changed or told something; null: its calls are unknown. */
  acted: boolean | null;
};

/** How one opened turn's hand-over ended (contract hand-over-build). */
export type HandOverFact = OnMachine & {
  /** When the opened turn ended. */
  at: string;
  agent: string; role: AgentType; wave: string | null; plan: string | null; session: string;
  path: "text" | "tool";
  expect: "required" | "optional";
  outcome: "accepted" | "missing" | "refused";
  /** It was required and missing at the turn's end, before it was asked for again. */
  wasMissing: boolean;
  /** Calls or answers that did not fit the schema. */
  malformed: number;
  /** Those that fitted it and failed a check or could not be applied. */
  refused: number;
};

export type PlanSpecInputs = OnMachine & {
  plan: string; at: string;
  repo: { sourceFiles: number; sourceChars: number; map: MapCoverage };
  specifications: { id: string; requirements: number; textChars: number; estimate: string | null }[];
};

export type MergeFact = OnMachine & { at: string; wave: string | null; plan: string | null; task: string; taskId: string; commit: string; files: { path: string; added: number | null; removed: number | null }[] };
export type WaveFact = OnMachine & { at: string; wave: string; plan: string | null; repo: string; base: string; factoryYaml: string | null };
export type ContextChange = OnMachine & { at: string; session: string; tool: string; beforeTokens: number | null; afterTokens: number | null };

export type RunFacts = {
  coveredWaves: string[];
  launches: LaunchFact[];
  spans: RuntimeSpan[];
  gates: GateFact[];
  providerEvents: ProviderEvent[];
  specInputs: PlanSpecInputs[];
  merges: MergeFact[];
  waves: WaveFact[];
  contextChanges: ContextChange[];
  /** In the order recorded. */
  orchestratorTurns: OrchestratorTurnFact[];
  handOvers: HandOverFact[];
  commands: CommandFact[];
  /** Every reading of the scope, oldest first. */
  agentReadings: AgentReading[];
  /** The samples of the asked window, whatever the scope; empty when none was asked. */
  machineSamples: MachineSample[];
};

/** ISO times; `from` belongs to it, `to` does not. */
export type TimeWindow = { from: string; to: string };

/** A part of an agent's first context as its writer has it; the store keeps its text once by hash. */
export type PromptPartInput = { name: string; kind: ContextPartKind; text: string };
type LaunchParts = { session: string; at: string; parts: PromptPartInput[] };
type SessionPrices = { session: string; at: string; prices: TokenPrices };

/** One fact to record; `fact` names its kind (the facts' own `kind` fields are taken), `machine` defaults to this one. */
export type RunFactInput = OnMachine & (
  | ({ fact: "launch" } & Omit<LaunchFact, "chars" | "parts" | "prices" | "usage"> & { parts: PromptPartInput[] })
  | ({ fact: "launch_parts" } & LaunchParts)
  | ({ fact: "prices" } & SessionPrices)
  | ({ fact: "span" } & RuntimeSpan)
  | ({ fact: "gate" } & GateFact)
  | ({ fact: "provider_event" } & ProviderEvent)
  | ({ fact: "merge" } & MergeFact)
  | ({ fact: "wave" } & WaveFact)
  | ({ fact: "spec_inputs" } & PlanSpecInputs)
  | ({ fact: "context_change" } & ContextChange)
  | ({ fact: "orchestrator_turn" } & OrchestratorTurnFact)
  | ({ fact: "hand_over" } & HandOverFact)
  | ({ fact: "command" } & Omit<CommandFact, "machine">)
  | ({ fact: "agent_usage" } & Omit<AgentReading, "machine">)
  | ({ fact: "machine_sample" } & Omit<MachineSample, "machine">)
);

/** A fact as one stored line: part texts replaced by their hashes. */
type StoredLaunch = { fact: "launch" } & Omit<LaunchFact, "chars" | "prices" | "usage">;
type StoredFact =
  | StoredLaunch
  | ({ fact: "launch_parts"; session: string; at: string; parts: PromptPart[] })
  | Exclude<RunFactInput, { fact: "launch" | "launch_parts" }>;

const factsDir = () => join(factoryHome(), "run-facts");
const machineDir = () => join(factsDir(), "machine");
const samplesDir = () => join(machineDir(), "samples");
/** The file in `dir` (`factsDir` or `machineDir`) of the wave's facts, or with null of the facts of no wave. */
const scopeFile = (dir: string, wave: string | null) => (wave === null ? join(dir, "unscoped.jsonl") : join(dir, "waves", `${wave}.jsonl`));
const planFile = (plan: string) => join(factsDir(), "plans", `${plan}.jsonl`);
const sessionWaveFile = (session: string) => join(factsDir(), "sessions", session);
const textFile = (hash: string) => join(factsDir(), "texts", hash);
const utcDay = (at: string) => new Date(at).toISOString().slice(0, "YYYY-MM-DD".length);

/** The name of this machine on every fact it writes. */
export function machineName(): string {
  return hostname();
}

// The tool-failure log (its reader and the agents' recorder are agents/tool-failures.ts)

const TOOL_FAILURE_LOG = "tool-failures.jsonl";

const toolFailureRecord = record("tool-failure", {
  describe: "A tool call of an agent that ended in an error",
  fields: { tool: line({ required: true }), action: line(), error: text({ required: true }), agent: line() },
});

/** The tool failures of the plan store `store`, or with null of the factory home. */
export function toolFailureLog(store: string | null) {
  return new Log(toolFailureRecord, store === null ? join(factoryHome(), TOOL_FAILURE_LOG) : join(memoryStoreRoot(), store, "run", TOOL_FAILURE_LOG), {});
}

export async function appendToolFailure(store: string | null, failure: { tool: string; action: string; error: string; agent: string }, by: string): Promise<void> {
  const log = toolFailureLog(store);
  await mkdir(dirname(log.file), { recursive: true });
  await log.add(failure, by);
}

async function logFailedWrite(action: string, error: unknown): Promise<void> {
  try {
    await appendToolFailure(null, { tool: "run-facts", action, error: errorText(error), agent: "" }, "factory");
  } catch (logError) {
    console.error("factory: recording a run fact failed", error, logError);
  }
}

// Writing

async function appendLine(file: string, value: unknown): Promise<void> {
  await mkdir(dirname(file), { recursive: true });
  await appendFile(file, `${JSON.stringify(value)}\n`);
}

const sha256 = (value: string) => createHash("sha256").update(value).digest("hex");

async function writeText(value: string): Promise<string> {
  const hash = sha256(value);
  const file = textFile(hash);
  if ((await ifMissing(readFile(file, "utf8"), null)) !== null) return hash;
  await mkdir(dirname(file), { recursive: true });
  await writeAtomic(file, value);
  return hash;
}

/** Stores `value` once per sha256 hash and answers the hash; a failed write is logged, the hash still answered. */
export async function storeText(value: string): Promise<string> {
  try {
    return await writeText(value);
  } catch (error) {
    await logFailedWrite("storeText", error);
    return sha256(value);
  }
}

export async function readPromptText(hash: string): Promise<string | null> {
  return ifMissing(readFile(textFile(hash), "utf8"), null);
}

async function storedParts(parts: PromptPartInput[]): Promise<PromptPart[]> {
  return Promise.all(parts.map(async (part) => ({ name: part.name, kind: part.kind, hash: await writeText(part.text), chars: part.text.length })));
}

/** The wave of the session's recorded launch; null: launched for no wave, or not yet. */
async function sessionWave(session: string): Promise<string | null> {
  return ifMissing(readFile(sessionWaveFile(session), "utf8"), null);
}

/** Whom the last recorded launch of `session` works for, its task by id; null: no factory agent. */
export async function launchedSubject(session: string): Promise<UsageSubject | null> {
  const facts = await readJsonl<StoredFact>(scopeFile(factsDir(), await sessionWave(session)));
  const launches = facts.filter((stored) => stored.fact === "launch");
  const launch = launches.findLast((stored) => stored.session === session);
  if (launch === undefined) return null;
  const { wave, plan, agent, role } = launch;
  const isTaskAgent = TASK_ROLES.some((taskRole) => taskRole === role);
  return { wave, plan, task: isTaskAgent ? agent.slice(`${role}:`.length) : null, agent };
}

async function storeFact(input: RunFactInput): Promise<void> {
  switch (input.fact) {
    case "launch": {
      const stored: StoredLaunch = { ...input, parts: await storedParts(input.parts) };
      if (input.wave !== null) {
        await mkdir(dirname(sessionWaveFile(input.session)), { recursive: true });
        await writeAtomic(sessionWaveFile(input.session), input.wave);
      }
      return appendLine(scopeFile(factsDir(), input.wave), stored);
    }
    case "launch_parts":
      return appendLine(scopeFile(factsDir(), await sessionWave(input.session)), { ...input, parts: await storedParts(input.parts) });
    case "prices":
    case "context_change":
      return appendLine(scopeFile(factsDir(), await sessionWave(input.session)), input);
    case "spec_inputs":
      return appendLine(planFile(input.plan), input);
    case "command":
      return appendLine(scopeFile(machineDir(), input.wave), input);
    case "agent_usage":
      return appendLine(scopeFile(machineDir(), await sessionWave(input.session)), input);
    case "machine_sample":
      return appendLine(join(samplesDir(), `${utcDay(input.at)}.jsonl`), input);
    default:
      return appendLine(scopeFile(factsDir(), input.wave), input);
  }
}

/** Appends one fact; never throws: a failed write is a tool failure of the factory and the caller goes on. */
export async function recordRunFact(input: RunFactInput): Promise<void> {
  try {
    await storeFact({ ...input, machine: input.machine ?? machineName() });
  } catch (error) {
    await logFailedWrite(input.fact, error);
  }
}

// Reading

async function readDirLines(dir: string): Promise<StoredFact[]> {
  // recursive: plan ids contain a slash, so their files sit in subfolders
  const names = (await ifMissing(readdir(dir, { recursive: true }), [] as string[])).filter((name) => name.endsWith(".jsonl")).sort();
  const files = await Promise.all(names.map((name) => readJsonl<StoredFact>(join(dir, name))));
  return files.flat();
}

function charsByKind(parts: PromptPart[]): Record<ContextPartKind, number> {
  const chars = Object.fromEntries(CONTEXT_PART_KINDS.map((kind) => [kind, 0])) as Record<ContextPartKind, number>;
  for (const part of parts) chars[part.kind] += part.chars;
  return chars;
}

/** The latest launch of `session` at or before `at`. */
function launchAt(launchesBySession: Map<string, LaunchFact[]>, session: string, at: string): LaunchFact | undefined {
  return (launchesBySession.get(session) ?? []).filter((launch) => launch.at <= at).at(-1);
}

function foldFacts(lines: StoredFact[]): RunFacts {
  const facts: RunFacts = { coveredWaves: [], launches: [], spans: [], gates: [], providerEvents: [], specInputs: [], merges: [], waves: [], contextChanges: [], orchestratorTurns: [], handOvers: [], commands: [], agentReadings: [], machineSamples: [] };
  const sessionAdditions: (({ fact: "launch_parts"; session: string; at: string; parts: PromptPart[] }) | ({ fact: "prices" } & SessionPrices))[] = [];
  for (const stored of lines) {
    const { fact: kind, ...fact } = stored;
    switch (stored.fact) {
      case "launch": facts.launches.push({ ...(fact as Omit<StoredLaunch, "fact">), parts: [...stored.parts], prices: null, usage: null, chars: charsByKind([]) }); break;
      case "launch_parts": case "prices": sessionAdditions.push(stored); break;
      case "span": facts.spans.push(fact as RuntimeSpan); break;
      case "gate": facts.gates.push(fact as GateFact); break;
      case "provider_event": facts.providerEvents.push(fact as ProviderEvent); break;
      case "merge": facts.merges.push(fact as MergeFact); break;
      case "wave": facts.waves.push(fact as WaveFact); break;
      case "spec_inputs": facts.specInputs.push(fact as PlanSpecInputs); break;
      case "context_change": facts.contextChanges.push(fact as ContextChange); break;
      case "orchestrator_turn": facts.orchestratorTurns.push(fact as OrchestratorTurnFact); break;
      case "hand_over": facts.handOvers.push(fact as HandOverFact); break;
      case "command": facts.commands.push(fact as CommandFact); break;
      case "agent_usage": facts.agentReadings.push(fact as AgentReading); break;
      case "machine_sample": facts.machineSamples.push(fact as MachineSample); break;
      // A kind of a newer release, read after a rollback.
      default: break;
    }
  }
  const byAt = <T extends { at: string }>(a: T, b: T) => a.at.localeCompare(b.at);
  const launchesBySession = Map.groupBy([...facts.launches].sort(byAt), (launch) => launch.session);
  for (const addition of sessionAdditions.sort(byAt)) {
    const launch = launchAt(launchesBySession, addition.session, addition.at);
    if (launch === undefined) continue;
    if (addition.fact === "prices") launch.prices = addition.prices;
    else launch.parts.push(...addition.parts);
  }
  for (const reading of facts.agentReadings.sort(byAt)) {
    const launch = launchAt(launchesBySession, reading.session, reading.at);
    if (launch !== undefined) launch.usage = reading.usage;
  }
  for (const launch of facts.launches) launch.chars = charsByKind(launch.parts);
  facts.coveredWaves = facts.waves.map((wave) => wave.wave);
  return facts;
}

/** The machine samples of `window`, from the day files it touches. */
async function readSamples(window: TimeWindow): Promise<StoredFact[]> {
  const [firstDay, lastDay] = [utcDay(window.from), utcDay(window.to)];
  const days = (await ifMissing(readdir(samplesDir()), [] as string[])).map((name) => name.replace(/\.jsonl$/, "")).sort();
  const touchedDays = days.filter((day) => day >= firstDay && day <= lastDay);
  const lines = await Promise.all(touchedDays.map((day) => readJsonl<StoredFact>(join(samplesDir(), `${day}.jsonl`))));
  const [fromMs, toMs] = [Date.parse(window.from), Date.parse(window.to)];
  return lines.flat().filter((sample) => sample.fact === "machine_sample" && Date.parse(sample.at) >= fromMs && Date.parse(sample.at) < toMs);
}

/** How much of the end of one file `readRecentCommands` and `readCommands` read: some thousand facts. */
const RECENT_TAIL_BYTES = 2 * 1024 * 1024;

/** The commands of all scopes that ended since `sinceMs`, read only from the ends of the files written since then. */
export async function readRecentCommands(sinceMs: number): Promise<CommandFact[]> {
  const waveFiles = await ifMissing(readdir(join(machineDir(), "waves")), [] as string[]);
  const paths = [scopeFile(machineDir(), null), ...waveFiles.map((name) => join(machineDir(), "waves", name))];
  const lines = await Promise.all(paths.map((path) => readRecentLines(path, sinceMs)));
  return foldFacts(lines.flat()).commands.filter((command) => Date.parse(command.endedAt) >= sinceMs);
}

/** The recorded commands of wave `wave`, null: of the work outside waves. Empty without a record. */
export async function readCommands(wave: string | null): Promise<CommandFact[]> {
  return foldFacts(await readRecentLines(scopeFile(machineDir(), wave), 0)).commands;
}

/** The facts at the end of the file at `path`; none when it was last written before `sinceMs`. */
async function readRecentLines(path: string, sinceMs: number): Promise<StoredFact[]> {
  const file = await ifMissing(stat(path), null);
  if (file === null || file.mtimeMs < sinceMs) return [];
  // A line the cut tears is skipped by `jsonLines`.
  const tail = Bun.file(path).slice(Math.max(0, file.size - RECENT_TAIL_BYTES));
  return jsonLines<StoredFact>(await tail.text());
}

/**
 * The recorded facts of one wave (plus the spec inputs of the plan its `wave` fact names, and its sessions' context
 * changes) or of every wave, with the machine samples of `options.samples`.
 * An empty store answers empty lists; a record file that exists but cannot be read throws.
 */
export async function readRunFacts(scope: { wave: string } | "all", options: { samples?: TimeWindow } = {}): Promise<RunFacts> {
  const samples = options.samples === undefined ? [] : await readSamples(options.samples);
  if (scope === "all") {
    const lines = await Promise.all([
      readDirLines(join(factsDir(), "waves")),
      readDirLines(join(factsDir(), "plans")),
      readJsonl<StoredFact>(scopeFile(factsDir(), null)),
      readDirLines(join(machineDir(), "waves")),
      readJsonl<StoredFact>(scopeFile(machineDir(), null)),
    ]);
    return foldFacts([...lines.flat(), ...samples]);
  }
  const [waveLines, machineLines] = await Promise.all([factsDir(), machineDir()].map((dir) => readJsonl<StoredFact>(scopeFile(dir, scope.wave))));
  const plan = waveLines.find((stored) => stored.fact === "wave")?.plan ?? null;
  const planLines = plan === null ? [] : await readJsonl<StoredFact>(planFile(plan));
  return foldFacts([...waveLines, ...planLines, ...machineLines, ...samples]);
}
