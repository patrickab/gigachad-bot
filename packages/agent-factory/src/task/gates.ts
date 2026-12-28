/**
 * The one gate runner (contract gate-runner): `runGates` runs a list of gate commands on a tree, in order, up to the
 * first failing one. Round gates, merge gates, a wave's suite and the gate proof all call it.
 * - A failed step runs once more; failing, then passing, it counts as passed and `flaky`. No rerun after exit
 *   `INFRA_EXIT`, a kill or a timeout, nor for a step whose trailer (`rerunsTrailer`, last output line) says it reran itself
 * - Each run books its cores (`coreRequest`) and is measured for `recordAs` through `runBooked` of `pool/core-budget.ts`,
 *   which alone decides that a run inside a booked command does neither. A run on the change's own tests is recorded
 *   under a name of its own (`recordedName`), as its size says nothing about the same step's full run
 * - Before its first step a run refreshes the packages of its root when that is a pi-slot folder (`refreshSlotPackages`),
 *   so a lockfile changed since the folder was prepared never runs the gates on old `node_modules`
 * - Throws only for an empty root, its own git failure or a failed package refresh; a failing command is a verdict
 * - A task gate run (`base` set) gives each step `FACTORY_BASE` and `FACTORY_CHANGED` (contract task-gate-env), computed
 *   before the step from the worktree as it is then; a git failure computing them leaves both unset and the step runs
 * - A task gate step's whole output may hold the selection line (`factory-tests: …`, contract task-gate-env): its step
 *   keeps the last valid one as `selection`; it never changes the verdict, which stays the exit code's
 * - With `onProgress` each step can report its tests while it runs (contract gate-progress, `gate-progress.ts`)
 * - Every run with a step records one gate fact (contract run-facts) for its caller's `recordAs`: the wait for
 *   the first step's cores, each step's time and exit, the tests counted in the steps' output tails, the flaky names
 */
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { git, removeUntracked, worktreeChangedPaths } from "../base/git.ts";
import type { FactoryConfig } from "../base/config.ts";
import { recordRunFact, type GateFact } from "../base/run-facts.ts";
import type { CommandOptions, CommandResult, Exec } from "../base/run.ts";
import type { CoreBooking, GateStep, TestSelection } from "../answers.ts";
import { INFRA_EXIT, KILLED_EXIT, OUTPUT_TAIL_CHARS, passed } from "./state.ts";
import { refreshSlotPackages } from "../pool/pi-slots-folder.ts";
import { runBooked, type CoreRequest } from "../pool/core-budget.ts";
import { withTestProgress, type StepProgress, type TestProgress } from "./gate-progress.ts";

export type GateVerdict = "passed" | "flaky" | "failed" | "infra";

/** The selection line: `factory-tests: <selected>/<total>` or `factory-tests: all <reason>`, from the line's start. */
const SELECTION_LINE = /^factory-tests: (?:(\d+)\/(\d+)|all (.*\S.*))$/;

/** The last valid selection line of `output`; null without one. */
export function testSelection(output: string): TestSelection | null {
  let selection: TestSelection | null = null;
  for (const line of output.split(/\r?\n/)) {
    const match = SELECTION_LINE.exec(line);
    if (match === null) continue;
    const [, selectedText, totalText, reason] = match;
    if (reason !== undefined) {
      selection = { all: reason.trim() };
      continue;
    }
    const selected = Number(selectedText);
    const total = Number(totalText);
    if (selected <= total) selection = { selected, total };
  }
  return selection;
}

/** A selection for reading: `12/103` or `all: <reason>`. */
export function selectionText(selection: TestSelection): string {
  return "all" in selection ? `all: ${selection.all}` : `${selection.selected}/${selection.total}`;
}

export interface GateRun {
  steps: GateStep[];
  verdict: GateVerdict;
  /** The failing step with the whole output of its last run; never stored, callers write it to their logs. */
  failing: (GateStep & { output: string }) | null;
}

/**
 * Whose gate run it is, as its gate fact names it (contract run-facts). With `merges` (a batch) `kind` stays that of
 * the merge running it, which decides the cores it books; the fact says `merge_batch`.
 */
export type GateRecord = Pick<GateFact, "kind" | "wave" | "plan" | "task" | "merges">;

export interface GateTree {
  /** The worktree the steps run in. */
  root: string;
  recordAs: GateRecord;
  exec: Exec;
  /** Runs the clean-up, which a cancel must not cut short. */
  cleanup: Exec;
  /** The commit a task's change is measured against: set for a task gate run only, never for `merge_gates`. */
  base?: () => Promise<string>;
  /** A wave task's merge: steps get `FACTORY_OWN_TESTS=1`, which asks a test gate for the changed test files alone. */
  ownTests?: boolean;
  /** Steps equal to one of these book their cores as checks, which go before every other command. */
  gatesQueue: readonly string[][];
  /** The worktree was clean before: untracked files after the steps are their output and are removed. */
  clean?: boolean;
  /** Told when a step starts, ends or gets on with its tests. */
  onProgress?: (progress: StepProgress) => void;
  stop: () => boolean;
}

/** The trailer `gate-reruns: {"flaky": [...], "reran": [...]}`: names the step reran itself, passing then (`flaky`) or failing again (`reran`). */
export const RERUNS_MARK = "gate-reruns: ";

/** The trailer line of a step that reran `flaky` (passed then) and `reran` (failed again) itself; null when it reran nothing. */
export function rerunsTrailer(flaky: readonly string[], reran: readonly string[]): string | null {
  return flaky.length === 0 && reran.length === 0 ? null : `${RERUNS_MARK}${JSON.stringify({ flaky, reran })}`;
}

/**
 * What the output's last line, its trailer (`rerunsTrailer`), says the step reran: `flaky` (passed then), `failing`
 * (failed again), `reran` whether it reran anything.
 */
export function innerReruns(output: string): { flaky: string[]; failing: string[]; reran: boolean } {
  const last = output.trimEnd().split("\n").at(-1)?.trim() ?? "";
  if (!last.startsWith(RERUNS_MARK)) return { flaky: [], failing: [], reran: false };
  let parsed: unknown;
  try {
    parsed = JSON.parse(last.slice(RERUNS_MARK.length));
  } catch {
    return { flaky: [], failing: [], reran: false };
  }
  const names = (value: unknown) => (Array.isArray(value) ? value.filter((name): name is string => typeof name === "string" && name.trim() !== "").map((name) => name.trim()) : []);
  const record = typeof parsed === "object" && parsed !== null ? (parsed as Record<string, unknown>) : {};
  const flaky = [...new Set(names(record.flaky))].slice(0, MAX_NAMES);
  const failing = [...new Set(names(record.reran))].slice(0, MAX_NAMES);
  return { flaky, failing, reran: flaky.length > 0 || failing.length > 0 };
}

/** Asks a test gate for the changed test files alone (contract task-gate-env). */
const OWN_TESTS_ENV = "FACTORY_OWN_TESTS";

/** At most this many names are recorded for one step. */
const MAX_NAMES = 20;

/** Lines that name a failing test: bun, jest, vitest, mocha-like marks, go, pytest. */
const FAILING_TEST = [/^\(fail\)\s+(.+?)(?:\s+\[[\d.]+\s*m?s\])?$/, /^[✗✕×]\s+(.+?)(?:\s+\(\d+(?:\.\d+)?\s*m?s\))?$/, /^--- FAIL:\s+(\S+)/, /^FAILED\s+(\S+)/];

/** The failing test names in a run's output, at most `MAX_NAMES`, in order and without repeats. */
export function failingTests(output: string): string[] {
  const names: string[] = [];
  for (const line of output.split("\n")) {
    const text = line.trim();
    for (const pattern of FAILING_TEST) {
      const name = pattern.exec(text)?.[1]?.trim();
      if (name && !names.includes(name)) names.push(name);
    }
    if (names.length >= MAX_NAMES) break;
  }
  return names.slice(0, MAX_NAMES);
}

/** Bun's summary: ` 1 fail` before `Ran 13 tests across 2 files.` */
const BUN_FAILED = /^(\d+) fail$/;
const BUN_RAN = /^Ran (\d+) tests? across/;
/** A summary line of jest, vitest, pytest or the repository's own runner: `1 failed, 12 passed`, in either order. */
const PASSED_COUNT = /\b(\d+) passed\b/;
const FAILED_COUNT = /\b(\d+) failed\b/;

/** The tests the last summary line of `output` counts; null without one. */
export function testCounts(output: string): { run: number; failed: number } | null {
  let counts: { run: number; failed: number } | null = null;
  let bunFailed = 0;
  for (const line of output.split("\n").map((text) => text.trim())) {
    const bunFailedMatch = BUN_FAILED.exec(line);
    if (bunFailedMatch !== null) bunFailed = Number(bunFailedMatch[1]);
    const bunRan = BUN_RAN.exec(line);
    if (bunRan !== null) counts = { run: Number(bunRan[1]), failed: bunFailed };
    const passedCount = PASSED_COUNT.exec(line);
    const failedCount = FAILED_COUNT.exec(line);
    if (passedCount === null && failedCount === null) continue;
    const failed = Number(failedCount?.[1] ?? 0);
    counts = { run: Number(passedCount?.[1] ?? 0) + failed, failed };
  }
  return counts;
}


/** The gate fact of `run`, ended now. */
function gateFact(recordAs: GateRecord, run: GateRun, queuedAt: string, startedAt: string | null): GateFact {
  const endedAt = new Date().toISOString();
  const counted = run.steps.flatMap((step) => testCounts(step.outputTail) ?? []);
  const tests = counted.length === 0 ? null : { run: counted.reduce((sum, counts) => sum + counts.run, 0), failed: counted.reduce((sum, counts) => sum + counts.failed, 0) };
  return {
    // A batch's own kind: its failure is not that of the merge that ran it.
    kind: recordAs.merges === undefined ? recordAs.kind : "merge_batch",
    wave: recordAs.wave,
    plan: recordAs.plan,
    task: recordAs.task,
    queuedAt,
    // Never started: a run cut short while it waited, whose whole time was the wait.
    startedAt: startedAt ?? endedAt,
    endedAt,
    steps: run.steps.map((step) => ({ name: step.argv.join(" "), durationMs: step.durationMs, exit: step.killed ? KILLED_EXIT : (step.exitCode ?? KILLED_EXIT) })),
    passed: run.failing === null,
    tests,
    flaky: [...new Set(run.steps.flatMap((step) => step.flaky ?? []))],
    ...(recordAs.merges === undefined ? {} : { merges: recordAs.merges }),
  };
}

/** Whether a failed run may run again: not after exit `INFRA_EXIT`, a kill or a timeout. */
function rerunnable(result: CommandResult): boolean {
  return !passed(result) && !result.killed && !result.timedOut && result.exitCode !== null && result.exitCode !== INFRA_EXIT;
}

/** Runs the gates of `list` on `tree` up to the first failing one; a run with a step leaves its gate fact. */
export async function runGates(list: readonly string[][], tree: GateTree): Promise<GateRun> {
  if (tree.root === "") throw new Error("runGates: the tree's root is empty");
  if (list.length > 0) await refreshSlotPackages(tree.root);
  const queuedAt = new Date().toISOString();
  let startedAt: string | null = null;
  const run = await runSteps(list, tree, (at) => {
    startedAt ??= at;
  });
  if (run.steps.length > 0) await recordRunFact({ fact: "gate", ...gateFact(tree.recordAs, run, queuedAt, startedAt) });
  return run;
}

/** The gates of a workspace's landing: `task_gates` alone with `gates_at_task_merge: false` where the repository has any, else `gates` too. */
export function workspaceLandingGates(config: FactoryConfig): string[][] {
  const isTaskGatesAlone = !config.gates_at_task_merge && config.task_gates.length > 0;
  return isTaskGatesAlone ? config.task_gates : [...config.gates, ...config.task_gates];
}

/** `runGates` without its fact; `onStart` is told each time a step got its cores and each time its command starts. */
async function runSteps(list: readonly string[][], tree: GateTree, onStart: (at: string) => void): Promise<GateRun> {
  const steps: GateStep[] = [];
  try {
    for (const argv of list) {
      let startedAt: string | null = null;
      const report = (tests: TestProgress | null) => tree.onProgress?.({ finished: steps.length, startedAt, tests });
      report(null);
      const { result, flaky } = await runStep(argv, tree, {
        onStart: (at) => {
          onStart(at);
          startedAt = at;
          report(null);
        },
        onTests: report,
      });
      const step = gateStep(argv, result, flaky);
      const selection = tree.base === undefined ? null : testSelection(result.output);
      if (selection !== null) step.selection = selection;
      steps.push(step);
      if (passed(result)) {
        tree.onProgress?.({ finished: steps.length, startedAt: null, tests: null });
        continue;
      }
      return { steps, verdict: failedVerdict(result), failing: { ...step, output: result.output } };
    }
  } finally {
    if (tree.clean) await removeUntracked(tree.cleanup, tree.root);
  }
  const isFlaky = steps.some((step) => step.flaky !== undefined);
  return { steps, verdict: isFlaky ? "flaky" : "passed", failing: null };
}

/** Whether a gate step passed: exit 0, not killed. */
export function gateStepPassed(step: GateStep): boolean {
  return step.exitCode === 0 && !step.killed;
}

/** A command's result as a gate step (`flaky` null: it did not pass on a rerun). */
export function gateStep(argv: string[], result: CommandResult, flaky: string[] | null = null): GateStep {
  const step: GateStep = { argv, exitCode: result.exitCode, killed: result.killed, durationMs: result.durationMs, outputTail: result.output.slice(-OUTPUT_TAIL_CHARS) };
  if (flaky !== null) step.flaky = flaky;
  return step;
}

/** `infra` for exit `INFRA_EXIT` without a kill, else `failed`. */
function failedVerdict(result: CommandResult): GateVerdict {
  return result.exitCode === INFRA_EXIT && !result.killed ? "infra" : "failed";
}

/** What the step `argv` books: a check, the full suite of a landing, else the affected tests (`probe`). */
function coreRequest(argv: string[], { gatesQueue, recordAs: { kind } }: GateTree): CoreRequest {
  const by = kind === "task" ? "agent" : "merge";
  const isCheck = gatesQueue.some((gate) => JSON.stringify(gate) === JSON.stringify(argv));
  if (isCheck) return { use: "check", by };
  const isFullSuite = kind === "landing" || kind === "plan" || kind === "proof";
  return { use: isFullSuite ? "suite" : "probe", by };
}

/** The name a step's run is recorded under and sized by; `env` is what the run gets, so one that lost its change variables counts as the full run it is. */
function recordedName(argv: string[], env: Record<string, string>): string {
  const command = argv.join(" ");
  return env[OWN_TESTS_ENV] === undefined ? command : `${OWN_TESTS_ENV}=${env[OWN_TESTS_ENV]} ${command}`;
}

interface StepEvents {
  onStart: (at: string) => void;
  onTests: (tests: TestProgress) => void;
}

/** One step, once more when it failed and may (`rerunnable`), did not rerun inside and `stop` allows. */
async function runStep(argv: string[], tree: GateTree, { onStart, onTests }: StepEvents): Promise<{ result: CommandResult; flaky: string[] | null }> {
  const { wave, plan, task } = tree.recordAs;
  // Inside a booked command nothing is booked: there only the command's own start tells when the step began.
  const exec: Exec = (...call) => {
    onStart(new Date().toISOString());
    return tree.exec(...call);
  };
  const onBooked = ({ gotAt }: CoreBooking) => onStart(gotAt);
  const options = { cwd: tree.root, exec, stop: tree.stop, onBooked, subject: { wave, plan, task, agent: null } };
  const runWith = (watch: Pick<CommandOptions, "env" | "onOutput">) =>
    withChangeEnv(tree, (env) => runBooked(argv, coreRequest(argv, tree), { ...options, ...watch, env: { ...env, ...watch.env }, command: recordedName(argv, env) }));
  const run = () => (tree.onProgress === undefined ? runWith({}) : withTestProgress(onTests, runWith));
  const first = await run();
  const inner = innerReruns(first.output);
  if (passed(first)) return { result: first, flaky: inner.flaky.length > 0 ? inner.flaky : null };
  if (inner.reran || !rerunnable(first) || tree.stop()) return { result: first, flaky: null };
  const second = await run();
  const result = { ...second, durationMs: first.durationMs + second.durationMs };
  if (!passed(second)) return { result, flaky: null };
  const names = [...new Set([...failingTests(first.output), ...innerReruns(second.output).flaky])].slice(0, MAX_NAMES);
  return { result, flaky: names.length > 0 ? names : [argv.join(" ")] };
}

/** Runs `run` with a task gate step's `FACTORY_BASE` and `FACTORY_CHANGED`, none without `base`; the changed-path file is removed after. */
async function withChangeEnv<T>(tree: GateTree, run: (changeEnv: Record<string, string>) => Promise<T>): Promise<T> {
  if (tree.base === undefined) return run({});
  const dir = await mkdtemp(join(tmpdir(), "factory-changed-"));
  try {
    // The contract's fallback: a gate run never fails for these variables, the step runs without them.
    const changeEnv = await taskGateEnv(tree, tree.base, join(dir, "changed")).catch(() => ({}));
    return await run(changeEnv);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

/** `FACTORY_BASE` (the full sha of `base`) and `FACTORY_CHANGED` (`file`, written: the changed paths, one per line). */
async function taskGateEnv(tree: GateTree, base: () => Promise<string>, file: string): Promise<Record<string, string>> {
  const commit = await git(tree.exec, tree.root, ["rev-parse", "--verify", `${await base()}^{commit}`]);
  const paths = await worktreeChangedPaths(tree.exec, tree.root, commit);
  await writeFile(file, paths.map((path) => `${path}\n`).join(""));
  return { FACTORY_BASE: commit, FACTORY_CHANGED: file, ...(tree.ownTests ? { [OWN_TESTS_ENV]: "1" } : {}) };
}
