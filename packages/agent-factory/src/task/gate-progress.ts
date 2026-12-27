/**
 * How far the gates of a landing are, while they run (contract gate-progress).
 * - A gate reports its tests in one of two ways, the first wins:
 *   - It overwrites the file named by `FACTORY_PROGRESS` with one line `<done>/<total>[ <unit>]`, e.g. `120/340 test files`
 *   - Its output shows pytest's own progress: the collected count and `[ 42%]` or `[ 40/340]`
 *   One that does neither still has its usual run time (`usualMs`), so a reader can estimate it
 * - `trackGates` keeps the state in `<factory home>/gate-progress/<id>.json` (`GateProgress`), `id` being the landing
 *   workspace's or the proof's. A file of its own because it changes every second: gigachad-bot reads it directly and
 *   asks for the workspace's answer only when its record changed
 * - The file says nothing about whether the run still lives: read it only while the workspace lands or its full run runs
 * - Best effort: nothing here fails a gate or a landing
 */
import { mkdir, mkdtemp, readdir, readFile, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { factoryHome } from "../base/home.ts";
import { readRecentCommands } from "../base/run-facts.ts";
import { ifMissing, writeAtomic } from "../base/util.ts";

const PROGRESS_ENV = "FACTORY_PROGRESS";
const POLL_MS = 1000;
/** The runs a gate's usual time is taken from: the last few passed ones of this period. */
const USUAL_WITHIN_MS = 14 * 24 * 60 * 60_000;
const USUAL_RUNS = 5;
/** A state unchanged for this long is of a killed run: no landing waits that long. */
const STALE_MS = 7 * 24 * 60 * 60_000;

export interface TestProgress {
  done: number;
  total: number;
  /** What is counted: `tests`, `test files`, or `%` when only a share is known. */
  unit: string;
}

/** Where one gate run stands: `finished` of its list are done, the next one runs since `startedAt` (null: it waits for cores, or none is left). */
export interface StepProgress {
  finished: number;
  startedAt: string | null;
  tests: TestProgress | null;
}

/** The published state of all the gates of one landing or proof. */
export interface GateProgress extends StepProgress {
  /** Every gate as its command line, in the order they run. */
  gates: string[];
  /** How long each gate usually takes; null when no run of it is on record. */
  usualMs: (number | null)[];
  /** How long each finished gate took; null when it was not seen running. */
  tookMs: (number | null)[];
  /** What the landing does while no gate runs, e.g. `queued for merge, 2 ahead`. */
  status: string | null;
}

const progressDir = (): string => join(factoryHome(), "gate-progress");
const progressPath = (id: string): string => join(progressDir(), `${id}.json`);

/** The progress a gate wrote into its file; null for anything but a valid line. */
export function reportedProgress(text: string): TestProgress | null {
  const match = /^\s*(\d+)\/(\d+)(?:[ \t]+(\S.{0,39}))?\s*$/.exec(text);
  if (match === null) return null;
  const [done, total] = [Number(match[1]), Number(match[2])];
  return total > 0 && done <= total ? { done, total, unit: match[3]?.trim() ?? "tests" } : null;
}

/** Reads pytest's progress from output that comes in pieces: each call answers where it stands after `chunk`. */
export function pytestProgress(): (chunk: string) => TestProgress | null {
  let rest = "";
  let total: number | null = null;
  let percent: number | null = null;
  let hasShown = false;
  return (chunk) => {
    const text = rest + chunk;
    const count = [...text.matchAll(/\bcollected (\d+) items?(?:[^\n]*?\/ (\d+) selected)?|\bworkers? \[(\d+) items?\]/g)].at(-1);
    if (count !== undefined) {
      total = Number(count[2] ?? count[1] ?? count[3]);
      // A gate may run pytest several times: shares before the count belong to the run before.
      percent = null;
    }
    const share = [...text.slice(count?.index ?? 0).matchAll(/\[ {0,2}(\d{1,3})%\]/g)].at(-1);
    if (share !== undefined) percent = Math.min(100, Number(share[1]));
    // `console_output_style = count` shows `[ 40/340]` instead of a share.
    const counted = total === null ? undefined : [...text.slice(count?.index ?? 0).matchAll(/\[ *(\d+)\/(\d+)\]/g)].filter((match) => Number(match[2]) === total).at(-1);
    if (counted !== undefined) percent = (100 * Math.min(Number(counted[1]), total!)) / total!;
    // Only the unfinished line: a count or share torn between two chunks is read with the next one.
    rest = text.slice(text.lastIndexOf("\n") + 1).slice(-1000);
    // Nothing before the first share: pytest may be set to show none (`classic`, `-s`), and the usual time says more than a lasting 0.
    hasShown ||= percent !== null || /\[ {0,2}\d{1,3}%\]/.test(text);
    if (!hasShown) return null;
    percent ??= 0;
    if (total === null || total === 0) return { done: Math.round(percent), total: 100, unit: "%" };
    return { done: Math.round((total * percent) / 100), total, unit: "tests" };
  };
}

/** Runs one gate and tells `onTests` whenever its progress changed; `run` gets what the gate's command needs for it. */
export async function withTestProgress<T>(onTests: (tests: TestProgress) => void, run: (watch: { env: Record<string, string>; onOutput: (chunk: string) => void }) => Promise<T>): Promise<T> {
  const dir = await mkdtemp(join(tmpdir(), "factory-progress-")).catch(() => null);
  const file = dir === null ? null : join(dir, "progress");
  const readOutput = pytestProgress();
  let isReported = false;
  let last = "";
  const tell = (tests: TestProgress | null) => {
    const key = JSON.stringify(tests);
    if (tests === null || key === last) return;
    last = key;
    onTests(tests);
  };
  const poll = setInterval(() => {
    if (file === null) return;
    void readFile(file, "utf8").then((text) => {
      const reported = reportedProgress(text);
      isReported ||= reported !== null;
      tell(reported);
    }, () => undefined);
  }, POLL_MS);
  try {
    return await run({
      env: file === null ? {} : { [PROGRESS_ENV]: file },
      onOutput: (chunk) => {
        const shown = readOutput(chunk);
        if (!isReported) tell(shown);
      },
    });
  } finally {
    clearInterval(poll);
    // A child that outlived its gate may still write into it.
    if (dir !== null) await rm(dir, { recursive: true, force: true }).catch(() => undefined);
  }
}

export interface GateTracker {
  /** The `onProgress` of a gate run whose first gate is number `offset` of all. */
  from: (offset: number) => (step: StepProgress) => void;
  /** What the landing does next. */
  status: (text: string) => void;
  /** Removes the state. */
  end: () => Promise<void>;
}

/** Publishes the progress of `gates`, all the gates the landing or proof `id` runs. */
export async function trackGates(id: string, gates: readonly string[][]): Promise<GateTracker> {
  const names = gates.map((argv) => argv.join(" "));
  const usual = await usualTimes(names).catch(() => new Map<string, number>());
  const usualMs = names.map((name) => usual.get(name) ?? null);
  let state: GateProgress = { gates: names, finished: 0, startedAt: null, tests: null, usualMs, tookMs: [], status: null };
  let written: Promise<unknown> = Promise.resolve();
  const change = (over: Partial<GateProgress>) => {
    state = { ...state, ...over };
    const text = JSON.stringify(state);
    written = written.then(() => writeAtomic(progressPath(id), text)).catch(() => undefined);
  };
  await mkdir(progressDir(), { recursive: true }).catch(() => undefined);
  await removeStale().catch(() => undefined);
  change({});
  return {
    from: (offset) => (step) => {
      const finished = offset + step.finished;
      const { tookMs, startedAt } = state;
      // Gates end one at a time; any other jump leaves its gates without a time.
      const took = Array.from({ length: finished }, (_, index) => tookMs[index] ?? (index === state.finished && startedAt !== null ? Date.now() - Date.parse(startedAt) : null));
      change({ ...step, finished, tookMs: took });
    },
    // A status after the last gate, or between two runs: no gate runs any more.
    status: (status) => change({ status }),
    end: async () => {
      await written;
      await rm(progressPath(id), { force: true }).catch(() => undefined);
    },
  };
}

/** Removes what killed runs left: a proof's id never comes back, so nothing else would. */
async function removeStale(): Promise<void> {
  for (const name of await readdir(progressDir())) {
    const path = join(progressDir(), name);
    const changed = await stat(path).catch(() => null);
    if (changed !== null && Date.now() - changed.mtimeMs > STALE_MS) await rm(path, { force: true });
  }
}

/** The median time of the last passed runs of each command. */
async function usualTimes(commands: readonly string[]): Promise<Map<string, number>> {
  const recent = await readRecentCommands(Date.now() - USUAL_WITHIN_MS);
  const passed = recent.filter((run) => run.exit === 0).sort((a, b) => a.endedAt.localeCompare(b.endedAt));
  const times = new Map<string, number>();
  for (const command of new Set(commands)) {
    const durations = passed.filter((run) => run.command === command).slice(-USUAL_RUNS).map((run) => Date.parse(run.endedAt) - Date.parse(run.startedAt));
    if (durations.length > 0) times.set(command, durations.sort((a, b) => a - b)[Math.floor(durations.length / 2)]!);
  }
  return times;
}

/** The published progress of `id`; null when none is kept. */
export async function readGateProgress(id: string): Promise<GateProgress | null> {
  const text = await ifMissing(readFile(progressPath(id), "utf8"), null);
  return text === null ? null : (JSON.parse(text) as GateProgress);
}
