/**
 * Write the records of the sample plan a claimed app shows: a brainstorm and a plan with a merged, a running and a blocked wave.
 *
 * - Run by `preview_sample_plan.py` with `{ repo, planName, worktree }` as JSON; writes below `PI_CODING_AGENT_DIR` and
 *   `MEMORY_STORE_ROOT`, nowhere else, through the factory's own modules, so that the records keep their present shape
 * - Starts nothing. A wave that builds and a task whose coder works read as interrupted without a living runner, so:
 *   - the running wave's lock names the init process, which lives as long as the machine. No action takes it for a
 *     runner to stop: a runner has the wave's id among its arguments
 *   - its open task waits for its review, a state that needs no runner
 * - The branches, the plan's worktree and the changes the records name do not exist: every commit is the repository's HEAD
 */
import { mkdir, writeFile } from "node:fs/promises";
import { basename, join } from "node:path";

import type { AgentLaunch, PlanSpecification, State, Usage, WaveReview } from "../packages/agent-factory/src/answers.ts";
import { factoryHome, registerRepo, repoDirName } from "../packages/agent-factory/src/base/home.ts";
import { handLockFile, lockFile } from "../packages/agent-factory/src/base/lock.ts";
import { create } from "../packages/agent-factory/src/base/store.ts";
import { openBrainstorm } from "../packages/agent-factory/src/plan/brainstorm.ts";
import { appendPlanEvent } from "../packages/agent-factory/src/plan/plan-state.ts";
import { specificationMarkdown } from "../packages/agent-factory/src/plan/plan-store.ts";
import type { EntryDraft } from "../packages/agent-factory/src/task/state.ts";
import { writeTask, type TaskRecord } from "../packages/agent-factory/src/task/tasks.ts";
import type { NewWaveEvent, WaveTaskEntry } from "../packages/agent-factory/src/wave/wave-record.ts";
import { appendWaveEvents, createWave, waveLockPath } from "../packages/agent-factory/src/wave/wave-store.ts";

const { repo, planName, worktree } = JSON.parse(process.argv.at(-1)!) as { repo: string; planName: string; worktree: string };
const PLAN = `${basename(repo)}/${planName}`;
const TARGET = "main";
const INIT_PROCESS = 1;
const CODER: AgentLaunch = { tier: "big", model: "anthropic/claude-sonnet-5-6", thinking: "medium" };
const REVIEWER: AgentLaunch = { tier: "huge", model: "anthropic/claude-opus-5-6", thinking: "medium" };
const CODER_USAGE: Usage = { input: 4_200, output: 6_800, cacheRead: 310_000, cacheWrite: 42_000, cost: 0.37 };
const REVIEWER_USAGE: Usage = { input: 2_100, output: 1_900, cacheRead: 88_000, cacheWrite: 21_000, cost: 0.24 };

type Goal = Omit<PlanSpecification, "id" | "repo"> & { after: string[] };

interface SampleTask {
  key: string;
  title: string;
  request: string;
  after?: string[];
  /** Absent: the task has not started. */
  work?: { state: Extract<State, "done" | "reviewing">; handoff: string };
}

interface SampleWave {
  goal: Goal;
  orchestration: string;
  startedMinutesAgo: number;
  tasks: SampleTask[];
}

const MERGED: SampleWave = {
  goal: {
    title: "feat: Convert Fahrenheit back to Celsius",
    today: ["The converter only knows Celsius to Fahrenheit"],
    requirements: ["`fahrenheit_to_celsius` is the inverse of `celsius_to_fahrenheit`", "The README names both directions"],
    constraints: ["Standard library only"],
    from: ["idea-1"],
    after: [],
  },
  orchestration: "Two tasks: the function with its tests, then the README.",
  startedMinutesAgo: 95,
  tasks: [
    {
      key: "inverse",
      title: "feat: Add fahrenheit_to_celsius",
      request: "Add the inverse conversion to converter.py with a test of the boiling and the freezing point.",
      work: { state: "done", handoff: "Added `fahrenheit_to_celsius` with two tests.\n\nHandoff\n- none" },
    },
    {
      key: "readme",
      title: "docs: Describe both conversions",
      request: "Name both functions in README.md with one example each.",
      after: ["inverse"],
      work: { state: "done", handoff: "The README shows both directions.\n\nHandoff\n- none" },
    },
  ],
};

const RUNNING: SampleWave = {
  goal: {
    title: "feat: Convert temperatures to Kelvin",
    today: ["Kelvin is not supported"],
    requirements: ["Celsius and Fahrenheit convert to Kelvin", "A value below absolute zero is refused"],
    constraints: ["The existing functions keep their signatures"],
    from: ["idea-1", "decision-1"],
    after: ["specification-1: it converts Fahrenheit through the new inverse"],
  },
  orchestration: "The conversion first, then the check of absolute zero and a command for the terminal on top of it.",
  startedMinutesAgo: 40,
  tasks: [
    {
      key: "kelvin",
      title: "feat: Add celsius_to_kelvin",
      request: "Add celsius_to_kelvin and fahrenheit_to_kelvin to converter.py with tests.",
      work: { state: "done", handoff: "Both conversions exist and are tested.\n\nHandoff\n- Fahrenheit goes through Celsius" },
    },
    {
      key: "absolute-zero",
      title: "feat: Refuse values below absolute zero",
      request: "Every conversion raises a ValueError for a temperature below 0 K, naming the value.",
      after: ["kelvin"],
      work: { state: "reviewing", handoff: "All conversions refuse values below 0 K.\n\nHandoff\n- The limit is one constant in Kelvin" },
    },
    {
      key: "command",
      title: "feat: Convert from the command line",
      request: "`python3 converter.py 100 C K` prints the converted value.",
      after: ["absolute-zero"],
    },
  ],
};

const BLOCKED: SampleWave = {
  goal: {
    title: "feat: Convert a CSV file of temperatures",
    today: ["Only single values can be converted"],
    requirements: ["A file with one temperature per line becomes a file with the converted values"],
    constraints: ["A line that is no number is reported, not skipped"],
    from: ["idea-2"],
    after: [],
  },
  orchestration: "Reading and writing are separate tasks that do not touch the same function.",
  startedMinutesAgo: 60,
  tasks: [
    {
      key: "read",
      title: "feat: Read temperatures from a CSV file",
      request: "read_temperatures(path) returns the numbers of a file and reports each line that is none.",
      work: { state: "done", handoff: "Reads the file and names bad lines.\n\nHandoff\n- An empty file gives an empty list" },
    },
    {
      key: "write",
      title: "feat: Write converted temperatures",
      request: "write_temperatures(path, values) writes one value per line.",
      work: { state: "done", handoff: "Writes one value per line.\n\nHandoff\n- none" },
    },
  ],
};

const FAILED_SUITE = `FAIL: test_empty_line (test_converter.ReadTemperaturesTest)
ValueError: could not convert string to float: ''
Ran 9 tests in 0.004s
FAILED (errors=1)`;

const startedAt = Date.now();
const minutesAgo = (minutes: number): string => new Date(startedAt - minutes * 60_000).toISOString();

async function writeBrainstorm(): Promise<void> {
  const { logs } = await openBrainstorm(repo);
  await logs.idea.add({ title: "Convert between all common units", text: "Celsius to Fahrenheit alone is rarely enough: add the way back and Kelvin." }, "user");
  await logs.idea.add({ title: "Convert whole files", text: "Measurements come as CSV files, one temperature per line." }, "user");
  await logs.idea.add({ title: "A small web page for the converter", text: "Two inputs that update each other." }, "user");
  await logs.question.add({ title: "What happens below absolute zero?", text: "Refuse the value or convert it anyway?", from: ["idea-1"] }, "supervisor");
  await logs.decision.add({ title: "Values below absolute zero are refused", text: "A silent wrong value is worse than an error.", from: ["question-1"] }, "user");
  await logs.plan.add({ plan_name: planName, approved: "yes", from: ["idea-1", "idea-2"] }, "user");
  await logs.plan.edit("plan-1", { factory_plans: [PLAN], target: TARGET }, "factory", 1);
  for (const { goal } of [MERGED, RUNNING, BLOCKED]) await logs.specification.add({ plan_name: planName, ...goal }, "supervisor");
}

async function writePlanStore(): Promise<void> {
  await create(PLAN, ["run"]);
  await appendPlanEvent(PLAN, { kind: "declared", repo, planName, branch: planName, worktree, target: TARGET, brainstormRepo: repo, origin: null });
}

/** Writes the wave of the specification `specificationId` as far as all of `tasks` with work went, then `ending`; answers its id. */
async function writeWave(head: string, specificationId: string, wave: SampleWave, ending: NewWaveEvent[]): Promise<string> {
  const id = crypto.randomUUID();
  const { goal, orchestration, startedMinutesAgo } = wave;
  const tag = `${planName}/${specificationId}`;
  const branch = `wave/${id.slice(0, 8)}`;
  const goalText = specificationMarkdown({ id: specificationId, repo, ...goal });
  const createdAt = minutesAgo(startedMinutesAgo);
  await createWave({
    id, repo, tag, plan: PLAN, title: goal.title, goal: goalText, specifications: [specificationId], branch, target: planName,
    base: head, origin: null, createdAt, overrides: {},
  });

  const tasks = wave.tasks.map((task) => ({ ...task, id: crypto.randomUUID(), sessionId: crypto.randomUUID() }));
  const declaredTasks = tasks.map(({ id: taskId, key, title, request, after = [] }): WaveTaskEntry => ({ id: taskId, key, title, request, after, review: true }));
  const startedTasks = tasks.filter((task) => task.work !== undefined);
  const buildingSince = minutesAgo(startedMinutesAgo - 5);
  await Promise.all(startedTasks.map((task) =>
    writeStartedTask({ id: task.id, repo, branch: `task/${task.id.slice(0, 8)}`, title: task.title, sessionId: task.sessionId, tag, wave: id }, task, { head, branch, startedMinutesAgo: startedMinutesAgo - 6 })));
  await appendWaveEvents(id, [
    { kind: "tasks", tasks: declaredTasks, at: buildingSince },
    { kind: "orchestrated", summary: orchestration, goal: goalText, plan_complete: true, at: buildingSince },
    { kind: "stage", stage: "building", reason: null, at: buildingSince },
    ...startedTasks.map(({ key, id: taskId, sessionId }): NewWaveEvent => ({ kind: "task", key, taskId, sessionId, at: buildingSince })),
    ...ending,
  ]);
  return id;
}

/** Writes the record and the session of a task whose coder ended its one round. */
async function writeStartedTask(
  identity: Pick<TaskRecord, "id" | "repo" | "branch" | "title" | "sessionId" | "tag" | "wave">,
  { request, work }: SampleTask,
  { head, branch, startedMinutesAgo }: { head: string; branch: string; startedMinutesAgo: number },
): Promise<void> {
  const { state, handoff } = work!;
  const sessionDir = join(factoryHome(), "sessions", repoDirName(repo));
  const createdAt = minutesAgo(startedMinutesAgo);
  const coderEnded = minutesAgo(startedMinutesAgo - 12);
  await writeTask({ ...identity, sessionDir, createdAt, plan: PLAN, origin: null });

  const task = { request, title: identity.title, settings: { branch, maxRounds: 3 }, agents: { coder: CODER }, branch: identity.branch, mainBranch: branch, baseSha: head };
  const gate = { round: 1, phase: "gates" as const, argv: ["python3", "-m", "unittest"], exitCode: 0, killed: false, durationMs: 900, outputTail: "OK" };
  const { cost, ...tokens } = CODER_USAGE;
  const answer = { role: "assistant", content: [{ type: "text", text: handoff }], usage: { ...tokens, cost: { total: cost } }, stopReason: "stop" };
  const entry = (at: string, draft: EntryDraft) => ({ ...draft, timestamp: at });
  const merged = { ok: true, commit: head, error: null, depsSynced: false, files: 2, config: false };
  const entries: object[] = [
    { type: "session", version: 3, id: identity.sessionId, cwd: repo, timestamp: createdAt },
    entry(createdAt, { type: "custom", customType: "factory-task", data: task }),
    entry(createdAt, { type: "custom", customType: "factory-round", data: { round: 1, trigger: "start" } }),
    entry(createdAt, { type: "custom", customType: "factory-state", data: { state: "running", round: 1, reason: "start" } }),
    { type: "message", timestamp: createdAt, message: { role: "user", content: [{ type: "text", text: request }] } },
    { type: "message", timestamp: coderEnded, message: answer },
    entry(coderEnded, { type: "custom", customType: "factory-gate", data: gate }),
    ...(state === "done" ? [entry(coderEnded, { type: "custom", customType: "factory-merge", data: merged })] : []),
    entry(coderEnded, { type: "custom", customType: "factory-state", data: { state, round: 1, reason: state === "done" ? "merged" : "gates passed" } }),
  ];
  await mkdir(sessionDir, { recursive: true });
  const fileName = `${createdAt.replaceAll(/[:.]/g, "-")}_${identity.sessionId}.jsonl`;
  await writeFile(join(sessionDir, fileName), entries.map((line) => `${JSON.stringify(line)}\n`).join(""));
}

function approval(commit: string): WaveReview {
  return { round: 1, scope: "whole", commit, at: minutesAgo(62), sessionId: null, agent: REVIEWER, verdict: "approved", status: "ok", findings: [], usage: REVIEWER_USAGE, wallMs: 180_000 };
}

function suite(exitCode: number, outputTail: string, at: string): NewWaveEvent {
  return { kind: "gate", phase: "review", steps: [{ argv: ["python3", "-m", "unittest"], exitCode, killed: false, durationMs: 2_300, outputTail }], at };
}

async function writeWaves(head: string): Promise<void> {
  await writeWave(head, "specification-1", MERGED, [
    { kind: "stage", stage: "reviewing", reason: null, built: true, at: minutesAgo(66) },
    suite(0, "Ran 4 tests in 0.002s\nOK", minutesAgo(65)),
    { kind: "review", ...approval(head) },
    { kind: "stage", stage: "merging", reason: null, at: minutesAgo(61) },
    { kind: "merge", from: head, to: head, commits: 2, subjects: MERGED.tasks.map((task) => task.title), files: 3, at: minutesAgo(60) },
    { kind: "stage", stage: "merged", reason: null, at: minutesAgo(60) },
  ]);

  const runningId = await writeWave(head, "specification-2", RUNNING, []);
  const lock = waveLockPath(runningId);
  await lockFile(lock, "the sample wave has a runner");
  await handLockFile(lock, INIT_PROCESS);

  await writeWave(head, "specification-3", BLOCKED, [
    { kind: "stage", stage: "reviewing", reason: null, built: true, at: minutesAgo(24) },
    suite(1, FAILED_SUITE, minutesAgo(23)),
    { kind: "stage", stage: "blocked", reason: "gates", detail: "The tests fail on the merged tasks: read_temperatures stops at an empty line (test_empty_line)", at: minutesAgo(23) },
  ]);
}

const head = (await Bun.$`git -C ${repo} rev-parse HEAD`.text()).trim();
await registerRepo(repo);
await writeBrainstorm();
await writePlanStore();
await writeWaves(head);
