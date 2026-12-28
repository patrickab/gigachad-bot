/**
 * A task's coder as an engine thread (`thread-task.ts`): on the Pi engine with harness-bridge's fake native Pi, a task
 * started with an engine configured asks its supervisor and waits, the answer continues the same thread, a message that
 * comes while it is asked for its commit message joins the round, one that comes during the round's gates gets a round of
 * its own, one that reaches it once its wave task is done becomes a note of the wave, and the round's commit lands on the
 * target. Its factory entries move the task's marker, its transcript does not. Between two steps of a run its worktree
 * gets the moved target, it is told to report and then to stop at its output limit, and its question ends the turn. A
 * message pending at such a stop gets a run of the task's own, and a runner lost during a turn is followed by one that
 * goes on in the same thread. A task cancelled during its run end stays cancelled. A coder whose engine service is too
 * old waits for a newer one, and a cancel ends that wait. What the coder hands over with `coder_done` stands once in the
 * task's log, also after a stop and a lost runner; a round without it is asked for it once. Its commit message is asked
 * outside its conversation, and in a turn with `commit_message` when that one is refused.
 *
 * What the messages of the coder's pool do to the task runs the runner's command and the pools in this process
 * (`useInProcessAgents`): there the test posts for the coder too, as the tool of its thread writes to the pools of a tool
 * server process.
 */
import { beforeEach, describe, expect, spyOn, test } from "bun:test";
import { appendFileSync, existsSync, mkdirSync, readFileSync, rmSync, statSync, watch, writeFileSync } from "node:fs";
import { join } from "node:path";
import { CODER_DONE, COMMIT_MESSAGE, type CommitMessage } from "agent-definitions/contracts";
import type { Engine, Json, SessionId } from "harness-bridge";
import type { MessageId, PoolMessage } from "harness-bridge/message-pools";
import { connectPi } from "harness-bridge/pi";
import { callServerTool, failingTurn, fakePiNativeCommand, fakePiPrompt, outsideReply, readFileToolCall, reply, streamedText, toolCall, writeFileToolCall } from "../../../harness-bridge/test/support/fakePi.ts";
import type { AgentSession } from "../agents/agent-contexts.ts";
import { readHandOver } from "../agents/hand-over.ts";
import * as messageClient from "../agents/message-client.ts";
import { sessionEntries, sessionFile, sessionThread } from "../agents/agent-runs.ts";
import { agentSessionEntries, modelRequests, transcriptItems } from "../agents/thread-transcript.ts";
import { threadRecordPath } from "../agents/tool-server.ts";
import { TIERS, type StoredSettings } from "../answers.ts";
import { connectEngine } from "../base/engine.ts";
import { readRunFacts } from "../base/run-facts.ts";
import { sessionFolder } from "../base/session-move.ts";
import { agentConfigPath } from "../base/settings.ts";
import { callAction, type TaskView } from "../core.ts";
import { coderKind } from "../plan/coder-kind.ts";
import { type CoderSeat, coderSeat } from "../wave/coder-seat.ts";
import { useInProcessAgents, useInProcessPools } from "../wave/in-process-agents-test-kit.ts";
import { readWave } from "../wave/wave-store.ts";
import { commitSettings, fakePiEngine, git, until } from "../base/base-test-kit.ts";
import { caseDir, fakeRecord, ID_1, makeRepo, messagesTaken, recordOf, runnerEnded, stateEntry, stateOf, stopToolServer, TASK_ENTRY, useCoreFixture, writeRestingTask, writeSession } from "./core-test-kit.ts";
import { registeredRepo, startWave } from "../actions/actions-test-kit.ts";
import { HAND_OVER_ASK_TYPE } from "./coder-hand-over.ts";
import { liveRunners, taskInboxPath } from "./launch.ts";
import { OUTPUT_LIMIT_REASON, OUTPUT_REPORT_TYPE, OUTPUT_STOP_TYPE, outputStopRefusal } from "./output-limits.ts";
import { runTaskCommand } from "./runner.ts";
import { lastFactoryState, readInboxOffset } from "./session-inbox.ts";
import { followUpMessages, rebuild } from "./state.ts";
import { sessionSummary } from "./task-views.ts";
import { listTasks, readTask, signalTaskChanged, taskChangedPath, tasksDir, type TaskRecord, writeTask } from "./tasks.ts";
import { MESSAGES_COMMAND } from "./thread-task.ts";

useCoreFixture();

const ENGINE_TEST_TIMEOUT_MS = 180_000;
const STATE_WAIT_MS = 90_000;
/** A model the fake Pi harness offers. */
const FAKE_PI_MODEL_ID = "fake/echo";
/** Words of the ask for the commit message, which stays outside the coder's conversation unless a message joins it. */
const COMMIT_MESSAGE_ASK = "Write its commit message";

/** The coder's question to its supervisor, which pauses its task. */
const askSupervisor = callServerTool("factory", "intercom", { action: "ask", to: "supervisor", message: "QUESTION?" });

/** The coder's call of `coder_done`. */
const coderDone = (report: { [key: string]: Json }) => callServerTool("factory", CODER_DONE.name, report);
const REPORT = { done: "b.txt is there", open_points: [] };
const HAND_OVER_TYPE = "factory-hand-over";

/** The path and outcome of each hand-over the task's coder was to give. */
async function handOverFacts({ sessionId }: TaskRecord): Promise<string[]> {
  const { handOvers } = await readRunFacts("all");
  return handOvers.filter(({ session }) => session === sessionId).map(({ path, outcome, refused }) => `${path} ${outcome}, ${refused} refused`);
}

/** `text` before and after the last `mark` in it. */
function splitAtLast(text: string, mark: string): [before: string, after: string] {
  const at = text.lastIndexOf(mark);
  if (at === -1) throw new Error(`no "${mark}" in: ${text}`);
  return [text.slice(0, at), text.slice(at + mark.length)];
}

/** A repository with `factoryYaml` whose tasks run as threads of the engine `pi` on the fake model. */
async function makeThreadRepo(pi: ReturnType<typeof fakePiEngine>, factoryYaml: string, settings: StoredSettings = {}): Promise<string> {
  writeFileSync(agentConfigPath(), pi.agentsYaml());
  const modelsPath = join(caseDir, "agent", "factory", "models.yaml");
  writeFileSync(modelsPath, Bun.YAML.stringify([...(Bun.YAML.parse(readFileSync(modelsPath, "utf8")) as string[]), FAKE_PI_MODEL_ID]));
  const repo = await registeredRepo();
  writeFileSync(join(repo, "factory.yaml"), factoryYaml);
  git(repo, "add", "-A");
  git(repo, "commit", "-qm", "chore: settings");
  commitSettings(repo, { models: Object.fromEntries(TIERS.map((tier) => [tier, FAKE_PI_MODEL_ID])), ...settings });
  return repo;
}

/** `read`s the session's thread on `pi`'s engine: `connectEngine` of this process keeps the one of its first test. */
async function withThread(pi: ReturnType<typeof fakePiEngine>, session: AgentSession, read: (engine: Engine, thread: SessionId) => Promise<void>): Promise<void> {
  const engine = await connectPi({ agentDir: pi.agentDir, stateDir: pi.stateDir, piCommand: fakePiNativeCommand() });
  try {
    await read(engine, (await sessionThread(session))!);
  } finally {
    await engine.close();
  }
}

/** Waits until the task rests in `state` and its runner ended. */
async function settles(record: TaskRecord, state: string): Promise<void> {
  await until(async () => (await stateOf(record)) === state, STATE_WAIT_MS);
  await until(() => runnerEnded(record), STATE_WAIT_MS);
}

test(
  "with an engine the coder runs as a thread: its ask waits for the answer, the same thread runs it; a message sent while it is asked aside reaches it before the merge and drops the commit message given then; all of it lands with the message and changelog entry it gives after that",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      const repo = await makeThreadRepo(pi, "changelog: true\n");
      const request = fakePiPrompt(askSupervisor, reply("asked"));
      const record = await recordOf((await callAction("tasks.start", { title: "feat: add b", request }, { cwd: repo })) as TaskView);
      await settles(record, "waiting_answer");
      const session = { dir: record.sessionDir, id: record.sessionId };
      const thread = await sessionThread(session);
      expect(thread).not.toBeNull();

      const heldBy = join(caseDir, "answer-released");
      const droppedMessage: CommitMessage = { title: "feat: add only b", body: "- b is new", changelog: "- DROPPED-ENTRY" };
      const message: CommitMessage = { title: "feat: add b and c", body: "- b and c are new", changelog: "- ASIDE-ENTRY" };
      const asideAnswer = outsideReply(JSON.stringify(droppedMessage), { heldBy });
      await callAction("tasks.message", { id: record.id, text: fakePiPrompt(writeFileToolCall("b.txt", "b\n"), reply("added b"), asideAnswer) });
      await until(() => existsSync(`${heldBy}.asked`), STATE_WAIT_MS);
      expect(JSON.stringify(await agentSessionEntries(session))).not.toContain(COMMIT_MESSAGE_ASK);
      await callAction("tasks.message", { id: record.id, text: fakePiPrompt(writeFileToolCall(".factory-scratch/probe.txt", "probe\n"), writeFileToolCall("c.txt", "c\n"), reply("added c"), outsideReply(JSON.stringify(message))) });
      writeFileSync(heldBy, "");
      await settles(record, "done");

      expect(git(repo, "show", "main:b.txt")).toBe("b");
      expect(git(repo, "show", "main:c.txt")).toBe("c");
      expect(git(repo, "ls-tree", "-r", "--name-only", "main")).not.toContain(".factory-scratch");
      expect(git(repo, "show", "main:CHANGELOG.md")).toContain("- ASIDE-ENTRY");
      const loggedMessages = await sessionEntries(await sessionFile(session), "factory-commit-message");
      // The task was given a conventional title: it stays the commit's.
      expect(loggedMessages.map(({ data }) => data)).toEqual([{ ...message, title: "feat: add b" }]);
      expect(git(repo, "log", "-1", "--format=%B", "main")).toContain(message.body);
      // The round's work, the ask the message joined, the ask after its change.
      expect(await handOverFacts(record)).toEqual(["tool missing, 0 refused", "tool missing, 0 refused", "text accepted, 0 refused"]);
      // The ask the message joined is in the conversation; the one after its round was answered aside again.
      const [beforeLastReply, afterLastReply] = splitAtLast(JSON.stringify(await agentSessionEntries(session)), "added c");
      expect(beforeLastReply).toContain(COMMIT_MESSAGE_ASK);
      expect(afterLastReply).not.toContain(COMMIT_MESSAGE_ASK);
      expect(await sessionThread(session)).toBe(thread);
    } finally {
      await stopToolServer();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a task whose session ran on Pi continues in a thread whose first message holds its request and the new message",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      const repo = await makeThreadRepo(pi, "task_gates: []\n");
      const record = await writeRestingTask(repo, "blocked");
      // As an earlier release left it: the task's entry, a message of its Pi session and no thread.
      const settings = { branch: "main", maxRounds: 2, lane: "fast" };
      const agents = { coder: { tier: "big", model: FAKE_PI_MODEL_ID, thinking: null } };
      const task = { title: record.title, request: "REQUEST-OF-THE-TASK", settings, agents, branch: record.branch, mainBranch: "main", baseSha: git(repo, "rev-parse", "main") };
      writeSession(record, [
        { type: "session", version: 3, id: record.sessionId, cwd: repo },
        { ...TASK_ENTRY, data: task },
        { type: "message", message: { role: "user", content: "asked on Pi" } },
        stateEntry("blocked"),
      ]);

      await callAction("tasks.message", { id: record.id, text: "NEW-MESSAGE" });
      await until(async () => (await sessionThread({ dir: record.sessionDir, id: record.sessionId })) !== null, STATE_WAIT_MS);
      await until(() => runnerEnded(record), STATE_WAIT_MS);

      await withThread(pi, { dir: record.sessionDir, id: record.sessionId }, async (engine, thread) => {
        const [first] = (await transcriptItems(engine, thread)).filter((item) => item.type === "user");
        expect(JSON.stringify(first)).toContain("REQUEST-OF-THE-TASK");
        expect(JSON.stringify(first)).toContain("NEW-MESSAGE");
      });
    } finally {
      await stopToolServer();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "the coder's question and state move the task's marker once they are in its log; a streamed answer does not",
  async () => {
    const pi = fakePiEngine(caseDir);
    const repo = await makeThreadRepo(pi, "task_gates: []\n");
    /** Every time the marker was seen to move. */
    const signalTimesMs: number[] = [];
    let marker: string | undefined;
    mkdirSync(tasksDir(), { recursive: true });
    const watcher = watch(tasksDir(), () => {
      if (marker !== undefined && existsSync(marker)) signalTimesMs.push(statSync(marker).mtimeMs);
    });
    try {
      const request = fakePiPrompt(
        writeFileToolCall("stream-start.txt", "s\n"),
        streamedText(["one ", "two ", "three ", "four"]),
        writeFileToolCall("stream-end.txt", "e\n"),
        askSupervisor,
        reply("asked"),
      );
      const record = await recordOf((await callAction("tasks.start", { title: "feat: add b", request }, { cwd: repo })) as TaskView);
      marker = taskChangedPath(record.id);
      const session = { dir: record.sessionDir, id: record.sessionId };
      const writtenAtMs = (name: string) => statSync(join(sessionFolder(session), name)).mtimeMs;
      await until(() => existsSync(join(sessionFolder(session), "stream-end.txt")), STATE_WAIT_MS);
      const [streamStartMs, streamEndMs] = [writtenAtMs("stream-start.txt"), writtenAtMs("stream-end.txt")];
      await until(async () => (await stateOf(record)) === "waiting_answer", STATE_WAIT_MS);
      await until(() => runnerEnded(record), STATE_WAIT_MS);

      const logPath = (await sessionFile(session))!;
      const entryTypes = (await sessionEntries(logPath)).map((entry) => entry.customType);
      expect(entryTypes.slice(-2)).toEqual(["factory-question", "factory-state"]);
      expect(statSync(marker).mtimeMs).toBeGreaterThanOrEqual(statSync(logPath).mtimeMs);
      expect(signalTimesMs.filter((time) => time > streamStartMs && time < streamEndMs)).toEqual([]);
      expect(signalTimesMs.some((time) => time >= streamEndMs)).toBe(true);
    } finally {
      watcher.close();
      await stopToolServer();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

/** Commits `name` on `branch` of `repo` from a checkout of its own, as another task's merge moves the target. */
function commitOnBranch(repo: string, branch: string, name: string, content: string): void {
  const mover = join(caseDir, "mover");
  git(repo, "worktree", "add", "--quiet", "--detach", mover, branch);
  writeFileSync(join(mover, name), content);
  git(mover, "add", name);
  git(mover, "commit", "--quiet", "-m", `feat: add ${name}`);
  git(repo, "update-ref", `refs/heads/${branch}`, git(mover, "rev-parse", "HEAD"));
  git(repo, "worktree", "remove", "--force", mover);
}

test(
  "a target moved during a run is in a thread coder's worktree before its next step",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      // Held once the coder's change is gated, so its thread is read before the merged task's is gone.
      const gateStarted = join(caseDir, "gate-started");
      const gateReleased = join(caseDir, "gate-released");
      const heldGate = `if [ -f b.txt ]; then touch '${gateStarted}'; while [ ! -f '${gateReleased}' ]; do sleep 0.1; done; fi`;
      const repo = await makeThreadRepo(pi, Bun.YAML.stringify({ task_gates: [["bash", "-c", heldGate]] }));
      // The stream holds the first step's successor open while the target moves.
      const heldBy = join(caseDir, "stream-released");
      const heldStream = streamedText(["one ", "two"], { pauseMs: 0, heldBy });
      const request = fakePiPrompt(writeFileToolCall("start.txt", "s\n"), heldStream, writeFileToolCall("b.txt", "b\n"), readFileToolCall("moved.txt"), reply("added b"));
      const wave = await startWave(repo, [{ key: "a", title: "feat: add b", request, review: false }]);
      await until(async () => (await listTasks()).some((task) => task.wave === wave.id), STATE_WAIT_MS);
      const record = (await listTasks()).find((task) => task.wave === wave.id)!;
      const session = { dir: record.sessionDir, id: record.sessionId };
      await until(() => existsSync(`${heldBy}.asked`), STATE_WAIT_MS);
      commitOnBranch(repo, wave.branch, "moved.txt", "MOVED-CONTENT\n");
      writeFileSync(heldBy, "");
      await until(() => existsSync(gateStarted), STATE_WAIT_MS);

      // The coder's read of the file: nothing else puts its content into the conversation.
      await withThread(pi, session, async (engine, thread) => {
        expect(JSON.stringify(await transcriptItems(engine, thread))).toContain("MOVED-CONTENT");
      });
      writeFileSync(gateReleased, "");
      await settles(record, "done");
    } finally {
      await stopToolServer();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a thread coder past its output limits is first asked for a report, then stopped, and its turn ends without an abort",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      // Every answer of the fake model counts 45 output tokens.
      const repo = await makeThreadRepo(pi, "task_gates: []\n", { outputReportTokens: 50, outputStopTokens: 150 });
      const reads = Array.from({ length: 6 }, () => readFileToolCall("factory.yaml"));
      const request = fakePiPrompt(...reads, writeFileToolCall("late.txt", "late\n"), reply("added late"));
      const record = await recordOf((await callAction("tasks.start", { title: "feat: add b", request }, { cwd: repo })) as TaskView);
      await settles(record, "blocked");

      const session = { dir: record.sessionDir, id: record.sessionId };
      const log = await sessionEntries(await sessionFile(session));
      const tellings = log.map((entry) => entry.customType).filter((type) => type === OUTPUT_REPORT_TYPE || type === OUTPUT_STOP_TYPE);
      expect(tellings).toEqual([OUTPUT_REPORT_TYPE, OUTPUT_STOP_TYPE]);
      expect(await lastFactoryState(record.sessionDir, record.sessionId)).toMatchObject({ reason: OUTPUT_LIMIT_REASON });
      await withThread(pi, session, async (engine, thread) => {
        const lastTurn = (await modelRequests(engine, thread)).at(-1)!.turn;
        expect(await engine.awaitTurn(lastTurn)).toMatchObject({ status: "completed" });
      });
      expect(existsSync(join(sessionFolder(session), "late.txt"))).toBe(false);
    } finally {
      await stopToolServer();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

/** The task's log as what a hand-over concerns: each hand-over with its value, each ask, each state. */
async function handOverCourse(record: TaskRecord): Promise<unknown[]> {
  const log = await sessionEntries(await sessionFile({ dir: record.sessionDir, id: record.sessionId }));
  return log.flatMap(({ customType, data }): unknown[] => {
    const { round, value, state } = (data ?? {}) as { round?: number; value?: unknown; state?: string };
    if (customType === HAND_OVER_TYPE) return [{ round, value }];
    if (customType === HAND_OVER_ASK_TYPE) return ["asked"];
    return customType === "factory-state" ? [state] : [];
  });
}

test(
  "a coder's accepted coder_done stands once in the log before the round's outcome, also when its run broke off right after it; a round without one is asked once and goes on, also one started without the tool, which is not asked",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      const repo = await makeThreadRepo(pi, "task_gates: []\n");
      const startTask = async (name: string, ...steps: string[]) => {
        const request = fakePiPrompt(writeFileToolCall(`${name}.txt`, "x\n"), ...steps);
        return recordOf((await callAction("tasks.start", { title: `feat: add ${name}`, request }, { cwd: repo })) as TaskView);
      };
      // It fits the schema: only the receiver's check refuses it.
      const unknownFinding = { ...REPORT, findings: [{ finding: "never-given", answer: "fixed", reason: "r" }] };
      const handingOver = await startTask("b", coderDone(unknownFinding), coderDone(REPORT), reply("handed over"));
      await settles(handingOver, "done");
      expect(await handOverCourse(handingOver)).toEqual(["running", { round: 1, value: REPORT }, "merging", "done"]);

      const brokenOff = await startTask("e", coderDone(REPORT), failingTurn("provider down"));
      await settles(brokenOff, "done");
      expect(await handOverCourse(brokenOff)).toEqual(["running", { round: 1, value: REPORT }, "merging", "done"]);

      const silent = await startTask("c", reply("added c"));
      await settles(silent, "done");
      expect(await handOverCourse(silent)).toEqual(["running", "asked", "merging", "done"]);

      const older = await startTask("d", askSupervisor);
      await settles(older, "waiting_answer");
      const recordPath = threadRecordPath((await sessionThread({ dir: older.sessionDir, id: older.sessionId }))!);
      const { contracts: _, ...olderRecord } = JSON.parse(readFileSync(recordPath, "utf8"));
      writeFileSync(recordPath, JSON.stringify(olderRecord));
      await callAction("tasks.message", { id: older.id, text: fakePiPrompt(reply("added d")) });
      await settles(older, "done");
      expect(await handOverCourse(older)).toEqual(["running", "waiting_answer", "running", "merging", "done"]);

      const { handOvers } = await readRunFacts("all");
      const factsOf = ({ sessionId }: TaskRecord) => handOvers.filter(({ session }) => session === sessionId).map(({ outcome, wasMissing, malformed, refused }) => ({ outcome, wasMissing, malformed, refused }));
      expect([handingOver, silent, older].map(factsOf)).toEqual([
        [{ outcome: "accepted", wasMissing: false, malformed: 0, refused: 1 }],
        [{ outcome: "missing", wasMissing: true, malformed: 0, refused: 0 }],
        [],
      ]);
    } finally {
      await stopToolServer();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "after the output stop any other call is refused and ends the turn; the coder is asked for coder_done, or calls it itself and may correct it",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      const repo = await makeThreadRepo(pi, "task_gates: []\n", { outputStopTokens: 1 });
      const stoppedReport = { ...REPORT, unfinished: { files: [], next_steps: ["write c.txt"] } };
      const stoppedTask = async (...steps: string[]) => {
        const request = fakePiPrompt(readFileToolCall("factory.yaml"), ...steps, reply("never"));
        const record = await recordOf((await callAction("tasks.start", { title: "feat: add b", request }, { cwd: repo })) as TaskView);
        await settles(record, "blocked");
        expect(await lastFactoryState(record.sessionDir, record.sessionId)).toMatchObject({ reason: OUTPUT_LIMIT_REASON });
        return record;
      };
      const correcting = await stoppedTask(coderDone(REPORT), coderDone(stoppedReport));
      expect(await handOverCourse(correcting)).toEqual(["running", { round: 1, value: stoppedReport }, "blocked"]);

      const writing = await stoppedTask(writeFileToolCall("late.txt", "late\n"));
      const session = { dir: writing.sessionDir, id: writing.sessionId };
      await withThread(pi, session, async (engine, thread) => {
        expect(JSON.stringify(await transcriptItems(engine, thread))).toContain(outputStopRefusal(true));
      });
      expect(existsSync(join(sessionFolder(session), "late.txt"))).toBe(false);
      expect(await handOverCourse(writing)).toEqual(["running", "asked", "blocked"]);
    } finally {
      await stopToolServer();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a run that fails on what the coder is told after its accepted coder_done does not count as finished",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      const repo = await makeThreadRepo(pi, "task_gates: []\n");
      const heldBy = join(caseDir, "stream-released");
      const lastAnswer = streamedText(["handed ", "over"], { pauseMs: 0, heldBy });
      const request = fakePiPrompt(writeFileToolCall("b.txt", "the coder's\n"), coderDone(REPORT), lastAnswer);
      const record = await recordOf((await callAction("tasks.start", { title: "feat: add b", request }, { cwd: repo })) as TaskView);
      await until(() => existsSync(`${heldBy}.asked`), STATE_WAIT_MS);
      // The run's end tells the coder of the conflict, and the note that goes with it breaks the provider.
      await writeTask({ ...(await readTask(record.id)), contractNotes: [fakePiPrompt(failingTurn("provider down"))] });
      writeFileSync(join(repo, "b.txt"), "main's\n");
      git(repo, "add", "b.txt");
      git(repo, "commit", "--quiet", "-m", "feat: main's b");
      writeFileSync(heldBy, "");
      await settles(record, "blocked");

      expect(await lastFactoryState(record.sessionDir, record.sessionId)).toMatchObject({ round: 1, reason: "agent_error" });
    } finally {
      await stopToolServer();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a coder_done accepted before the runner died is recorded by the next runner, once and in its round",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      const repo = await makeThreadRepo(pi, "task_gates: []\n");
      const pause = streamedText(["one ", "two"], { pauseMs: 0, heldBy: join(caseDir, "never-released") });
      const request = fakePiPrompt(writeFileToolCall("b.txt", "b\n"), coderDone(REPORT), pause);
      const record = await recordOf((await callAction("tasks.start", { title: "feat: add b", request }, { cwd: repo })) as TaskView);
      const session = { dir: record.sessionDir, id: record.sessionId };
      await until(async () => (await readHandOver(session, CODER_DONE)).kind === "accepted", STATE_WAIT_MS);
      const [runner] = await liveRunners(record);
      process.kill(runner!, "SIGKILL");
      // Until reaped it still holds the task's lock.
      await until(() => !existsSync(`/proc/${runner}`), STATE_WAIT_MS);

      await callAction("tasks.retry", { id: record.id });
      await settles(record, "done");
      expect(await handOverCourse(record)).toEqual(["running", { round: 1, value: REPORT }, "blocked", "running", "asked", "merging", "done"]);
    } finally {
      await stopToolServer();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a message pending when a step ends the turn gets a run of the task's own",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      // The first step is told the output stop; the second ends the turn, the message steered in before it.
      const repo = await makeThreadRepo(pi, "task_gates: []\n", { outputStopTokens: 1 });
      const heldBy = join(caseDir, "stream-released");
      const heldStream = streamedText(["one ", "two"], { pauseMs: 0, heldBy });
      const request = fakePiPrompt(readFileToolCall("factory.yaml"), heldStream, readFileToolCall("factory.yaml"), reply("never"));
      const record = await recordOf((await callAction("tasks.start", { title: "feat: add b", request }, { cwd: repo })) as TaskView);
      const session = { dir: record.sessionDir, id: record.sessionId };
      const isStopTold = async () => (await sessionEntries(await sessionFile(session))).some((entry) => entry.customType === OUTPUT_STOP_TYPE);
      await until(isStopTold, STATE_WAIT_MS);
      await callAction("tasks.message", { id: record.id, text: fakePiPrompt(writeFileToolCall("after.txt", "a\n"), reply("added after")) });
      // Released earlier, the second step could end before the message is there to be pending.
      await withThread(pi, session, async (engine, thread) => {
        const isMessagePending = async () => JSON.stringify(await engine.pendingMessages(thread)).includes("after.txt");
        await until(isMessagePending, STATE_WAIT_MS);
      });
      writeFileSync(heldBy, "");
      await until(() => existsSync(join(sessionFolder(session), "after.txt")), STATE_WAIT_MS);
      await settles(record, "blocked");

      const { rounds } = (await callAction("tasks.get", { id: record.id })) as TaskView;
      expect(rounds.map(({ trigger }) => trigger)).toEqual(["start", "message"]);
    } finally {
      await stopToolServer();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a runner lost during a turn is followed by a retry that goes on in the same thread",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      const repo = await makeThreadRepo(pi, "task_gates: []\n");
      // The runner is killed during the stream: the write after it then waits for a decider, and the turn stays open.
      const pause = streamedText(["one ", "two ", "three ", "four"], { pauseMs: 1000 });
      const request = fakePiPrompt(writeFileToolCall("start.txt", "s\n"), pause, writeFileToolCall("b.txt", "b\n"), reply("added b"));
      const record = await recordOf((await callAction("tasks.start", { title: "feat: add b", request }, { cwd: repo })) as TaskView);
      const session = { dir: record.sessionDir, id: record.sessionId };
      await until(() => existsSync(join(sessionFolder(session), "start.txt")), STATE_WAIT_MS);
      const thread = await sessionThread(session);
      const [runner] = await liveRunners(record);
      process.kill(runner!, "SIGKILL");
      // Until reaped it still holds the task's lock.
      await until(() => !existsSync(`/proc/${runner}`), STATE_WAIT_MS);

      await callAction("tasks.retry", { id: record.id });
      await settles(record, "done");

      expect(git(repo, "show", "main:start.txt")).toBe("s");
      expect(await sessionThread(session)).toBe(thread);
    } finally {
      await stopToolServer();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a thread coder's question ends its turn, and the answer resumes the task",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      const repo = await makeThreadRepo(pi, "task_gates: []\n");
      const request = fakePiPrompt(askSupervisor, writeFileToolCall("after-ask.txt", "a\n"), reply("asked"));
      const record = await recordOf((await callAction("tasks.start", { title: "feat: add b", request }, { cwd: repo })) as TaskView);
      await settles(record, "waiting_answer");
      const session = { dir: record.sessionDir, id: record.sessionId };
      expect(existsSync(join(sessionFolder(session), "after-ask.txt"))).toBe(false);

      await callAction("tasks.message", { id: record.id, text: fakePiPrompt(writeFileToolCall("b.txt", "b\n"), reply("added b")) });
      await settles(record, "done");
      expect(git(repo, "show", "main:b.txt")).toBe("b");
    } finally {
      await stopToolServer();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a message that reaches a thread coder's host once its wave task is done becomes a note of the wave",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      const gateStarted = join(caseDir, "gate-started");
      const gateReleased = join(caseDir, "gate-released");
      // Only the merge of the coder's change is held: the gate proof of the wave's base has no b.txt.
      const heldGate = `if [ -f b.txt ]; then touch '${gateStarted}'; while [ ! -f '${gateReleased}' ]; do sleep 0.1; done; fi`;
      const repo = await makeThreadRepo(pi, Bun.YAML.stringify({ task_gates: [["bash", "-c", heldGate]] }));

      const request = fakePiPrompt(writeFileToolCall("b.txt", "b\n"), reply("added b"));
      const wave = await startWave(repo, [{ key: "a", title: "feat: add b", request, review: false }]);
      await until(() => existsSync(gateStarted), STATE_WAIT_MS);
      const record = (await listTasks()).find((task) => task.wave === wave.id)!;
      // As a message accepted before the merge began: the runner sends it once the task is done.
      appendFileSync(taskInboxPath(record.id), `${JSON.stringify({ text: "IMPORTANT" })}\n`);
      writeFileSync(gateReleased, "");
      await settles(record, "done");

      const notes = (await readWave(wave.id)).events.filter((event) => event.kind === "note");
      expect(notes).toEqual([expect.objectContaining({ taskId: record.id, to: "a", text: expect.stringContaining("IMPORTANT") })]);
    } finally {
      await stopToolServer();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,);

/**
 * A task whose runner meets an engine service too old to start its coder until `replaceEngine`; resolves once the coder
 * waits. The runner is a process of its own: a preload stands in for the older service.
 */
async function startOnOutdatedEngine(pi: ReturnType<typeof fakePiEngine>, request: string) {
  const outdatedMark = join(caseDir, "engine-outdated");
  writeFileSync(outdatedMark, "");
  const preload = join(caseDir, "outdated-engine.ts");
  const bridge = join(import.meta.dirname, "..", "..", "..", "harness-bridge", "src");
  writeFileSync(
    preload,
    `import { existsSync } from "node:fs";
import { EngineError } from "${join(bridge, "index.ts")}";
import { PiEngine } from "${join(bridge, "pi", "engine.ts")}";
const { createSession } = PiEngine.prototype;
PiEngine.prototype.createSession = function (input) {
  return existsSync("${outdatedMark}") ? Promise.reject(new EngineError("outdated", "no such method")) : createSession.call(this, input);
};
`,
  );
  Object.assign(process.env, { BUN_OPTIONS: `--preload=${preload}`, FACTORY_OUTDATED_ENGINE_RETRY_MS: "50" });
  const repo = await makeThreadRepo(pi, Bun.YAML.stringify({ task_gates: [] }));
  const record = await recordOf((await callAction("tasks.start", { title: "feat: add b", request }, { cwd: repo })) as TaskView);
  await until(() => readFileSync(join(tasksDir(), `${record.id}.log`), "utf8").includes("older version"), STATE_WAIT_MS);
  return { repo, record, replaceEngine: () => rmSync(outdatedMark) };
}

test(
  "a coder whose engine service is too old starts once it is replaced, with a message sent meanwhile",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      const { repo, record, replaceEngine } = await startOnOutdatedEngine(pi, fakePiPrompt(writeFileToolCall("b.txt", "b\n"), reply("added b")));
      await callAction("tasks.message", { id: record.id, text: "SENT WHILE WAITING" });
      await until(async () => (await messagesTaken(record)).length === 1, STATE_WAIT_MS);
      replaceEngine();
      await settles(record, "done");

      expect(git(repo, "show", "main:b.txt")).toBe("b");
      await withThread(pi, { dir: record.sessionDir, id: record.sessionId }, async (engine, thread) => {
        expect(JSON.stringify((await engine.transcript(thread)).items)).toContain("SENT WHILE WAITING");
      });
    } finally {
      await stopToolServer();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test.each(["the live runner takes", "stops the runner"])(
  "a cancel that %s ends a coder's wait for a newer engine service, without a thread",
  async (way) => {
    const pi = fakePiEngine(caseDir);
    try {
      const { record } = await startOnOutdatedEngine(pi, fakePiPrompt(reply("never")));
      await callAction("tasks.message", { id: record.id, text: "a message that must not start the coder" });
      await until(async () => (await messagesTaken(record)).length === 1, STATE_WAIT_MS);
      if (way === "stops the runner") await callAction("tasks.cancel", { id: record.id });
      else appendFileSync(taskInboxPath(record.id), `${JSON.stringify({ text: "/factory cancel" })}\n`);
      await settles(record, "cancelled");

      expect(await sessionThread({ dir: record.sessionDir, id: record.sessionId })).toBeNull();
    } finally {
      await stopToolServer();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a task cancelled during its run end stays cancelled: a waiting message gets no run",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      const gateStarted = join(caseDir, "gate-started");
      // The gate proof of the wave's base runs it too: only the coder's change is held, until the cancel kills it.
      const heldGate = `if [ -f b.txt ]; then touch '${gateStarted}'; sleep 600; fi`;
      const repo = await makeThreadRepo(pi, Bun.YAML.stringify({ gates: [["bash", "-c", heldGate]] }));

      const request = fakePiPrompt(writeFileToolCall("b.txt", "b\n"), reply("added b"));
      const wave = await startWave(repo, [{ key: "a", title: "feat: add b", request, review: false }]);
      await until(() => existsSync(gateStarted), STATE_WAIT_MS);
      const record = (await listTasks()).find((task) => task.wave === wave.id)!;
      await callAction("tasks.message", { id: record.id, text: fakePiPrompt(writeFileToolCall("c.txt", "c\n"), reply("added c")) });
      // Not `tasks.cancel`: that stops the runner first. This is a cancel the live runner takes itself.
      appendFileSync(taskInboxPath(record.id), `${JSON.stringify({ text: "/factory cancel" })}\n`);
      await settles(record, "cancelled");

      expect(existsSync(join(sessionFolder({ dir: record.sessionDir, id: record.sessionId }), "c.txt"))).toBe(false);
    } finally {
      await stopToolServer();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a message sent during the round's gates starts a message round before the task ends, and is the task's one follow-up",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      const gateStarted = join(caseDir, "gate-started");
      const gateReleased = join(caseDir, "gate-released");
      // The gate proof of the wave's base runs it too: only the coder's change is held.
      const heldGate = `if [ -f b.txt ]; then touch '${gateStarted}'; while [ ! -f '${gateReleased}' ]; do sleep 0.1; done; fi`;
      const repo = await makeThreadRepo(pi, Bun.YAML.stringify({ gates: [["bash", "-c", heldGate]] }));

      const request = fakePiPrompt(writeFileToolCall("b.txt", "b\n"), reply("added b"));
      // Only a wave's task runs gates in its rounds.
      const wave = await startWave(repo, [{ key: "a", title: "feat: add b", request, review: false }]);
      await until(() => existsSync(gateStarted), STATE_WAIT_MS);
      const record = (await listTasks()).find((task) => task.wave === wave.id)!;
      const message = fakePiPrompt(writeFileToolCall("c.txt", "c\n"), reply("added c"));
      await callAction("tasks.message", { id: record.id, text: message });
      writeFileSync(gateReleased, "");
      await settles(record, "done");

      const { rounds, merged } = (await callAction("tasks.get", { id: record.id })) as TaskView;
      expect(rounds.map(({ trigger }) => trigger)).toEqual(["start", "message"]);
      expect(git(repo, "show", `${merged}:c.txt`)).toBe("c");
      const log = await sessionEntries(await sessionFile({ dir: record.sessionDir, id: record.sessionId }));
      expect(followUpMessages(log as { type: string }[])).toEqual([expect.stringContaining(message)]);
    } finally {
      await stopToolServer();
      await pi.stop();
    }
  },
  ENGINE_TEST_TIMEOUT_MS,
);

describe("the messages of the coder's pool", () => {
  const agents = useInProcessAgents();
  beforeEach(() => agents.isolated());
  // After `isolated`, which points the client at the tool server: that one would start runners of its own.
  useInProcessPools();

  /** A lone task `title` whose thread coder starts with `request`; with `task_gates` its merge runs. */
  async function coderTask(request: string, taskGates: string[][] = [], title = "feat: add b") {
    const repo = makeRepo();
    writeFileSync(join(repo, "factory.yaml"), Bun.YAML.stringify({ gates: [], task_gates: taskGates }));
    git(repo, "commit", "--quiet", "--all", "-m", "gates");
    const record = fakeRecord(ID_1, repo);
    git(repo, "branch", record.branch, "main");
    await writeTask(record);
    const settings = { branch: "main", maxRounds: 3, lane: "fast" };
    const start = `/factory start ${JSON.stringify({ title, request, settings, agents: { coder: { tier: "big", model: FAKE_PI_MODEL_ID, thinking: null } } })}`;
    return { record, start, seat: (await coderSeat(record))! };
  }

  const run = (record: TaskRecord, command: string) => runTaskCommand(record.id, record.sessionDir, record.sessionId, taskInboxPath(record.id), "coder", command);
  const sessionOf = (record: TaskRecord): AgentSession => ({ dir: record.sessionDir, id: record.sessionId });
  const snapshotOf = async (record: TaskRecord) => rebuild(await sessionEntries(await sessionFile(sessionOf(record))))!;
  /** Stores a message of the partner and signals the task's runner, as the tool server does. */
  async function tell({ pool, post, partner }: CoderSeat, text: string): Promise<void> {
    await messageClient.postMessage({ kind: "message", pool, from: partner, to: post, text });
    signalTaskChanged(ID_1);
  }
  const ask = ({ pool, post, partner }: CoderSeat, fallback: string | null) => messageClient.postMessage({ kind: "question", pool, from: post, to: partner, text: "WHICH-WAY", default: fallback });
  const answer = ({ pool, post, partner }: CoderSeat, question: MessageId, text: string) => messageClient.postMessage({ kind: "answer", question, pool, from: partner, to: post, text, data: { author: "owner" } });
  const isAllConfirmed = async (seat: CoderSeat) => (await messageClient.pendingMessages(seat.post)).length === 0;

  /** How often the coder's conversation holds `text`. */
  async function readCount(record: TaskRecord, text: string): Promise<number> {
    const items = await transcriptItems((await connectEngine(() => {}))!, (await sessionThread(sessionOf(record)))!);
    return JSON.stringify(items.filter((item) => item.type === "user")).split(text).length - 1;
  }

  /** A step that called the pool tool, as the runner sees it; the question itself is the test's. */
  const askStepWith = (tool: string) => toolCall({ name: `mcp__factory__${tool}`, input: { action: "ask", to: "supervisor", message: "WHICH-WAY" }, output: "stored" });
  const askStep = askStepWith("intercom");

  /** Starts a coder that holds between two steps until `meanwhile` has run, then plays `rest`; ends with its runner. */
  async function runWithPause(rest: string[], meanwhile: (task: { record: TaskRecord; seat: CoderSeat }) => Promise<void>) {
    const heldBy = join(caseDir, "stream-released");
    const task = await coderTask(fakePiPrompt(writeFileToolCall("b.txt", "b\n"), streamedText(["one ", "two"], { pauseMs: 0, heldBy }), ...rest));
    const running = run(task.record, task.start);
    await until(() => existsSync(join(sessionFolder(sessionOf(task.record)), "b.txt")), STATE_WAIT_MS);
    await meanwhile(task);
    writeFileSync(heldBy, "");
    expect(await running).toBe(0);
    return task;
  }

  /** A task that waits for the answer to `question`. */
  async function pausedTask(step = askStep) {
    let question: PoolMessage | undefined;
    const task = await runWithPause([step, writeFileToolCall("after-ask.txt", "a\n"), reply("asked")], async ({ seat }) => {
      question = await ask(seat, null);
    });
    expect(await stateOf(task.record)).toBe("waiting_answer");
    return { ...task, question: question! };
  }

  test(
    "what a coder handed over is its last message, not the short reply that ended its run",
    async () => {
      const { record, start } = await coderTask(fakePiPrompt(writeFileToolCall("b.txt", "b\n"), coderDone(REPORT), reply("SHORT-REPLY")));
      await run(record, start);
      expect(JSON.stringify(await agentSessionEntries(sessionOf(record)))).toContain("SHORT-REPLY");
      const { handoff, lastMessage, hasOpenPoints } = await sessionSummary(sessionOf(record));
      expect(handoff).toContain(REPORT.done);
      expect([lastMessage, hasOpenPoints]).toEqual([handoff, false]);
    },
    ENGINE_TEST_TIMEOUT_MS,
  );

  test(
    "a task in plain words lands under the title its coder hands over in a turn once the message it gave aside was refused; its report stays the last message",
    async () => {
      const heldBy = join(caseDir, "answer-released");
      const refusedAnswer = outsideReply(JSON.stringify({ title: "Still plain words", body: "" }), { heldBy });
      const request = fakePiPrompt(writeFileToolCall("b.txt", "b\n"), coderDone(REPORT), reply("SHORT-REPLY"), refusedAnswer);
      const { record, start } = await coderTask(request, [], "Add b");
      const running = run(record, start);
      await until(() => existsSync(`${heldBy}.asked`), STATE_WAIT_MS);
      // The note goes with the coder's next turn, the one that asks for the message.
      const message: CommitMessage = { title: "feat: add b by tool", body: "" };
      const handsOverMessage = fakePiPrompt(callServerTool("factory", COMMIT_MESSAGE.name, message), reply("MESSAGE-REPLY"));
      await writeTask({ ...(await readTask(record.id)), contractNotes: [handsOverMessage] });
      writeFileSync(heldBy, "");
      expect(await running).toBe(0);

      expect([git(record.repo, "log", "-1", "--format=%s", "main"), (await readTask(record.id)).title]).toEqual([message.title, message.title]);
      expect(await handOverFacts(record)).toEqual(["tool accepted, 0 refused", "tool accepted, 1 refused"]);
      const conversation = JSON.stringify(await agentSessionEntries(sessionOf(record)));
      for (const text of ["SHORT-REPLY", "MESSAGE-REPLY", "no conventional commit title"]) expect(conversation).toContain(text);
      const { handoff, lastMessage } = await sessionSummary(sessionOf(record));
      expect(handoff).toContain(REPORT.done);
      expect(lastMessage).toBe(handoff);
    },
    ENGINE_TEST_TIMEOUT_MS,
  );

  test(
    "a question asked by the tool's older name pauses the task before the next step too",
    async () => {
      const { record } = await pausedTask(askStepWith("factory_message"));
      expect(existsSync(join(sessionFolder(sessionOf(record)), "after-ask.txt"))).toBe(false);
    },
    ENGINE_TEST_TIMEOUT_MS,
  );

  test(
    "a question without a default pauses the task with its message id before the next step; a plain message leaves it paused, the owner's answer resumes the same round with both and is named as the owner's",
    async () => {
      const { record, seat, question } = await pausedTask();
      expect(await snapshotOf(record)).toMatchObject({ question: "WHICH-WAY", questionMessage: question.id });
      expect(existsSync(join(sessionFolder(sessionOf(record)), "after-ask.txt"))).toBe(false);

      await tell(seat, "PLAIN");
      await run(record, MESSAGES_COMMAND);
      expect([await stateOf(record), await readCount(record, "PLAIN")]).toEqual(["waiting_answer", 0]);

      await answer(seat, question.id, "THIS-WAY");
      await run(record, MESSAGES_COMMAND);
      expect(await snapshotOf(record)).toMatchObject({ state: "done", round: 1 });
      expect([await readCount(record, "PLAIN"), await readCount(record, "THIS-WAY"), await isAllConfirmed(seat)]).toEqual([1, 1, true]);
      expect(await readCount(record, "The owner wrote this message")).toBe(1);
    },
    ENGINE_TEST_TIMEOUT_MS,
  );

  test(
    "a line of the runner's inbox that comes during the asking step reaches the coder before the question pauses the task",
    async () => {
      let question: PoolMessage | undefined;
      const { record } = await runWithPause([askStep, writeFileToolCall("after-ask.txt", "a\n"), reply("asked")], async (task) => {
        question = await ask(task.seat, null);
        const text = `CONTRACT-NOTE ${fakePiPrompt(writeFileToolCall("note-read.txt", "n\n"), writeFileToolCall("after-note.txt", "n\n"), reply("read"))}`;
        appendFileSync(taskInboxPath(task.record.id), `${JSON.stringify({ text })}\n`);
        await until(async () => (await messagesTaken(task.record)).includes(text), STATE_WAIT_MS);
      });
      expect(await snapshotOf(record)).toMatchObject({ state: "waiting_answer", round: 1, questionMessage: question!.id });
      expect(await readCount(record, "CONTRACT-NOTE")).toBe(1);
      const written = ["note-read.txt", "after-note.txt", "after-ask.txt"].filter((name) => existsSync(join(sessionFolder(sessionOf(record)), name)));
      expect(written).toEqual(["note-read.txt"]);
    },
    ENGINE_TEST_TIMEOUT_MS,
  );

  test(
    "a partner's plain message steered in during the asking step delays no pause and is read once, with the answer",
    async () => {
      let question: PoolMessage | undefined;
      const { record, seat } = await runWithPause([askStep, writeFileToolCall("after-ask.txt", "a\n"), reply("asked")], async (task) => {
        question = await ask(task.seat, null);
        await tell(task.seat, "PLAIN");
        await until(async () => (await messagesTaken(task.record)).some((taken) => taken.includes("PLAIN")), STATE_WAIT_MS);
      });
      expect([await stateOf(record), await readCount(record, "PLAIN"), await isAllConfirmed(seat)]).toEqual(["waiting_answer", 0, false]);

      await answer(seat, question!.id, "THIS-WAY");
      await run(record, MESSAGES_COMMAND);
      expect([await readCount(record, "PLAIN"), await readCount(record, "THIS-WAY"), await isAllConfirmed(seat)]).toEqual([1, 1, true]);
    },
    ENGINE_TEST_TIMEOUT_MS,
  );

  test(
    "an older release's runner argument and inbox line with sender lines are posted into the pool and read once, the line's offset stored after its post",
    async () => {
      const { record, seat } = await pausedTask();
      const inboxPath = taskInboxPath(record.id);
      appendFileSync(inboxPath, `${JSON.stringify({ text: "From the supervisor:\nOLDER-LINE" })}\n`);
      const isLineTakenOver = async () => (await readInboxOffset(inboxPath)) === statSync(inboxPath).size;
      // The resumed run stays open until the line has reached the coder: one that waits at the merge gets a round of its own.
      const heldBy = join(caseDir, "older-release-released");
      const resumed = fakePiPrompt(streamedText(["one ", "two"], { pauseMs: 0, heldBy }), reply("read"));
      const offsetsAtPost: number[] = [];
      const say = messageClient.say;
      const posted = spyOn(messageClient, "say").mockImplementation(async (message) => {
        offsetsAtPost.push(await readInboxOffset(inboxPath));
        return say(message);
      });
      try {
        const running = run(record, `From your orchestrator:\nOLDER-ARGUMENT ${resumed}`);
        await until(isLineTakenOver, STATE_WAIT_MS);
        writeFileSync(heldBy, "");
        expect(await running).toBe(0);
      } finally {
        posted.mockRestore();
      }

      expect(offsetsAtPost).toEqual([0, 0]);
      expect(await isLineTakenOver()).toBe(true);
      expect(await snapshotOf(record)).toMatchObject({ state: "done", round: 1 });
      expect([await readCount(record, "OLDER-ARGUMENT"), await readCount(record, "OLDER-LINE"), await isAllConfirmed(seat)]).toEqual([1, 1, true]);
    },
    ENGINE_TEST_TIMEOUT_MS,
  );

  test(
    "the return of a pausing question resumes its round",
    async () => {
      const { record, seat, question } = await pausedTask();
      const { standing } = coderKind;
      const partnerEnded = spyOn(coderKind, "standing").mockImplementation(async (pool, address) =>
        address === seat.partner ? { state: "ended", inCharge: null } : standing(pool, address),
      );
      try {
        await messageClient.pendingMessages(seat.partner);
        await run(record, MESSAGES_COMMAND);
      } finally {
        partnerEnded.mockRestore();
      }
      expect(await snapshotOf(record)).toMatchObject({ state: "done", round: 1 });
      expect(await readCount(record, `your message ${question.id} never reached`)).toBe(1);
    },
    ENGINE_TEST_TIMEOUT_MS,
  );

  const settledQuestions: { name: string; settle: (seat: CoderSeat) => Promise<void> }[] = [
    {
      name: "answered when the turn ends",
      settle: async (seat) => {
        const { id } = await ask(seat, null);
        await answer(seat, id, "THIS-WAY");
      },
    },
    { name: "with a default", settle: async (seat) => void (await ask(seat, "go left")) },
  ];
  for (const { name, settle } of settledQuestions) {
    test(
      `a question ${name} never pauses the task`,
      async () => {
        const { record } = await runWithPause([askStep, reply("added b")], ({ seat }) => settle(seat));
        const states = (await sessionEntries(await sessionFile(sessionOf(record)), "factory-state")).map((entry) => (entry.data as { state: string }).state);
        expect(states).not.toContain("waiting_answer");
        expect(states.at(-1)).toBe("done");
      },
      ENGINE_TEST_TIMEOUT_MS,
    );
  }

  test(
    "messages stored before the start, during a round and during the merge at its run's end each reach the coder once",
    async () => {
      const [gateStarted, gateReleased, heldBy] = ["gate-started", "gate-released", "stream-released"].map((name) => join(caseDir, name)) as [string, string, string];
      const heldGate = `if [ -f b.txt ]; then touch '${gateStarted}'; while [ ! -f '${gateReleased}' ]; do sleep 0.1; done; fi`;
      const request = fakePiPrompt(writeFileToolCall("b.txt", "b\n"), streamedText(["one ", "two"], { pauseMs: 0, heldBy }), reply("added b"));
      const { record, start, seat } = await coderTask(request, [["bash", "-c", heldGate]]);
      await tell(seat, "BEFORE-START");
      const running = run(record, start);
      await until(() => existsSync(join(sessionFolder(sessionOf(record)), "b.txt")), STATE_WAIT_MS);
      await tell(seat, "DURING-ROUND");
      await until(async () => (await messagesTaken(record)).length === 2, STATE_WAIT_MS);
      writeFileSync(heldBy, "");
      await until(() => existsSync(gateStarted), STATE_WAIT_MS);
      await tell(seat, "AT-RUN-END");
      writeFileSync(gateReleased, "");
      await running;

      const texts = ["BEFORE-START", "DURING-ROUND", "AT-RUN-END"];
      expect(await Promise.all(texts.map((text) => readCount(record, text)))).toEqual([1, 1, 1]);
      expect((await messagesTaken(record)).map((taken) => texts.find((text) => taken.includes(text)))).toEqual(texts);
      expect(await isAllConfirmed(seat)).toBe(true);
    },
    ENGINE_TEST_TIMEOUT_MS,
  );

  test(
    "a message the coder read before its runner died is only confirmed by the next one; one it never got is given with the next run, both logged once",
    async () => {
      const { record, start, seat } = await coderTask(fakePiPrompt(reply("nothing to change")));
      await tell(seat, "READ-BEFORE-CRASH");
      const unconfirmed = spyOn(messageClient, "confirmMessages").mockRejectedValue(new Error("the runner died"));
      try {
        await run(record, start);
      } finally {
        unconfirmed.mockRestore();
      }
      const { round } = await snapshotOf(record);
      expect(await isAllConfirmed(seat)).toBe(false);
      await run(record, MESSAGES_COMMAND);
      expect([await isAllConfirmed(seat), (await snapshotOf(record)).round, await readCount(record, "READ-BEFORE-CRASH")]).toEqual([true, round, 1]);

      await tell(seat, "NEVER-GOT");
      const { message, text } = (await messageClient.pendingMessages(seat.post))[0]!;
      const entry = { type: "custom", customType: "factory-message", timestamp: new Date().toISOString(), data: { text, message: message.id } };
      appendFileSync((await sessionFile(sessionOf(record)))!, `${JSON.stringify(entry)}\n`);
      await run(record, MESSAGES_COMMAND);
      expect((await snapshotOf(record)).round).toBe(round);
      await tell(seat, "NEXT");
      await run(record, MESSAGES_COMMAND);
      expect([await readCount(record, "NEVER-GOT"), await readCount(record, "NEXT"), await isAllConfirmed(seat)]).toEqual([1, 1, true]);
      expect((await messagesTaken(record)).filter((taken) => taken.includes("NEVER-GOT"))).toHaveLength(1);
    },
    ENGINE_TEST_TIMEOUT_MS,
  );
});
