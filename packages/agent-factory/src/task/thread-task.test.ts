/**
 * A task's coder as an engine thread (`thread-task.ts`): on the Pi engine with harness-bridge's fake native Pi, a task
 * started with an engine configured asks its supervisor and waits, the answer continues the same thread, a message that
 * comes while it is asked for its commit message joins the round, one that comes during the round's gates gets a round of
 * its own, one that reaches it once its wave task is done becomes a note of the wave, and the round's commit lands on the
 * target. Its factory entries move the task's marker, its transcript does not. Between two steps of a run its worktree
 * gets the moved target, it is told to report and then to stop at its output limit, and its question ends the turn. A
 * message pending at such a stop gets a run of the task's own, and a runner lost during a turn is followed by one that
 * goes on in the same thread. A task cancelled during its run end stays cancelled.
 */
import { expect, test } from "bun:test";
import { appendFileSync, existsSync, mkdirSync, readFileSync, statSync, watch, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { Engine, SessionId } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";
import { callServerTool, fakePiNativeCommand, fakePiPrompt, outsideReply, readFileToolCall, reply, streamedText, writeFileToolCall } from "../../../harness-bridge/test/support/fakePi.ts";
import type { AgentSession } from "../agents/agent-contexts.ts";
import { sessionEntries, sessionFile, sessionThread } from "../agents/agent-runs.ts";
import { agentSessionEntries, modelRequests, transcriptItems } from "../agents/thread-transcript.ts";
import { toolServerPaths } from "../agents/tool-server.ts";
import { TIERS, type StoredSettings } from "../answers.ts";
import { lockHeld } from "../base/lock.ts";
import { sessionFolder } from "../base/session-move.ts";
import { agentConfigPath } from "../base/settings.ts";
import { stopProcesses } from "../base/spawn.ts";
import { callAction, type TaskView } from "../core.ts";
import { readWave } from "../wave/wave-store.ts";
import { commitSettings, fakePiEngine, git, until } from "../base/base-test-kit.ts";
import { caseDir, recordOf, runnerEnded, stateEntry, stateOf, TASK_ENTRY, useCoreFixture, writeRestingTask, writeSession } from "./core-test-kit.ts";
import { registeredRepo, startWave } from "../actions/actions-test-kit.ts";
import { liveRunners, taskInboxPath } from "./launch.ts";
import { OUTPUT_LIMIT_REASON, OUTPUT_REPORT_TYPE, OUTPUT_STOP_TYPE } from "./output-limits.ts";
import { lastFactoryState } from "./session-inbox.ts";
import { followUpMessages } from "./state.ts";
import { listTasks, taskChangedPath, tasksDir, type TaskRecord } from "./tasks.ts";

useCoreFixture();

const ENGINE_TEST_TIMEOUT_MS = 180_000;
const STATE_WAIT_MS = 90_000;
/** A model the fake Pi harness offers. */
const FAKE_PI_MODEL_ID = "fake/echo";
/** Words of the ask for the commit message, which stays outside the coder's conversation unless a message joins it. */
const COMMIT_MESSAGE_ASK = "Write its commit message";

async function stopToolServer(): Promise<void> {
  const { lock } = toolServerPaths();
  if (!existsSync(lock)) return;
  const pid = Number(readFileSync(lock, "utf8").split(" ")[0]);
  await stopProcesses(async () => ((await lockHeld(lock)) ? [pid] : []), "the tool server");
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
  "with an engine the coder runs as a thread: its ask waits for the answer, the same thread runs it; a message sent while it is asked aside reaches it before the merge; all of it lands with the changelog entry it is asked for",
  async () => {
    const pi = fakePiEngine(caseDir);
    try {
      const repo = await makeThreadRepo(pi, "changelog: true\n");
      const request = fakePiPrompt(callServerTool("factory", "factory_ask_supervisor", { question: "QUESTION?" }), reply("asked"));
      const record = await recordOf((await callAction("tasks.start", { title: "feat: add b", request }, { cwd: repo })) as TaskView);
      await settles(record, "waiting_answer");
      const session = { dir: record.sessionDir, id: record.sessionId };
      const thread = await sessionThread(session);
      expect(thread).not.toBeNull();

      const heldBy = join(caseDir, "answer-released");
      const asideAnswer = outsideReply("feat: add b\n\n- b is new\n\n## Changelog\n- ASIDE-ENTRY", { heldBy });
      await callAction("tasks.message", { id: record.id, text: fakePiPrompt(writeFileToolCall("b.txt", "b\n"), reply("added b"), asideAnswer) });
      await until(() => existsSync(`${heldBy}.asked`), STATE_WAIT_MS);
      expect(JSON.stringify(await agentSessionEntries(session))).not.toContain(COMMIT_MESSAGE_ASK);
      await callAction("tasks.message", { id: record.id, text: fakePiPrompt(writeFileToolCall(".factory-scratch/probe.txt", "probe\n"), writeFileToolCall("c.txt", "c\n"), reply("added c")) });
      writeFileSync(heldBy, "");
      await settles(record, "done");

      expect(git(repo, "show", "main:b.txt")).toBe("b");
      expect(git(repo, "show", "main:c.txt")).toBe("c");
      expect(git(repo, "ls-tree", "-r", "--name-only", "main")).not.toContain(".factory-scratch");
      expect(git(repo, "show", "main:CHANGELOG.md")).toContain("- ASIDE-ENTRY");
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
  "the coder's notes, question and state move the task's marker once they are in its log; a streamed answer does not",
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
        callServerTool("factory", "factory_note", { kind: "risk", text: "RISK" }),
        callServerTool("factory", "factory_ask_supervisor", { question: "QUESTION?" }),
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
      expect(entryTypes.slice(-3)).toEqual(["factory-note", "factory-question", "factory-state"]);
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
      const ask = callServerTool("factory", "factory_ask_supervisor", { question: "QUESTION?" });
      const request = fakePiPrompt(ask, writeFileToolCall("after-ask.txt", "a\n"), reply("asked"));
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
