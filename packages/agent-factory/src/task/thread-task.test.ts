/**
 * A task's coder as an engine thread (`thread-task.ts`): on the Pi engine with harness-bridge's fake native Pi, a task
 * started with an engine configured asks its supervisor and waits, the answer continues the same thread, a message that
 * comes while it is asked for its commit message joins the round, one that comes during the round's gates gets a round of
 * its own, and the round's commit lands on the target. Its factory entries move the task's marker, its transcript does not.
 */
import { expect, test } from "bun:test";
import { existsSync, mkdirSync, readFileSync, statSync, watch, writeFileSync } from "node:fs";
import { join } from "node:path";
import { callServerTool, fakePiPrompt, outsideReply, reply, streamedText, writeFileToolCall } from "../../../harness-bridge/test/support/fakePi.ts";
import { sessionFile, sessionThread } from "../agents/agent-runs.ts";
import { agentSessionEntries } from "../agents/thread-transcript.ts";
import { toolServerPaths } from "../agents/tool-server.ts";
import { TIERS } from "../answers.ts";
import { lockHeld } from "../base/lock.ts";
import { sessionFolder } from "../base/session-move.ts";
import { agentConfigPath } from "../base/settings.ts";
import { stopProcesses } from "../base/spawn.ts";
import { callAction, type TaskView } from "../core.ts";
import { caseDir, commitSettings, fakePiEngine, git, recordOf, registeredRepo, runnerEnded, startWave, stateOf, until, useCoreFixture } from "./core-test-kit.ts";
import { sessionEntries } from "./session-inbox.ts";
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
async function makeThreadRepo(pi: ReturnType<typeof fakePiEngine>, factoryYaml: string): Promise<string> {
  writeFileSync(agentConfigPath(), pi.agentsYaml({ agents: true }));
  const modelsPath = join(caseDir, "agent", "factory", "models.yaml");
  writeFileSync(modelsPath, Bun.YAML.stringify([...(Bun.YAML.parse(readFileSync(modelsPath, "utf8")) as string[]), FAKE_PI_MODEL_ID]));
  const repo = await registeredRepo();
  writeFileSync(join(repo, "factory.yaml"), factoryYaml);
  git(repo, "add", "-A");
  git(repo, "commit", "-qm", "chore: settings");
  commitSettings(repo, { models: Object.fromEntries(TIERS.map((tier) => [tier, FAKE_PI_MODEL_ID])) });
  return repo;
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
      await callAction("tasks.message", { id: record.id, text: fakePiPrompt(writeFileToolCall("c.txt", "c\n"), reply("added c")) });
      writeFileSync(heldBy, "");
      await settles(record, "done");

      expect(git(repo, "show", "main:b.txt")).toBe("b");
      expect(git(repo, "show", "main:c.txt")).toBe("c");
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
