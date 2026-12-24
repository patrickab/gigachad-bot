/**
 * A task's coder as an engine thread (`thread-task.ts`): on the Pi engine with harness-bridge's fake native Pi, a task
 * started with an engine configured asks its supervisor and waits, the answer continues the same thread, a message that
 * comes while it is asked for its commit message joins the round, and the round's commit lands on the target.
 */
import { expect, test } from "bun:test";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { callServerTool, fakePiPrompt, outsideReply, reply, writeFileToolCall } from "../../../harness-bridge/test/support/fakePi.ts";
import { sessionThread } from "../agents/agent-runs.ts";
import { agentSessionEntries } from "../agents/thread-transcript.ts";
import { toolServerPaths } from "../agents/tool-server.ts";
import { TIERS } from "../answers.ts";
import { lockHeld } from "../base/lock.ts";
import { agentConfigPath } from "../base/settings.ts";
import { stopProcesses } from "../base/spawn.ts";
import { callAction, type TaskView } from "../core.ts";
import { caseDir, commitSettings, fakePiEngine, git, makeRepo, recordOf, runnerEnded, stateOf, until, useCoreFixture } from "./core-test-kit.ts";
import type { TaskRecord } from "./tasks.ts";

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
      writeFileSync(agentConfigPath(), pi.agentsYaml({ agents: true }));
      const modelsPath = join(caseDir, "agent", "factory", "models.yaml");
      writeFileSync(modelsPath, Bun.YAML.stringify([...(Bun.YAML.parse(readFileSync(modelsPath, "utf8")) as string[]), FAKE_PI_MODEL_ID]));
      const repo = makeRepo();
      writeFileSync(join(repo, "factory.yaml"), "changelog: true\n");
      git(repo, "add", "-A");
      git(repo, "commit", "-qm", "chore: settings");
      commitSettings(repo, { models: Object.fromEntries(TIERS.map((tier) => [tier, FAKE_PI_MODEL_ID])) });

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
