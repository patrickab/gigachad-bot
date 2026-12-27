/**
 * Orchestrators and coders that message through the pools, end to end (`scenario-kit.ts`): the real tool server holds the messages,
 * the real wave runners fetch them, the model is scripted as orchestrators and coders.
 * - The waves serve goals of two plans. The link between them is set once both work, so that neither waits to start
 * - The asker's coder waits until its orchestrator read the reply: without a wake its wave would never go on
 * - A coder's question goes up to the supervisor and its answer back down, as messages the tool server keeps across its
 *   own restart
 * - No step waits for a time: a missed reaction to a message shows as a step that takes the 10 s of a runner's own look
 */
import { expect } from "bun:test";
import { readFileSync } from "node:fs";
import { MESSAGE_TOOL_NAME } from "../agents/message-host.ts";
import { poolName, postAddress } from "../agents/messages.ts";
import { toolServerPaths } from "../agents/tool-server.ts";
import { lockHolderPid } from "../base/lock.ts";
import { messagesTaken, recordById } from "../task/core-test-kit.ts";
import { openOrchestratorQuestion } from "../wave/wave-questions.ts";
import { listWaves } from "../wave/wave-store.ts";
import { isPoolMessage, scenario, verdict, write, type Case, type Script } from "./scenario-kit.ts";

const ASKER = "feat: add asker";
const RESTER = "feat: add rester";
const PEER_QUESTION = "Which name does your export get?";
const PEER_REPLY = "It is named shared";
const SUPERVISOR_QUESTION = "Which of the two formats does the owner want?";
const SUPERVISOR_ANSWER = "The short format";

const CLOSING = JSON.stringify({ summary: "one task", plan_complete: false, decisions: [{ key: "one-task", decision: "one task", reason: "one file" }] });
/** What a turn ends with that leaves the plan as it is. */
const RELAYED = JSON.stringify({ done: "read" });

type Recipient = { pool: string; to: string };
const resterInPool = Promise.withResolvers<Recipient>();
const resterSupervisor = Promise.withResolvers<Recipient>();
const askerReadReply = Promise.withResolvers<void>();

const message = (args: Record<string, unknown>) => ({ name: MESSAGE_TOOL_NAME, args });
const addTask = (title: string) => ({ name: "factory", args: { action: "waves.add", tasks: [{ key: "x", title, request: `BUILD ${title}` }] } });

async function plan(title: string, prompt: string) {
  if (title === ASKER) {
    return [addTask(title), message({ action: "ask", ...(await resterInPool.promise), message: PEER_QUESTION, default: "I take any name" })];
  }
  if (prompt.includes(SUPERVISOR_ANSWER)) return [addTask(title)];
  return [message({ action: "ask", ...(await resterSupervisor.promise), message: SUPERVISOR_QUESTION })];
}

const orchestrate: Script = async ({ prompt }) => {
  if (prompt.includes("Write its changelog entry")) return "- The file is there";
  const briefPath = prompt.match(/its brief is in (\S+),/)?.[1];
  if (briefPath !== undefined) return plan(readFileSync(briefPath, "utf8").match(/^# Wave \S+: (.+)$/m)![1]!, prompt);
  const question = prompt.match(/^Question (\S+) from/m)?.[1];
  if (question !== undefined) return [message({ action: "reply", messageId: question, message: PEER_REPLY })];
  if (prompt.includes(PEER_REPLY)) askerReadReply.resolve();
  return RELAYED;
};

const script: Script = async (call) => {
  if (call.role === "orchestrator") return orchestrate(call);
  if (call.role === "reviewer") return verdict();
  const title = call.prompt.match(/BUILD (.+)/)?.[1];
  if (title === undefined) return undefined;
  if (title === ASKER) await askerReadReply.promise;
  return [write(`${title.split(" ").at(-1)}.txt`, `${title}\n`)];
};

/** Ends the turn of a tool result: only a reply is sent in a turn that leaves the plan as it is. */
const endTurn: Script = ({ role, prompt }) => {
  if (role !== "orchestrator") return undefined;
  return prompt.startsWith("Answer to question") ? RELAYED : CLOSING;
};

const addRecord = async (c: Case, record: "plan" | "specification", data: Record<string, unknown>): Promise<string> =>
  (await c.act("brainstorm.call", { record, op: "add", data })).item.id;

/** An approved plan of one goal, whose wave starts at once. */
async function startPlan(c: Case, planName: string, title: string): Promise<{ goal: string; plan: string }> {
  const goal = await addRecord(c, "specification", { plan_name: planName, title, today: [], requirements: [title], constraints: [], after: [] });
  return { goal, plan: await addRecord(c, "plan", { plan_name: planName, approved: "yes" }) };
}

scenario(
  "S23 an orchestrator's question wakes the one of a linked wave and the reply wakes the asker; a question without default rests its wave until waves.message answers it",
  script,
  async (c) => {
    const waveOf = async (title: string) => (await listWaves({ repo: c.repo })).find(({ declaration }) => declaration.title === title)!;
    /** How often an orchestrator was given `text` in a turn's prompt. */
    const toldCount = (text: string) => c.calls.filter(({ role, prompt }) => role === "orchestrator" && prompt.includes(text)).length;
    const isResting = async () => {
      const { fold, events } = await waveOf(RESTER);
      const question = openOrchestratorQuestion(events);
      const isAsked = question?.text === SUPERVISOR_QUESTION && question.default === null;
      return isAsked && fold.stage === "orchestrating" && fold.tasks.length === 0;
    };

    await c.act("repos.add");
    await c.act("brainstorm.open");
    const asker = await startPlan(c, "first", ASKER);
    const rester = await startPlan(c, "second", RESTER);
    const { revision } = await c.act("graph.get");
    await c.act("graph.apply", { revision, changes: [{ op: "link", goal: rester.goal, to: asker.goal, reason: "uses its file" }] });
    const resterWave = (await waveOf(RESTER)).fold.id;

    // The question without default rests its wave and reaches the supervisor.
    const ownPool = poolName({ kind: "orchestrator", wave: resterWave });
    resterSupervisor.resolve({ pool: ownPool, to: postAddress({ role: "supervisor", pool: ownPool }) });
    await c.until(isResting);
    await c.until(() => c.notices.some(({ text }) => text.includes(SUPERVISOR_QUESTION)));

    // The question of the linked wave's orchestrator wakes the resting one, whose reply wakes the asker.
    resterInPool.resolve({ pool: poolName({ kind: "plan", plan: rester.plan }), to: postAddress({ role: "orchestrator", wave: resterWave }) });
    await c.until(async () => (await waveOf(ASKER)).fold.stage === "merged");
    expect(await isResting()).toBe(true);

    const { question } = await c.act("waves.message", { id: resterWave, text: SUPERVISOR_ANSWER });
    expect(question).toBe(SUPERVISOR_QUESTION);
    await c.until(async () => (await waveOf(RESTER)).fold.stage === "merged");
    const { fold, events } = await waveOf(RESTER);
    expect(openOrchestratorQuestion(events)).toBeNull();
    expect(fold.tasks.map(({ title }) => title)).toEqual([RESTER]);
    expect(["asker.txt", "rester.txt"].map((path) => c.git("show", `${fold.target}:${path}`))).toEqual([ASKER, RESTER]);
    expect([PEER_QUESTION, PEER_REPLY, SUPERVISOR_ANSWER].map(toldCount)).toEqual([1, 1, 1]);
  },
  { afterTool: endTurn },
);

const CODER_TITLE = "feat: add format";
const CODER_QUESTION = "Which format does the file get?";
const FORWARDED_QUESTION = "The coder needs the format: which one?";
const OWNERS_FORMAT = "FORMAT-SHORT";
const CODER_REPLY = "Write it in the short format";

/** An orchestrator that settles nothing itself: a coder's question goes to its supervisor, whose answer to the coder. */
function relayingScript(): Script {
  let coderQuestion = "";
  return ({ role, prompt }) => {
    if (role === "reviewer") return verdict();
    if (role === "coder") {
      if (prompt.includes(CODER_REPLY)) return [write("format.txt", "short\n")];
      return [message({ action: "ask", to: "post:orchestrator", message: CODER_QUESTION })];
    }
    if (prompt.includes("Write its changelog entry")) return "- The file is there";
    if (prompt.includes("its brief is in")) return [addTask(CODER_TITLE)];
    if (prompt.includes(CODER_QUESTION)) {
      coderQuestion = prompt.match(/^Question (\S+) from/m)![1]!;
      return [message({ action: "ask", to: "post:supervisor", message: FORWARDED_QUESTION })];
    }
    if (prompt.includes(OWNERS_FORMAT)) return [message({ action: "reply", messageId: coderQuestion, message: CODER_REPLY })];
    return RELAYED;
  };
}

/** Ends the turn of a tool result: one that asked or replied leaves the plan as it is, one that added the task closes it. */
const endRelayingTurn: Script = ({ role, prompt }) => {
  if (role !== "orchestrator") return undefined;
  const isMessageStored = /^(Question|Answer to question) /.test(prompt);
  return isMessageStored ? RELAYED : CLOSING;
};

/** Ends the running tool server, as a restart of it does; whoever needs one next starts the successor. */
async function endToolServer(c: Case): Promise<number> {
  const { lock } = toolServerPaths();
  const pid = (await lockHolderPid(lock))!;
  process.kill(pid, "SIGTERM");
  await c.until(async () => (await lockHolderPid(lock)) !== pid);
  return pid;
}

scenario(
  "S24 a coder's question goes through its orchestrator to the supervisor and the answer back, across a restart of the tool server; the coder goes on in its round and each message is read once",
  relayingScript(),
  async (c) => {
    const theWave = async () => (await listWaves({ repo: c.repo })).find(({ declaration }) => declaration.title === CODER_TITLE)!;
    const readCount = (role: string, text: string) => c.calls.filter((call) => call.role === role && call.prompt.includes(text)).length;

    await c.act("repos.add");
    await c.act("brainstorm.open");
    await startPlan(c, "relayed", CODER_TITLE);
    await c.until(async () => openOrchestratorQuestion((await theWave()).events)?.text === FORWARDED_QUESTION);
    await c.until(() => c.notices.some(({ text }) => text.includes(FORWARDED_QUESTION)));
    const { fold } = await theWave();
    const task = fold.tasks[0]!.id;
    const asking = await c.act("tasks.get", { id: task });
    expect([asking.state, asking.question]).toEqual(["waiting_answer", CODER_QUESTION]);

    const endedServer = await endToolServer(c);
    await c.act("waves.message", { id: fold.id, text: OWNERS_FORMAT });
    await c.until(async () => (await theWave()).fold.stage === "merged");
    expect(await lockHolderPid(toolServerPaths().lock)).not.toBe(endedServer);

    const done = await c.act("tasks.get", { id: task });
    expect([done.state, done.round]).toEqual(["done", 1]);
    expect(c.git("show", `${fold.target}:format.txt`)).toBe("short");
    const reads = [readCount("orchestrator", CODER_QUESTION), readCount("orchestrator", OWNERS_FORMAT), readCount("coder", CODER_REPLY)];
    expect(reads).toEqual([1, 1, 1]);
    expect(await messagesTaken(await recordById(task))).toEqual([expect.stringContaining(CODER_REPLY)]);
    expect(c.notices.filter((notice) => isPoolMessage(notice) && notice.text.includes(FORWARDED_QUESTION))).toHaveLength(1);
  },
  { afterTool: endRelayingTurn },
);
