/**
 * The stored messages (`plan-messages.ts`): whom a name means, which messages are due to which session and the
 * planner's inbox, over plan records and stores written by hand in the wave fixture's home. A stand-in listens on the
 * tool server's socket, so a send starts no process.
 */
import { afterEach, expect } from "bun:test";
import { appendFileSync, mkdirSync, readFileSync } from "node:fs";
import { createServer, type Server } from "node:net";
import { join } from "node:path";
import { toolServerPaths } from "../agents/tool-server.ts";
import { openBrainstorm, type Brainstorm } from "../plan/brainstorm.ts";
import { appendPlanEvent } from "../plan/plan-state.ts";
import { appendWaveEvent, createWave, listWaves, removeWave, UnreadableWave, wavePath } from "../wave/wave-store.ts";
import { caseDir, declaration, useWaveFixture } from "../wave/wave-test-kit.ts";
import { claimNotices, readDelivered } from "./notified.ts";
import {
  duePlanMessages,
  messagesDir,
  planMessageKey,
  plannerInbox,
  readPlanMessages,
  resolveRecipient,
  sendPlanMessage,
  takePlannerMessages,
  type MessageRecipient,
  type MessageSenderParty,
} from "./plan-messages.ts";

const test = useWaveFixture();

let toolServer: Server | undefined;
afterEach(() => void toolServer?.close());

const SUPERVISOR: MessageSenderParty = { kind: "supervisor", session: "session-x", plan: null };
const PLANNER: MessageSenderParty = { kind: "planner", run: "run-1" };

/** One brainstorm with the plans a case writes; a plan is named by its record id. */
class World {
  private constructor(
    readonly brainstorm: Brainstorm,
    readonly repo: string,
  ) {}

  static async create(): Promise<World> {
    process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
    const { dir, socket } = toolServerPaths();
    mkdirSync(dir, { recursive: true });
    toolServer = createServer().listen(socket);
    return World.inRepo("repo");
  }

  /** A further repository of the case, with its own brainstorm. */
  static async inRepo(name: string): Promise<World> {
    const repo = join(caseDir, name);
    mkdirSync(repo);
    return new World(await openBrainstorm(repo), repo);
  }

  async plan(planName: string, sessions = [`session-of-${planName}`]): Promise<string> {
    const { id } = await this.brainstorm.logs.plan.add({ plan_name: planName, approved: "no" }, "user");
    // The log names a new record's sessions itself: the case's own are written afterwards.
    await this.setSessions(id, sessions);
    return id;
  }

  async setSessions(id: string, sessions: string[]): Promise<void> {
    const { plan } = this.brainstorm.logs;
    await plan.edit(id, { sessions }, "factory", (await plan.get(id))!.seq);
  }

  /** A started plan whose one store has landed or whose one wave was cancelled. */
  async endedPlan(planName: string, end: "landed" | "cancelled"): Promise<string> {
    const id = await this.plan(planName);
    const store = `repo/${planName}`;
    await appendPlanEvent(store, { kind: "declared", repo: this.repo, planName, branch: planName, worktree: this.repo, target: "main", brainstormRepo: this.repo, origin: null });
    const { plan } = this.brainstorm.logs;
    await plan.edit(id, { factory_plans: [store] }, "factory", (await plan.get(id))!.seq);
    if (end === "landed") {
      await appendPlanEvent(store, { kind: "landed", target: "main", commit: "abc" });
    } else {
      const waveId = crypto.randomUUID();
      await createWave(declaration(waveId, { repo: this.repo, plan: store }));
      await appendWaveEvent(waveId, { kind: "stage", stage: "cancelled", reason: null });
    }
    return id;
  }

  async send(to: MessageRecipient, text: string, from = SUPERVISOR): Promise<string> {
    return (await sendPlanMessage({ repo: this.repo, from, to, text })).id;
  }
}

test("a name resolves to the planner, a plan record or the live plan of that name", async () => {
  const world = await World.create();
  await world.endedPlan("alpha", "landed");
  const alpha = await world.plan("alpha");
  const namedPlanner = await world.plan("planner");
  expect(await resolveRecipient(world.repo, "planner")).toEqual({ kind: "planner" });
  expect(await resolveRecipient(world.repo, "alpha")).toEqual({ kind: "plan", plan: alpha });
  expect(await resolveRecipient(world.repo, namedPlanner)).toEqual({ kind: "plan", plan: namedPlanner });
});

type Refusal = {
  name: string;
  code: "not_found" | "refused" | "invalid";
  /** Writes the case and answers what is to be refused. */
  attempt(world: World): Promise<unknown>;
};

const toPlan = async (world: World, plan: Promise<string>, from = SUPERVISOR) => world.send({ kind: "plan", plan: await plan }, "hello", from);

const REFUSALS: Refusal[] = [
  { name: "an unknown name", code: "not_found", attempt: (world) => resolveRecipient(world.repo, "nothing") },
  { name: "an unknown record id", code: "not_found", attempt: (world) => toPlan(world, Promise.resolve("plan-9")) },
  { name: "a repository without a brainstorm", code: "not_found", attempt: () => sendPlanMessage({ repo: join(caseDir, "bare"), from: SUPERVISOR, to: { kind: "planner" }, text: "hello" }) },
  {
    name: "a name several live plans have",
    code: "refused",
    async attempt(world) {
      await world.plan("twin");
      await world.plan("twin");
      return resolveRecipient(world.repo, "twin");
    },
  },
  {
    name: "the name of a landed plan",
    code: "refused",
    async attempt(world) {
      await world.endedPlan("done", "landed");
      return resolveRecipient(world.repo, "done");
    },
  },
  { name: "a landed plan", code: "refused", attempt: (world) => toPlan(world, world.endedPlan("done", "landed")) },
  { name: "a cancelled plan", code: "refused", attempt: (world) => toPlan(world, world.endedPlan("dropped", "cancelled")) },
  { name: "a plan no session supervises", code: "refused", attempt: (world) => toPlan(world, world.plan("orphan", [])) },
  {
    name: "a supervisor writing to its own plan",
    code: "refused",
    attempt: (world) => toPlan(world, world.plan("mine", ["session-x"])),
  },
  { name: "a blank text", code: "invalid", attempt: (world) => world.send({ kind: "planner" }, " \n ") },
];

for (const { name, code, attempt } of REFUSALS) {
  test(`${name} is ${code} and stores nothing`, async () => {
    const world = await World.create();
    await expect(attempt(world)).rejects.toMatchObject({ code });
    expect(await readPlanMessages(world.repo)).toEqual([]);
    expect(await Array.fromAsync(new Bun.Glob("*.jsonl").scan(messagesDir())).catch(() => [])).toEqual([]);
  });
}

/** `duePlanMessages` of a case whose repositories are all readable. */
const readDue = async () =>
  duePlanMessages(await readDelivered(), (error) => {
    throw error;
  });

const dueTexts = async () => (await readDue()).map(({ message, session }) => [message.text, session]);

test("messages are due to the plan's first session in the order sent, follow it and end with their delivery", async () => {
  const world = await World.create();
  const alpha = await world.plan("alpha", ["session-a", "session-later"]);
  const beta = await world.plan("beta", ["session-b"]);
  const first = await world.send({ kind: "plan", plan: alpha }, "first", { kind: "supervisor", session: "session-b", plan: beta });
  await world.send({ kind: "plan", plan: alpha }, "second", PLANNER);
  await world.send({ kind: "planner" }, "not for a plan");

  const due = await readDue();
  expect(due.map(({ message, session, senderName, answerTo }) => [message.text, session, senderName, answerTo])).toEqual([
    ["first", "session-a", "the supervisor of plan beta", "beta"],
    ["second", "session-a", "the planner", "planner"],
  ]);

  await world.setSessions(alpha, ["session-new"]);
  await claimNotices([{ key: planMessageKey(first) }]);
  expect(await dueTexts()).toEqual([["second", "session-new"]]);
  const [delivered] = await readPlanMessages(world.repo);
  expect(delivered!.deliveredAt).not.toBeNull();
});

test("a sender whose plan name is shared is answered by its record id", async () => {
  const world = await World.create();
  const alpha = await world.plan("alpha");
  const twin = await world.plan("twin");
  await world.plan("twin");
  await world.send({ kind: "plan", plan: alpha }, "hello", { kind: "architect", plan: twin });
  const [due] = await readDue();
  expect(due).toMatchObject({ senderName: "the architect of plan twin", answerTo: twin });
});

/** Appends an event kind this release does not know to the wave's log. */
function makeUnreadable(waveId: string): void {
  const lastAction = JSON.parse(readFileSync(wavePath(waveId), "utf8").trimEnd().split("\n").at(-1)!);
  appendFileSync(wavePath(waveId), `${JSON.stringify({ ...lastAction, seq: lastAction.seq + 1, data: { kind: "from_a_newer_release" } })}\n`);
}

test("a repository with an unreadable wave is reported and holds back no other repository's messages", async () => {
  const world = await World.create();
  await world.send({ kind: "plan", plan: await world.plan("alpha") }, "readable");
  const broken = await World.inRepo("broken");
  await broken.send({ kind: "plan", plan: await broken.plan("beta") }, "held back");
  await broken.endedPlan("gamma", "cancelled");
  const [wave] = await listWaves();
  makeUnreadable(wave!.declaration.id);

  const errors: unknown[] = [];
  const due = await duePlanMessages(await readDelivered(), (error) => errors.push(error));
  expect(due.map(({ message, repo }) => [message.text, repo])).toEqual([["readable", world.repo]]);
  expect(errors).toEqual([expect.any(UnreadableWave)]);
  // The fixture reads every wave when the case ends.
  await removeWave(wave!.declaration.id);
});

test("the planner's inbox lists oldest first and changes nothing; taking takes the named ids once", async () => {
  const world = await World.create();
  const first = await world.send({ kind: "planner" }, "first");
  const second = await world.send({ kind: "planner" }, "second");
  const toAlpha = await world.send({ kind: "plan", plan: await world.plan("alpha") }, "for a plan");
  const inboxTexts = async () => (await plannerInbox(world.repo)).map((message) => message.text);

  expect(await inboxTexts()).toEqual(["first", "second"]);
  expect(await inboxTexts()).toEqual(["first", "second"]);

  await takePlannerMessages(world.repo, [first, toAlpha]);
  expect(await inboxTexts()).toEqual(["second"]);
  expect(await dueTexts()).toEqual([["for a plan", "session-of-alpha"]]);

  await takePlannerMessages(world.repo, [first, second, second]);
  expect(await inboxTexts()).toEqual([]);
  const sendingsByKey = await readDelivered();
  expect([first, second].map((id) => sendingsByKey.get(planMessageKey(id))?.count)).toEqual([1, 1]);
});
