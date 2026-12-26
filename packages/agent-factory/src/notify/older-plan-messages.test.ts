/**
 * The takeover of messages an older release stored by plan name (`older-plan-messages.ts`): files written line by line as
 * that release wrote them, plan records of a real brainstorm, and the real message pools open in this process.
 */
import { afterEach, expect } from "bun:test";
import { appendFileSync, mkdirSync, readFileSync, rmSync } from "node:fs";
import { join } from "node:path";
import type { PostAddress } from "harness-bridge/message-pools";
import { openTestPools } from "../actions/actions-test-kit.ts";
import { confirmMessages, pendingMessages } from "../agents/message-client.ts";
import { poolName, postAddress } from "../agents/messages.ts";
import { factoryHome } from "../base/home.ts";
import { openBrainstorm } from "../plan/brainstorm.ts";
import { appendPlanEvent } from "../plan/plan-state.ts";
import { caseDir, useWaveFixture } from "../wave/wave-test-kit.ts";
import { claimNotices, notifiedPath } from "./notified.ts";
import { takeOverOlderPlanMessages } from "./older-plan-messages.ts";

const test = useWaveFixture();

let closePools: () => Promise<void> = async () => {};
afterEach(() => closePools());

const FROM_SUPERVISOR = { kind: "supervisor", session: "session-x", plan: null };

async function openCase(): Promise<void> {
  process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
  closePools = await openTestPools();
}

/** A repository with a brainstorm and the file an older release keeps for it. */
async function repositoryOf(name: string) {
  const repo = join(caseDir, name);
  mkdirSync(repo);
  const { plan } = (await openBrainstorm(repo)).logs;
  const olderFile = join(factoryHome(), "messages", `${encodeURIComponent(repo)}.jsonl`);
  let seq = 0;

  const editPlan = async (id: string, fields: Record<string, unknown>) => void (await plan.edit(id, fields, "factory", (await plan.get(id))!.seq));
  return {
    repo,
    planner: postAddress({ role: "planner", repo }),
    editPlan,
    /** A live plan supervised by the first of `sessions`; answers its record id. */
    async plan(planName: string, sessions: string[]): Promise<string> {
      const { id } = await plan.add({ plan_name: planName, approved: "no" }, "user");
      await editPlan(id, { sessions });
      return id;
    },
    async land(id: string): Promise<void> {
      const store = `repo/${id}`;
      await appendPlanEvent(store, { kind: "declared", repo, planName: id, branch: id, worktree: repo, target: "main", brainstormRepo: repo, origin: null });
      await editPlan(id, { factory_plans: [store] });
      await appendPlanEvent(store, { kind: "landed", target: "main", commit: "abc" });
    },
    /** Stores a message as `messages.send` of the older release did; answers its id. */
    send(to: object, text: string, from: object = FROM_SUPERVISOR): string {
      const id = crypto.randomUUID();
      seq += 1;
      mkdirSync(join(factoryHome(), "messages"), { recursive: true });
      appendFileSync(olderFile, `${JSON.stringify({ seq, at: new Date().toISOString(), by: "factory", op: "event", data: { id, from, to, text } })}\n`);
      return id;
    },
    storedLines: () => readFileSync(olderFile, "utf8"),
  };
}

const toPlan = (plan: string) => ({ kind: "plan", plan });
const TO_PLANNER = { kind: "planner" };
const supervisor = (session: string) => postAddress({ role: "supervisor", session });

const failOnError = (error: unknown) => {
  throw error;
};
const takeOver = () => takeOverOlderPlanMessages(failOnError);
const waiting = async (post: PostAddress) => (await pendingMessages(post)).map(({ message }) => message);
const waitingTexts = async (post: PostAddress) => (await waiting(post)).map(({ text }) => text);

test("undelivered messages to a supervisor and to the planner are posted once in their order, delivered ones not", async () => {
  await openCase();
  const { repo, planner, plan, send, storedLines } = await repositoryOf("repo");
  const alpha = await plan("alpha", ["session-a", "session-later"]);
  await claimNotices([{ key: `message:${send(toPlan(alpha), "delivered")}` }, { key: `message:${send(TO_PLANNER, "read")}` }]);
  send(toPlan(alpha), "first");
  send(TO_PLANNER, "a wish");
  send(toPlan(alpha), "second", { kind: "planner", run: "run-1" });
  const linesBefore = storedLines();

  await takeOver();
  await takeOver();

  const messages = await waiting(supervisor("session-a"));
  expect(messages.map(({ text, from, pool }) => [text, from, pool])).toEqual([
    ["first", supervisor("session-x"), poolName({ kind: "repository", repo })],
    ["second", planner, poolName({ kind: "repository", repo })],
  ]);
  expect(await waitingTexts(planner)).toEqual(["a wish"]);
  expect(storedLines()).toBe(linesBefore);
});

test("a message stored after a takeover is taken over by the next one, alone", async () => {
  await openCase();
  const { planner, send } = await repositoryOf("repo");
  send(TO_PLANNER, "early");
  await takeOver();
  await confirmMessages(planner, (await waiting(planner)).map(({ id }) => id));

  send(TO_PLANNER, "late");
  await takeOver();
  expect(await waitingTexts(planner)).toEqual(["late"]);
});

test("a takeover that died before it claimed the message stores it once", async () => {
  await openCase();
  const { planner, send } = await repositoryOf("repo");
  send(TO_PLANNER, "a wish");
  await takeOver();
  rmSync(notifiedPath());
  await takeOver();
  expect(await waitingTexts(planner)).toEqual(["a wish"]);
});

test("a message to an ended plan is dropped for good, one to a plan without a supervisor waits for it", async () => {
  await openCase();
  const { plan, land, editPlan, send } = await repositoryOf("repo");
  const landed = await plan("landed", ["session-a"]);
  await land(landed);
  const orphan = await plan("orphan", []);
  send(toPlan(landed), "too late");
  send(toPlan(orphan), "for whoever comes");
  await takeOver();
  expect(await waitingTexts(supervisor("session-a"))).toEqual([]);

  await editPlan(landed, { factory_plans: [] });
  await editPlan(orphan, { sessions: ["session-b"] });
  await takeOver();
  expect(await waitingTexts(supervisor("session-a"))).toEqual([]);
  expect(await waitingTexts(supervisor("session-b"))).toEqual(["for whoever comes"]);
});

test("an architect's message says who wrote it", async () => {
  await openCase();
  const { plan, send } = await repositoryOf("repo");
  const alpha = await plan("alpha", ["session-a"]);
  const beta = await plan("beta", ["session-b"]);
  send(toPlan(alpha), "I need your interface", { kind: "architect", plan: beta });
  await takeOver();
  expect(await waitingTexts(supervisor("session-a"))).toEqual([expect.stringMatching(/architect of plan beta[^]*I need your interface/)]);
});

test("a repository whose file cannot be read is reported and holds back no other one", async () => {
  await openCase();
  const { planner, send } = await repositoryOf("repo");
  send(TO_PLANNER, "a wish");
  // Read before the other: a folder where its file should be.
  mkdirSync(join(factoryHome(), "messages", `${encodeURIComponent(join(caseDir, "broken"))}.jsonl`));

  const errors: unknown[] = [];
  await takeOverOlderPlanMessages((error) => errors.push(error));
  expect(errors).toHaveLength(1);
  expect(await waitingTexts(planner)).toEqual(["a wish"]);
});
