/** The guarantees of a session's opened turn (`hand-over.ts`): which call counts, the one limit and that reading marks nothing. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentContract } from "agent-definitions/contracts";
import { obj, str } from "harness-bridge/schema";
import { FactoryError } from "../base/util.ts";
import type { AgentSession } from "./agent-contexts.ts";
import { handOverRefusals, MAX_HAND_OVER_REFUSALS, openHandOver, readHandOver, refuseHandOver, takeHandOver, type HandOverOutcome } from "./hand-over.ts";

const REPORT: AgentContract<{ text: string }> = { name: "sample_report", description: "A sample", schema: obj({ text: str({ description: "The text" }) }) };
const OTHER: AgentContract<{ text: string }> = { ...REPORT, name: "other_report" };
const UNFIT = "unfit";

let session: AgentSession;

beforeEach(async () => {
  session = { dir: await mkdtemp(join(tmpdir(), "factory-hand-over-")), id: "session-1" };
  await openHandOver(session, { contract: REPORT, expect: "required" });
});
afterEach(() => rm(session.dir, { recursive: true, force: true }));

/** A call of the agent; the receiver's check refuses the text `UNFIT`. */
async function call(value: unknown, contract = REPORT): Promise<boolean> {
  const check = (written: unknown) => {
    if ((written as { text: string }).text === UNFIT) throw new FactoryError("invalid", "the text is unfit");
  };
  return (await takeHandOver(session, contract, value, check)).isAccepted;
}

const read = () => readHandOver(session, REPORT);

async function acceptedId(): Promise<string> {
  const outcome = await read();
  if (outcome.kind !== "accepted") throw new Error(`the hand-over is ${outcome.kind}`);
  return outcome.id;
}

test("the last accepted call counts, a refused one after it leaves it standing", async () => {
  await call({ text: "first" });
  await call({ text: "second" });
  expect(await call({ text: 1 })).toBe(false);
  expect(await call({ text: UNFIT })).toBe(false);
  expect(await read()).toMatchObject({ kind: "accepted", value: { text: "second" } });
});

test("refusals of schema, check and effect share one limit, after which no call is taken", async () => {
  expect(MAX_HAND_OVER_REFUSALS).toBe(3);
  await call({ text: 1 });
  await call({ text: UNFIT });
  await call({ text: "fits" });
  expect(await refuseHandOver(session, await acceptedId(), "cannot be applied")).toBe(false);

  expect(await call({ text: "fits too" })).toBe(false);
  expect(await read()).toEqual({ kind: "refused", reason: "cannot be applied" });
  expect(await handOverRefusals(session)).toEqual({ malformed: 1, refused: 2 });
});

test("a hand-over refused for its effect is replaced by the next accepted call, never by an earlier one", async () => {
  await call({ text: "earlier" });
  await call({ text: "refused" });
  const id = await acceptedId();
  expect(await refuseHandOver(session, id, "cannot be applied")).toBe(true);
  expect(await read()).toEqual({ kind: "refused", reason: "cannot be applied" });

  await call({ text: "corrected" });
  // A repeat after a crash.
  expect(await refuseHandOver(session, id, "cannot be applied")).toBe(true);
  expect(await read()).toMatchObject({ kind: "accepted", value: { text: "corrected" } });
  expect(await handOverRefusals(session)).toEqual({ malformed: 0, refused: 1 });
});

test.each([
  { next: "the same contract", turn: { contract: REPORT, expect: "optional" as const } },
  { next: "none", turn: null },
])("opening a turn that expects $next drops the earlier call and its refusals", async ({ turn }) => {
  await call({ text: 1 });
  await call({ text: "earlier" });
  await openHandOver(session, turn);
  expect(await read()).toEqual({ kind: "missing" });
  expect(await handOverRefusals(session)).toEqual({ malformed: 0, refused: 0 });
});

test("a call that ends after the next turn was opened does not count for that turn", async () => {
  const isLateTaken = await takeHandOver(session, REPORT, { text: "late" }, () => openHandOver(session, { contract: REPORT, expect: "required" }));
  expect(isLateTaken.isAccepted).toBe(true);
  expect(await read()).toEqual({ kind: "missing" });
});

test("a call the turn does not expect is refused without counting", async () => {
  expect(await call({ text: "t" }, OTHER)).toBe(false);
  await openHandOver(session, null);
  expect(await call({ text: "t" })).toBe(false);
  expect(await handOverRefusals(session)).toEqual({ malformed: 0, refused: 0 });
});

test("reading twice, also from a second process, gives the same id and value", async () => {
  await call({ text: "kept" });
  const first = await read();
  const script = `
    const { readHandOver } = await import(${JSON.stringify(join(import.meta.dir, "hand-over.ts"))});
    console.log(JSON.stringify(await readHandOver(${JSON.stringify(session)}, ${JSON.stringify(REPORT)})));`;
  const child = Bun.spawn(["bun", "-e", script], { env: process.env, stdout: "pipe", stderr: "inherit" });
  const readElsewhere = (await new Response(child.stdout).json()) as HandOverOutcome<{ text: string }>;

  expect(first).toMatchObject({ kind: "accepted", value: { text: "kept" } });
  expect(await read()).toEqual(first);
  expect(readElsewhere).toEqual(first);
});
