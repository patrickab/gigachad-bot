/** The exploration library through its roles' tools: what each may write, which writes are refused, and starting one. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { explorationTool, renderReport, startExploration, type ExplorationRole } from "./index.ts";

const EXPLORATION = "shop/explorations/locking";
const START = { goal: "Find lost writes", yardstick: "A user loses data", repository: "shop" };
const PROPOSAL = {
  title: "Lock leaks", kind: "bug", area: "store", file: "src/store.ts", line: 42, evidence: "no `finally`",
  proposed_change: "add a finally", expected_gain: "no blocked writes", added_complexity: "none", rank: "high",
};

let root: string;
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "memory-store-exploration-"));
  await startExploration(EXPLORATION, START, { root });
});
afterEach(async () => {
  await rm(root, { recursive: true, force: true });
});

async function call(role: ExplorationRole, params: Record<string, unknown>): Promise<{ text: string; isError: boolean }> {
  const tool = await explorationTool(EXPLORATION, role, { root });
  const answer = await tool.execute("call", { record: "finding", ...params });
  return { text: answer.content[0]!.text, isError: answer.isError === true };
}

const add = (fields: Record<string, unknown> = {}) => call("finder", { op: "add", data: { ...PROPOSAL, ...fields } });
const judge = (id: string, based_on_seq: number, data: Record<string, unknown>) => call("judge", { op: "edit", id, based_on_seq, data });
const shownInFull = async (id: string) => (await call("finder", { op: "list", id })).text;

const findingsFile = () => readFile(join(root, EXPLORATION, "findings.jsonl"), "utf8");

async function expectRefused(write: () => Promise<{ text: string; isError: boolean }>, field: string): Promise<void> {
  const before = await findingsFile();
  const answer = await write();
  expect(answer.isError).toBe(true);
  expect(answer.text).toMatch(new RegExp(`\\b${field}\\b`));
  expect(await findingsFile()).toBe(before);
}

const refusedAdds: [string, Record<string, unknown>][] = [
  ...Object.keys(PROPOSAL).map((field): [string, Record<string, unknown>] => [field, { [field]: undefined }]),
  ["evidence", { evidence: " \n\t" }],
  ["title", { title: "" }],
  ["rank", { rank: "low" }],
  ["kind", { kind: "typo" }],
  ["line", { line: 0 }],
  ["line", { line: 1.5 }],
  ["status", { status: "confirmed" }],
  ["status_reason", { status_reason: "sure" }],
];
test.each(refusedAdds)("an add is refused naming %s: %p", async (field, fields) => {
  await add();
  const data = Object.fromEntries(Object.entries({ ...PROPOSAL, ...fields }).filter(([, value]) => value !== undefined));
  await expectRefused(() => call("finder", { op: "add", data }), field);
});

const refusedVerdicts: [string, Record<string, unknown>][] = [
  ["status_reason", { status: "confirmed" }],
  ["status_reason", { status: "confirmed", status_reason: " " }],
  ["status", { status: "proposed", status_reason: "unsure again" }],
  ["duplicate_of", { status: "duplicate", status_reason: "same" }],
  ["duplicate_of", { status: "duplicate", status_reason: "same", duplicate_of: "finding-9" }],
  ["duplicate_of", { status: "duplicate", status_reason: "same", duplicate_of: "finding-1" }],
  ["evidence", { evidence: "rewritten by the judge" }],
];
test.each(refusedVerdicts)("a verdict is refused naming %s: %p", async (field, verdict) => {
  await add();
  await expectRefused(() => judge("finding-1", 1, verdict), field);
});

test("a new verdict needs its own reason, and keeps the finding from being proposed again", async () => {
  await add();
  await judge("finding-1", 1, { status: "confirmed", status_reason: "reproduced" });
  await expectRefused(() => judge("finding-1", 2, { status: "rejected" }), "status_reason");
  await expectRefused(() => judge("finding-1", 2, { status: "proposed", status_reason: "unsure" }), "status");
  expect((await judge("finding-1", 2, { status: "rejected", status_reason: "guarded by the caller" })).isError).toBe(false);
});

test("a finder's tool cannot edit", async () => {
  await add();
  await expectRefused(() => call("finder", { op: "edit", id: "finding-1", based_on_seq: 1, data: { rank: "medium" } }), "edit");
});

test("a judge sets status, reason, rank and the finding it duplicates", async () => {
  await add();
  await add();
  const verdict = { status: "duplicate", status_reason: "same lock", rank: "medium", duplicate_of: "finding-1" };
  expect(await judge("finding-2", 2, verdict)).toEqual({ text: "edit finding-2 seq 3", isError: false });
  const shown = await shownInFull("finding-2");
  for (const value of Object.values(verdict)) expect(shown).toContain(value);
});

test("a finding cannot be marked a duplicate of one that is itself a duplicate", async () => {
  await add();
  await add();
  await judge("finding-1", 1, { status: "duplicate", status_reason: "same lock", duplicate_of: "finding-2" });
  await expectRefused(() => judge("finding-2", 2, { status: "duplicate", status_reason: "same lock", duplicate_of: "finding-1" }), "duplicate_of");
});

test("a duplicate's rank stays editable after the finding it names became a duplicate, its link does not", async () => {
  await add();
  await add();
  await add();
  await judge("finding-1", 1, { status: "duplicate", status_reason: "same lock", duplicate_of: "finding-2" });
  await judge("finding-2", 2, { status: "duplicate", status_reason: "same lock", duplicate_of: "finding-3" });
  await expectRefused(() => judge("finding-1", 4, { duplicate_of: "finding-2" }), "duplicate_of");
  expect(await judge("finding-1", 4, { rank: "medium" })).toEqual({ text: "edit finding-1 seq 6", isError: false });
});

test("list narrows by rank, kind, area and status", async () => {
  await add();
  await add({ rank: "critical", kind: "security", area: "login" });
  await judge("finding-2", 2, { status: "confirmed", status_reason: "reproduced" });
  for (const filter of [{ rank: "critical" }, { kind: "security" }, { area: "login" }, { status: "confirmed" }]) {
    const { text } = await call("finder", { op: "list", data: filter });
    expect(text).toContain("finding-2");
    expect(text).not.toContain("finding-1");
  }
});

test("of two starts at once only one wins, and a later one changes nothing", async () => {
  const path = "shop/explorations/race";
  const starts = await Promise.allSettled(["first", "second"].map((goal) => startExploration(path, { ...START, goal }, { root })));
  expect(starts.map((start) => start.status).toSorted()).toEqual(["fulfilled", "rejected"]);
  const report = await renderReport(path, { root });
  await expect(startExploration(path, { ...START, goal: "third" }, { root })).rejects.toMatchObject({ code: "refused" });
  expect(await renderReport(path, { root })).toBe(report);
});

test("a start with a blank field creates nothing", async () => {
  const start = startExploration("blank", { ...START, yardstick: " " }, { root });
  await expect(start).rejects.toMatchObject({ code: "invalid", message: expect.stringContaining("yardstick") });
  expect(await readdir(root)).not.toContain("blank");
});

test("a path without an exploration is not_found and stays absent", async () => {
  await expect(explorationTool("absent", "finder", { root })).rejects.toMatchObject({ code: "not_found" });
  await expect(renderReport("absent", { root })).rejects.toMatchObject({ code: "not_found" });
  expect(await readdir(root)).not.toContain("absent");
  // A memory_store that holds something else is no exploration either.
  await expect(renderReport("shop/explorations", { root })).rejects.toMatchObject({ code: "not_found" });
});
