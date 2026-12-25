/**
 * The exploration library: what each role's tool may write, which writes are refused, starting one, loading whole
 * reports of findings and verdicts, and resolving and reopening findings.
 */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdir, mkdtemp, readdir, readFile, rm, utimes, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  addFindings, explorationTool, listExplorations, findingProposal, isJudgementDue, readFindings, renderReport, reopenFindings, resolveFindings,
  settleFindings, startExploration, type ExplorationRole, type FindingProposal, type FindingVerdict, type Resolution,
} from "./index.ts";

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
  ["boundary", { kind: "structure", boundary: ["src/store"] }],
  ["boundary", { kind: "structure", boundary: ["src/store", "src/store"] }],
  ["boundary", { kind: "structure", boundary: ["src/store", " "] }],
  ["boundary", { kind: "bug", boundary: ["src/store", "src/routes"] }],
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
  await judge("finding-1", 1, { status: "confirmed", status_reason: "reproduced", gain: "high", complexity: "small" });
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

const proposalOf = (fields: Partial<FindingProposal> = {}): FindingProposal => findingProposal({ ...PROPOSAL, ...fields });
const addAll = (proposals: FindingProposal[]) => addFindings(EXPLORATION, proposals, "scout-1", { root });
const settleAll = (verdicts: FindingVerdict[]) => settleFindings(EXPLORATION, verdicts, "judge-1", { root });

test("the same proposals added twice leave one finding each", async () => {
  const proposals = [proposalOf(), proposalOf({ line: 43 }), proposalOf({ kind: "structure" }), proposalOf()];
  const added = await addAll(proposals);
  expect(added.map(({ id, line, kind }) => [id, line, kind])).toEqual([["finding-1", 42, "bug"], ["finding-2", 43, "bug"], ["finding-3", 42, "structure"]]);
  expect(await addAll([...proposals, proposalOf({ title: "Lock blocks" })])).toMatchObject([{ id: "finding-4", title: "Lock blocks", status: "proposed", by: "scout-1" }]);
  expect(await readFindings(EXPLORATION, { root })).toHaveLength(4);
});

test("a structure finding keeps its boundary, from a finder's tool and from a report", async () => {
  const structure = { kind: "structure" as const, boundary: ["src/store", "src/routes"] };
  expect((await add(structure)).isError).toBe(false);
  await addAll([proposalOf({ ...structure, line: 43 })]);
  expect(await readFindings(EXPLORATION, { root })).toMatchObject([structure, structure]);
});

test("a missing boundary reads as [], also of a finding stored before the field existed, which stays judgeable", async () => {
  expect(proposalOf().boundary).toEqual([]);
  await add();
  const storedBefore = (await findingsFile()).replace('"boundary":[],', "");
  expect(storedBefore).not.toContain("boundary");
  await writeFile(join(root, EXPLORATION, "findings.jsonl"), storedBefore);

  expect(await settleAll([{ id: "finding-1", status: "confirmed", status_reason: "reproduced", gain: "high", complexity: "small" }])).toEqual([]);
  expect(await readFindings(EXPLORATION, { root })).toMatchObject([{ status: "confirmed", boundary: [] }]);
  expect(await shownInFull("finding-1")).not.toContain("undefined");
});

test("one faulty proposal adds none", async () => {
  await expect(addAll([proposalOf(), { ...proposalOf(), line: 0 }])).rejects.toMatchObject({ code: "invalid", message: expect.stringContaining("line") });
  expect(await readFindings(EXPLORATION, { root })).toEqual([]);
});

test("settling applies the valid verdicts and answers the refused ones with their reason", async () => {
  await addAll([1, 2, 3, 4].map((line) => proposalOf({ line })));
  const refused = await settleAll([
    { id: "finding-1", status: "confirmed", status_reason: "reproduced", gain: "high", complexity: "small", rank: "medium", duplicate_of: undefined },
    { id: "finding-2", status: "rejected", status_reason: " " },
    { id: "finding-3", status: "duplicate", status_reason: "same lock", duplicate_of: "finding-1" },
    { id: "finding-4", status: "duplicate", status_reason: "same lock", duplicate_of: "finding-3" },
    { id: "finding-9", status: "confirmed", status_reason: "reproduced", gain: "high", complexity: "small" },
  ]);
  expect(refused).toEqual([
    { id: "finding-2", refusal: expect.stringContaining("status_reason") },
    { id: "finding-4", refusal: expect.stringContaining("duplicate_of") },
    { id: "finding-9", refusal: expect.stringContaining("finding-9") },
  ]);
  expect(await readFindings(EXPLORATION, { root })).toMatchObject([
    { status: "confirmed", status_reason: "reproduced", gain: "high", complexity: "small", rank: "medium", by: "judge-1" },
    { status: "proposed" },
    { status: "duplicate", duplicate_of: "finding-1", rank: "high" },
    { status: "proposed" },
  ]);
});

test("a verdict on a finding that has one already changes nothing and is not refused", async () => {
  await addAll([proposalOf()]);
  await settleAll([{ id: "finding-1", status: "confirmed", status_reason: "reproduced", gain: "high", complexity: "small" }]);
  const before = await findingsFile();
  expect(await settleAll([{ id: "finding-1", status: "rejected", status_reason: "guarded" }])).toEqual([]);
  expect(await findingsFile()).toBe(before);
});

test("a duplicate of a rejected finding takes a new verdict, one of a confirmed finding stays as it is", async () => {
  await addAll([1, 2, 3, 4].map((line) => proposalOf({ line })));
  const ofRejected: FindingVerdict = { id: "finding-3", status: "duplicate", status_reason: "same lock", duplicate_of: "finding-1" };
  await settleAll([
    ofRejected,
    { id: "finding-4", status: "duplicate", status_reason: "same lock", duplicate_of: "finding-2" },
    { id: "finding-1", status: "rejected", status_reason: "guarded" },
    { id: "finding-2", status: "confirmed", status_reason: "reproduced", gain: "high", complexity: "small" },
  ]);
  const before = await findingsFile();
  expect(await settleAll([ofRejected, { id: "finding-4", status: "confirmed", status_reason: "seen", gain: "high", complexity: "small" }])).toEqual([]);
  expect(await findingsFile()).toBe(before);

  expect(await settleAll([{ id: "finding-3", status: "confirmed", status_reason: "seen", gain: "high", complexity: "small" }])).toEqual([]);
  expect(await readFindings(EXPLORATION, { root })).toMatchObject([
    { status: "rejected" },
    { status: "confirmed" },
    { status: "confirmed", status_reason: "seen", gain: "high", complexity: "small", duplicate_of: "" },
    { status: "duplicate", duplicate_of: "finding-2" },
  ]);
});

const RESOLUTION: Resolution = { resolution: "fixed", commit: "abc1234", reason: "closed in a finally" };
const resolve = (id: string, resolution: Record<string, unknown> = {}) =>
  resolveFindings(EXPLORATION, [id], { ...RESOLUTION, ...resolution } as Resolution, "supervisor", { root });
const reopen = (id: string) => reopenFindings(EXPLORATION, [id], "supervisor", { root });
const listedIds = async (data: Record<string, unknown> = {}) =>
  (await call("finder", { op: "list", data })).text.match(/^finding-\d+/gm) ?? [];
const dueIds = async () => {
  const findings = await readFindings(EXPLORATION, { root });
  return findings.filter((finding) => isJudgementDue(finding, findings)).map(({ id }) => id);
};

test("resolving and reopening leave the verdict as it is and only append to the log", async () => {
  await addAll([proposalOf()]);
  await settleAll([{ id: "finding-1", status: "rejected", status_reason: "guarded" }]);
  const judged = await findingsFile();

  await resolve("finding-1");
  await resolve("finding-1", { resolution: "obsolete", commit: "def5678" });
  expect(await readFindings(EXPLORATION, { root })).toMatchObject([
    { status: "rejected", status_reason: "guarded", resolution: "obsolete", resolved_commit: "def5678", resolved_on: expect.stringMatching(/^\d{4}-\d{2}-\d{2}$/) },
  ]);
  await reopen("finding-1");
  expect(await readFindings(EXPLORATION, { root })).toMatchObject([
    { status: "rejected", status_reason: "guarded", resolution: null, resolved_commit: "", resolved_on: "", resolution_reason: "" },
  ]);
  expect((await findingsFile()).startsWith(judged)).toBe(true);
  await expect(reopen("finding-1")).rejects.toMatchObject({ code: "refused" });
});

test.each<[string, Record<string, unknown>]>([
  ["resolution", { resolution: null }],
  ["resolution", { resolution: "done" }],
  ["resolved_commit", { commit: "abc" }],
  ["resolved_commit", { commit: undefined }],
  ["resolution_reason", { reason: " " }],
  ["resolution_reason", { reason: "two\nlines" }],
  ["resolved_on", { resolved_on: "2020-01-01" }],
])("an incomplete resolution is refused naming %s: %p", async (field, resolution) => {
  await add();
  const before = await findingsFile();
  await expect(resolve("finding-1", resolution)).rejects.toMatchObject({ code: "invalid", message: expect.stringContaining(field) });
  expect(await findingsFile()).toBe(before);
});

test.each([
  ["fixed", 2],
  ["obsolete", 2],
  ["dropped", 1],
] as const)("a finding reported again after it was resolved as %s is held %i times", async (resolution, count) => {
  await addAll([proposalOf()]);
  await resolve("finding-1", { resolution });
  await addAll([proposalOf()]);
  await addAll([proposalOf()]);
  expect(await readFindings(EXPLORATION, { root })).toHaveLength(count);
});

test("neither a proposal nor a verdict sets a resolution", async () => {
  expect(() => findingProposal({ ...PROPOSAL, resolution: "fixed" })).toThrow("resolution");
  await add();
  await expectRefused(() => add({ resolution: "fixed" }), "resolution");
  await expectRefused(() => judge("finding-1", 1, { resolution: "fixed" }), "resolution");
  const verdict = { id: "finding-1", status: "confirmed", status_reason: "seen", resolution: "fixed" } as FindingVerdict;
  expect(await settleAll([verdict])).toEqual([{ id: "finding-1", refusal: expect.stringContaining("resolution") }]);
});

test("a finding stored before resolutions existed reads as open, and can be judged and resolved", async () => {
  await add();
  const storedBefore = (await findingsFile()).replace(',"resolution":null,"resolved_commit":"","resolved_on":"","resolution_reason":""', "");
  expect(storedBefore).not.toContain("resol");
  await writeFile(join(root, EXPLORATION, "findings.jsonl"), storedBefore);

  expect(await readFindings(EXPLORATION, { root })).toMatchObject([{ resolution: null, resolved_commit: "" }]);
  expect(await shownInFull("finding-1")).not.toContain("undefined");
  expect(await settleAll([{ id: "finding-1", status: "confirmed", status_reason: "reproduced", gain: "high", complexity: "small" }])).toEqual([]);
  await resolve("finding-1");
  expect(await readFindings(EXPLORATION, { root })).toMatchObject([{ status: "confirmed", resolution: "fixed" }]);
});

test("duplicates of a resolved finding, also through a chain, are neither listed nor due until it is reopened", async () => {
  await addAll([1, 2, 3].map((line) => proposalOf({ line })));
  await settleAll([{ id: "finding-2", status: "duplicate", status_reason: "same", duplicate_of: "finding-1" }]);
  await judge("finding-1", 1, { status: "duplicate", status_reason: "same", duplicate_of: "finding-3" });
  // A duplicate of a rejected finding is due for judgement while it is open.
  await judge("finding-3", 3, { status: "rejected", status_reason: "guarded" });
  await resolve("finding-3");

  expect(await listedIds()).toEqual([]);
  expect(await listedIds({ all: true })).toEqual(["finding-1", "finding-2", "finding-3"]);
  expect(await shownInFull("finding-2")).toContain("finding-2");
  expect(await dueIds()).toEqual([]);
  expect((await call("finder", { op: "list" })).text).toContain("bug: 0 unresolved, 3 resolved");
  await expect(reopen("finding-2")).rejects.toMatchObject({ code: "refused", message: expect.stringContaining("finding-3") });

  await reopen("finding-3");
  expect(await listedIds()).toEqual(["finding-1", "finding-2", "finding-3"]);
  expect(await dueIds()).toEqual(["finding-1"]);
});

test("list narrows by rank, kind, area and status", async () => {
  await add();
  await add({ rank: "critical", kind: "security", area: "login" });
  await judge("finding-2", 2, { status: "confirmed", status_reason: "reproduced", gain: "high", complexity: "small" });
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
  await expect(readFindings("absent", { root })).rejects.toMatchObject({ code: "not_found" });
  expect(await readdir(root)).not.toContain("absent");
  // A memory_store that holds something else is no exploration either.
  await expect(renderReport("shop/explorations", { root })).rejects.toMatchObject({ code: "not_found" });
});

test.each([
  ["no gain", { complexity: "small" }, /gain/],
  ["no complexity", { gain: "high" }, /complexity/],
  ["a small gain at high complexity", { gain: "small", complexity: "high" }, /reject it/],
])("a verdict with %s confirms nothing", async (_name, assessment, refusal) => {
  await addFindings(EXPLORATION, [findingProposal(PROPOSAL)], "finder", { root });
  const verdict = { id: "finding-1", status: "confirmed", status_reason: "seen", ...assessment } as FindingVerdict;
  expect(await settleAll([verdict])).toEqual([{ id: "finding-1", refusal: expect.stringMatching(refusal) }]);
  expect(await readFindings(EXPLORATION, { root })).toMatchObject([{ status: "proposed" }]);
});

test("the explorations of a repository are listed, the last changed first", async () => {
  expect(await listExplorations("absent", { root })).toEqual([]);
  expect(await listExplorations(".os", { root })).toEqual([]);
  const other = "shop/explorations/caching";
  await startExploration(other, START, { root });
  const dateFile = (path: string, file: string, seconds: number) => utimes(join(root, path, file), seconds, seconds);
  await dateFile(EXPLORATION, "exploration.jsonl", 100);
  await dateFile(other, "exploration.jsonl", 200);
  await mkdir(join(root, "shop/explorations/never-started"));
  expect(await listExplorations("shop", { root })).toEqual([other, EXPLORATION]);

  await addFindings(EXPLORATION, [findingProposal(PROPOSAL)], "finder", { root });
  await dateFile(EXPLORATION, "findings.jsonl", 300);
  expect(await listExplorations("shop", { root })).toEqual([EXPLORATION, other]);
});
