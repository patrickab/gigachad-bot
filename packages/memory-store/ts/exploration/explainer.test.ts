/**
 * The log's side of the explainer: what each outcome of a report does to the findings, which findings wait for one, what is
 * left of a clean-up and when one may be requested.
 */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  addFindings, applyExplainerReport, explainerBrief, explanationState, finishCleanUp, importFindings, isCleanUpRunning, isClosedByExplainer,
  leftToCleanUp, readExplainerAnswer, readFindings, recordExplainFailure, reopenFindings, reportFinding, requestCleanUp,
  requestedCleanUp, resolveFindings, startExploration, waitingForExplanation, type ExplainerRun, type Explanation, type Finding, type FindingOutcome, type FindingReport,
} from "./index.ts";
import type { AgentAnswer } from "../agent-answers.ts";

const LOG = "shop/explorations/reported";
const RUN: Omit<ExplainerRun, "ids"> = { exploration: LOG, kind: "explain", commit: "abcdef1" };
const EXPLANATION: Explanation = {
  problem: "The list is slow", impact: "Everyone, daily", recommended: 1, recommendation: "It is simpler",
  solutions: [{ title: "Cache", description: "Keep the list", effort: "small" }, { title: "Pages", description: "Load less", effort: "medium" }],
};
const RATED = { gain: "high", complexity: "small" } as const;
const REASON = { reason: "seen in a.ts:1" };
const real = (id: string, fields: object = {}): FindingOutcome => ({ id, outcome: "real", ...REASON, ...RATED, explanation: EXPLANATION, ...fields });
const duplicate = (id: string, duplicate_of: string): FindingOutcome => ({ id, outcome: "duplicate", ...REASON, duplicate_of });

let root: string;
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "memory-store-explainer-"));
});
afterEach(() => rm(root, { recursive: true, force: true }));

/** Reports a finding whose title and only file are `title`. */
const report = (title: string, fields: Partial<FindingReport> = {}) =>
  reportFinding("shop", { category: "bug", impact: "high", title, problem: `${title} fails`, evidence: [{ file: title, line: 1 }], ...fields }, { session: title, by: "coder" }, { root });
const apply = (findings: FindingOutcome[], ids: string[], fields: Partial<ExplainerRun> = {}) =>
  applyExplainerReport({ ...RUN, ids, ...fields }, { findings }, "scout:1", { root });
const findings = () => readFindings(LOG, { root });
const only = async (id: string) => (await findings()).find((finding) => finding.id === id)!;
const reopen = (id: string) => reopenFindings(LOG, [id], "user", { root });
const drop = (id: string) => resolveFindings(LOG, [id], { resolution: "dropped", reason: "no" }, "user", { root });
const NOTHING_LEFT = { missed: [], refused: [] };

const CLOSING = { closed_by: "explainer", resolution_reason: REASON.reason, resolved_on: expect.stringMatching(/^\d{4}-\d{2}-\d{2}$/) };
const CHECKED = { checked_on: expect.stringMatching(/^\d{4}-.*Z$/), closed_by: null };
test.each<[string, FindingOutcome, object]>([
  ["real", real("finding-1"), { status: "confirmed", status_reason: REASON.reason, ...RATED, explanation: EXPLANATION, impact: "high", ...CHECKED }],
  ["real, corrected to medium", real("finding-1", { impact: "medium" }), { status: "confirmed", ...RATED, explanation: null, impact: "medium", ...CHECKED }],
  ["not-real", { id: "finding-1", outcome: "not-real", ...REASON }, { status: "rejected", status_reason: REASON.reason, closed_by: "explainer", resolution: null }],
  ["not-worth", { id: "finding-1", outcome: "not-worth", ...REASON }, { status: "proposed", resolution: "dropped", resolved_commit: "", ...CLOSING }],
  ["fixed", { id: "finding-1", outcome: "fixed", ...REASON }, { status: "proposed", resolution: "fixed", resolved_commit: "abcdef1", ...CLOSING }],
  ["outdated", { id: "finding-1", outcome: "outdated", ...REASON }, { status: "proposed", resolution: "obsolete", resolved_commit: "abcdef1", ...CLOSING }],
])("%s is stored as such, and the same report again changes nothing", async (_name, outcome, stored) => {
  await report("a.ts");
  expect(await apply([outcome], ["finding-1"])).toEqual(NOTHING_LEFT);
  const [finding] = await findings();
  expect(finding).toMatchObject(stored);
  expect(await apply([outcome], ["finding-1"])).toEqual(NOTHING_LEFT);
  expect(await findings()).toEqual([finding!]);
});

test("a clean-up only notes that a real finding was checked", async () => {
  await report("a.ts");
  const before = await only("finding-1");
  const cleanUp = () => apply([real("finding-1", { impact: "medium" })], ["finding-1"], { kind: "clean-up" });
  expect(await cleanUp()).toEqual(NOTHING_LEFT);
  const checked = await only("finding-1");
  expect(checked).toEqual({ ...before, checked_on: expect.stringMatching(/Z$/), seq: 2, by: "scout:1", at: expect.any(String) });
  await cleanUp();
  expect(await only("finding-1")).toEqual(checked);
});

test("a duplicate leaves one finding with all evidence, all sightings and the higher impact", async () => {
  await report("a.ts", { impact: "medium" });
  await report("a.ts", { impact: "medium" });
  await report("b.ts", { impact: "critical", evidence: [{ file: "b.ts", line: 1 }, { file: "a.ts", line: 1 }] });
  const outcomes = [duplicate("finding-2", "finding-1"), real("finding-1", { impact: "medium" })];
  expect(await apply(outcomes, ["finding-1"])).toEqual(NOTHING_LEFT);

  const merged = await findings();
  expect(merged).toMatchObject([
    { status: "confirmed", impact: "critical", explanation: EXPLANATION, evidence: [{ file: "a.ts", line: 1 }, { file: "b.ts", line: 1 }] },
    { status: "duplicate", duplicate_of: "finding-1", status_reason: REASON.reason, closed_by: null },
  ]);
  expect(merged[0]!.sightings.map(({ session }) => session)).toEqual(["a.ts", "a.ts", "b.ts"]);
  await apply(outcomes, ["finding-1"]);
  expect(await findings()).toEqual(merged);
});

test("a duplicate merged by an earlier run does not keep a later one from lowering the impact", async () => {
  await report("a.ts", { impact: "critical" });
  await report("b.ts", { impact: "critical" });
  await apply([duplicate("finding-2", "finding-1")], ["finding-2"]);

  expect(await apply([real("finding-1", { impact: "medium", explanation: undefined })], ["finding-1"])).toEqual(NOTHING_LEFT);
  expect(await only("finding-1")).toMatchObject({ status: "confirmed", impact: "medium" });
});

test("a duplicate of a finding whose own merge is refused is merged", async () => {
  for (const title of ["a.ts", "b.ts"]) await report(title);
  const outcomes = [duplicate("finding-1", "finding-2"), duplicate("finding-2", "finding-9")];

  const { missed } = await apply(outcomes, ["finding-1", "finding-2"]);
  expect(missed.map(({ id }) => id)).toEqual(["finding-2"]);
  expect(await findings()).toMatchObject([{ status: "duplicate", duplicate_of: "finding-2" }, { status: "proposed" }]);
});

test("after a merge a repeat of either first report is counted on the original, a new place is not", async () => {
  await report("a.ts");
  await report("b.ts");
  await apply([duplicate("finding-2", "finding-1")], ["finding-2"]);

  for (const title of ["a.ts", "b.ts"]) expect(await report(title)).toMatchObject({ kind: "counted", finding: { id: "finding-1" } });
  expect(await findings()).toHaveLength(2);
  expect(await report("a.ts", { evidence: [{ file: "c.ts", line: 1 }] })).toMatchObject({ kind: "stored" });
});

test("merging into a finding stored in the old format keeps its category and problem", async () => {
  await report("b.ts");
  const old = {
    title: "Old", kind: "performance", area: "", file: "old.ts", line: 3, evidence: "old text", proposed_change: "", expected_gain: "", added_complexity: "",
    rank: "medium", status: "proposed", status_reason: "", duplicate_of: "",
  };
  const file = join(root, LOG, "findings.jsonl");
  const oldLine = JSON.stringify({ seq: 2, at: "2026-01-01T00:00:00.000Z", by: "old", op: "add", id: "finding-2", data: old });
  await writeFile(file, `${await readFile(file, "utf8")}${oldLine}\n`);

  expect(await apply([duplicate("finding-1", "finding-2")], ["finding-1"])).toEqual(NOTHING_LEFT);
  expect(await only("finding-2")).toMatchObject({
    category: "performance", problem: "old text", impact: "high", evidence: [{ file: "old.ts", line: 3 }, { file: "b.ts", line: 1 }],
  });
});

const missedCases: [string, FindingOutcome[]][] = [
  ["no outcome", []],
  ["two outcomes", [real("finding-1"), { id: "finding-1", outcome: "fixed", ...REASON }]],
  ["no gain", [real("finding-1", { gain: undefined })]],
  ["no complexity", [real("finding-1", { complexity: undefined })]],
  ["no explanation", [real("finding-1", { explanation: undefined })]],
  ["a small gain at high complexity", [real("finding-1", { gain: "small", complexity: "high" })]],
  ["an unknown original", [duplicate("finding-1", "finding-9")]],
  ["itself as original", [duplicate("finding-1", "finding-1")]],
  ["an original the report closes", [duplicate("finding-1", "finding-2"), { id: "finding-2", outcome: "fixed", ...REASON }]],
];
test.each(missedCases)("a given finding with %s is missed and stays as it is", async (_name, outcomes) => {
  await report("a.ts");
  await report("b.ts");
  const before = await only("finding-1");
  expect(await apply(outcomes, ["finding-1"])).toEqual({ missed: [{ id: "finding-1", reason: expect.any(String) }], refused: [] });
  expect(await only("finding-1")).toEqual(before);
});

test("a finding that was not given can be closed, but not explained", async () => {
  for (const file of ["a.ts", "b.ts", "c.ts", "d.ts"]) await report(file);
  const outcomes = [real("finding-1"), real("finding-2"), { id: "finding-3", outcome: "fixed", ...REASON }, duplicate("finding-4", "finding-3")] as FindingOutcome[];
  expect(await apply(outcomes, ["finding-1"])).toEqual({ missed: [], refused: [{ id: "finding-4", reason: expect.stringContaining("finding-3") }] });
  expect(await findings()).toMatchObject([{ status: "confirmed" }, { status: "proposed", checked_on: "" }, { resolution: "fixed" }, { status: "proposed" }]);
});

test("a reopened finding is neither closed nor merged, but can be explained whatever its rating, and be an original", async () => {
  await report("a.ts");
  await report("b.ts");
  await apply([{ id: "finding-1", outcome: "not-real", ...REASON }], ["finding-1"]);
  await reopen("finding-1");
  const reopened = await only("finding-1");

  const missed = { missed: [{ id: "finding-1", reason: expect.stringContaining("reopened") }], refused: [] };
  expect(await apply([{ id: "finding-1", outcome: "fixed", ...REASON }], ["finding-1"])).toEqual(missed);
  expect(await apply([duplicate("finding-1", "finding-2")], ["finding-1"])).toEqual(missed);
  expect(await only("finding-1")).toEqual(reopened);

  const outcomes = [real("finding-1", { gain: "small", complexity: "high" }), duplicate("finding-2", "finding-1")];
  expect(await apply(outcomes, ["finding-1", "finding-2"])).toEqual(NOTHING_LEFT);
  expect(await findings()).toMatchObject([{ status: "confirmed", gain: "small", explanation: EXPLANATION }, { status: "duplicate" }]);
});

test("a finding closed meanwhile stays as it is and is not missed", async () => {
  await report("a.ts");
  await drop("finding-1");
  const closed = await findings();
  expect(await apply([real("finding-1")], ["finding-1"])).toEqual(NOTHING_LEFT);
  expect(await findings()).toEqual(closed);
});

test("a duplicate whose original was rejected gets a new outcome without the old link", async () => {
  await report("a.ts");
  await report("b.ts");
  await apply([duplicate("finding-2", "finding-1")], ["finding-2"]);
  await apply([{ id: "finding-1", outcome: "not-real", ...REASON }], ["finding-1"]);
  expect(await apply([real("finding-2")], ["finding-2"])).toEqual(NOTHING_LEFT);
  expect(await only("finding-2")).toMatchObject({ status: "confirmed", duplicate_of: "" });
});

const fail = (ids: string[], kind: ExplainerRun["kind"] = "explain") => recordExplainFailure({ ...RUN, kind, ids }, "no block", "scout:1", { root });

test("critical findings wait first, then the oldest; medium, explained, closed, duplicate and twice failed ones do not", async () => {
  const importAt = (title: string, impact: Finding["impact"], year: number) =>
    importFindings("shop", [{
      category: "bug", impact, title, problem: "p", evidence: [], imported_from: title, date: `${year}-01-01T00:00:00.000Z`,
      session: "", chat: "", task: "", wave: "", plan: "", by: "import",
    }], { root });
  await importAt("newer high", "high", 2002);
  await importAt("older high", "high", 2001);
  await importAt("critical", "critical", 2003);
  await importAt("medium", "medium", 2000);
  for (const title of ["explained", "closed", "duplicate", "not real"]) await importAt(title, "critical", 2000);
  await apply([real("finding-5"), duplicate("finding-7", "finding-5"), { id: "finding-8", outcome: "not-real", ...REASON }], ["finding-5"]);
  await drop("finding-6");
  const waiting = async () => waitingForExplanation(await findings()).map(({ title }) => title);
  expect(await waiting()).toEqual(["critical", "older high", "newer high"]);

  await fail(["finding-2", "finding-3"]);
  await fail(["finding-3"], "clean-up");
  expect(await waiting()).toEqual(["critical", "older high", "newer high"]);
  await fail(["finding-2"]);
  expect(await waiting()).toEqual(["critical", "newer high"]);
  expect((await only("finding-2")).explain_failures).toEqual([1, 2].map(() => ({ date: expect.any(String), reason: "no block" })));
});

test("only a reported critical or high finding waits for an explanation or fails, one of an exploration has it or not", async () => {
  await report("a.ts");
  await report("medium", { impact: "medium" });
  const stateOf = async (id: string) => explanationState(await only(id), LOG);
  expect(await stateOf("finding-2")).toBe("none");
  expect(await stateOf("finding-1")).toBe("waiting");
  await fail(["finding-1"]);
  await fail(["finding-1"]);
  expect(await stateOf("finding-1")).toBe("failed");
  await apply([real("finding-1")], ["finding-1"]);
  expect(await stateOf("finding-1")).toBe("explained");
  await drop("finding-1");
  expect(await stateOf("finding-1")).toBe("explained");

  const exploration = "shop/explorations/locking";
  await startExploration(exploration, { goal: "g", yardstick: "y", repository: "shop" }, { root });
  await addFindings(exploration, [{ title: "t", category: "bug", impact: "high", area: "", problem: "p", evidence: [{ file: "a.ts", line: 1 }], boundary: [] }], "finder", { root });
  const stateThere = async () => explanationState((await readFindings(exploration, { root }))[0]!, exploration);
  expect(await stateThere()).toBe("none");
  await apply([real("finding-1")], ["finding-1"], { exploration });
  expect(await stateThere()).toBe("explained");
});

test("what the explainer closed counts as closed by it until it is reopened, what it merged and what the user closed does not", async () => {
  for (const file of ["a.ts", "b.ts", "c.ts", "d.ts", "e.ts"]) await report(file);
  const outcomes = [{ id: "finding-1", outcome: "not-real", ...REASON }, { id: "finding-2", outcome: "fixed", ...REASON }, duplicate("finding-3", "finding-4")] as FindingOutcome[];
  await apply(outcomes, ["finding-1", "finding-2", "finding-3"]);
  await drop("finding-5");
  const closedByExplainer = async () => (await findings()).filter(isClosedByExplainer).map(({ id }) => id);
  expect(await closedByExplainer()).toEqual(["finding-1", "finding-2"]);
  await reopen("finding-1");
  await reopen("finding-2");
  expect(await closedByExplainer()).toEqual([]);
});

test("left of a clean-up are the open findings it has not checked, without the reopened ones", async () => {
  for (const file of ["a.ts", "b.ts", "c.ts", "d.ts", "e.ts"]) await report(file);
  await drop("finding-2");
  await drop("finding-3");
  await reopen("finding-3");
  await apply([duplicate("finding-4", "finding-1")], ["finding-4"]);
  const left = async (since: string) => leftToCleanUp(await findings(), since).map(({ id }) => id);
  const since = new Date().toISOString();
  expect(await left(since)).toEqual(["finding-1", "finding-5"]);
  await apply([real("finding-1")], ["finding-1"], { kind: "clean-up" });
  expect(await left(since)).toEqual(["finding-5"]);
  expect(await left("2999-01-01T00:00:00.000Z")).toEqual(["finding-1", "finding-5"]);
});

test("a second clean-up request is refused until the first is finished", async () => {
  await finishCleanUp("shop", { root });
  expect(await isCleanUpRunning("shop", { root })).toBe(false);
  const requests = await Promise.allSettled([requestCleanUp("shop", { root }), requestCleanUp("shop", { root })]);
  expect(requests.map(({ status }) => status).toSorted()).toEqual(["fulfilled", "rejected"]);
  await expect(requestCleanUp("shop", { root })).rejects.toMatchObject({ code: "refused" });
  expect(await isCleanUpRunning("shop", { root })).toBe(true);

  await finishCleanUp("shop", { root });
  expect(await requestedCleanUp("shop", { root })).toBeNull();
  const since = await requestCleanUp("shop", { root });
  expect(await requestedCleanUp("shop", { root })).toBe(since);
});

test("an exploration stored before clean-ups existed has none and takes one", async () => {
  await report("a.ts");
  const file = join(root, LOG, "exploration.jsonl");
  const storedBefore = (await readFile(file, "utf8")).replace(/,?"clean_up_requested_on":""/, "").replace("{,", "{");
  expect(storedBefore).not.toContain("clean_up");
  await writeFile(file, storedBefore);
  expect(await isCleanUpRunning("shop", { root })).toBe(false);
  await requestCleanUp("shop", { root });
  expect(await isCleanUpRunning("shop", { root })).toBe(true);
});

const answer = (findings: unknown) => `Checked.\n\`\`\`json\n{}\n\`\`\`\nThen:\n\`\`\`json\n${JSON.stringify({ findings })}\n\`\`\`\n`;
const readBlock = (report: string) => readExplainerAnswer({ report, answer: null });

test("the last json block of an answer is read, without unknown fields", () => {
  const outcomes = [real("finding-1"), duplicate("finding-2", "finding-1")];
  expect(readBlock(answer([{ ...outcomes[0], note: "x" }, outcomes[1]]))).toEqual({ findings: outcomes });
});

test.each<[string, (outcomes: FindingOutcome[]) => AgentAnswer]>([
  ["typed", (findings) => ({ report: "Checked.", answer: { findings } })],
  ["in a JSON block", (findings) => ({ report: answer(findings), answer: null })],
])("an answer %s has the same effect, its null fields left out", async (_name, given) => {
  await report("a.ts");
  await report("b.ts");
  const nulls = { duplicate_of: null, impact: null };
  const outcomes = [real("finding-1", nulls), { id: "finding-2", outcome: "fixed" as const, ...REASON, gain: null, explanation: null }];
  expect(await apply(readExplainerAnswer(given(outcomes)).findings, ["finding-1", "finding-2"])).toEqual(NOTHING_LEFT);
  expect(await findings()).toMatchObject([
    { status: "confirmed", impact: "high", duplicate_of: "", explanation: EXPLANATION },
    { resolution: "fixed", gain: null, explanation: null },
  ]);
});

test.each<[string, FindingOutcome]>([
  ["a duplicate without its original", { id: "finding-1", outcome: "duplicate", ...REASON, duplicate_of: null }],
  ["a recommended position from 1", real("finding-1", { explanation: { ...EXPLANATION, recommended: 2 } })],
])("%s is left out alone", async (_name, broken) => {
  await report("a.ts");
  await report("b.ts");
  const before = await only("finding-1");
  const { missed } = await apply([broken, real("finding-2")], ["finding-1", "finding-2"]);
  expect(missed.map(({ id }) => id)).toEqual(["finding-1"]);
  expect(await only("finding-1")).toEqual(before);
  expect(await only("finding-2")).toMatchObject({ status: "confirmed" });
});

test("a report that does not fit the contract is refused whole as invalid", async () => {
  await report("a.ts");
  const unfit = { ...real("finding-1"), reason: " " };
  await expect(apply([unfit], ["finding-1"])).rejects.toMatchObject({ code: "invalid" });
});

test.each<[string, string, RegExp]>([
  ["no block", "All fine.", /json block/],
  ["no reason", answer([{ id: "finding-1", outcome: "fixed" }]), /findings\.0/],
  ["an unclosed block", "```json\n{}", /not closed/],
  ["broken JSON", "```json\n{\n```", /valid JSON/],
  ["no findings", "```json\n{}\n```", /findings/],
  ["an unknown outcome", answer([{ id: "finding-1", outcome: "maybe", reason: "r" }]), /findings\.0\.outcome/],
  ["a blank reason", answer([{ id: "finding-1", outcome: "fixed", reason: " " }]), /findings\.0\.reason/],
  ["four solutions", answer([real("finding-1", { explanation: { ...EXPLANATION, solutions: Array(4).fill(EXPLANATION.solutions[0]) } })]), /solutions/],
])("an answer with %s is refused naming the fault", (_name, text, fault) => {
  expect(() => readBlock(text)).toThrow(fault);
});

test("the brief holds the given findings in full and every other open one, and asks for no form of answer", async () => {
  for (const file of ["a.ts", "b.ts", "c.ts"]) await report(file);
  await drop("finding-3");
  for (const kind of ["explain", "clean-up"] as const) {
    const brief = await explainerBrief({ ...RUN, kind, ids: ["finding-1"] }, { root });
    expect(brief).toContain("a.ts fails");
    expect(brief).toMatch(/^finding-2 .*b\.ts:1$/m);
    expect(brief).not.toContain("b.ts fails");
    expect(brief).not.toContain("c.ts");
    expect(brief).not.toContain("```");
  }
  await expect(explainerBrief({ ...RUN, ids: ["finding-9"] }, { root })).rejects.toMatchObject({ code: "not_found" });
});
