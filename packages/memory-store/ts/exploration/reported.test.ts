/** What a report and an import do to a repository's log of reported findings, and what the reporting agent is answered. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  importFindings, listExplorations, readReportedFindings, reportAnswer, reportFinding, resolveFindings, applyExplainerReport,
  type FindingOutcome, type FindingReport, type ImportedFinding, type ReportSource, type Resolution,
} from "./index.ts";

const LOG = "shop/explorations/reported";
const REPORT: FindingReport = {
  category: "friction", impact: "medium", title: "The gate hides its log", problem: "A failed run shows no cause",
  evidence: [{ file: "gates.sh", line: 4 }, { command: "gates.sh", output: "exit 1" }],
};
const SOURCE: ReportSource = { session: "coder-1", chat: "chat-1", task: "task-1", wave: "wave-1", plan: "plan-1", commit: "abcdef1", by: "coder" };
const IMPORTED: ImportedFinding = {
  ...REPORT, evidence: [], imported_from: "feedback-1", date: "2025-03-01T10:00:00.000Z",
  session: "coder-9", chat: "", task: "task-9", wave: "", plan: "", by: "coder",
};

let root: string;
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "memory-store-reported-"));
});
afterEach(() => rm(root, { recursive: true, force: true }));

const report = (fields: Partial<FindingReport> = {}, source: Partial<ReportSource> = {}) =>
  reportFinding("shop", { ...REPORT, ...fields }, { ...SOURCE, ...source }, { root });
const findings = () => readReportedFindings("shop", { root });
const explain = (outcome: FindingOutcome) =>
  applyExplainerReport({ exploration: LOG, kind: "explain", ids: [outcome.id], commit: "abc1234" }, { findings: [outcome] }, "explainer", { root });
const resolve = (id: string, resolution: Resolution["resolution"]) =>
  resolveFindings(LOG, [id], { resolution, commit: "abcdef1", reason: `it is ${resolution}` }, "user", { root });

test("without a report there is nothing to read, and reading creates no log", async () => {
  expect(await findings()).toEqual([]);
  expect(await listExplorations("shop", { root })).toEqual([]);
});

test.each([".os", "my repo"])("a repository folder %p keeps no findings, and a report says why", async (repository) => {
  expect(await readReportedFindings(repository, { root })).toEqual([]);
  await expect(reportFinding(repository, REPORT, SOURCE, { root })).rejects.toThrow(`no finding can be kept for the repository folder "${repository}"`);
});

test("parallel first reports all arrive, equal ones as one finding with every sighting", async () => {
  const equalReports = Array.from({ length: 12 }, (_, index) => report({}, { session: `equal-${index}` }));
  const otherReports = Array.from({ length: 12 }, (_, index) => report({ title: `Other ${index}` }));
  const outcomes = await Promise.all([...equalReports, ...otherReports]);

  expect(outcomes.filter(({ kind }) => kind === "stored")).toHaveLength(13);
  const stored = await findings();
  expect(stored).toHaveLength(13);
  const repeated = stored.find(({ title }) => title === REPORT.title)!;
  expect(repeated.sightings.map(({ session }) => session).toSorted()).toEqual(Array.from({ length: 12 }, (_, index) => `equal-${index}`).toSorted());
});

test("a stored finding keeps where it came from", async () => {
  await report();
  const { by, session, chat, task, wave, plan, commit, sightings } = (await findings())[0]!;
  expect({ by, session, chat, task, wave, plan, commit }).toEqual(SOURCE as Required<ReportSource>);
  expect(sightings).toEqual([{ session: "coder-1", chat: "chat-1", task: "task-1", date: expect.any(String) }]);
});

test("a repeat with the same places in another order is counted, and the higher impact wins", async () => {
  await report();
  const raised = await report({ impact: "critical", title: ` ${REPORT.title} `, evidence: REPORT.evidence.toReversed(), problem: "Said otherwise" });
  expect(raised).toMatchObject({ kind: "counted", finding: { id: "finding-1", impact: "critical", problem: REPORT.problem } });
  expect((await report({ impact: "high" })).finding).toMatchObject({ impact: "critical", sightings: { length: 3 } });
});

test.each([
  ["category", { category: "performance" }],
  ["title", { title: "Another" }],
  ["evidence", { evidence: [{ file: "gates.sh", line: 5 }] }],
])("a report with another %s is a finding of its own", async (_, fields) => {
  await report();
  expect((await report(fields)).kind).toBe("stored");
});

test("a repeat of a dropped or rejected finding is counted, stays closed and is answered with the reason", async () => {
  await report();
  await resolve("finding-1", "dropped");
  await report({ title: "Not real" });
  await explain({ id: "finding-2", outcome: "not-real", reason: "the log is there" });

  const dropped = await report({ impact: "critical" });
  expect(dropped).toMatchObject({ kind: "dismissed", reason: "it is dropped", finding: { resolution: "dropped", impact: "medium", sightings: { length: 2 } } });
  const rejected = await report({ title: "Not real" });
  expect(rejected).toMatchObject({ kind: "dismissed", reason: "the log is there", finding: { status: "rejected", sightings: { length: 2 } } });
  expect(reportAnswer(rejected)).toContain("the log is there");
  expect(await findings()).toHaveLength(2);
});

test.each(["fixed", "obsolete"] as const)("a repeat of a finding resolved as %s is stored anew, the next one counted on it", async (resolution) => {
  await report();
  await resolve("finding-1", resolution);
  expect(await report()).toMatchObject({ kind: "stored", samePlace: [], finding: { id: "finding-2", resolution: null } });
  expect(await report()).toMatchObject({ kind: "counted", finding: { id: "finding-2" } });
});

test("a repeat of a duplicate is counted on its original", async () => {
  await report();
  await report({ title: "Same in other words" });
  await explain({ id: "finding-2", outcome: "duplicate", reason: "same cause", duplicate_of: "finding-1" });
  expect(await report({ title: "Same in other words" })).toMatchObject({ kind: "counted", finding: { id: "finding-1", sightings: { length: 3 } } });
});

test("the open findings on the same file or command are named", async () => {
  await report({ title: "Same file", evidence: [{ file: "gates.sh", line: 90 }] });
  await report({ title: "Same command", evidence: [{ command: "gates.sh", input: "--all" }] });
  await report({ title: "Elsewhere", evidence: [{ file: "other.sh", line: 4 }] });
  await report({ title: "Closed", evidence: [{ file: "gates.sh", line: 7 }] });
  await resolve("finding-4", "dropped");

  const outcome = await report();
  expect(outcome).toMatchObject({ kind: "stored", samePlace: [{ id: "finding-1" }, { id: "finding-2" }] });
  const answer = reportAnswer(outcome);
  for (const named of ["finding-1", "Same file", "finding-2", "Same command"]) expect(answer).toContain(named);
});

test("a report without evidence is refused before a log is created", async () => {
  await expect(report({ evidence: [] })).rejects.toMatchObject({ code: "invalid" });
  expect(await listExplorations("shop", { root })).toEqual([]);
});

test("importing twice adds nothing, and equal findings of different records stay apart with their dates", async () => {
  const imports = [IMPORTED, { ...IMPORTED, imported_from: "feedback-2", by: "reviewer" }];
  expect(await importFindings("shop", imports, { root })).toEqual({ imported: 2, skipped: 0 });
  const later = { ...IMPORTED, imported_from: "feedback-3" };
  expect(await importFindings("shop", [...imports, later, later], { root })).toEqual({ imported: 1, skipped: 3 });

  const stored = await findings();
  expect(stored.map(({ imported_from, by }) => [imported_from, by])).toEqual([["feedback-1", "coder"], ["feedback-2", "reviewer"], ["feedback-3", "coder"]]);
  expect(stored[0]!.sightings).toEqual([{ session: "coder-9", chat: "", task: "task-9", date: IMPORTED.date }]);
});

test("an import without the id of its source is refused", async () => {
  await report();
  await expect(importFindings("shop", [{ ...IMPORTED, imported_from: "" }], { root })).rejects.toMatchObject({ code: "invalid" });
});
