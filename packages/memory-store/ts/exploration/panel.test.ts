import { afterEach, beforeEach, expect, setSystemTime, test } from "bun:test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  addFindings, applyExplainerReport, dismissFindings, readFindingDetails, readFindings, readFindingsPanel, recordExplainFailure, reopenFindings,
  reportFinding, requestCleanUp, resolveFindings, startExploration,
  type Explanation, type Finding, type FindingOutcome, type FindingReport, type FindingSection, type PanelRequest, type ReportSource,
} from "./index.ts";

const REPORTED = "shop/explorations/reported";
const SEARCH = "shop/explorations/search";

let root: string;
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "memory-store-panel-"));
});
afterEach(() => rm(root, { recursive: true, force: true }));

const read = (request: Partial<PanelRequest> = {}) => readFindingsPanel("shop", { directory: root, ...request }, { root });
const ids = ({ refs }: FindingSection) => refs.map((ref) => ref.id);
const ref = (exploration: string, number: number) => ({ exploration, id: `finding-${number}` });

/** Reports findings, each on a day of its own. */
async function store(...findings: Partial<FindingReport & ReportSource>[]): Promise<void> {
  for (const [index, fields] of findings.entries()) {
    const {
      category = "friction", impact = "high", title = `Finding ${index}`, problem = "p", evidence = [{ file: "gates.sh", line: 1 }],
      session = "other", by = "coder", ...source
    } = fields;
    setSystemTime(new Date(`2026-01-0${index + 1}T00:00:00.000Z`));
    await reportFinding("shop", { category, impact, title, problem, evidence }, { session, by, ...source }, { root });
  }
  setSystemTime();
}

const EXPLANATION: Explanation = {
  problem: "p", impact: "i", solutions: [{ title: "t", description: "d", effort: "small" }], recommended: 0, recommendation: "r",
};

async function explain(exploration: string, ...outcomes: FindingOutcome[]): Promise<void> {
  const run = { exploration, kind: "explain" as const, ids: outcomes.map(({ id }) => id), commit: "abcdef1" };
  expect(await applyExplainerReport(run, { findings: outcomes }, "explainer", { root })).toEqual({ missed: [], refused: [] });
}

const proposal = (title: string, category = "bug") => ({
  title, category, impact: "high" as const, area: "", problem: "p", evidence: [{ file: "a.ts", line: 1 }], boundary: [],
});

/** Writes the log directly: only so can a finding name another session or have the old format. */
async function explore(path: string, ...findings: Record<string, unknown>[]): Promise<void> {
  await startExploration(path, { goal: "g", yardstick: "y", repository: "shop" }, { root });
  const lines = findings.map((data, index) =>
    JSON.stringify({ seq: index + 1, at: "2026-01-01T00:00:00.000Z", by: "finder", op: "add", id: `finding-${index + 1}`, data }));
  await writeFile(join(root, path, "findings.jsonl"), lines.map((line) => `${line}\n`).join(""));
}

test("important and medium are ordered by impact, then sightings, then the newest first sighting", async () => {
  await store({ impact: "high" }, { impact: "medium" }, { impact: "critical" }, { impact: "high" }, { impact: "high" }, { impact: "medium" });
  const seenTwice = { category: "friction", impact: "high" as const, title: "Seen twice", problem: "p", evidence: [{ file: "a.ts", line: 1 }] };
  for (const session of ["s", "t"]) await reportFinding("shop", seenTwice, { session, by: "coder" }, { root });

  const panel = await read();
  expect(ids(panel.important)).toEqual(["finding-3", "finding-7", "finding-5", "finding-4", "finding-1"]);
  expect(panel.important.findings![1]).toMatchObject({ number: "7", sightings: 2, place: "a.ts:1" });
  expect(ids(panel.medium)).toEqual(["finding-6", "finding-2"]);
});

test("collapsed sections answer their refs and their findings only once opened", async () => {
  await store({ impact: "medium" });

  const collapsed = await read();
  expect(collapsed.medium).toEqual({ refs: [ref(REPORTED, 1)], findings: null });
  expect(collapsed.closedByExplainer).toEqual({ refs: [], findings: null });

  const opened = await read({ open: ["medium", "closedByExplainer"] });
  expect(opened.medium.findings).toMatchObject([{ id: "finding-1", title: "Finding 0" }]);
  expect(opened.closedByExplainer).toEqual({ refs: [], findings: [] });
});

test("an exploration's open findings are ordered by category, gain and complexity, unrated ones last", async () => {
  // The first is judged in the old format, which has `kind` and `rank`.
  await explore(SEARCH, {
    title: "old", kind: "bug", area: "", file: "a.ts", line: 1, evidence: "e", proposed_change: "c", expected_gain: "g",
    added_complexity: "a", rank: "high", status: "confirmed", status_reason: "r", gain: "medium", complexity: "medium", duplicate_of: "",
  });
  const titles = ["unrated", "security", "medium small", "high", "medium high", "rejected", "duplicate"];
  await addFindings(SEARCH, titles.map((title) => proposal(title, title === "security" ? "security" : "bug")), "finder", { root });
  const rate = (number: number, gain: "high" | "medium", complexity: "high" | "medium" | "small") =>
    ({ id: `finding-${number}`, outcome: "real" as const, reason: "r", gain, complexity, explanation: EXPLANATION });
  await explain(
    SEARCH,
    rate(3, "high", "high"), rate(4, "medium", "small"), rate(5, "high", "high"), rate(6, "medium", "high"),
    { id: "finding-7", outcome: "not-real" as const, reason: "r" },
    { id: "finding-8", outcome: "duplicate" as const, reason: "r", duplicate_of: "finding-1" },
  );

  const { explored, exploration } = await read();
  expect(exploration).toBe(SEARCH);
  expect(explored.findings!.map(({ title }) => title)).toEqual(["high", "medium small", "old", "medium high", "unrated", "security"]);
});

test("sessions narrow to what they saw; sessions that saw nothing get the whole repository", async () => {
  await store({ chat: "chat-1" }, {}, { impact: "medium", session: "chat-1" });
  await explore(SEARCH, proposal("foreign"), { ...proposal("mine"), session: "chat-1" });
  await explore("shop/explorations/foreign", proposal("foreign"));

  const own = await read({ sessions: ["chat-1"] });
  expect(own).toMatchObject({ scope: "own", explorations: [SEARCH], exploration: SEARCH });
  expect(ids(own.explored)).toEqual(["finding-2"]);
  expect(ids(own.important)).toEqual(["finding-1"]);
  expect(ids(own.medium)).toEqual(["finding-3"]);
  expect(own.categories).toEqual([{ category: "friction", reported: 3, fixed: 0, dismissed: 0, notReal: 0 }]);

  const unseen = await read({ sessions: ["nobody"], exploration: SEARCH });
  expect(unseen).toMatchObject({ scope: "repository", exploration: SEARCH, explorations: ["shop/explorations/foreign", SEARCH] });
  expect(ids(unseen.important)).toEqual(["finding-2", "finding-1"]);
});

test("with own scope only explorations of the sessions are listed, an asked other one falls back to the first", async () => {
  await store({ chat: "chat-1" });
  await explore(SEARCH, proposal("foreign"));

  const panel = await read({ sessions: ["chat-1"], exploration: SEARCH });
  expect(panel).toMatchObject({ scope: "own", explorations: [], exploration: null, explored: { refs: [], findings: [] } });
});

test("a finding whose file changed since its commit is marked outdated", async () => {
  const git = (...args: string[]) => {
    const identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"];
    const result = Bun.spawnSync(["git", ...identity, ...args], { cwd: root });
    if (result.exitCode !== 0) throw new Error(`git ${args.join(" ")}: ${result.stderr.toString()}`);
    return result.stdout.toString().trim();
  };
  const commit = async (content: string) => {
    await writeFile(join(root, "a.ts"), content);
    git("add", "a.ts");
    git("commit", "-q", "-m", content);
    return git("rev-parse", "HEAD");
  };
  git("init", "-q");
  const before = await commit("one");
  const current = await commit("two");
  for (const [title, seen] of [["stale", before], ["current", current]] as const) {
    const report = { category: "friction", impact: "high" as const, title, problem: "p", evidence: [{ file: "a.ts", line: 1 }] };
    await reportFinding("shop", report, { session: "s", commit: seen, by: "coder" }, { root });
  }

  const { important } = await read();
  expect(Object.fromEntries(important.findings!.map(({ title, isOutdated }) => [title, isOutdated]))).toEqual({ stale: true, current: false });
  expect(await readFindingDetails([ref(REPORTED, 1)], root, { root })).toMatchObject([{ isOutdated: true }]);
});

test("categories count the reported findings, the most reported first", async () => {
  await store({ category: "rare" }, {}, {}, {});
  await resolveFindings(REPORTED, ["finding-2"], { resolution: "fixed", commit: "abcdef1", reason: "r" }, "user", { root });
  await resolveFindings(REPORTED, ["finding-3"], { resolution: "dropped", reason: "r" }, "user", { root });

  expect((await read()).categories).toEqual([
    { category: "friction", reported: 3, fixed: 1, dismissed: 1, notReal: 0 },
    { category: "rare", reported: 1, fixed: 0, dismissed: 0, notReal: 0 },
  ]);
});

test("the details of a finding hold what its page shows, its sightings as their number", async () => {
  await store({ task: "task-1", plan: "plan-1", wave: "wave-1", chat: "chat-1" });

  expect(await readFindingDetails([ref(REPORTED, 1)], root, { root })).toStrictEqual([{
    ...ref(REPORTED, 1), number: "1", category: "friction", impact: "high", title: "Finding 0", problem: "p", evidence: [{ file: "gates.sh", line: 1 }],
    gain: null, complexity: null, sightings: 1, isOutdated: false, explanationState: "waiting", explanation: null,
    proposedChange: "", expectedGain: "", addedComplexity: "", task: "task-1", plan: "plan-1",
  }]);
});

test("an explained, a waiting and a failed finding answer their state, in the panel and in the details", async () => {
  await store({ title: "explained" }, { title: "waiting" }, { title: "failed" }, { title: "never", impact: "medium" });
  await explain(REPORTED, { id: "finding-1", outcome: "real", reason: "r", gain: "high", complexity: "small", explanation: EXPLANATION });
  const run = { exploration: REPORTED, kind: "explain" as const, ids: ["finding-3"], commit: "abcdef1" };
  for (const reason of ["first", "second"]) await recordExplainFailure(run, reason, "explainer", { root });

  const { important, medium } = await read({ open: ["medium"] });
  const answered = (findings: { title: string; explanationState: string; explanation: Explanation | null }[]) =>
    Object.fromEntries(findings.map(({ title, explanationState, explanation }) => [title, [explanationState, explanation]]));
  const expected = { explained: ["explained", EXPLANATION], waiting: ["waiting", null], failed: ["failed", null], never: ["none", null] };
  expect(answered([...important.findings!, ...medium.findings!])).toEqual(expected);
  expect(answered(await readFindingDetails([1, 2, 3, 4].map((number) => ref(REPORTED, number)), root, { root }))).toEqual(expected);
});

test("what the explainer closed stands apart with its reason until reopened, what the user dismissed does not", async () => {
  await store({}, {}, {});
  await explore(SEARCH, proposal("explored"));
  await explain(REPORTED, { id: "finding-1", outcome: "not-real", reason: "refuted" }, { id: "finding-2", outcome: "not-worth", reason: "petty" });
  await explain(SEARCH, { id: "finding-1", outcome: "fixed", reason: "done already" });
  await dismissFindings([ref(REPORTED, 3)], "unwanted", "user", { root });

  const { closedByExplainer, important, explored } = await read({ open: ["closedByExplainer"] });
  const reasons = closedByExplainer.findings!.map(({ exploration, number, closedReason }) => `${exploration} ${number}: ${closedReason}`);
  expect(reasons.toSorted()).toEqual([`${REPORTED} 1: refuted`, `${REPORTED} 2: petty`, `${SEARCH} 1: done already`]);
  expect([...important.refs, ...explored.refs]).toEqual([]);

  await reopenFindings(REPORTED, ["finding-1"], "user", { root });
  const reopened = await read();
  expect(ids(reopened.important)).toEqual(["finding-1"]);
  expect(reopened.closedByExplainer.refs).toHaveLength(2);
});

test("a requested clean-up shows as running", async () => {
  await store({});
  expect((await read()).isCleanUpRunning).toBe(false);
  await requestCleanUp("shop", { root });
  expect((await read()).isCleanUpRunning).toBe(true);
});

test("details keep the asked order and refuse an unknown ref", async () => {
  await store({ title: "reported" });
  await explore(SEARCH, proposal("explored"));

  const details = await readFindingDetails([ref(SEARCH, 1), ref(REPORTED, 1)], root, { root });
  expect(details).toMatchObject([
    { exploration: SEARCH, number: "1", title: "explored", evidence: [{ file: "a.ts", line: 1 }], proposedChange: "" },
    { exploration: REPORTED, title: "reported", sightings: 1 },
  ]);
  expect(readFindingDetails([ref(REPORTED, 1), ref(SEARCH, 9)], root, { root })).rejects.toMatchObject({ code: "not_found" });
});

test("dismissing drops the open findings of each log and leaves closed ones alone", async () => {
  await store({}, {});
  await explore(SEARCH, proposal("open"));
  await resolveFindings(REPORTED, ["finding-2"], { resolution: "fixed", commit: "abcdef1", reason: "done" }, "user", { root });

  await dismissFindings([ref(REPORTED, 1), ref(SEARCH, 1), ref(REPORTED, 2)], "  ", "user", { root });

  const state = async (path: string) => (await readFindings(path, { root })).map(({ resolution, resolution_reason }: Finding) => [resolution, resolution_reason]);
  expect(await state(REPORTED)).toEqual([["dropped", "Dismissed without a reason"], ["fixed", "done"]]);
  expect(await state(SEARCH)).toEqual([["dropped", "Dismissed without a reason"]]);
  expect(dismissFindings([ref(SEARCH, 9)], "r", "user", { root })).rejects.toMatchObject({ code: "not_found" });
});
