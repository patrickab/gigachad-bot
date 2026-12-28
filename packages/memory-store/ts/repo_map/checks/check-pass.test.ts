/**
 * Tests of ./check-pass.ts on a temporary git repository and store, with a `factory` and a `repomix` played within the test's
 * process (../populate/test-support.ts).
 *
 * - The played factory plays a scout within its `scouts.start`: for each page of the concern it follows the test's plan
 *   (change the page, change its source, answer a verdict; by default the page holds), hands its verdicts over typed and
 *   logs what it was given
 * - `scouts.get` answers the scouts an aborted run left open, with the report and its JSON block the plan holds for them
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { readFileSync, rmSync, writeFileSync } from "node:fs";
import { delimiter, join } from "node:path";
import { readFindings, type FindingProposal } from "memory-store/exploration";
import { cleanUpTestWorld, createCommittedRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import { FINDING_RULES, openRunExploration } from "../explore/findings.ts";
import { headCommit } from "../git.ts";
import { readNote } from "../notes/read.ts";
import { readDirectories } from "../notes/snapshot.ts";
import { writeNote } from "../notes/write.ts";
import { writeOverview } from "../pages/page.ts";
import {
  blockReport,
  finishedScoutReply,
  holdingVerdict,
  listedItemsOf,
  playFactory,
  playRepomix,
  typedAnswer,
  writeScoutOverview,
  type FactoryCall,
  type FactoryReply,
} from "../populate/test-support.ts";
import { resolveStore, type ResolvedStore } from "../store.ts";
import { checkNotes, checkOverviews, planCheck } from "./check-pass.ts";
import { readCheckLog, readPageStates, recordStartedCheck } from "./records.ts";
import type { CheckPassOptions } from "./types.ts";

const TEST_TIMEOUT_MS = 60_000;
const LARGE_TARGET_TOKENS = 1_000_000;
const AUTHOR = { role: "coder", id: "writer" };
const NOTED_FILE = "a/x.ts";
const REPOSITORY_FILES = Object.fromEntries([NOTED_FILE, "a/b/y.ts", "c/z.ts"].map((path) => [path, `export const value = "${path}";\n`]));
const OPEN_SCOUT = "open-scout";
const EVIDENCE = { path: NOTED_FILE, line: 1 };
const FINDING: Omit<FindingProposal, "boundary"> = {
  title: "The value is kept twice",
  category: "structure",
  impact: "medium",
  area: "a",
  problem: "a/x.ts:1 and a/b/y.ts:1 hold it.",
  evidence: [{ file: NOTED_FILE, line: 1 }],
};
const ERROR = { claim: "Wrong text.", correction: "Right text.", kind: "wrong-actor", evidence: [EVIDENCE] };

/** What the scout does with one page. */
interface PageAct {
  isNamedTwice?: boolean;
  newSummary?: string;
  newSource?: string;
  /** Default: the page holds; null: left out of the report. */
  verdict?: object | null;
}

interface FakePlan {
  first?: Record<string, PageAct>;
  retry?: Record<string, PageAct>;
  /** The first scout's report, which leaves no typed verdicts then. */
  firstReport?: string;
  /** The wrong documentation both scouts of a job list; default none. */
  documentation?: object[];
  /** The findings of the first scout and of the retry; default: an answer without that list. */
  findings?: { first?: object[]; retry?: object[] };
  /** The id of a scout the factory joins the start to, instead of a new one. */
  joinedScout?: string;
  /** The reports of the scouts an aborted run left open; any other `scouts.get` fails. */
  openReports?: Record<string, string>;
}

interface StartedScout {
  pages: string[];
  concern: string;
  isRetry: boolean;
  /** The name of the contract it was asked by. */
  contract?: string;
  /** Everything the scout was told to read. */
  deliveredText: string;
}

const savedStoreRoot = process.env.MEMORY_STORE_ROOT;
const savedPath = process.env.PATH;
let repositoryDir: string;
let store: ResolvedStore;
let world: string;
let scoutPlan: FakePlan;
/** In start order. */
let startedScouts: StartedScout[];

beforeEach(async () => {
  world = createTemporaryDirectory();
  process.env.MEMORY_STORE_ROOT = createTemporaryDirectory();
  process.env.PATH = [world, savedPath].join(delimiter);
  playFactory(join(world, "factory"), checkByPlan, answerOpenScout);
  playRepomix(join(world, "repomix"));
  scoutPlan = {};
  startedScouts = [];

  repositoryDir = createCommittedRepository(REPOSITORY_FILES).repositoryDir;
  store = await resolveStore(repositoryDir);
});

afterEach(() => {
  process.env.PATH = savedPath;
  if (savedStoreRoot === undefined) delete process.env.MEMORY_STORE_ROOT;
  else process.env.MEMORY_STORE_ROOT = savedStoreRoot;
  cleanUpTestWorld();
});

describe("checkNotes", () => {
  test("a corrected page is stored with its error and checked again only after its source changed", async () => {
    await writeTestNote(NOTED_FILE, "Wrong text.");
    scoutPlan = { first: { [NOTED_FILE]: { newSummary: "Right text.", verdict: { verdict: "corrected", errors: [ERROR], absolutes: [] } } } };

    const outcome = await checkNotes(options());

    const correction = { kind: "note", path: NOTED_FILE, claim: "Wrong text.", correction: "Right text.", errorKind: "wrong-actor", evidence: [EVIDENCE] };
    expect(outcome.groups).toMatchObject([{ checked: [NOTED_FILE], unchecked: [], corrections: [correction] }]);
    expect((await readCheckLog(store)).settled).toMatchObject([{ checked: [{ path: NOTED_FILE }], corrections: [correction] }]);

    scoutPlan = {};
    expect(await checkNotes(options())).toMatchObject({ groups: [], alreadyChecked: [NOTED_FILE] });

    writeRepositoryFile(repositoryDir, NOTED_FILE, "export const value = 2;\n");
    expect(await checkNotes(options())).toMatchObject({ groups: [{ checked: [NOTED_FILE] }], alreadyChecked: [] });
  }, TEST_TIMEOUT_MS);

  const corrected = { verdict: "corrected", errors: [ERROR], absolutes: [] };
  const holds = { verdict: "holds", errors: [], absolutes: [] };
  const withEvidence = (path: string, line: number) => ({ ...corrected, errors: [{ ...ERROR, evidence: [{ path, line }] }] });
  const refusedCases: [string, string, PageAct, string, number][] = [
    ["no verdict", "Text.", { verdict: null }, "no verdict", 2],
    ["two verdicts", "Text.", { isNamedTwice: true }, "more than once", 2],
    ["corrected without an error", "Text.", { newSummary: "Other.", verdict: { ...corrected, errors: [] } }, "no error", 2],
    ["corrected, the text unchanged", "Text.", { verdict: corrected }, "same as before", 2],
    ["holds, an error named", "Text.", { verdict: { ...holds, errors: [ERROR] } }, "errors are named", 2],
    ["holds, the text changed", "Text.", { newSummary: "Other.", verdict: holds }, "text changed", 2],
    ["evidence past the end of a file", "Text.", { newSummary: "Other.", verdict: withEvidence(NOTED_FILE, 2) }, `${NOTED_FILE}:2`, 2],
    ["evidence in no file", "Text.", { newSummary: "Other.", verdict: withEvidence("gone.ts", 1) }, "gone.ts:1", 2],
    ["evidence outside the repository", "Text.", { newSummary: "Other.", verdict: withEvidence("/etc/passwd", 1) }, "/etc/passwd:1", 2],
    ["an absolute kept without a search", "Always there.", { verdict: holds }, "Always", 2],
    ["the source changed meanwhile", "Text.", { newSource: "export const value = 3;\n", verdict: holds }, "source changed", 1],
  ];
  test.each(refusedCases)("refused: %s", async (_case, summary, act, reason, scoutCount) => {
    await writeTestNote(NOTED_FILE, summary);
    scoutPlan = { first: { [NOTED_FILE]: act }, retry: { [NOTED_FILE]: act } };

    const outcome = await checkNotes(options());

    expect(outcome.groups).toMatchObject([{ checked: [], unchecked: [{ kind: "note", path: NOTED_FILE, reason: expect.stringContaining(reason) }], corrections: [] }]);
    expect(startedScouts).toHaveLength(scoutCount);
    expect(startedScouts[0]!.contract).toBe("page_verdicts");
    if (scoutCount > 1) expect(startedScouts[1]!.concern).toContain(reason);
    const { open, settled } = await readCheckLog(store);
    expect(open).toEqual([]);
    expect(settled.flatMap(({ checked }) => checked)).toEqual([]);
  }, TEST_TIMEOUT_MS);

  test("a compound such as read-only is no absolute", async () => {
    await writeTestNote(NOTED_FILE, "A read-only view.");
    expect(await checkNotes(options())).toMatchObject({ groups: [{ checked: [NOTED_FILE] }] });
  }, TEST_TIMEOUT_MS);

  test("a correction of a first scout with an unusable report is named by the retry, which is shown the earlier text", async () => {
    await writeTestNote(NOTED_FILE, "Wrong text.");
    scoutPlan = {
      first: { [NOTED_FILE]: { newSummary: "Right text." } },
      firstReport: "All is well.",
      retry: { [NOTED_FILE]: { verdict: corrected } },
    };

    const outcome = await checkNotes(options());

    expect(outcome.groups).toMatchObject([{ checked: [NOTED_FILE], unchecked: [], corrections: [{ claim: "Wrong text.", correction: "Right text." }] }]);
    const [first, retry] = startedScouts;
    expect([first.isRetry, retry.isRetry]).toEqual([false, true]);
    expect(retry.deliveredText).toContain("Wrong text.");
    expect(retry.concern).toContain("no fenced json block");
  }, TEST_TIMEOUT_MS);

  test("wrong documentation both scouts of a job met is listed once, another claim of the same line kept", async () => {
    await writeTestNote(NOTED_FILE, "Text.");
    const claims = ["Never fails.", "Runs once."];
    const documentation = claims.map((claim) => ({ ...EVIDENCE, claim, correction: "", kind: "absolute", evidence: [EVIDENCE] }));
    scoutPlan = { first: { [NOTED_FILE]: { verdict: null } }, documentation };

    const outcome = await checkNotes(options());

    expect(startedScouts).toHaveLength(2);
    expect(outcome.groups[0].wrongDocumentation.map(({ claim }) => claim)).toEqual(claims);
  }, TEST_TIMEOUT_MS);

  test("a scout an aborted run left open is collected, not started anew", async () => {
    await writeTestNote(NOTED_FILE, "Wrong text.");
    await leaveScoutOpen();
    await writeTestNote(NOTED_FILE, "Right text.");
    scoutPlan = { openReports: { [OPEN_SCOUT]: reportOf([{ path: NOTED_FILE, ...corrected }]) } };

    const outcome = await checkNotes(options());

    expect(outcome).toMatchObject({ groups: [{ index: 1, checked: [NOTED_FILE], corrections: [{ claim: "Wrong text." }] }], alreadyChecked: [] });
    expect(startedScouts).toEqual([]);
    expect((await readCheckLog(store)).open).toEqual([]);
  }, TEST_TIMEOUT_MS);

  test("a page of an open scout without a usable report gets a new scout and is told in that group alone", async () => {
    await writeTestNote(NOTED_FILE, "Text.");
    await leaveScoutOpen();
    scoutPlan = { openReports: { [OPEN_SCOUT]: "nothing" } };

    const outcome = await checkNotes(options());

    expect(outcome.groups).toMatchObject([{ index: 1, checked: [], unchecked: [] }, { index: 2, checked: [NOTED_FILE], unchecked: [] }]);
  }, TEST_TIMEOUT_MS);

  test("a start joined to a scout the log already holds is judged and not recorded a second time", async () => {
    await writeTestNote(NOTED_FILE, "Text.");
    await leaveScoutOpen();
    scoutPlan = { openReports: { [OPEN_SCOUT]: "nothing" }, joinedScout: OPEN_SCOUT };

    const outcome = await checkNotes(options());

    expect(outcome.groups[1]).toMatchObject({ checked: [NOTED_FILE], unchecked: [] });
    const { open, settled } = await readCheckLog(store);
    expect([open.length, settled.length]).toEqual([0, 1]);
  }, TEST_TIMEOUT_MS);

  test("a page whose open scout may still run gets no second scout, and the scout stays open", async () => {
    await writeTestNote(NOTED_FILE, "Text.");
    await leaveScoutOpen();

    const outcome = await checkNotes(options());

    expect(outcome.groups).toMatchObject([{ checked: [], unchecked: [{ path: NOTED_FILE }] }]);
    expect(startedScouts).toEqual([]);
    expect((await readCheckLog(store)).open).toMatchObject([{ scoutId: OPEN_SCOUT }]);
  }, TEST_TIMEOUT_MS);

  test("pages limits the check to exactly those files; one without a note is uncheckable", async () => {
    await writeTestNote(NOTED_FILE, "Text.");
    await writeTestNote("c/z.ts", "Text.");

    const outcome = await checkNotes(options({ pages: [NOTED_FILE, "a/b/y.ts", "c"] }));

    expect(startedScouts.map(({ pages }) => pages)).toEqual([[NOTED_FILE]]);
    expect(outcome.uncheckable).toMatchObject([{ kind: "note", path: "a/b/y.ts" }]);
  }, TEST_TIMEOUT_MS);
});

describe("an exploring check", () => {
  let exploration: string;

  beforeEach(async () => {
    exploration = await openRunExploration(store, "first");
    await writeTestNote(NOTED_FILE, "Text.");
  });

  const findingTitles = async (): Promise<string[]> =>
    (await readFindings(exploration, { root: store.root })).map(({ title }) => title);

  test("findings are stored also when a page of the same report is refused", async () => {
    await writeTestNote("c/z.ts", "Text.");
    const noVerdict = { [NOTED_FILE]: { verdict: null } };
    scoutPlan = { first: noVerdict, retry: noVerdict, findings: { first: [FINDING], retry: [FINDING, { ...FINDING, title: "Another" }] } };

    const outcome = await checkNotes(options({ exploration }));

    expect(outcome.groups).toMatchObject([{ checked: ["c/z.ts"], unchecked: [{ path: NOTED_FILE }], findingCount: 2 }]);
    expect(await findingTitles()).toEqual([FINDING.title, "Another"]);
  }, TEST_TIMEOUT_MS);

  test("an answer without a findings list gets a retry", async () => {
    scoutPlan = { findings: { retry: [] } };

    const outcome = await checkNotes(options({ exploration }));

    expect(startedScouts.map(({ isRetry }) => isRetry)).toEqual([false, true]);
    expect(outcome.groups).toMatchObject([{ checked: [NOTED_FILE], unchecked: [], findingCount: 0 }]);
  }, TEST_TIMEOUT_MS);

  test("a scout left open delivers into its own exploration when a run without one collects it, a second load adds nothing", async () => {
    const holds = { path: NOTED_FILE, verdict: "holds", errors: [], absolutes: [] };
    const report = reportOf([holds], [FINDING]);
    const secondScout = "second-scout";
    scoutPlan = { openReports: { [OPEN_SCOUT]: report, [secondScout]: report } };
    await leaveScoutOpen(OPEN_SCOUT, exploration);

    const outcome = await checkNotes(options());

    expect(outcome.groups).toMatchObject([{ checked: [NOTED_FILE], findingCount: 1 }]);
    expect(await findingTitles()).toEqual([FINDING.title]);

    await leaveScoutOpen(secondScout, exploration);
    expect((await checkNotes(options())).groups).toMatchObject([{ checked: [NOTED_FILE], findingCount: 0 }]);
    expect(await findingTitles()).toEqual([FINDING.title]);
  }, TEST_TIMEOUT_MS);

  test("a scout left open whose exploration was deleted is settled without its findings", async () => {
    const holds = { path: NOTED_FILE, verdict: "holds", errors: [], absolutes: [] };
    scoutPlan = { openReports: { [OPEN_SCOUT]: reportOf([holds], [FINDING]) } };
    await leaveScoutOpen(OPEN_SCOUT, exploration);
    rmSync(join(store.directory, "explorations"), { recursive: true });

    const outcome = await checkNotes(options());

    expect(outcome.groups).toMatchObject([{ checked: [NOTED_FILE], findingCount: 0 }]);
    expect((await readCheckLog(store)).open).toEqual([]);
  }, TEST_TIMEOUT_MS);

  test("only with an exploration the concern asks for findings, of notes and of overviews", async () => {
    await writeTestOverview("a", "Text.");
    scoutPlan = { findings: { first: [] } };

    await checkNotes(options({ exploration }));
    await checkOverviews(options({ exploration }));
    writeRepositoryFile(repositoryDir, NOTED_FILE, "export const value = 2;\n");
    await checkNotes(options());
    await checkOverviews(options());

    const concerns = startedScouts.map(({ concern }) => concern);
    expect(concerns.map((concern) => concern.includes(FINDING_RULES.join("\n")))).toEqual([true, true, false, false]);
    expect(concerns.map((concern) => /finding/i.test(concern))).toEqual([true, true, false, false]);
  }, TEST_TIMEOUT_MS);
});

describe("checkOverviews", () => {
  beforeEach(async () => {
    for (const directory of ["a/b", "a", "c", ""]) await writeTestOverview(directory, "Wrong text.");
  });

  test("the deepest directories are checked first, and a parent's scout sees the corrected child", async () => {
    const corrected = { verdict: "corrected", errors: [ERROR], absolutes: [] };
    scoutPlan = { first: { "a/b": { newSummary: "Right text of the child.", verdict: corrected } } };
    const plan = await planCheck("overview", options());

    const outcome = await checkOverviews(options());

    const scouts = startedScouts;
    expect(scouts.map(({ pages }) => pages)).toEqual([["a/b"], ["a", "c"], ["."]]);
    expect(scouts[1].deliveredText).toContain("Right text of the child.");
    expect(outcome.groups.map(({ checked }) => checked)).toEqual([["a/b"], ["a", "c"], [""]]);
    expect(plan.groups).toEqual([["a/b"], ["a", "c"], [""]]);
  }, TEST_TIMEOUT_MS);

  test("pages limits the check to exactly those directories, not what lies below", async () => {
    await checkOverviews(options({ pages: ["a", ""] }));
    expect(startedScouts.map(({ pages }) => pages)).toEqual([["a"], ["."]]);
  }, TEST_TIMEOUT_MS);
});

function options(overrides: Partial<CheckPassOptions> = {}): CheckPassOptions {
  return {
    repositoryDir,
    factoryCommand: join(world, "factory"),
    workDirectory: createTemporaryDirectory(),
    targetTokens: LARGE_TARGET_TOKENS,
    scope: [],
    pages: [],
    exploration: null,
    ...overrides,
  };
}

async function writeTestNote(path: string, summary: string): Promise<void> {
  const { contentHash } = await readNote(repositoryDir, path);
  await writeNote({ repositoryDir, path, contentHash: contentHash!, author: AUTHOR, summary, description: "", consumes: [], provides: [] });
}

async function writeTestOverview(directory: string, summary: string): Promise<void> {
  const { directories } = await readDirectories(repositoryDir, { store: store.store, commit: await headCommit(repositoryDir) });
  const overview = directories.find((candidate) => candidate.path === directory)?.overview;
  const base = overview?.version ?? null;
  const result = await writeOverview({ repositoryDir, store: store.store, directory, base, author: AUTHOR, parts: { summary } });
  expect(result.ok).toBe(true);
}

/** The log as a run leaves it that was aborted while its scout checked the noted file. */
async function leaveScoutOpen(scoutId = OPEN_SCOUT, exploration: string | null = null): Promise<void> {
  const states = await readPageStates(repositoryDir, "note");
  await recordStartedCheck(store, { scoutId, pages: [states.get(NOTED_FILE)!], exploration });
}

/** As a scout asked for a JSON block reports; without `findings` the block has no such list. */
function reportOf(pages: object[], findings?: object[]): string {
  return ["RESULT", "Done.", "", "ANSWERS", blockReport({ pages, documentation: [], findings })].join("\n");
}

/** Checks each page of the call as the plan says and logs what the scout was given. */
async function checkByPlan({ params }: FactoryCall): Promise<FactoryReply> {
  const { task: concern, params: { repo, writes } } = params;
  const pages = listedItemsOf(params);
  const isRetry = concern.includes("An earlier scout had these pages");
  const deliveredPaths = [...concern.matchAll(/^- (\/\S+\.txt)$/gm)].map((match) => match[1]!);
  const deliveredText = deliveredPaths.map((path) => readFileSync(path, "utf8")).join("");
  startedScouts.push({ pages, concern, isRetry, contract: params.answer, deliveredText });

  const verdicts: object[] = [];
  for (const page of pages) {
    const act = (isRetry ? scoutPlan.retry : scoutPlan.first)?.[page] ?? {};
    if (act.newSummary !== undefined) {
      if (writes === undefined) await writeTestNote(page, act.newSummary);
      else await writeScoutOverview(repo, page === "." ? "" : page, act.newSummary);
    }
    if (act.newSource !== undefined) writeFileSync(join(repo, page), act.newSource);
    if (act.verdict !== null) verdicts.push(act.verdict === undefined ? holdingVerdict(page) : { path: page, ...act.verdict });
    if (act.isNamedTwice) verdicts.push(verdicts.at(-1)!);
  }
  const findings = isRetry ? scoutPlan.findings?.retry : scoutPlan.findings?.first;
  const answered = typedAnswer({ pages: verdicts, documentation: scoutPlan.documentation ?? [], findings });
  const { firstReport } = scoutPlan;
  const left = isRetry || firstReport === undefined ? answered : { report: firstReport };
  return finishedScoutReply({ id: scoutPlan.joinedScout ?? crypto.randomUUID(), ...left });
}

async function answerOpenScout(scoutId: string): Promise<FactoryReply> {
  const report = scoutPlan.openReports?.[scoutId];
  if (report === undefined) throw new Error(`scout ${scoutId} is not known`);
  return finishedScoutReply({ id: scoutId, report });
}
