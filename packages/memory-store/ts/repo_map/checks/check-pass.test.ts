/**
 * Tests of ./check-pass.ts on a temporary git repository and store, with a fake `factory` command and a fake `repomix` on PATH.
 *
 * - The fake factory plays a scout within its `scouts.start`: for each page of the concern it follows the test's plan
 *   (change the page, change its source, answer a verdict; by default the page holds) and logs what it was given
 * - `scouts.get` answers the scouts an aborted run left open, with the report the plan holds for them
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { chmodSync, existsSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { delimiter, join } from "node:path";
import { readFindings, type FindingProposal } from "memory-store/exploration";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import { FINDING_RULES, openRunExploration } from "../explore/findings.ts";
import { readNote } from "../notes/read.ts";
import { writeNote } from "../notes/write.ts";
import { readPage, writeOverview } from "../pages/page.ts";
import { resolveStore, type ResolvedStore } from "../store.ts";
import { checkNotes, checkOverviews, planCheck } from "./check-pass.ts";
import { readCheckLog, readPageStates, recordStartedCheck } from "./records.ts";
import type { CheckPassOptions } from "./types.ts";

const TEST_TIMEOUT_MS = 60_000;
const LARGE_TARGET_TOKENS = 1_000_000;
const AUTHOR = { role: "coder", id: "writer" };
const NOTED_FILE = "a/x.ts";
const OPEN_SCOUT = "open-scout";
const EVIDENCE = { path: NOTED_FILE, line: 1 };
const FINDING: Omit<FindingProposal, "boundary"> = {
  title: "The value is kept twice",
  kind: "structure",
  area: "a",
  file: NOTED_FILE,
  line: 1,
  evidence: "a/x.ts:1 and a/b/y.ts:1 hold it.",
  proposed_change: "Keep it in one place.",
  expected_gain: "One place to change.",
  added_complexity: "One import.",
  rank: "medium",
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
  /** The first scout's report in place of the one with its verdicts. */
  firstReport?: string;
  /** The wrong documentation both scouts of a job list; default none. */
  documentation?: object[];
  /** The findings of the first scout and of the retry; default: a report without that list. */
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
  /** Everything the scout was told to read. */
  deliveredText: string;
}

const savedStoreRoot = process.env.MEMORY_STORE_ROOT;
const savedPath = process.env.PATH;
let repositoryDir: string;
let store: ResolvedStore;
let world: string;

beforeEach(async () => {
  world = createTemporaryDirectory();
  process.env.MEMORY_STORE_ROOT = createTemporaryDirectory();
  process.env.PATH = [world, savedPath].join(delimiter);
  writeExecutable("factory", fakeFactorySource());
  writeExecutable("repomix", FAKE_REPOMIX_SOURCE);
  writePlan({});

  repositoryDir = createRepository();
  for (const path of [NOTED_FILE, "a/b/y.ts", "c/z.ts"]) writeRepositoryFile(repositoryDir, path, `export const value = "${path}";\n`);
  commitAll(repositoryDir, "first");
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
    writePlan({ first: { [NOTED_FILE]: { newSummary: "Right text.", verdict: { verdict: "corrected", errors: [ERROR], absolutes: [] } } } });

    const outcome = await checkNotes(options());

    const correction = { kind: "note", path: NOTED_FILE, claim: "Wrong text.", correction: "Right text.", errorKind: "wrong-actor", evidence: [EVIDENCE] };
    expect(outcome.groups).toMatchObject([{ checked: [NOTED_FILE], unchecked: [], corrections: [correction] }]);
    expect((await readCheckLog(store)).settled).toMatchObject([{ checked: [{ path: NOTED_FILE }], corrections: [correction] }]);

    writePlan({});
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
    writePlan({ first: { [NOTED_FILE]: act }, retry: { [NOTED_FILE]: act } });

    const outcome = await checkNotes(options());

    expect(outcome.groups).toMatchObject([{ checked: [], unchecked: [{ kind: "note", path: NOTED_FILE, reason: expect.stringContaining(reason) }], corrections: [] }]);
    expect(startedScouts()).toHaveLength(scoutCount);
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
    writePlan({
      first: { [NOTED_FILE]: { newSummary: "Right text." } },
      firstReport: "All is well.",
      retry: { [NOTED_FILE]: { verdict: corrected } },
    });

    const outcome = await checkNotes(options());

    expect(outcome.groups).toMatchObject([{ checked: [NOTED_FILE], unchecked: [], corrections: [{ claim: "Wrong text.", correction: "Right text." }] }]);
    const [first, retry] = startedScouts();
    expect([first.isRetry, retry.isRetry]).toEqual([false, true]);
    expect(retry.deliveredText).toContain("Wrong text.");
    expect(retry.concern).toContain("no fenced json block");
  }, TEST_TIMEOUT_MS);

  test("wrong documentation both scouts of a job met is listed once, another claim of the same line kept", async () => {
    await writeTestNote(NOTED_FILE, "Text.");
    const claims = ["Never fails.", "Runs once."];
    const documentation = claims.map((claim) => ({ ...EVIDENCE, claim, correction: "", kind: "absolute", evidence: [EVIDENCE] }));
    writePlan({ first: { [NOTED_FILE]: { verdict: null } }, documentation });

    const outcome = await checkNotes(options());

    expect(startedScouts()).toHaveLength(2);
    expect(outcome.groups[0].wrongDocumentation.map(({ claim }) => claim)).toEqual(claims);
  }, TEST_TIMEOUT_MS);

  test("a scout an aborted run left open is collected, not started anew", async () => {
    await writeTestNote(NOTED_FILE, "Wrong text.");
    await leaveScoutOpen();
    await writeTestNote(NOTED_FILE, "Right text.");
    writePlan({ openReports: { [OPEN_SCOUT]: reportOf([{ path: NOTED_FILE, ...corrected }]) } });

    const outcome = await checkNotes(options());

    expect(outcome).toMatchObject({ groups: [{ index: 1, checked: [NOTED_FILE], corrections: [{ claim: "Wrong text." }] }], alreadyChecked: [] });
    expect(startedScouts()).toEqual([]);
    expect((await readCheckLog(store)).open).toEqual([]);
  }, TEST_TIMEOUT_MS);

  test("a page of an open scout without a usable report gets a new scout and is told in that group alone", async () => {
    await writeTestNote(NOTED_FILE, "Text.");
    await leaveScoutOpen();
    writePlan({ openReports: { [OPEN_SCOUT]: "nothing" } });

    const outcome = await checkNotes(options());

    expect(outcome.groups).toMatchObject([{ index: 1, checked: [], unchecked: [] }, { index: 2, checked: [NOTED_FILE], unchecked: [] }]);
  }, TEST_TIMEOUT_MS);

  test("a start joined to a scout the log already holds is judged and not recorded a second time", async () => {
    await writeTestNote(NOTED_FILE, "Text.");
    await leaveScoutOpen();
    writePlan({ openReports: { [OPEN_SCOUT]: "nothing" }, joinedScout: OPEN_SCOUT });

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
    expect(startedScouts()).toEqual([]);
    expect((await readCheckLog(store)).open).toMatchObject([{ scoutId: OPEN_SCOUT }]);
  }, TEST_TIMEOUT_MS);

  test("pages limits the check to exactly those files; one without a note is uncheckable", async () => {
    await writeTestNote(NOTED_FILE, "Text.");
    await writeTestNote("c/z.ts", "Text.");

    const outcome = await checkNotes(options({ pages: [NOTED_FILE, "a/b/y.ts", "c"] }));

    expect(startedScouts().map(({ pages }) => pages)).toEqual([[NOTED_FILE]]);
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
    writePlan({ first: noVerdict, retry: noVerdict, findings: { first: [FINDING], retry: [FINDING, { ...FINDING, title: "Another" }] } });

    const outcome = await checkNotes(options({ exploration }));

    expect(outcome.groups).toMatchObject([{ checked: ["c/z.ts"], unchecked: [{ path: NOTED_FILE }], findingCount: 2 }]);
    expect(await findingTitles()).toEqual([FINDING.title, "Another"]);
  }, TEST_TIMEOUT_MS);

  test("a report without a findings list gets a retry", async () => {
    writePlan({ findings: { retry: [] } });

    const outcome = await checkNotes(options({ exploration }));

    expect(startedScouts().map(({ isRetry }) => isRetry)).toEqual([false, true]);
    expect(outcome.groups).toMatchObject([{ checked: [NOTED_FILE], unchecked: [], findingCount: 0 }]);
  }, TEST_TIMEOUT_MS);

  test("a scout left open delivers into its own exploration when a run without one collects it, a second load adds nothing", async () => {
    const holds = { path: NOTED_FILE, verdict: "holds", errors: [], absolutes: [] };
    const report = reportOf([holds], [FINDING]);
    const secondScout = "second-scout";
    writePlan({ openReports: { [OPEN_SCOUT]: report, [secondScout]: report } });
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
    writePlan({ openReports: { [OPEN_SCOUT]: reportOf([holds], [FINDING]) } });
    await leaveScoutOpen(OPEN_SCOUT, exploration);
    rmSync(join(store.directory, "explorations"), { recursive: true });

    const outcome = await checkNotes(options());

    expect(outcome.groups).toMatchObject([{ checked: [NOTED_FILE], findingCount: 0 }]);
    expect((await readCheckLog(store)).open).toEqual([]);
  }, TEST_TIMEOUT_MS);

  test("only with an exploration the concern asks for findings, of notes and of overviews", async () => {
    await writeTestOverview("a", "Text.");
    writePlan({ findings: { first: [] } });

    await checkNotes(options({ exploration }));
    await checkOverviews(options({ exploration }));
    writeRepositoryFile(repositoryDir, NOTED_FILE, "export const value = 2;\n");
    await checkNotes(options());
    await checkOverviews(options());

    const concerns = startedScouts().map(({ concern }) => concern);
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
    writePlan({ first: { "a/b": { newSummary: "Right text of the child.", verdict: corrected } } });
    const plan = await planCheck("overview", options());

    const outcome = await checkOverviews(options());

    const scouts = startedScouts();
    expect(scouts.map(({ pages }) => pages)).toEqual([["a/b"], ["a", "c"], ["."]]);
    expect(scouts[1].deliveredText).toContain("Right text of the child.");
    expect(outcome.groups.map(({ checked }) => checked)).toEqual([["a/b"], ["a", "c"], [""]]);
    expect(plan.groups).toEqual([["a/b"], ["a", "c"], [""]]);
  }, TEST_TIMEOUT_MS);

  test("pages limits the check to exactly those directories, not what lies below", async () => {
    await checkOverviews(options({ pages: ["a", ""] }));
    expect(startedScouts().map(({ pages }) => pages)).toEqual([["a"], ["."]]);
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
  const { overview } = await readPage(repositoryDir, directory, store);
  const base = overview?.version ?? null;
  const result = await writeOverview({ repositoryDir, store: store.store, directory, base, author: AUTHOR, parts: { summary } });
  expect(result.ok).toBe(true);
}

/** The log as a run leaves it that was aborted while its scout checked the noted file. */
async function leaveScoutOpen(scoutId = OPEN_SCOUT, exploration: string | null = null): Promise<void> {
  const states = await readPageStates(repositoryDir, "note");
  await recordStartedCheck(store, { scoutId, pages: [states.get(NOTED_FILE)!], exploration });
}

/** Without `findings` the block has no such list. */
function reportOf(pages: object[], findings?: object[]): string {
  return ["RESULT", "Done.", "", "ANSWERS", "```json", JSON.stringify({ pages, documentation: [], findings }), "```"].join("\n");
}

function writePlan(plan: FakePlan): void {
  writeFileSync(join(world, "plan.json"), JSON.stringify(plan));
}

/** In start order. */
function startedScouts(): StartedScout[] {
  const logPath = join(world, "started.jsonl");
  if (!existsSync(logPath)) return [];
  return readFileSync(logPath, "utf8").trim().split("\n").map((line) => JSON.parse(line) as StartedScout);
}

function writeExecutable(name: string, source: string): void {
  const path = join(world, name);
  writeFileSync(path, source);
  chmodSync(path, 0o755);
}

/** A bun script playing `factory scouts.start` and `scouts.get`; paths of the test world are baked in. */
function fakeFactorySource(): string {
  return `#!${process.execPath}
import { appendFileSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { readNote, readPage, repoStoreName, writeNote, writeOverview } from ${JSON.stringify(join(import.meta.dir, "../index.ts"))};

const world = ${JSON.stringify(world)};
const plan = JSON.parse(readFileSync(join(world, "plan.json"), "utf8"));
const params = JSON.parse(await Bun.stdin.text());
const answer = (id, report) => {
  console.log(JSON.stringify({ result: { scout: { id, state: "done", error: null, interrupted: false, usage: null, report } } }));
  process.exit(0);
};

if (process.argv[2] === "scouts.get") {
  const report = plan.openReports?.[params.id];
  if (report === undefined) process.exit(1);
  answer(params.id, report);
}

const { concern, repo, writes } = params;
const pages = concern.split("\\n\\n")[0].split("\\n").slice(1).map((line) => line.slice(2));
const isRetry = concern.includes("An earlier scout had these pages");
const partPaths = [...concern.matchAll(/^- (\\/\\S+\\.txt)$/gm)].map((match) => match[1]);
const deliveredText = partPaths.map((partPath) => readFileSync(partPath, "utf8")).join("");
appendFileSync(join(world, "started.jsonl"), JSON.stringify({ pages, concern, isRetry, deliveredText }) + "\\n");

const author = { role: "scout", id: "fake" };
const writeSummary = async (page, summary) => {
  if (writes === undefined) {
    const { contentHash } = await readNote(repo, page);
    await writeNote({ repositoryDir: repo, path: page, contentHash, author, summary, description: "", consumes: [], provides: [] });
    return;
  }
  const directory = page === "." ? "" : page;
  const store = await repoStoreName(repo);
  const { overview } = await readPage(repo, directory, { store });
  await writeOverview({ repositoryDir: repo, store, directory, base: overview.version, author, parts: { summary } });
};

const verdicts = [];
for (const page of pages) {
  const act = plan[isRetry ? "retry" : "first"]?.[page] ?? {};
  if (act.newSummary !== undefined) await writeSummary(page, act.newSummary);
  if (act.newSource !== undefined) writeFileSync(join(repo, page), act.newSource);
  if (act.verdict !== null) verdicts.push({ path: page, ...(act.verdict ?? { verdict: "holds", errors: [], absolutes: [] }) });
  if (act.isNamedTwice) verdicts.push(verdicts.at(-1));
}
const report = "\`\`\`json\\n" + JSON.stringify({ pages: verdicts, documentation: plan.documentation ?? [], findings: plan.findings?.[isRetry ? "retry" : "first"] }) + "\\n\`\`\`\\n";
answer(plan.joinedScout ?? crypto.randomUUID(), isRetry ? report : plan.firstReport ?? report);
`;
}

/** Playing `repomix`: a token count tree of 100 tokens per file, or a pack of the files. */
const FAKE_REPOMIX_SOURCE = `#!${process.execPath}
import { readFileSync, writeFileSync } from "node:fs";

const args = process.argv.slice(2);
const paths = (await Bun.stdin.text()).split("\\n").filter(Boolean);
if (args.includes("--token-count-tree")) {
  console.log(["Token Count Tree:", ...paths.map((path) => "├── " + path + " (100 tokens)")].join("\\n"));
} else {
  const files = paths.map((path) => '<file path="' + path + '">\\n' + readFileSync(path, "utf8") + "</file>\\n");
  writeFileSync(args[args.indexOf("--output") + 1], files.join(""));
}
`;
