/** The map parts of launch contexts (`context-map.ts`) from real repos and their maps. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { addFindings, startExploration } from "memory-store/exploration";
import { readNote, repoStoreName, writeNote, writeOverview } from "memory-store/repo-map";
import { agentMapView, goalMap, goalNamesMapDirectory, taskMap, wholeMap } from "./context-map.ts";
import { git } from "../base/base-test-kit.ts";
import { makeRepo, useCoreFixture } from "../task/core-test-kit.ts";

useCoreFixture();

let root: string;
beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), "context-map-"));
});
afterEach(() => rmSync(root, { recursive: true, force: true }));

const AUTHOR = { role: "coder", id: "task-1" };

function commitFiles(repo: string, files: Record<string, string>): void {
  for (const [path, text] of Object.entries(files)) {
    mkdirSync(join(repo, path, ".."), { recursive: true });
    writeFileSync(join(repo, path), text);
  }
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "files");
}

/**
 * `src/a.ts`, `src/pi/b.ts` and `lib/c.ts` with headers; overviews of the root, `src` and `src/pi`, none of `lib`;
 * `src/extra.ts` committed after them makes the overview of `src` stale.
 */
async function mapRepo(): Promise<string> {
  const repo = makeRepo();
  commitFiles(repo, { "src/a.ts": "/** A-HEADER */\n", "src/pi/b.ts": "/** B-HEADER */\n", "lib/c.ts": "/** C-HEADER */\n" });
  const store = await repoStoreName(repo);
  for (const [directory, summary] of [["src/pi", "PI-OVERVIEW"], ["src", "SRC-OVERVIEW"], ["", "ROOT-OVERVIEW"]] as const) {
    await writeOverview({ store, repositoryDir: repo, directory, base: null, author: AUTHOR, parts: { summary, description: `What ${directory}/ is for.` } });
  }
  commitFiles(repo, { "src/extra.ts": "/** EXTRA-HEADER */\n" });
  return repo;
}

const reducedDirectory = (path: string, state: "current" | "stale" | "none") => ({ target: "directory" as const, path, level: "reduced" as const, state });
const reducedFile = (path: string) => ({ target: "file" as const, path, level: "reduced" as const, state: "current" as const });

async function writeFileNote(repo: string, file: string, description: string): Promise<void> {
  const store = await repoStoreName(repo);
  const { contentHash } = await readNote(repo, file, { store });
  await writeNote({ store, repositoryDir: repo, path: file, contentHash: contentHash!, author: AUTHOR, summary: `${file} in one line`, description, consumes: [], provides: [] });
}

test("taskMap: the index and, per file of the task, its directory and its own view; a new folder's file has its nearest directory alone, nothing named the index alone", async () => {
  const repo = await mapRepo();

  const filesTask = await taskMap(repo, ["src/pi/b.ts", "src/a.ts"]);
  expect(filesTask.inputs.mapIndex).toContain("pi/");
  expect(filesTask.inputs.mapIndex).not.toContain("b.ts");
  for (const shown of ["PI-OVERVIEW", "SRC-OVERVIEW", "What src/pi/ is for."]) expect(filesTask.inputs.mapViews).toContain(shown);
  for (const absent of ["ROOT-OVERVIEW", "Imports"]) expect(filesTask.inputs.mapViews).not.toContain(absent);
  expect(filesTask.delivered).toEqual([reducedDirectory("src/pi", "current"), reducedFile("src/pi/b.ts"), reducedDirectory("src", "stale"), reducedFile("src/a.ts")]);

  const newFolderTask = await taskMap(repo, ["src/fresh/x.ts", "lib"]);
  expect(newFolderTask.delivered).toEqual([reducedDirectory("src", "stale"), reducedDirectory("lib", "none")]);
  expect(newFolderTask.inputs.mapViews).not.toContain("does not exist");

  const nothingNamed = await taskMap(repo, []);
  expect(nothingNamed).toMatchObject({ delivered: [], inputs: { mapIndex: filesTask.inputs.mapIndex! } });
  expect(nothingNamed.inputs.mapViews).toBeUndefined();
});

test("a named folder shows its text and one line for each own file without a view of its own; a named file its note alone", async () => {
  const repo = await mapRepo();
  await writeFileNote(repo, "src/a.ts", "A-NOTE");
  await writeFileNote(repo, "src/extra.ts", "EXTRA-NOTE");

  const folderAndFile = (await taskMap(repo, [], { reads: [{ path: "src/" }, { path: "src/a.ts" }] })).inputs.mapViews!;
  for (const shown of ["What src/ is for.", "- src/extra.ts — src/extra.ts in one line", "A-NOTE"]) expect(folderAndFile).toContain(shown);
  for (const absent of ["- src/a.ts", "EXTRA-NOTE", "b.ts"]) expect(folderAndFile).not.toContain(absent);

  const fileAlone = await taskMap(repo, [], { reads: [{ path: "src/a.ts" }] });
  expect(fileAlone.inputs.mapViews).toContain("A-NOTE");
  expect(fileAlone.inputs.mapViews).not.toContain("SRC-OVERVIEW");
  expect(fileAlone.delivered).toEqual([reducedFile("src/a.ts")]);
});

test("above the ceiling, views are shortened to lines, reduced files before full ones, and the brief says how many", async () => {
  const repo = await mapRepo();
  commitFiles(repo, { "lib/d.ts": "/** D-HEADER */\n" });
  // About 80,000 tokens per note: two of them are above the ceiling of 150,000
  for (const file of ["src/a.ts", "lib/c.ts", "lib/d.ts"]) await writeFileNote(repo, file, "word ".repeat(64_000));

  const map = await taskMap(repo, ["src/a.ts"], { reads: [{ path: "lib/d.ts" }, { path: "lib/c.ts", full: true }] });

  const { mapIndex, mapViews } = map.inputs;
  expect((mapIndex!.length + mapViews!.length) / 4).toBeLessThanOrEqual(150_000);
  for (const line of ["- src/a.ts — src/a.ts in one line", "lib/d.ts [", "shortened to keep it within its ceiling: 2."]) expect(mapViews).toContain(line);
  expect(map.delivered.map(({ path, level }) => [path, level])).toEqual([
    ["src", "reduced"],
    ["lib/c.ts", "full"],
  ]);
});

test("reads with full: true alone brings interfaces, also for a path the task's files name", async () => {
  const repo = await mapRepo();
  const signature = "sharedHelper(count: number): string";
  commitFiles(repo, {
    "src/pi/b.ts": `/** B-HEADER */\nexport function ${signature} {\n  return String(count);\n}\n`,
    "lib/c.ts": '/** C-HEADER */\nimport { sharedHelper } from "../src/pi/b.ts";\nsharedHelper(1);\n',
  });
  const files = ["src/pi/b.ts"];

  const reduced = await taskMap(repo, files, { reads: [{ path: "src/pi/" }, { path: "lib/c.ts", full: false }] });
  expect(reduced.inputs.mapViews).toContain("PI-OVERVIEW");
  expect(reduced.inputs.mapViews).not.toContain(signature);

  for (const path of ["src/pi/", "src/pi/b.ts"]) {
    const full = await taskMap(repo, files, { reads: [{ path, full: true }] });
    expect(full.inputs.mapViews).toContain(signature);
    expect(full.delivered.map((view) => [view.path, view.level])).toEqual([
      ["src/pi", path === "src/pi/" ? "full" : "reduced"],
      ["src/pi/b.ts", path === "src/pi/b.ts" ? "full" : "reduced"],
    ]);
  }
});

test("a path of reads the commit lacks is said not to exist and delivers nothing; the views are those of the commit", async () => {
  const repo = await mapRepo();
  const commit = git(repo, "rev-parse", "HEAD");
  commitFiles(repo, { "src/later.ts": "/** LATER */\n" });
  const reads = [{ path: "src/later.ts" }, { path: "fresh/" }, { path: "./" }];

  const map = await taskMap(repo, [], { reads, commit });

  expect(map.delivered).toEqual([reducedDirectory("", "current")]);
  for (const path of ["src/later.ts", "fresh/"]) expect(map.inputs.mapViews).toContain(`\`${path}\` does not exist yet`);
  expect((await taskMap(repo, [], { reads })).delivered.map(({ path }) => path)).toEqual(["src/later.ts", ""]);
});

test("goalMap of a goal with reads takes exactly these instead of the folders its text names", async () => {
  const repo = await mapRepo();

  const map = await goalMap(repo, "Change src/pi/.", { reads: [{ path: "lib/" }, { path: "src/a.ts" }] });

  expect(map.delivered).toEqual([reducedDirectory("lib", "none"), reducedFile("src/a.ts")]);
  expect(map.inputs.mapViews).not.toContain("PI-OVERVIEW");
});

test("wholeMap: the reduced view of every directory, without a line for a file", async () => {
  const repo = await mapRepo();

  const map = await wholeMap(repo);

  expect(map.delivered).toEqual([reducedDirectory("", "current"), reducedDirectory("lib", "none"), reducedDirectory("src", "stale"), reducedDirectory("src/pi", "current")]);
  for (const overview of ["ROOT-OVERVIEW", "SRC-OVERVIEW", "PI-OVERVIEW"]) expect(map.inputs.mapViews).toContain(overview);
  for (const file of ["b.ts", "c.ts"]) expect(map.inputs.mapViews).not.toContain(file);
});

test("goalMap without reads: the views of the directories the goal names, in order, each once", async () => {
  const repo = await mapRepo();
  const goal = `Change src/pi/b.ts and lib/, see ./src. and src/pi: not ${join(repo, "lib")}, /etc/passwd, and/or ~/src/x.`;

  const map = await goalMap(repo, goal);

  expect(map.inputs.mapIndex).toContain("pi/");
  expect(map.inputs.mapIndex).not.toContain("b.ts");
  expect(map.delivered).toEqual([reducedDirectory("src/pi", "current"), reducedDirectory("lib", "none"), reducedDirectory("src", "stale")]);
  const views = map.inputs.mapViews ?? "";
  expect(views.indexOf("PI-OVERVIEW")).toBeLessThan(views.indexOf("SRC-OVERVIEW"));
  expect(views).toContain("- src/a.ts");
});

/** A log of `repo` holding one finding per file of `evidenceFiles`, `finding-1` first. */
async function findingLog(repo: string, evidenceFiles: string[], name = "audit"): Promise<string> {
  const repository = await repoStoreName(repo);
  const log = `${repository}/explorations/${name}`;
  await startExploration(log, { goal: "Audit", yardstick: "Worth it", repository });
  const proposals = evidenceFiles.map((file, index) => ({
    title: `Finding ${index}`, problem: "A problem", category: "slop", impact: "medium" as const, area: "", boundary: [], evidence: [{ file, line: 1 }],
  }));
  await addFindings(log, proposals, "finder");
  return log;
}

const deliveredDirectories = async (repo: string, goal: string): Promise<string[]> =>
  (await goalMap(repo, goal)).delivered.map(({ path }) => path);

test("goalMap of a goal that names findings: the directories named outside Constraints, then those of their evidence, most findings first", async () => {
  const repo = await mapRepo();
  const log = await findingLog(repo, ["lib/c.ts", "src/pi/b.ts", "src/pi/gone/x.ts"]);
  const references = [
    "Fix finding-1, finding-2 and finding-3.",
    "Finding-1 and finding-2 and Finding-3",
    "these findings for this goal: 1 2 3",
    "about tests and test helpers: findings 1 2 3",
    "Findings 1, 2 and 3",
    "Fix findings 1 2 3. Then stop.",
  ];

  for (const reference of references) {
    const goal = `${reference}\nThe log is ${log}; write finding-<number> in the commit.\n## Constraints\nDo not touch src/.`;
    expect([reference, await deliveredDirectories(repo, goal)]).toEqual([reference, ["src/pi", "lib"]]);
  }
  expect(await deliveredDirectories(repo, `Start in src/a.ts with findings 1 2 3 of ${log}.`)).toEqual(["src", "src/pi", "lib"]);
  for (const logPath of [`~/.pi/memory_store/${log}/findings.jsonl`, `${log}/findings.jsonl`]) {
    expect([logPath, await deliveredDirectories(repo, `Findings 1 2 3 of ${logPath}`)]).toEqual([logPath, ["src/pi", "lib"]]);
  }
  const map = await goalMap(repo, `finding-2 of ${log}`);
  expect(map.inputs.mapViews).toContain("PI-OVERVIEW");
});

test("goalMap takes neither a range of findings nor a numbered list below a heading for finding numbers", async () => {
  const repo = await mapRepo();
  const log = await findingLog(repo, ["lib/c.ts"]);

  for (const reference of ["findings 1-3", "findings 12-15", "\n### Findings\n\n1. Something"]) {
    const goal = `Change src/pi/. Not meant: ${reference} of ${log}`;
    expect([reference, await deliveredDirectories(repo, goal)]).toEqual([reference, ["src/pi"]]);
  }
});

test("goalMap of a goal with findings and no log reads the repository's reported findings", async () => {
  const repo = await mapRepo();
  await findingLog(repo, ["lib/c.ts"], "reported");

  expect(await deliveredDirectories(repo, "Fix finding-1.")).toEqual(["lib"]);
});

test("goalMap of a goal with findings cuts the views at the first that passes the token budget", async () => {
  const repo = await mapRepo();
  const long = Array.from({ length: 6 }, (_, index) => `long-${index}`);
  commitFiles(repo, Object.fromEntries(long.map((directory) => [`${directory}/a.ts`, "/** A */\n"])));
  const store = await repoStoreName(repo);
  // 4000 characters are about 1000 tokens: five such views fit the budget of 6000, six do not
  const parts = { summary: "LONG", description: "x".repeat(4000) };
  for (const directory of long) await writeOverview({ store, repositoryDir: repo, directory, base: null, author: AUTHOR, parts });
  const log = await findingLog(repo, [...long.map((directory) => `${directory}/a.ts`), "src/pi/b.ts"]);

  expect(await deliveredDirectories(repo, `Findings 1 2 3 4 5 6 7 of ${log}`)).toEqual(long.slice(0, 5));
});

test("goalMap of a goal without findings: the directories named outside Constraints before those only Constraints names", async () => {
  const repo = await mapRepo();
  const goal = "## Constraints\nKeep lib/ as it is.\n## Work\nChange src/pi/.";

  const map = await goalMap(repo, goal);

  expect(map.delivered).toEqual([reducedDirectory("src/pi", "current"), reducedDirectory("lib", "none")]);
});

test("goalMap with a finding log that cannot be read keeps the index and the views of the directories the goal names", async () => {
  const repo = await mapRepo();
  const log = await findingLog(repo, ["lib/c.ts"]);
  writeFileSync(join(process.env.MEMORY_STORE_ROOT as string, log, "findings.jsonl"), "damaged\n");

  const map = await goalMap(repo, `Fix finding-1 of ${log} in src/pi/.`);

  expect(map.inputs.mapIndex).toContain("pi/");
  expect(map.delivered.map(({ path }) => path)).toEqual(["src/pi"]);
  expect(map.inputs.mapViews).toContain("b.ts");
});

test("goalNamesMapDirectory counts a path under Constraints and no finding", async () => {
  const repo = await mapRepo();

  expect(await goalNamesMapDirectory(repo, "## Constraints\nDo not touch lib/.")).toBe(true);
  expect(await goalNamesMapDirectory(repo, "Fix finding-1 and finding-2.")).toBe(false);
});

test("taskMap gives the writer instructions exactly when the store holds INSTRUCTIONS.md", async () => {
  const repo = await mapRepo();
  expect((await taskMap(repo, [])).inputs.writerInstructions).toBeUndefined();

  const storeDirectory = join(process.env.MEMORY_STORE_ROOT as string, await repoStoreName(repo));
  writeFileSync(join(storeDirectory, "INSTRUCTIONS.md"), "OWNER-RULES\n");

  expect((await taskMap(repo, [])).inputs.writerInstructions).toBe("OWNER-RULES");
});

test("a map that cannot be read names the error and delivers nothing", async () => {
  const notARepo = join(root, "plain");
  mkdirSync(notARepo);

  const map = await taskMap(notARepo, ["a.ts"]);

  expect(map.inputs.mapIndex).toContain("not a git repository");
  expect(map.inputs.mapIndex).not.toContain("map_read");
  expect(map.delivered).toEqual([]);
});

test("agentMapView: the parts each role's launch holds always, one on-demand part per directory as the launch renders it, and their totals", async () => {
  const repo = await mapRepo();
  const storeDirectory = join(process.env.MEMORY_STORE_ROOT as string, await repoStoreName(repo));
  writeFileSync(join(storeDirectory, "INSTRUCTIONS.md"), "OWNER-RULES\n");
  const directories = ["", "lib", "src", "src/pi"];
  const textOf = (view: Awaited<ReturnType<typeof agentMapView>>, kind: string, path: string) =>
    view.parts.find((part) => part.kind === kind && part.path === path)?.text;

  const orchestrator = await agentMapView(repo, "orchestrator");
  const goalLaunch = await goalMap(repo, "Change src/pi/");
  expect(orchestrator.parts.filter((part) => part.kind === "always").map((part) => part.text)).toEqual([goalLaunch.inputs.mapIndex!]);
  expect(orchestrator.parts.filter((part) => part.kind === "on-demand").map((part) => part.path)).toEqual(directories);
  expect(textOf(orchestrator, "on-demand", "src/pi")).toBe(goalLaunch.inputs.mapViews!);

  const coder = await agentMapView(repo, "coder");
  const taskLaunch = await taskMap(repo, ["src/pi/"]);
  const coderAlways = coder.parts.filter((part) => part.kind === "always").map((part) => part.text);
  expect(coderAlways).toEqual([taskLaunch.inputs.mapIndex!]);
  expect(coder.parts.filter((part) => part.kind === "on-demand").map((part) => part.path)).toEqual(directories);
  expect(textOf(coder, "on-demand", "src/pi")).toBe(taskLaunch.inputs.mapViews!);

  for (const view of [orchestrator, coder]) {
    const tokensOf = (kind: string) => view.parts.filter((part) => part.kind === kind).reduce((sum, part) => sum + Math.ceil(part.text.length / 4), 0);
    expect([view.alwaysTokens, view.onDemandTokens, view.totalTokens]).toEqual([tokensOf("always"), tokensOf("on-demand"), tokensOf("always") + tokensOf("on-demand")]);
    expect(view.note).toBeUndefined();
  }
});

test("agentMapView of a directory without a map answers no parts and a note", async () => {
  const notARepo = join(root, "plain");
  mkdirSync(notARepo);

  const view = await agentMapView(notARepo, "coder");

  expect(view).toMatchObject({ parts: [], alwaysTokens: 0, onDemandTokens: 0, totalTokens: 0 });
  expect(view.note).toBeDefined();
});
