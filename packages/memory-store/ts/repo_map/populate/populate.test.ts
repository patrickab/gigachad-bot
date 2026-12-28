/**
 * Tests of `repo-map populate` end to end, through the command line of ../cli.ts on a temp git repository.
 *
 * - The full run is all real processes: the command, and scouts that write through repo-map from a process of their
 *   own, so it alone shows that populate reads what others wrote. The other cases run the command in this process
 * - Fake `repomix` and fake `factory` commands go first on PATH; the real ones never run. Only in the full run are they
 *   processes, elsewhere this process plays them
 *   - The fake factory plays every kind of scout (./test-support.ts), except the paths in `omittedPaths`:
 *     - a check scout: every page holds, but for the overviews of `correctedDirectories`, which it corrects
 *     - a scout that lists or follows a workflow, examines folders: one workflow, "Load"
 *     - an explainer: every finding real, rated and explained
 *     - another call with `writes` is an overviews scout, any other a notes scout
 *   - A writing scout of the kind `stillRunningKind` writes its pages, but is never seen to end
 *   - It lists that it takes typed answers: a scout asked by a contract hands over a value, the explainer a JSON block
 *   - A scout asked for findings reports one, titled "Found by <kind of scout>"
 * - repo-map's store root (MEMORY_STORE_ROOT) and the system temp directory (TMPDIR) point into the test's world
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync } from "node:fs";
import { delimiter, join } from "node:path";
import { addFindings, readFindings, renderReport } from "memory-store/exploration";
import { runCommandInProcess, runCommandProcess, type CommandRun } from "../cli/test-support.ts";
import { explorationPath, openRunExploration } from "../explore/findings.ts";
import { noteStates, readRepository, resolveStore } from "../index.ts";
import { cleanUpTestWorld, createCommittedRepository, createTemporaryDirectory, git } from "../module-map/test-support.ts";
import {
  blockReport,
  finishedScoutReply,
  holdingVerdict,
  isCheckScout,
  listedItemsOf,
  playFactory,
  playRepomix,
  runningScoutReply,
  typedAnswer,
  writeExecutable,
  writeScoutNotes,
  writeScoutOverview,
  writeScoutOverviews,
  type FactoryCall,
  type FactoryReply,
  type ScoutParams,
} from "./test-support.ts";

const TEST_TIMEOUT_MS = 60_000;
const EXIT_FAILED = 1;
const EXIT_USAGE = 2;
/** Every fake file is 100 tokens, so a target of 100 gives more than one group for the repository below. */
const TARGET_TOKENS = "100";
const REPOSITORY_FILES = {
  "lib/c.ts": "export const c = 3;\n",
  "src/a.ts": "export const a = 1;\n",
  "src/b.ts": "export const b = 2;\n",
};
const MODULE_MAP_RELATIVE_PATH = join(".docs", "module-map.md");
const RENDERED_PAGES_RELATIVE_PATH = join(".docs", "map");
/** An import across folders, so that the decoupling pass has the folders lib and src to examine. */
const COUPLED_FILES = { ...REPOSITORY_FILES, "src/a.ts": 'import { c } from "../lib/c.ts";\nexport const a = c;\n' };
/** How the concern of each exploring scout opens. */
const EXPLORING_SCOUTS = [
  { opening: "List the workflows", kind: "workflow-list" },
  { opening: "Follow the workflow", kind: "workflow" },
  { opening: "Examine these", kind: "decoupling" },
  { opening: "Check these findings about this repository", kind: "explain" },
] as const;
type ExploringScoutKind = (typeof EXPLORING_SCOUTS)[number]["kind"];
/** The directories of the map of REPOSITORY_FILES, the root as "". */
const REPOSITORY_DIRECTORIES = ["", "lib", "src"];
const EXPLANATION = {
  problem: "Loading fails.", impact: "Every user.", recommended: 0, recommendation: "It is small.",
  solutions: [{ title: "Load once", description: "The app loads once.", effort: "small" }],
};

let world: string;
let repositoryDir: string;
let binDirectory: string;
let systemTempDirectory: string;
let omittedPaths: string[];
let correctedDirectories: string[];
let stillRunningKind: "notes" | "overviews" | null;
/** Each call the fake factory played, in call order: the kind of scout, then the pages, folders or findings it was given. */
let factoryCalls: string[];
/** Kind of scout -> the list of known findings its request named, null when it named none. */
let knownFindingsByKind: Map<string, string | null>;
const savedStoreRoot = process.env.MEMORY_STORE_ROOT;

beforeEach(() => {
  world = createTemporaryDirectory();
  repositoryDir = createCommittedRepository(REPOSITORY_FILES).repositoryDir;
  binDirectory = join(world, "bin");
  systemTempDirectory = join(world, "tmp");
  for (const directory of [binDirectory, systemTempDirectory, join(world, "store")]) mkdirSync(directory);
  omittedPaths = [];
  correctedDirectories = [];
  stillRunningKind = null;
  factoryCalls = [];
  knownFindingsByKind = new Map();
  playRepomix(join(binDirectory, "repomix"));
  playFactory(join(binDirectory, "factory"), playScout);
  process.env.MEMORY_STORE_ROOT = join(world, "store");
});

afterEach(() => {
  if (savedStoreRoot === undefined) delete process.env.MEMORY_STORE_ROOT;
  else process.env.MEMORY_STORE_ROOT = savedStoreRoot;
  cleanUpTestWorld();
});

describe("repo-map populate", () => {
  test("a full run writes every note, every overview and the module map, removes its work directory and exits 0", async () => {
    writeRepomixProcess();
    writeFactoryOfSeparateProcesses();

    const result = runCommandProcess(["populate", repositoryDir, "--target", TARGET_TOKENS], world, commandEnvironment());

    expect(result.exitCode).toBe(0);
    expect(await unwrittenPaths()).toEqual([]);
    expect(await directoriesWithoutCurrentStructuredOverview()).toEqual([]);
    expect(readFileSync(join(repositoryDir, MODULE_MAP_RELATIVE_PATH), "utf8")).toContain("src/");
    expect(readdirSync(systemTempDirectory)).toEqual([]);
    expect(untrackedOrChangedPaths()).toEqual([".docs/"]);
  }, TEST_TIMEOUT_MS);

  test("a second run on the populated repository starts no scout and still renders", async () => {
    await runCli([repositoryDir, "--target", TARGET_TOKENS]);
    const firstRunCallCount = factoryCalls.length;
    expect(firstRunCallCount).toBeGreaterThan(0);
    rmSync(join(repositoryDir, MODULE_MAP_RELATIVE_PATH));

    const result = await runCli([repositoryDir, "--target", TARGET_TOKENS]);

    expect(result.exitCode).toBe(0);
    expect(factoryCalls.length).toBe(firstRunCallCount);
    expect(existsSync(join(repositoryDir, MODULE_MAP_RELATIVE_PATH))).toBe(true);
  }, TEST_TIMEOUT_MS);

  test("--rewrite on a populated repository starts both kinds of scout and gives every note and every overview another version", async () => {
    await runCli([repositoryDir, "--target", TARGET_TOKENS]);
    const noteVersionsBefore = await noteVersions();
    const overviewVersionsBefore = await overviewVersions();
    factoryCalls = [];

    const result = await runCli([repositoryDir, "--target", TARGET_TOKENS, "--rewrite"]);

    expect(result.exitCode).toBe(0);
    expect(factoryCallKinds()).toEqual(expect.arrayContaining(["notes", "overviews"]));
    const noteVersionsAfter = await noteVersions();
    for (const path of Object.keys(REPOSITORY_FILES)) {
      expect(noteVersionsBefore.get(path)).toBeDefined();
      expect(noteVersionsAfter.get(path)).not.toBe(noteVersionsBefore.get(path));
    }
    const overviewVersionsAfter = await overviewVersions();
    for (const directory of REPOSITORY_DIRECTORIES) {
      expect(overviewVersionsBefore.get(directory)).toBeDefined();
      expect(overviewVersionsAfter.get(directory)).not.toBe(overviewVersionsBefore.get(directory));
    }
  }, TEST_TIMEOUT_MS);

  test("a full run renders the map pages and names them; a rerun on the unchanged map rewrites none", async () => {
    const firstRun = await runCli([repositoryDir, "--target", TARGET_TOKENS]);
    const pagePaths = renderedPagePaths();
    const modificationTimesAfterFirstRun = renderedFileModificationTimes();
    const secondRun = await runCli([repositoryDir, "--target", TARGET_TOKENS]);

    expect(firstRun.exitCode).toBe(0);
    expect(existsSync(join(repositoryDir, MODULE_MAP_RELATIVE_PATH))).toBe(true);
    expect(pagePaths.length).toBeGreaterThan(0);
    for (const pagePath of pagePaths) expect(firstRun.stdout).toContain(pagePath);
    expect(secondRun.exitCode).toBe(0);
    expect(renderedFileModificationTimes()).toEqual(modificationTimesAfterFirstRun);
  }, TEST_TIMEOUT_MS);

  test("a full run checks the notes before the overviews are written, then the overviews, and renders what the check corrected", async () => {
    correctedDirectories = ["lib"];

    const result = await runCli([repositoryDir, "--target", TARGET_TOKENS]);

    expect(result.exitCode).toBe(0);
    const kinds = factoryCallKinds();
    const kindsInOrder = kinds.filter((kind, position) => kind !== kinds[position - 1]);
    expect(kindsInOrder).toEqual(["notes", "check-notes", "overviews", "check-overviews"]);
    expect(readFileSync(join(repositoryDir, MODULE_MAP_RELATIVE_PATH), "utf8")).toContain("Corrected overview of lib");
    expect(result.stdout).toContain("Corrected overview of lib");
  }, TEST_TIMEOUT_MS);

  const stillRunningCases: ["notes" | "overviews", string[], string[]][] = [
    ["notes", ["notes", "overviews", "check-overviews"], Object.keys(REPOSITORY_FILES)],
    ["overviews", ["notes", "check-notes", "overviews"], [".", "lib", "src"]],
  ];
  test.each(stillRunningCases)("pages whose %s scout may still run get no check scout and fail the run", async (kind, expectedKinds, heldPages) => {
    stillRunningKind = kind;

    const result = await runCli([repositoryDir]);

    expect(result.exitCode).toBe(EXIT_FAILED);
    expect([...new Set(factoryCallKinds())]).toEqual(expectedKinds);
    for (const page of heldPages) expect(result.stdout).toContain(`${page}: its writing scout may still run`);
    expect(result.stdout).toContain("Work directory kept");
  }, TEST_TIMEOUT_MS);

  test("--only check checks the existing pages, writes no missing one and fails only while a page is left unchecked", async () => {
    await writePagesOfSource();

    omittedPaths = ["src/a.ts"];
    const failedRun = await runCli([repositoryDir, "--only", "check"]);
    omittedPaths = [];
    const completeRun = await runCli([repositoryDir, "--only", "check"]);

    expect(failedRun.exitCode).toBe(EXIT_FAILED);
    expect(failedRun.stdout).toContain("src/a.ts: the report has no verdict on it");
    expect(completeRun.exitCode).toBe(0);
    expect(factoryCalls).toEqual([
      "check-notes src/a.ts src/b.ts",
      "check-notes src/a.ts",
      "check-overviews src",
      "check-notes src/a.ts",
    ]);
    expect(await unwrittenPaths()).toEqual(["lib/c.ts"]);
    expect(await directoriesWithoutCurrentStructuredOverview()).toEqual(["", "lib"]);
  }, TEST_TIMEOUT_MS);

  test("--page checks exactly the named pages", async () => {
    await writePagesOfSource();

    const directoryRun = await runCli([repositoryDir, "--only", "check", "--page", "src/"]);
    const fileRun = await runCli([repositoryDir, "--only", "check", "--page", "./src/b.ts", "--page", "."]);

    expect(directoryRun.exitCode).toBe(0);
    expect(fileRun.exitCode).toBe(0);
    expect(factoryCalls).toEqual(["check-overviews src", "check-notes src/b.ts"]);
    expect(fileRun.stdout).toContain(".: no stored overview");
  }, TEST_TIMEOUT_MS);

  test("--dry-run of a check starts no scout and names the pages it would check", async () => {
    await writePagesOfSource();

    const result = await runCli([repositoryDir, "--only", "check", "--dry-run"]);

    expect(result.exitCode).toBe(0);
    expect(factoryCalls.length).toBe(0);
    expect(result.stdout).toContain("1. src/a.ts, src/b.ts");
    expect(result.stdout).toContain("1. src\n");
  }, TEST_TIMEOUT_MS);

  test("--dry-run calls no factory, writes nothing into the repository and prints the groups of both passes", async () => {
    const result = await runCli([repositoryDir, "--target", TARGET_TOKENS, "--dry-run"]);

    expect(result.exitCode).toBe(0);
    expect(factoryCalls.length).toBe(0);
    expect(untrackedOrChangedPaths()).toEqual([]);
    expect(result.stdout).toContain("lib/");
    expect(result.stdout).toContain("src/");
    const overviewsOnly = await runCli([repositoryDir, "--dry-run", "--only", "overviews"]);
    for (const directory of ["lib", "src"]) expect(overviewsOnly.stdout).toContain(directory);
    for (const line of overviewsOnly.stdout.split("\n").filter(Boolean)) expect(result.stdout).toContain(line);
  }, TEST_TIMEOUT_MS);

  test("--only notes starts no overviews scout", async () => {
    const result = await runCli([repositoryDir, "--target", TARGET_TOKENS, "--only", "notes"]);

    expect(result.exitCode).toBe(0);
    expect(await unwrittenPaths()).toEqual([]);
    expect(factoryCallKinds()).not.toContain("overviews");
    expect(factoryCallKinds()).toContain("notes");
  }, TEST_TIMEOUT_MS);

  test("--only overviews starts no notes scout and runs without repomix on PATH", async () => {
    rmSync(join(binDirectory, "repomix"));

    const result = await runCli([repositoryDir, "--only", "overviews"]);

    expect(result.exitCode).toBe(0);
    expect(await directoriesWithoutCurrentStructuredOverview()).toEqual([]);
    expect(factoryCallKinds()).not.toContain("notes");
    expect(factoryCallKinds()).toContain("overviews");
  }, TEST_TIMEOUT_MS);

  test("a directory still missed after its retry fails the run, is named in the report and the overviews written stay", async () => {
    omittedPaths = ["lib"];

    const result = await runCli([repositoryDir, "--only", "overviews"]);

    expect(result.exitCode).toBe(EXIT_FAILED);
    expect(result.stdout).toContain("lib");
    const missing = await directoriesWithoutCurrentStructuredOverview();
    expect(missing).toContain("lib");
    expect(missing).not.toContain("src");
    expect(existsSync(join(repositoryDir, MODULE_MAP_RELATIVE_PATH))).toBe(true);
  }, TEST_TIMEOUT_MS);

  test.each([
    ["an unknown --only value", ["--only", "render"]],
    ["a non-positive --overview-target", ["--overview-target", "0"]],
    ["--rewrite with --only check", ["--only", "check", "--rewrite"]],
    ["--page without --only check", ["--page", "src"]],
    ["--page with --path", ["--only", "check", "--page", "src", "--path", "src"]],
    ["--explore with --only notes", ["--explore", "trial", "--only", "notes"]],
    ["--explore with --only overviews", ["--explore", "trial", "--only", "overviews"]],
    ["--only workflows without --explore", ["--only", "workflows"]],
    ["--only decoupling without --explore", ["--only", "decoupling"]],
    ["--only explain without --explore", ["--only", "explain"]],
    ["--rewrite with --only explain", ["--explore", "trial", "--only", "explain", "--rewrite"]],
    ["an empty --page", ["--only", "check", "--page", ""]],
    ["a --page outside the map", ["--only", "check", "--page", "src", "--page", "gone"]],
  ])("%s ends with a usage error", async (_, flags) => {
    const result = await runCli([repositoryDir, ...flags]);

    expect(result.exitCode).toBe(EXIT_USAGE);
    expect(factoryCalls.length).toBe(0);
  }, TEST_TIMEOUT_MS);

  test("an exploring full run explains after all finders and ends with the exploration's report; run again it starts no scout", async () => {
    repositoryDir = createCommittedRepository(COUPLED_FILES).repositoryDir;

    const result = await runCli([repositoryDir, "--explore", "trial"]);
    const callCount = factoryCalls.length;
    const repeatedRun = await runCli([repositoryDir, "--explore", "trial"]);

    expect(result.exitCode).toBe(0);
    const kinds = factoryCallKinds();
    const kindsInOrder = kinds.filter((kind, position) => kind !== kinds[position - 1]);
    expect(kindsInOrder).toEqual([
      "notes", "check-notes", "overviews", "check-overviews", "workflow-list", "workflow", "decoupling", "explain",
    ]);
    expect(await findingStatuses()).toEqual({
      "Found by check-notes": "confirmed",
      "Found by check-overviews": "confirmed",
      "Found by workflow": "confirmed",
      "Found by decoupling": "confirmed",
    });
    expect(await unexplainedTitles()).toEqual([]);
    expect(result.stdout).toEndWith(await explorationReport());
    expect(readdirSync(systemTempDirectory)).toEqual([]);
    expect(repeatedRun.exitCode).toBe(0);
    expect(factoryCalls.length).toBe(callCount);
    expect(repeatedRun.stdout).toEndWith(await explorationReport());
  }, TEST_TIMEOUT_MS);

  test("--only workflows, decoupling and explain run alone on one exploration, within --path and without repomix", async () => {
    repositoryDir = createCommittedRepository(COUPLED_FILES).repositoryDir;
    rmSync(join(binDirectory, "repomix"));

    for (const passName of ["workflows", "decoupling", "explain"]) {
      const result = await runCli([repositoryDir, "--explore", "trial", "--only", passName, "--path", "src"]);
      expect(result.exitCode).toBe(0);
      expect(result.stdout).toEndWith(await explorationReport());
    }

    expect(factoryCalls).toEqual(["workflow-list", "workflow", "decoupling src", "explain finding-1 finding-2"]);
    expect(await findingStatuses()).toEqual({ "Found by workflow": "confirmed", "Found by decoupling": "confirmed" });
    expect(await unexplainedTitles()).toEqual([]);
  }, TEST_TIMEOUT_MS);

  const leftOverCases: [string, string, string][] = [
    ["a missing workflow list", "workflows", "workflow-list"],
    ["an unexplored workflow", "workflows", "Load"],
    ["an unexamined folder", "decoupling", "src"],
    ["an unchecked finding", "explain", "finding-1"],
  ];
  test.each(leftOverCases)("%s fails the run, and the same command completes it", async (_, passName, omitted) => {
    repositoryDir = createCommittedRepository(COUPLED_FILES).repositoryDir;
    if (passName === "explain") await runCli([repositoryDir, "--explore", "trial", "--only", "workflows"]);
    const command = [repositoryDir, "--explore", "trial", "--only", passName];

    omittedPaths = [omitted];
    const failedRun = await runCli(command);
    omittedPaths = [];
    const continuedRun = await runCli(command);

    expect(failedRun.exitCode).toBe(EXIT_FAILED);
    expect(failedRun.stdout).toContain("Work directory kept");
    expect(continuedRun.exitCode).toBe(0);
  }, TEST_TIMEOUT_MS);

  test("every kind of finder of a new exploration is given the findings of an earlier one", async () => {
    repositoryDir = createCommittedRepository(COUPLED_FILES).repositoryDir;
    const earlier = await openRunExploration(await resolveStore(repositoryDir), "earlier");
    const finding = {
      title: "Known already", category: "bug", impact: "high" as const, area: "src", problem: "Problem.", evidence: [{ file: "src/b.ts", line: 1 }], boundary: [],
    };
    await addFindings(earlier, [finding], "scout", { root: join(world, "store") });

    const result = await runCli([repositoryDir, "--explore", "trial"]);

    expect(result.exitCode).toBe(0);
    for (const kind of ["check-notes", "check-overviews", "workflow", "decoupling"]) {
      expect(knownFindingsByKind.get(kind)).toContain("Known already | earlier finding-1");
    }
    for (const kind of ["workflow-list", "explain"]) expect(knownFindingsByKind.get(kind)).toBeNull();
  }, TEST_TIMEOUT_MS);

  test("--dry-run with --explore lists the exploring passes and creates no exploration", async () => {
    repositoryDir = createCommittedRepository(COUPLED_FILES).repositoryDir;

    const result = await runCli([repositoryDir, "--explore", "trial", "--dry-run"]);

    expect(result.exitCode).toBe(0);
    expect(factoryCalls.length).toBe(0);
    for (const passTitle of ["Workflow pass", "Decoupling pass", "Explain pass"]) expect(result.stdout).toContain(passTitle);
    expect(existsSync(join(world, "store", await trialExploration()))).toBe(false);
  }, TEST_TIMEOUT_MS);

  test.each(["", "a/b", ".."])("the exploration name %p is refused before any work starts", async (name) => {
    const result = await runCli([repositoryDir, "--explore", name]);

    expect(result.exitCode).toBe(EXIT_USAGE);
    expect(result.stderr).toContain("--explore");
    expect(factoryCalls.length).toBe(0);
    expect(readdirSync(systemTempDirectory)).toEqual([]);
  }, TEST_TIMEOUT_MS);

  test("files still missed after the retry fail the run, keep the written notes and are named in the report", async () => {
    omittedPaths = ["src/a.ts"];

    const result = await runCli([repositoryDir, "--target", TARGET_TOKENS]);

    expect(result.exitCode).toBe(EXIT_FAILED);
    expect(await unwrittenPaths()).toEqual(["src/a.ts"]);
    expect(result.stdout).toContain("src/a.ts");
    expect(existsSync(join(repositoryDir, MODULE_MAP_RELATIVE_PATH))).toBe(true);
  }, TEST_TIMEOUT_MS);

  test("a directory that is no git repository fails with an explicit message", async () => {
    const result = await runCli([createTemporaryDirectory()]);

    expect(result.exitCode).toBe(EXIT_USAGE);
    expect(result.stderr).toContain("not a git repository");
  }, TEST_TIMEOUT_MS);

  test("run from a subdirectory with ., it covers the whole repository and renders at its root", async () => {
    const subdirectory = join(repositoryDir, "src");

    const result = await runCommandInProcess(["populate", "."], subdirectory, commandEnvironment());

    expect(result.exitCode).toBe(0);
    expect(await unwrittenPaths()).toEqual([]);
    expect(await directoriesWithoutCurrentStructuredOverview()).toEqual([]);
    expect(untrackedOrChangedPaths()).toEqual([".docs/"]);
  }, TEST_TIMEOUT_MS);

  test("a known name wins over a folder of that name", async () => {
    const { store: name } = await resolveStore(repositoryDir);
    const folderOfThatName = join(world, name);
    mkdirSync(folderOfThatName);
    git(folderOfThatName, "init", "-q");

    const result = await runCli([name]);

    expect(result.exitCode).toBe(0);
    expect(await unwrittenPaths()).toEqual([]);
    expect(existsSync(join(repositoryDir, MODULE_MAP_RELATIVE_PATH))).toBe(true);
    expect(readdirSync(folderOfThatName)).toEqual([".git"]);
  }, TEST_TIMEOUT_MS);

  test("an argument that names nothing is a usage error and starts no scout", async () => {
    const result = await runCli(["unknown"]);

    expect(result.exitCode).toBe(EXIT_USAGE);
    expect(factoryCalls).toEqual([]);
    expect(readdirSync(systemTempDirectory)).toEqual([]);
  }, TEST_TIMEOUT_MS);

  test("a known repository whose folder is gone is refused before any scout starts", async () => {
    const { store: name } = await resolveStore(repositoryDir);
    rmSync(repositoryDir, { recursive: true, force: true });

    const result = await runCli([name]);

    expect(result.exitCode).toBe(EXIT_USAGE);
    for (const part of [name, "is not available", repositoryDir]) expect(result.stderr).toContain(part);
    expect(factoryCalls).toEqual([]);
    expect(readdirSync(systemTempDirectory)).toEqual([]);
  }, TEST_TIMEOUT_MS);

  test("--path limits both passes to the given directory", async () => {
    const result = await runCli([repositoryDir, "--path", "src/"]);

    expect(result.exitCode).toBe(0);
    expect(await unwrittenPaths()).toEqual(["lib/c.ts"]);
    const versions = await overviewVersions();
    expect(REPOSITORY_DIRECTORIES.filter((path) => versions.get(path) !== undefined)).toEqual(["src"]);
  }, TEST_TIMEOUT_MS);

  test("a --path outside the map is a usage error and starts no scout", async () => {
    const result = await runCli([repositoryDir, "--path", "gone"]);

    expect(result.exitCode).toBe(EXIT_USAGE);
    expect(result.stderr).toContain("gone");
    expect(factoryCalls.length).toBe(0);
  }, TEST_TIMEOUT_MS);

  test("a missing repomix fails with an explicit message", async () => {
    rmSync(join(binDirectory, "repomix"));

    const result = await runCli([repositoryDir]);

    expect(result.exitCode).toBe(EXIT_USAGE);
    expect(result.stderr).toContain("repomix is not on PATH");
  }, TEST_TIMEOUT_MS);
});

function runCli(args: string[]): Promise<CommandRun> {
  return runCommandInProcess(["populate", ...args], world, commandEnvironment());
}

/** The fakes first on PATH, every other `repomix` or `factory` taken off it; temp files and the store in the test's world. */
function commandEnvironment(): Record<string, string> {
  return {
    PATH: [binDirectory, ...pathWithoutRealTools()].join(delimiter),
    TMPDIR: systemTempDirectory,
    MEMORY_STORE_ROOT: join(world, "store"),
  };
}

function pathWithoutRealTools(): string[] {
  const directories = (process.env.PATH ?? "").split(delimiter);
  const holdsRealTool = (directory: string) => existsSync(join(directory, "repomix")) || existsSync(join(directory, "factory"));
  return directories.filter((directory) => !holdsRealTool(directory));
}

async function unwrittenPaths(): Promise<string[]> {
  const entries = await noteStates(repositoryDir, Object.keys(REPOSITORY_FILES));
  const unwritten = entries.filter((entry) => entry.status.state === "unexplored" || entry.status.state === "stale");
  return unwritten.map((entry) => entry.path);
}

async function noteVersions(): Promise<Map<string, string | undefined>> {
  const entries = await noteStates(repositoryDir, Object.keys(REPOSITORY_FILES));
  return new Map(entries.map((entry) => [entry.path, entry.note?.version]));
}

/** Gives src/ and its files their pages without a check, lib/ and the root none, and forgets the calls that took. */
async function writePagesOfSource(): Promise<void> {
  for (const passName of ["notes", "overviews"]) {
    const { exitCode } = await runCli([repositoryDir, "--only", passName, "--path", "src"]);
    expect(exitCode).toBe(0);
  }
  factoryCalls = [];
}

/** Title -> status of every finding of the exploration. */
async function findingStatuses(): Promise<Record<string, string>> {
  const findings = await readFindings(await trialExploration(), { root: join(world, "store") });
  return Object.fromEntries(findings.map(({ title, status }) => [title, status]));
}

async function unexplainedTitles(): Promise<string[]> {
  const findings = await readFindings(await trialExploration(), { root: join(world, "store") });
  return findings.filter(({ explanation }) => explanation === null).map(({ title }) => title);
}

async function explorationReport(): Promise<string> {
  return renderReport(await trialExploration(), { root: join(world, "store") });
}

/** The memory_store path of the exploration "trial". */
async function trialExploration(): Promise<string> {
  return explorationPath(await resolveStore(repositoryDir), "trial");
}

/** The kind of scout of each factory call, e.g. "notes", "check-overviews" or "explain". */
function factoryCallKinds(): string[] {
  return factoryCalls.map((call) => call.split(" ")[0]!);
}

async function overviewVersions(): Promise<Map<string, string | undefined>> {
  const { directories } = await readRepository(repositoryDir);
  return new Map(directories.map((directory) => [directory.path, directory.overview?.version]));
}

/** The directories of the map that have no structured overview, or a stale one. */
async function directoriesWithoutCurrentStructuredOverview(): Promise<string[]> {
  const { directories } = await readRepository(repositoryDir);
  expect(directories.map((directory) => directory.path)).toEqual(REPOSITORY_DIRECTORIES);
  const isCurrentStructured = (overview: (typeof directories)[number]["overview"]) =>
    overview !== null && overview.parts.summary !== null && overview.stale.length === 0;
  return directories.filter((directory) => !isCurrentStructured(directory.overview)).map((directory) => directory.path);
}

/** The page files under .docs/map/, relative to .docs/ as the render reports them. */
function renderedPagePaths(): string[] {
  const pagesDirectory = join(repositoryDir, RENDERED_PAGES_RELATIVE_PATH);
  const pageFiles = readdirSync(pagesDirectory, { recursive: true, withFileTypes: true }).filter((entry) => entry.isFile());
  const docsDirectory = join(repositoryDir, ".docs");
  return pageFiles.map((entry) => join(entry.parentPath, entry.name).slice(docsDirectory.length + 1)).sort();
}

/** Rendered file (relative to .docs/) -> its modification time in milliseconds. */
function renderedFileModificationTimes(): Record<string, number> {
  const renderedPaths = ["module-map.md", ...renderedPagePaths()];
  const modificationTimes = renderedPaths.map((path) => [path, statSync(join(repositoryDir, ".docs", path)).mtimeMs]);
  return Object.fromEntries(modificationTimes);
}

function untrackedOrChangedPaths(): string[] {
  const status = git(repositoryDir, "status", "--porcelain");
  return status.split("\n").filter(Boolean).map((line) => line.slice(3));
}

/** Replaces the played repomix by a bun script: a token count tree of 100 tokens per file, or a pack of the files. */
function writeRepomixProcess(): void {
  writeExecutable(
    join(binDirectory, "repomix"),
    `#!${process.execPath}
import { writeFileSync } from "node:fs";

const args = process.argv.slice(2);
const outputPath = args[args.indexOf("--output") + 1];
const paths = (await Bun.stdin.text()).split("\\n").filter(Boolean);

if (!args.includes("--token-count-tree")) {
  const packed = paths.map((path) => '<file path="' + path + '">\\n' + Bun.file(path).size + "\\n</file>");
  writeFileSync(outputPath, packed.join("\\n") + "\\n");
  process.exit(0);
}

writeFileSync(outputPath, "");
const root = {};
for (const path of paths) {
  const segments = path.split("/");
  let node = root;
  for (const directory of segments.slice(0, -1)) node = node[directory + "/"] ??= {};
  node[segments.at(-1)] = null;
}
const lines = ["🔢 Token Count Tree:", "────────────────────"];
function addLines(node, depth) {
  for (const name of Object.keys(node).sort()) {
    lines.push("    ".repeat(depth) + "├── " + name + " (100 tokens)");
    if (node[name] !== null) addLines(node[name], depth + 1);
  }
}
addLines(root, 0);
console.log(lines.join("\\n") + "\\n");
`,
  );
}

/** Plays the scout a call asks for and logs it. */
async function playScout({ params }: FactoryCall): Promise<FactoryReply> {
  const pageKind = params.params.writes === undefined ? "notes" : "overviews";
  const exploringKind = EXPLORING_SCOUTS.find(({ opening }) => params.task.startsWith(opening))?.kind;
  const listPath = /`([^`]*known-findings\.txt)`/.exec(params.task)?.[1];
  const scoutKind = exploringKind ?? (isCheckScout(params) ? `check-${pageKind}` : pageKind);
  knownFindingsByKind.set(scoutKind, listPath === undefined ? null : readFileSync(listPath, "utf8"));
  if (exploringKind !== undefined) return finishedScoutReply(exploringAnswer(exploringKind, params));
  if (isCheckScout(params)) return finishedScoutReply(typedAnswer(await checkAnswer(`check-${pageKind}`, params)));

  factoryCalls.push(pageKind);
  if (pageKind === "overviews") await writeScoutOverviews(params, new Set(omittedPaths));
  else await writeScoutNotes(params, new Set(omittedPaths));
  if (stillRunningKind === pageKind) return runningScoutReply(crypto.randomUUID());
  return finishedScoutReply({ usage: { cost: 0.5 } });
}

async function checkAnswer(kind: string, params: ScoutParams): Promise<Record<string, unknown>> {
  const listedPaths = listedItemsOf(params);
  factoryCalls.push([kind, ...listedPaths].join(" "));
  const pages = [];
  for (const path of listedPaths) if (!omittedPaths.includes(path)) pages.push(await verdictOf(path));
  return { pages, documentation: [], ...findingsBy(kind, params) };
}

async function verdictOf(path: string): Promise<Record<string, unknown>> {
  if (!correctedDirectories.includes(path)) return holdingVerdict(path);
  const correction = `Corrected overview of ${path}`;
  await writeScoutOverview(repositoryDir, path, correction);
  const error = { claim: `Scout summary of '${path}'`, correction, kind: "other", evidence: [{ path: "src/a.ts", line: 1 }] };
  return { path, verdict: "corrected", errors: [error], absolutes: [] };
}

/** What the scout leaves: an omitted one a blank report alone. */
function exploringAnswer(kind: ExploringScoutKind, params: ScoutParams): { report: string; answer?: unknown } {
  const nothing = { report: "" };
  const isOmitted = (item: string) => omittedPaths.includes(item);
  const items = kind === "decoupling" ? listedItemsOf(params) : kind === "explain" ? givenFindingIds(params) : [];
  factoryCalls.push([kind, ...items].join(" "));
  switch (kind) {
    case "workflow-list":
      return isOmitted(kind) ? nothing : typedAnswer({ workflows: [{ name: "Load", description: "Loads.", paths: ["src/a.ts"] }] });
    case "workflow":
      return isOmitted("Load") ? nothing : typedAnswer(findingsBy(kind, params));
    case "decoupling":
      return items.some(isOmitted) ? nothing : typedAnswer(findingsBy(kind, params));
    case "explain": {
      const explainedIds = items.filter((id) => !isOmitted(id));
      const outcomes = explainedIds.map((id) => ({ id, outcome: "real", reason: "Seen.", gain: "high", complexity: "small", explanation: EXPLANATION }));
      return { report: blockReport({ findings: outcomes }) };
    }
  }
}

/** The ids an explainer's request opens with. */
function givenFindingIds(params: ScoutParams): string[] {
  return params.task.split("\n", 1)[0]!.match(/finding-\d+/g)!;
}

/** The answer's list of findings, for a scout that is asked for one. */
function findingsBy(kind: string, params: ScoutParams): Record<string, unknown> {
  if (!params.task.includes('"findings"')) return {};
  const finding = {
    title: `Found by ${kind}`, category: "bug", impact: "high", area: "src", problem: "Problem.", evidence: [{ file: "src/a.ts", line: 1 }],
  };
  return { findings: [finding] };
}

/** Replaces the fake factory by one whose scouts write through repo-map from the called process itself; its checks hold. */
function writeFactoryOfSeparateProcesses(): void {
  const testSupportPath = join(import.meta.dir, "test-support.ts");
  writeExecutable(
    join(binDirectory, "factory"),
    `#!${process.execPath}
import {
  finishedScoutReply, holdingVerdict, isCheckScout, listedItemsOf, START_LISTING, typedAnswer, writeScoutNotes, writeScoutOverviews,
} from ${JSON.stringify(testSupportPath)};

if (process.argv[2] === "scouts.get") process.exit(1);
if (process.argv[2] === "actions") {
  console.log(JSON.stringify(START_LISTING));
  process.exit(0);
}
const params = JSON.parse(await Bun.stdin.text());
let left = {};
if (isCheckScout(params)) left = typedAnswer({ pages: listedItemsOf(params).map(holdingVerdict), documentation: [] });
else if (params.params.writes === undefined) await writeScoutNotes(params, new Set());
else await writeScoutOverviews(params, new Set());
console.log(JSON.stringify(finishedScoutReply(left).answer));
`,
  );
}
