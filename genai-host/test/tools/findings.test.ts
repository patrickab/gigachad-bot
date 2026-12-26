/** The `report_finding` tool (src/tools/findings.ts) through the MCP endpoint, on temp repositories, roles and memory-store root. */
import { afterEach, beforeEach, expect, spyOn, test } from "bun:test";
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { dismissFindings, readReportedFindings } from "memory-store/exploration";
import { wakeExplainer } from "../../src/explainers.ts";
import { createFindingTools, type FindingToolsOptions } from "../../src/tools/findings.ts";
import { fakeToolDeps, startToolServer, TEST_SESSION, type TestToolServer } from "../support/toolServer.ts";

const DEFAULT_NAMES = ["security", "data-loss", "performance"];
const REPORT = {
  category: "security",
  impact: "high",
  title: "The token is logged",
  problem: "Everyone who reads the log can use it.",
  evidence: [{ file: "src/log.ts", line: 3 }],
};

let base: string;
let savedRoot: string | undefined;
/** The folders whose explainer was woken. */
let wokenFolders: string[];
const servers: TestToolServer[] = [];

beforeEach(() => {
  base = realpathSync(mkdtempSync(join(tmpdir(), "finding-tools-")));
  savedRoot = process.env.MEMORY_STORE_ROOT;
  process.env.MEMORY_STORE_ROOT = join(base, "stores");
  wokenFolders = [];
  mkdirSync(join(base, "roles"));
  writeRole("plain", "");
});

afterEach(async () => {
  await Promise.all(servers.splice(0).map((server) => server.close()));
  if (savedRoot === undefined) delete process.env.MEMORY_STORE_ROOT;
  else process.env.MEMORY_STORE_ROOT = savedRoot;
  rmSync(base, { recursive: true, force: true });
});

function writeRole(name: string, additionalKeys: string): void {
  writeFileSync(join(base, "roles", `${name}.role.md`), `---\nname: ${name}\ndefaults:\n  harness: pi-bare\n  model: m\n${additionalKeys}---\n`);
}

function git(directory: string, ...args: string[]): string {
  const identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"];
  return execFileSync("git", ["-C", directory, ...identity, ...args], { encoding: "utf8" }).trim();
}

/** A repository named `app` on branch main, with `factoryYaml` committed when given. */
function repository(factoryYaml?: string): string {
  const directory = join(base, "app");
  mkdirSync(directory);
  git(directory, "init", "-q", "-b", "main");
  if (factoryYaml !== undefined) commitFactoryYaml(directory, factoryYaml);
  else git(directory, "commit", "-q", "--allow-empty", "-m", "start");
  return directory;
}

function commitFactoryYaml(directory: string, content: string): void {
  writeFileSync(join(directory, "factory.yaml"), content);
  git(directory, "add", ".");
  git(directory, "commit", "-q", "-m", "rules");
}

/** The tool as a genai-host started now serves it to a thread working in `folder`. */
async function serve(folder: string | undefined, role = "plain", wake: FindingToolsOptions["wakeExplainer"] = recordWake): Promise<TestToolServer> {
  const deps = fakeToolDeps({ sessionWorkspace: async () => folder });
  const options = { rolesDirectory: join(base, "roles"), listingsPath: join(base, "state", "listings.json"), wakeExplainer: wake };
  const server = await startToolServer({ tools: createFindingTools(deps, options), role });
  servers.push(server);
  return server;
}

async function recordWake(folder: string): Promise<void> {
  wokenFolders.push(folder);
}

async function listedCategories(server: TestToolServer): Promise<string[]> {
  const [tool] = await server.listTools();
  const { properties } = tool!.inputSchema as { properties: { category: { enum: string[] } } };
  return properties.category.enum;
}

test("the listing shows the repository's committed categories, whatever else is wrong in its factory.yaml, and the role's own", async () => {
  writeRole("naming", "categories_findings_additional:\n  wording: Unclear text.\n");
  const directory = repository("misspelt_key: 1\nmerge_batch: none\ncategories_findings:\n  style: Code reads badly.\n");
  writeFileSync(join(directory, "factory.yaml"), "categories_findings:\n  uncommitted: Not yet.\n");

  expect(await listedCategories(await serve(directory, "naming"))).toEqual(["style", "wording"]);
});

test.each([
  ["a repository without the key", () => repository("gates: []\n")],
  ["a repository without a factory.yaml", () => repository()],
  ["a wrong value of the key", () => repository("categories_findings: {}\n")],
  ["a folder without git", () => base],
  ["a session without a folder", () => undefined],
])("the listing shows the defaults for %s", async (_, folder) => {
  expect(await listedCategories(await serve(folder()))).toEqual(DEFAULT_NAMES);
});

test("a call stores the finding with the chat's session, commit and role in the log of the primary checkout, also from a worktree", async () => {
  const directory = repository();
  const worktree = join(base, "worktree-of-app");
  git(directory, "worktree", "add", "-q", "-b", "work", worktree);
  git(worktree, "commit", "-q", "--allow-empty", "-m", "work");

  const answer = await (await serve(worktree)).callTool("report_finding", { ...REPORT, session: "made up" });

  expect(answer.isError).toBe(false);
  const source = { session: TEST_SESSION as string, commit: git(worktree, "rev-parse", "HEAD") };
  expect(await readReportedFindings("app")).toMatchObject([{ ...REPORT, ...source, by: "plain" }]);
});

test("a stored and a counted report wake the explainer with the chat's folder, a dismissed one does not", async () => {
  const directory = repository();
  const server = await serve(directory);
  await server.callTool("report_finding", REPORT);
  await server.callTool("report_finding", REPORT);
  expect(wokenFolders).toEqual([directory, directory]);

  await dismissFindings([{ exploration: "app/explorations/reported", id: "finding-1" }], "unwanted", "user");
  await server.callTool("report_finding", REPORT);
  expect(wokenFolders).toHaveLength(2);
});

test("a wake that fails or never ends leaves the answer unchanged", async () => {
  const directory = repository();
  const report = async (wake: FindingToolsOptions["wakeExplainer"], title: string) =>
    (await serve(directory, "plain", wake)).callTool("report_finding", { ...REPORT, title, evidence: [{ file: `${title}.ts`, line: 1 }] });
  const answer = await report(recordWake, "one");

  const savedCli = process.env.AGENT_FACTORY_CLI;
  process.env.AGENT_FACTORY_CLI = join(base, "missing");
  const warn = spyOn(console, "warn").mockImplementation(() => {});
  try {
    expect(await report(wakeExplainer, "two")).toEqual({ ...answer, text: answer.text.replace("finding-1", "finding-2") });
    expect(warn).toHaveBeenCalledTimes(1);
  } finally {
    warn.mockRestore();
    if (savedCli === undefined) delete process.env.AGENT_FACTORY_CLI;
    else process.env.AGENT_FACTORY_CLI = savedCli;
  }
  const neverEnds = () => new Promise<void>(() => {});
  expect(await report(neverEnds, "three")).toEqual({ ...answer, text: answer.text.replace("finding-1", "finding-3") });
});

test("a folder without git stores under its own name, without a commit", async () => {
  const folder = join(base, "notes");
  mkdirSync(folder);

  expect((await (await serve(folder)).callTool("report_finding", REPORT)).isError).toBe(false);
  expect(await readReportedFindings("notes")).toMatchObject([{ title: REPORT.title, commit: "" }]);
});

test("a wrong category is refused with the allowed names", async () => {
  const answer = await (await serve(repository())).callTool("report_finding", { ...REPORT, category: "friction" });
  expect(answer).toMatchObject({ isError: true, text: expect.stringContaining(DEFAULT_NAMES.join(", ")) });
});

test("a category the thread was listed is taken after the repository changed its categories and genai-host restarted", async () => {
  const directory = repository("categories_findings:\n  style: Code reads badly.\n");
  await (await serve(directory)).listTools();
  commitFactoryYaml(directory, "categories_findings:\n  speed: Slow.\n");

  const restarted = await serve(directory);
  expect((await restarted.callTool("report_finding", { ...REPORT, category: "style" })).isError).toBe(false);
});

test("a session without a folder is refused", async () => {
  const answer = await (await serve(undefined)).callTool("report_finding", REPORT);
  expect(answer).toMatchObject({ isError: true, text: expect.stringContaining("no folder") });
});
