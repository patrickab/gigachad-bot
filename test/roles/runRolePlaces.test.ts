// Tests `runRole` with and without `RoleRunInput.places` (contract `places`, section "`runRole`") against the fake
// engine: the role passed is the role layer between a temp global file and a project file committed in a temp git
// repository. Tool servers are object literals of the `ToolServer` type that record what they issue.
import { afterAll, describe, expect, test } from "bun:test";
import { mkdir, mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { runRole, type HarnessId, type ModelId, type Role } from "../../src/index";
import type { ToolGrant, ToolServer } from "../../src/tools/types";
import { FakeEngine, fakeHarness } from "../support/fakeEngine";

const PI = "pi" as HarnessId;
const CODEX = "codex" as HarnessId;
const PLACE_FILE = ".agents/place.md";
const GIT_ENVIRONMENT = { ...process.env, GIT_CONFIG_GLOBAL: "/dev/null", GIT_CONFIG_NOSYSTEM: "1" };
const IDENTITY = ["-c", "user.name=Test", "-c", "user.email=test@example.com"];

const role: Role<string> = {
  name: "coder",
  path: "/roles/coder.role.md",
  defaults: { harness: PI, model: "role-model" as ModelId, thinking: "high" },
  hasHandoff: false,
  systemPrompt: "You write code.",
  tools: ["edit"],
  mcpServers: [],
  skills: [],
  contextFiles: [],
  handoffSchema: null,
  harnessExtras: {},
  serverTools: { memory: ["recall"] },
};

const temporaryDirectories: string[] = [];

afterAll(async () => {
  await Promise.all(temporaryDirectories.map((directory) => rm(directory, { recursive: true, force: true })));
});

async function temporaryDirectory(): Promise<string> {
  const directory = await realpath(await mkdtemp(join(tmpdir(), "run-role-places-")));
  temporaryDirectories.push(directory);
  return directory;
}

async function writeText(path: string, text: string): Promise<void> {
  await mkdir(dirname(path), { recursive: true });
  await writeFile(path, text);
}

function git(directory: string, ...args: string[]): void {
  const result = Bun.spawnSync(["git", "-C", directory, ...IDENTITY, ...args], { env: GIT_ENVIRONMENT });
  if (result.exitCode !== 0) throw new Error(`git ${args.join(" ")} failed: ${result.stderr.toString()}`);
}

/** A temp repository whose default branch commits `placeText` as its root place file. */
async function repositoryCommitting(placeText: string): Promise<string> {
  const repository = await temporaryDirectory();
  git(repository, "init", "--quiet", "-b", "main");
  await writeText(join(repository, PLACE_FILE), placeText);
  git(repository, "add", "--", PLACE_FILE);
  git(repository, "commit", "--quiet", "-m", "place");
  return repository;
}

/** A `ToolServer` that records the tools of every grant it issues. */
function recordingToolServer(name: string): ToolServer & { issuedTools: (readonly string[])[] } {
  const issuedTools: (readonly string[])[] = [];
  return {
    name,
    url: `http://127.0.0.1:1/${name}`,
    issuedTools,
    issue({ tools }): ToolGrant {
      issuedTools.push(tools);
      return {
        mcpServer: { name, url: `http://127.0.0.1:1/${name}/mcp` },
        bind: async () => {},
        revoke: async () => {},
      };
    },
    revoke: async () => {},
    wake: async () => {},
    status: () => {},
    notice: () => {},
    close: async () => {},
  };
}

function newEngine(): FakeEngine {
  return new FakeEngine([fakeHarness(PI), fakeHarness(CODEX)]);
}

describe("runRole with places", () => {
  test("creates the session from the role between the global and project layers, run values winning over deviations", async () => {
    const globalDirectory = await temporaryDirectory();
    const globalFile = join(globalDirectory, "place.md");
    await writeText(globalFile, ["---", "tools: [read]", "serverTools: { memory: [store] }", "---", ""].join("\n"));
    const workspace = await repositoryCommitting(["---", "tools: [grep]", "---", "Project prompt."].join("\n"));
    const engine = newEngine();
    const memory = recordingToolServer("memory");

    await runRole(engine, role, {
      workspace,
      task: "t",
      harness: CODEX,
      model: "run-model" as ModelId,
      thinking: "low",
      toolServers: [memory],
      places: {
        globalFile,
        deviations: { harness: PI, model: "deviation-model" as ModelId, thinking: "max", tools: ["ls"] },
      },
    });

    const [session] = engine.createSessionCalls;
    expect(session).toMatchObject({ harness: CODEX, model: "run-model", thinking: "low" });
    expect(session!.agent.tools).toEqual(["read", "edit", "grep", "ls"]);
    expect(session!.agent.systemPrompt).toBe("Project prompt.");
    expect(memory.issuedTools).toEqual([["store", "recall"]]);
  });
});

describe("runRole without places", () => {
  test("reads no project file even when the workspace's repository commits one", async () => {
    const workspace = await repositoryCommitting(["---", "tools: [nope]", "unknownField: 1", "---", "Ignored."].join("\n"));
    const engine = newEngine();
    const memory = recordingToolServer("memory");

    await runRole(engine, role, { workspace, task: "t", toolServers: [memory] });

    const [session] = engine.createSessionCalls;
    expect(session).toMatchObject({ harness: PI, model: "role-model", thinking: "high" });
    expect(session!.agent).toEqual({
      systemPrompt: "You write code.",
      tools: ["edit"],
      mcpServers: [{ name: "memory", url: "http://127.0.0.1:1/memory/mcp" }],
      skills: [],
      contextFiles: [],
    });
    expect(memory.issuedTools).toEqual([["recall"]]);
  });
});
