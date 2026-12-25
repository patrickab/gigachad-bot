// Tests `runRole` with and without `RoleRunInput.places` (contract `places`, section "`runRole`") against the fake
// engine: the role passed is the role layer between a temp global file and a project file committed in a temp git
// repository. Tool servers are object literals of the `ToolServer` type that record what they issue.
// The Pi extras of a place are tested on the Pi engine with the fake Pi, since the engine refuses what is not completed.
import { afterAll, describe, expect, spyOn, test } from "bun:test";
import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join, normalize, relative } from "node:path";
import { connectPi } from "../../src/pi";
import { stopService } from "../../src/pi/client";
import { sessionLaunchPaths } from "../../src/pi/launch";
import { runRole, type HarnessId, type ModelId, type PiExtras, type Role } from "../../src/index";
import type { ToolGrant, ToolServer } from "../../src/tools/types";
import { FakeEngine, fakeHarness } from "../support/fakeEngine";
import { FAKE_PI_MODEL, fakePiNativeCommand } from "../support/fakePi";
import {
  git,
  removeTemporaryDirectories,
  temporaryDirectory as createTemporaryDirectory,
  writeText,
} from "../support/gitRepository";
import { startQuietService } from "../support/quietService";

const PI = "pi" as HarnessId;
const CODEX = "codex" as HarnessId;
const PLACE_FILE = ".agents/place.md";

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

afterAll(removeTemporaryDirectories);

const temporaryDirectory = () => createTemporaryDirectory("run-role-places");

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

test("a global file's `~` and relative extensions and its agentDirCopies reach the Pi engine completed", async () => {
  const root = await temporaryDirectory();
  const [agentDir, stateDir, placeDirectory] = [join(root, "agent"), join(root, "state"), join(root, "places")];
  const homeExtension = join(root, "home-extension.ts");
  const relativeExtension = join(placeDirectory, "extensions", "relative.ts");
  const globalFile = join(placeDirectory, "place.md");
  const placeLines = [
    "---",
    "harness:",
    "  pi-bare:",
    `    extensions: ["~/${relative(homedir(), homeExtension)}", extensions/relative.ts]`,
    "    agentDirCopies: [prune]",
    "---",
    "",
  ];
  await Promise.all([
    writeText(homeExtension, "export default () => {};\n"),
    writeText(relativeExtension, "export default () => {};\n"),
    writeText(join(agentDir, "prune", "settings.json"), '{"enabled":true}'),
    writeText(globalFile, placeLines.join("\n")),
  ]);
  const savedAgentDir = process.env.PI_CODING_AGENT_DIR;
  process.env.PI_CODING_AGENT_DIR = agentDir;
  await startQuietService({ agentDir, stateDir });
  const engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
  try {
    const createSession = spyOn(engine, "createSession");

    const { session, handoff } = await runRole(engine, { ...role, serverTools: {} }, {
      workspace: root,
      task: "t",
      harness: "pi-bare" as HarnessId,
      model: `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId,
      places: { globalFile },
    });
    await handoff;

    const extras = createSession.mock.calls[0]![0].agent.extras as PiExtras;
    expect(extras.extensions.map((path) => normalize(path))).toEqual([homeExtension, relativeExtension]);
    expect(extras).not.toHaveProperty("agentDirCopies");
    expect(extras.agentDirFiles).toEqual({ "prune/settings.json": '{"enabled":true}' });
    const sessionAgentDir = sessionLaunchPaths(stateDir, session.id).agentDir;
    expect(await readFile(join(sessionAgentDir, "prune", "settings.json"), "utf8")).toBe('{"enabled":true}');
  } finally {
    if (savedAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
    else process.env.PI_CODING_AGENT_DIR = savedAgentDir;
    await engine.close();
    await stopService(stateDir);
  }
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
