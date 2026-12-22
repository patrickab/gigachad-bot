/**
 * gigachad's role files (`roles/*.role.md`, contract role-files): each loads, `coding` reaches pi-host's gateway and
 * gives each harness its own instruction file through `roleSession`, and every `workbench-<kind>` role mirrors
 * `coding` plus its kind's prompt (the role format has no include), minus the user memory tools and the user memory
 * prompt extension only `coding` lists.
 */
import { afterAll, describe, expect, test } from "bun:test";
import { access, mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { loadRole, type Role } from "harness-bridge";
import type { ToolServer } from "harness-bridge/tools";
import { roleSession } from "../src/engine/roleDefinition.ts";
import { GATEWAY_EXTENSION } from "../src/gateway/extension.ts";

const ROLES_DIR = resolve(import.meta.dir, "../../roles");
const PI_HARNESS = "pi-bare";
const WORKBENCH_PROMPTS_DIR = resolve(import.meta.dir, "../../templates/workbench");
const WORKBENCH_KINDS = ["latex", "markdown", "notebook", "pdf", "canvas"];
// Tool words of omp, the harness the prompts were first written for; Pi has no such tools.
const OMP_TOOL_WORDS = ["glob", "`cp`", "shell (", ".omp/", "sed", "perl"];
// Only coding remembers: the roles that mirror coding's tools and extensions leave these out.
const USER_MEMORY_TOOLS = ["memory_tree", "memory_read", "memory_remember", "memory_edit"];
const USER_MEMORY_EXTENSION = resolve(import.meta.dir, "../extensions/user-memory.ts");

/** The Pi harness's extensions, resolved against the role file's folder as the engine bridge resolves them. */
function piExtensionPaths(role: Role): string[] {
  const piExtras = role.harnessExtras[PI_HARNESS] as { extensions: string[] };
  return piExtras.extensions.map((path) => resolve(dirname(role.path), path));
}

/** `harnessExtras` without the user memory prompt extension on the Pi harness. */
function withoutMemoryExtension(role: Role): Role["harnessExtras"] {
  const piExtras = role.harnessExtras[PI_HARNESS] as { extensions: string[] };
  const extensions = piExtras.extensions.filter((path) => resolve(dirname(role.path), path) !== USER_MEMORY_EXTENSION);
  return { ...role.harnessExtras, [PI_HARNESS]: { ...piExtras, extensions } };
}

/** `serverTools` without the user memory tools. */
function withoutMemoryTools(serverTools: Readonly<Record<string, readonly string[]>>): Record<string, string[]> {
  const entries = Object.entries(serverTools).map(([server, tools]) => [server, tools.filter((tool) => !USER_MEMORY_TOOLS.includes(tool))]);
  return Object.fromEntries(entries);
}

const roleFiles = (await readdir(ROLES_DIR)).filter((name) => name.endsWith(".role.md"));

const workspaces: string[] = [];
afterAll(() => Promise.all(workspaces.map((workspace) => rm(workspace, { recursive: true, force: true }))));

/** A temporary workspace holding an `AGENTS.md`, removed after the file's tests. */
async function workspaceWithGuide(): Promise<string> {
  const workspace = await mkdtemp(join(tmpdir(), "role-workspace-"));
  workspaces.push(workspace);
  await writeFile(join(workspace, "AGENTS.md"), "# Workspace guide\n");
  return workspace;
}

/** A tool server named like pi-host's whose grants hold a fixed MCP entry; nothing listens. */
function fakeToolServer(): ToolServer {
  const grant = { mcpServer: { name: "gigachad", url: "http://127.0.0.1:1/mcp" }, bind: async () => {}, revoke: async () => {} };
  return { name: "gigachad", url: "http://127.0.0.1:1", issue: () => grant, revoke: async () => {}, wake: async () => {}, status: () => {}, notice: () => {}, close: async () => {} };
}

describe("role files", () => {
  test("the roles folder holds role files", () => {
    expect(roleFiles).toContain("coding.role.md");
  });

  test.each(roleFiles)("%s loads without RoleError", async (fileName) => {
    await expect(loadRole(join(ROLES_DIR, fileName))).resolves.toBeDefined();
  });

  test("coding loads pi-host's gateway-provider extension on its Pi harness", async () => {
    const role = await loadRole(join(ROLES_DIR, "coding.role.md"));
    expect(role.defaults.harness as string).toBe(PI_HARNESS);
    expect(piExtensionPaths(role)).toContain(GATEWAY_EXTENSION);
  });

  test("coding drives its browser through gigachad's browser tool, not t3's server browser", async () => {
    const role = await loadRole(join(ROLES_DIR, "coding.role.md"));
    expect(role.serverTools.gigachad).toContain("browser");
    expect(role.mcpServers).toEqual([]);
  });

  test.each(roleFiles)("%s lists the user memory tools only when it is coding", async (fileName) => {
    const role = await loadRole(join(ROLES_DIR, fileName));
    const memoryTools = (role.serverTools.gigachad ?? []).filter((tool) => USER_MEMORY_TOOLS.includes(tool));
    expect(memoryTools).toEqual(role.name === "coding" ? USER_MEMORY_TOOLS : []);
  });

  test.each(roleFiles)("%s loads the user memory prompt extension only when it is coding", async (fileName) => {
    const role = await loadRole(join(ROLES_DIR, fileName));
    expect(piExtensionPaths(role).includes(USER_MEMORY_EXTENSION)).toBe(role.name === "coding");
  });

  test("supervisor adds the factory MCP tools to coding's and omits agent-factory's Pi extension", async () => {
    const coding = await loadRole(join(ROLES_DIR, "coding.role.md"));
    const supervisor = await loadRole(join(ROLES_DIR, "supervisor.role.md"));
    const factoryExtension = "~/.pi/agent/factory/releases/current/src/pi/index.ts";
    const extensionsOf = (role: typeof coding) => (role.harnessExtras[PI_HARNESS] as { extensions: string[] }).extensions;

    expect(supervisor.name).toBe("supervisor");
    expect(supervisor.serverTools.factory).toEqual(["factory", "brainstorm"]);
    expect(supervisor.serverTools.gigachad).toEqual(withoutMemoryTools(coding.serverTools).gigachad);
    expect(supervisor.tools).toEqual(["read", "bash", "edit", "write"]);
    expect(supervisor.defaults).toEqual(coding.defaults);
    expect(extensionsOf(coding)).toContain(factoryExtension);
    expect(extensionsOf(supervisor)).not.toContain(factoryExtension);
  });

  test.each(WORKBENCH_KINDS)("workbench-%s is role coding plus its kind's prompt", async (kind) => {
    const coding = await loadRole(join(ROLES_DIR, "coding.role.md"));
    const workbench = await loadRole(join(ROLES_DIR, `workbench-${kind}.role.md`));
    const kindPrompt = join(WORKBENCH_PROMPTS_DIR, `${kind}.md`);
    await access(kindPrompt);

    expect(workbench.name).toBe(`workbench-${kind}`);
    expect(workbench.defaults).toEqual(coding.defaults);
    expect(workbench.tools).toEqual(coding.tools);
    expect(workbench.serverTools).toEqual(withoutMemoryTools(coding.serverTools));
    expect(workbench.mcpServers).toEqual(coding.mcpServers);
    expect(workbench.skills).toEqual(coding.skills);
    expect(workbench.harnessExtras).toEqual(withoutMemoryExtension(coding));
    expect(workbench.harnessContextFiles).toEqual(coding.harnessContextFiles);
    expect(workbench.contextFiles).toEqual([...coding.contextFiles, { root: "role", path: kindPrompt }]);
  });

  test.each(WORKBENCH_KINDS)("workbench-%s and its prompt hold no placeholder and no omp tool words", async (kind) => {
    const roleText = await readFile(join(ROLES_DIR, `workbench-${kind}.role.md`), "utf8");
    const promptText = await readFile(join(WORKBENCH_PROMPTS_DIR, `${kind}.md`), "utf8");
    for (const text of [roleText, promptText]) {
      expect(text).not.toContain("{{");
      for (const word of OMP_TOOL_WORDS) expect(text).not.toContain(word);
    }
  });

  test.each([
    [PI_HARNESS, join(homedir(), ".pi/agent/AGENTS.md")],
    ["claude-bare", join(homedir(), ".claude/CLAUDE.md")],
  ])("coding on %s gets its own instruction file, then the workspace's AGENTS.md", async (harness, instructionFile) => {
    const workspace = await workspaceWithGuide();
    const { input } = await roleSession("coding", { workspace, harness }, ROLES_DIR, fakeToolServer());
    const { contextFiles } = input.agent as { contextFiles: { path: string }[] };
    expect(contextFiles).toEqual([{ path: instructionFile }, { path: join(workspace, "AGENTS.md") }]);
  });

  test("coding's Pi extras carry its agent-dir entries and settings keys, with absolute extensions", async () => {
    const workspace = await workspaceWithGuide();
    const savedAgentDir = process.env.PI_CODING_AGENT_DIR;
    // An empty agent dir: the copies must not read the user's real ~/.pi/agent
    const agentDir = await mkdtemp(join(tmpdir(), "role-agent-dir-"));
    workspaces.push(agentDir);
    process.env.PI_CODING_AGENT_DIR = agentDir;
    const { input } = await roleSession("coding", { workspace, harness: PI_HARNESS }, ROLES_DIR, fakeToolServer()).finally(() => {
      if (savedAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
      else process.env.PI_CODING_AGENT_DIR = savedAgentDir;
    });
    const { extras } = input.agent as { extras: { extensions: string[]; agentDirEntries: string[]; settingsKeys: string[] } };
    expect(extras.agentDirEntries).toEqual(["factory"]);
    expect(extras).toHaveProperty("agentDirFiles", expect.any(Object));
    expect(extras).not.toHaveProperty("agentDirCopies");
    expect(extras.settingsKeys).toEqual(["tinyModel"]);
    expect(extras.extensions).toContain(GATEWAY_EXTENSION);
    expect(extras.extensions.every((path) => path.startsWith("/"))).toBe(true);
  });

  test("the latex prompt reads the template sets from the lead line", async () => {
    const promptText = await readFile(join(WORKBENCH_PROMPTS_DIR, "latex.md"), "utf8");
    expect(promptText).toContain("`Templates: <absolute path>`");
  });
});
