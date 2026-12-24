/**
 * gigachad's role files (`roles/*.role.md`, harness-bridge's place format, contract places), read through harness-bridge
 * only: each loads; `coding` reaches genai-host's gateway and alone remembers; `supervisor` and every `workbench-<kind>`
 * include `coding` and differ from it exactly by their stated differences (so inherit its Pi codemode switch), resolved
 * over a fixture global place file (never the user's) that lists agent-factory's Pi extension, as the real one does.
 */
import { afterAll, describe, expect, test } from "bun:test";
import { access, mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { loadRole, resolvePlace, type HarnessId, type Json, type ResolvedPlace } from "harness-bridge";
import { GATEWAY_EXTENSION } from "../src/gateway/extension.ts";

const ROLES_DIR = resolve(import.meta.dir, "../../roles");
const CODING_ROLE = join(ROLES_DIR, "coding.role.md");
const PI_HARNESS = "pi-bare";
const WORKBENCH_PROMPTS_DIR = resolve(import.meta.dir, "../../templates/workbench");
const WORKBENCH_KINDS = ["latex", "markdown", "notebook", "pdf", "canvas"];
// Tool words of omp, the harness the prompts were first written for; Pi has no such tools.
const OMP_TOOL_WORDS = ["glob", "`cp`", "shell (", ".omp/", "sed", "perl"];
// Only coding remembers: the roles including coding hide these.
const USER_MEMORY_TOOLS = ["memory_tree", "memory_read", "memory_remember", "memory_edit"];
// Only coding works in a workspace of its own, which these review, merge and open again.
const WORKSPACE_TOOLS = ["review_fix_merge", "merge_now", "hold_merge", "resume_merge", "request_worktree"];
const USER_MEMORY_EXTENSION = resolve(import.meta.dir, "../extensions/user-memory.ts");
const FACTORY_TOOLS = ["factory", "brainstorm"];
const FACTORY_EXTENSION = "~/.pi/agent/factory/releases/current/src/pi/index.ts";
const GLOBAL_PLACE_FILE = `---\nharness:\n  ${PI_HARNESS}:\n    extensions:\n      - ${FACTORY_EXTENSION}\n---\n`;

type PiExtras = { [key: string]: Json; extensions: string[] };

/** A Pi extension entry as a path: `~` to home, relative to the roles folder (every relative entry is a role's). */
function extensionPath(entry: string): string {
  return entry.startsWith("~/") ? join(homedir(), entry.slice(2)) : resolve(ROLES_DIR, entry);
}

function piExtensionPaths(extras: Json | undefined): string[] {
  return (extras as PiExtras).extensions.map(extensionPath);
}

/** The role's own lists, as `loadRole` reads them. */
async function piExtensionsOfRole(roleFile: string): Promise<string[]> {
  return piExtensionPaths((await loadRole(roleFile)).harnessExtras[PI_HARNESS]);
}

const roleFiles = (await readdir(ROLES_DIR)).filter((name) => name.endsWith(".role.md"));

const temporaryDirectories: string[] = [];
afterAll(() => Promise.all(temporaryDirectories.map((path) => rm(path, { recursive: true, force: true }))));

/** A workspace outside any repository and the fixture global place file, removed after the file's tests. */
async function placeFixture(): Promise<{ workspace: string; globalFile: string }> {
  const workspace = await mkdtemp(join(tmpdir(), "role-workspace-"));
  temporaryDirectories.push(workspace);
  const globalFile = join(workspace, "global-place.md");
  await writeFile(globalFile, GLOBAL_PLACE_FILE);
  return { workspace, globalFile };
}

/** Role `roleName` on pi-bare over the fixture global place file, no project place file. */
async function resolveRole(roleName: string): Promise<ResolvedPlace> {
  const { workspace, globalFile } = await placeFixture();
  const deviations = { role: join(ROLES_DIR, `${roleName}.role.md`), harness: PI_HARNESS as HarnessId };
  return resolvePlace(workspace, deviations, { globalFile, project: false });
}

/** What a resolved role amounts to, without its provenance, layers and version. */
function setupOf(place: ResolvedPlace) {
  const { harness, model, thinking, definition, serverTools } = place;
  return { harness, model, thinking, definition, serverTools };
}

/** Coding's setup without the workspace tools, the user memory tools and prompt extension, as every role including coding hides them. */
function withoutCodingOnly(coding: ResolvedPlace) {
  const setup = setupOf(coding);
  const piExtras = setup.definition.extras as PiExtras;
  const extensions = piExtras.extensions.filter((entry) => extensionPath(entry) !== USER_MEMORY_EXTENSION);
  const gigachadTools = setup.serverTools.gigachad!.filter((tool) => ![...USER_MEMORY_TOOLS, ...WORKSPACE_TOOLS].includes(tool));
  return {
    ...setup,
    definition: { ...setup.definition, extras: { ...piExtras, extensions } },
    serverTools: { ...setup.serverTools, gigachad: gigachadTools },
  };
}

describe("role files", () => {
  test("the roles folder holds role files", () => {
    expect(roleFiles).toContain("coding.role.md");
  });

  test.each(roleFiles)("%s loads without RoleError", async (fileName) => {
    await expect(loadRole(join(ROLES_DIR, fileName))).resolves.toBeDefined();
  });

  test.each(roleFiles.filter((fileName) => fileName !== "coding.role.md"))("%s includes coding", async (fileName) => {
    const { layers } = await resolveRole(fileName.replace(".role.md", ""));
    const roleFilesRead = layers.filter((layer) => layer.place === "role").map((layer) => layer.path);
    expect(roleFilesRead).toEqual([CODING_ROLE, join(ROLES_DIR, fileName)]);
  });

  test("coding loads genai-host's gateway-provider extension on its Pi harness", async () => {
    const role = await loadRole(CODING_ROLE);
    expect(role.defaults.harness as string).toBe(PI_HARNESS);
    expect(await piExtensionsOfRole(CODING_ROLE)).toContain(GATEWAY_EXTENSION);
  });

  test.each(["coding", "supervisor"])("%s turns on Pi's codemode on its Pi harness", async (roleName) => {
    const { definition } = await resolveRole(roleName);
    expect((definition.extras as PiExtras).codemode).toBe(true);
  });

  test("coding drives its browser through gigachad's browser tool, not an MCP server of its own", async () => {
    const role = await loadRole(CODING_ROLE);
    expect(role.serverTools.gigachad).toContain("browser");
    expect(role.mcpServers).toEqual([]);
  });

  test("coding lists the user memory tools and the user memory prompt extension", async () => {
    const role = await loadRole(CODING_ROLE);
    expect(role.serverTools.gigachad).toEqual(expect.arrayContaining(USER_MEMORY_TOOLS));
    expect(await piExtensionsOfRole(CODING_ROLE)).toContain(USER_MEMORY_EXTENSION);
  });

  test.each(roleFiles)("%s lists request_worktree only when it is coding", async (fileName) => {
    const { serverTools } = await resolveRole(fileName.replace(".role.md", ""));
    expect(serverTools.gigachad!.includes("request_worktree")).toBe(fileName === "coding.role.md");
  });

  test("supervisor is coding with the factory MCP tools, without coding's own tools and agent-factory's Pi extension", async () => {
    const coding = withoutCodingOnly(await resolveRole("coding"));
    const codingExtras = coding.definition.extras as PiExtras;
    expect(codingExtras.extensions).toContain(FACTORY_EXTENSION);

    const extensions = codingExtras.extensions.filter((entry) => entry !== FACTORY_EXTENSION);
    const expected = {
      ...coding,
      definition: { ...coding.definition, extras: { ...codingExtras, extensions } },
      serverTools: { ...coding.serverTools, factory: FACTORY_TOOLS },
    };
    expect(setupOf(await resolveRole("supervisor"))).toEqual(expected);
  });

  test.each(WORKBENCH_KINDS)("workbench-%s is coding plus its kind's prompt, without coding's own tools", async (kind) => {
    const coding = withoutCodingOnly(await resolveRole("coding"));
    const kindPrompt = join(WORKBENCH_PROMPTS_DIR, `${kind}.md`);
    await access(kindPrompt);

    const contextFiles = [...coding.definition.contextFiles, { path: kindPrompt }];
    const expected = { ...coding, definition: { ...coding.definition, contextFiles } };
    expect(setupOf(await resolveRole(`workbench-${kind}`))).toEqual(expected);
  });

  test.each(WORKBENCH_KINDS)("workbench-%s and its prompt hold no placeholder and no omp tool words", async (kind) => {
    const roleText = await readFile(join(ROLES_DIR, `workbench-${kind}.role.md`), "utf8");
    const promptText = await readFile(join(WORKBENCH_PROMPTS_DIR, `${kind}.md`), "utf8");
    for (const text of [roleText, promptText]) {
      expect(text).not.toContain("{{");
      for (const word of OMP_TOOL_WORDS) expect(text).not.toContain(word);
    }
  });

  test("the latex prompt reads the template sets from the lead line", async () => {
    const promptText = await readFile(join(WORKBENCH_PROMPTS_DIR, "latex.md"), "utf8");
    expect(promptText).toContain("`Templates: <absolute path>`");
  });
});
