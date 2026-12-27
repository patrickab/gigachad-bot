/**
 * gigachad's role files (`roles/*.role.md`, harness-bridge's place format, contract places), read through harness-bridge
 * only: the base role `thread` reaches genai-host's gateway; `coding`, `supervisor` and every `workbench-<kind>` include
 * it and differ from it exactly by what they add (`coding` alone works in a workspace and remembers), resolved over a
 * fixture global place file (never the user's) that lists agent-factory's Pi extension, as the real one does.
 */
import { afterAll, describe, expect, test } from "bun:test";
import { access, mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { dirname, join, relative, resolve } from "node:path";
import { loadRole, resolvePlace, type HarnessId, type Json, type ResolvedPlace } from "harness-bridge";
import { GATEWAY_EXTENSION } from "../src/gateway/extension.ts";

const ROLES_DIR = resolve(import.meta.dir, "../../roles");
const BASE_ROLE = join(ROLES_DIR, "thread.role.md");
const CODING_ROLE = join(ROLES_DIR, "coding.role.md");
const PI_HARNESS = "pi-bare";
const WORKBENCH_PROMPTS_DIR = resolve(import.meta.dir, "../../templates/workbench");
const LATEX_GUIDE = resolve(import.meta.dir, "../../skills/gigachad-latex/SKILL.md");
const WORKBENCH_KINDS = ["latex", "markdown", "notebook", "pdf", "canvas"];
// Only coding reports what it notices.
const FINDING_TOOL = "report_finding";
// Only coding remembers.
const USER_MEMORY_TOOLS = ["memory_tree", "memory_read", "memory_remember", "memory_edit"];
// Only coding works in a workspace of its own, which these review, merge and open again.
const WORKSPACE_TOOLS = ["review_fix_merge", "report_fixes", "merge_now", "hold_merge", "resume_merge", "request_worktree"];
const USER_MEMORY_EXTENSION = resolve(import.meta.dir, "../extensions/user-memory.ts");
const ZETTELKASTEN_EXTENSION = resolve(import.meta.dir, "../extensions/zettelkasten.ts");
// Only threads started in the app's composer, which are coding ones, write notes for the user.
const ZETTELKASTEN_TOOLS = ["zettelkasten_search", "zettelkasten_write"];
const CODING_ONLY_TOOLS = [...WORKSPACE_TOOLS, ...USER_MEMORY_TOOLS, ...ZETTELKASTEN_TOOLS, FINDING_TOOL];
const FACTORY_TOOLS = ["factory", "brainstorm", "factory_message"];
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
const threadRoleFiles = roleFiles.filter((fileName) => join(ROLES_DIR, fileName) !== BASE_ROLE);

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
  const { harness, model, thinking, worktree, definition, serverTools } = place;
  return { harness, model, thinking, worktree, definition, serverTools };
}

describe("role files", () => {
  test.each(threadRoleFiles)("%s includes the base role", async (fileName) => {
    const { layers } = await resolveRole(fileName.replace(".role.md", ""));
    const roleFilesRead = layers.filter((layer) => layer.place === "role").map((layer) => layer.path);
    expect(roleFilesRead).toEqual([BASE_ROLE, join(ROLES_DIR, fileName)]);
  });

  test("coding loads genai-host's gateway-provider extension on its Pi harness", async () => {
    const role = await loadRole(CODING_ROLE);
    expect(role.defaults.harness as string).toBe(PI_HARNESS);
    expect(await piExtensionsOfRole(CODING_ROLE)).toContain(GATEWAY_EXTENSION);
  });

  test("coding turns on Pi's codemode on its Pi harness", async () => {
    const { definition } = await resolveRole("coding");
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

  test("Supervisor and the workbench roles lack the workspace, memory, zettelkasten and finding tools and the user memory extension without a hide list for them, and coding has them", async () => {
    const rolesWithCodingOnlyItems: string[] = [];
    for (const fileName of threadRoleFiles) {
      const { serverTools, definition, provenance } = await resolveRole(fileName.replace(".role.md", ""));
      const extensions = piExtensionPaths(definition.extras);
      const tools = serverTools.gigachad!.filter((tool) => CODING_ONLY_TOOLS.includes(tool));
      const hasCodingOnlyItem = tools.length > 0 || extensions.includes(USER_MEMORY_EXTENSION) || extensions.includes(ZETTELKASTEN_EXTENSION);
      if (hasCodingOnlyItem) rolesWithCodingOnlyItems.push(fileName);

      const itemsHiddenFromRoles = provenance.filter((entry) => entry.hiddenBy !== undefined && entry.from.place === "role");
      expect(itemsHiddenFromRoles).toEqual([]);
    }
    expect(rolesWithCodingOnlyItems).toEqual(["coding.role.md"]);
  });

  test("coding is the base role plus its workspace, the LaTeX guide, the workspace, memory, zettelkasten and finding tools and the user memory and zettelkasten extensions", async () => {
    const base = setupOf(await resolveRole("thread"));
    const baseExtras = base.definition.extras as PiExtras;
    const extensions = [...baseExtras.extensions, relative(ROLES_DIR, USER_MEMORY_EXTENSION), relative(ROLES_DIR, ZETTELKASTEN_EXTENSION)];
    const expected = {
      ...base,
      worktree: true,
      definition: { ...base.definition, skills: [...base.definition.skills, { name: "gigachad-latex", path: dirname(LATEX_GUIDE) }], extras: { ...baseExtras, extensions } },
      serverTools: { ...base.serverTools, gigachad: [...base.serverTools.gigachad!, ...CODING_ONLY_TOOLS] },
    };
    expect(setupOf(await resolveRole("coding"))).toEqual(expected);
  });

  test("supervisor is the base role with the factory MCP tools, without agent-factory's Pi extension", async () => {
    const base = setupOf(await resolveRole("thread"));
    const baseExtras = base.definition.extras as PiExtras;
    expect(baseExtras.extensions).toContain(FACTORY_EXTENSION);

    const extensions = baseExtras.extensions.filter((entry) => entry !== FACTORY_EXTENSION);
    const expected = {
      ...base,
      definition: { ...base.definition, extras: { ...baseExtras, extensions } },
      serverTools: { ...base.serverTools, factory: FACTORY_TOOLS },
    };
    expect(setupOf(await resolveRole("supervisor"))).toEqual(expected);
  });

  test.each(WORKBENCH_KINDS)("workbench-%s is the base role plus its kind's prompt", async (kind) => {
    const base = setupOf(await resolveRole("thread"));
    const kindPrompt = join(WORKBENCH_PROMPTS_DIR, `${kind}.md`);
    await access(kindPrompt);

    // LaTeX has the guide every coding thread can read, here from the start
    const guides = kind === "latex" ? [{ path: LATEX_GUIDE }] : [];
    const contextFiles = [...base.definition.contextFiles, ...guides, { path: kindPrompt }];
    const expected = { ...base, definition: { ...base.definition, contextFiles } };
    expect(setupOf(await resolveRole(`workbench-${kind}`))).toEqual(expected);
  });

  test("the latex prompt reads the template sets from the lead line", async () => {
    const promptText = await readFile(join(WORKBENCH_PROMPTS_DIR, "latex.md"), "utf8");
    expect(promptText).toContain("`Templates: <absolute path>`");
  });
});
