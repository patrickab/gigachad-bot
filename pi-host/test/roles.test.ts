/**
 * gigachad's role files (`roles/*.role.md`, contract role-files): each loads, `coding` reaches pi-host's gateway, and
 * every `workbench-<kind>` role mirrors `coding` plus its kind's prompt (the role format has no include).
 */
import { describe, expect, test } from "bun:test";
import { access, readdir, readFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { loadRole } from "harness-bridge";
import { GATEWAY_EXTENSION } from "../src/gateway/extension.ts";

const ROLES_DIR = resolve(import.meta.dir, "../../roles");
const PI_HARNESS = "pi-bare";
const WORKBENCH_PROMPTS_DIR = resolve(import.meta.dir, "../../templates/workbench");
const WORKBENCH_KINDS = ["latex", "markdown", "notebook", "pdf", "canvas"];
// Tool words of omp, the harness the prompts were first written for; Pi has no such tools.
const OMP_TOOL_WORDS = ["glob", "`cp`", "shell (", ".omp/", "sed", "perl"];

const roleFiles = (await readdir(ROLES_DIR)).filter((name) => name.endsWith(".role.md"));

describe("role files", () => {
  test("the roles folder holds role files", () => {
    expect(roleFiles).toContain("coding.role.md");
  });

  test.each(roleFiles)("%s loads without RoleError", async (fileName) => {
    await expect(loadRole(join(ROLES_DIR, fileName))).resolves.toBeDefined();
  });

  test("coding loads pi-host's gateway-provider extension on its Pi harness", async () => {
    const role = await loadRole(join(ROLES_DIR, "coding.role.md"));
    const piExtras = role.harnessExtras[PI_HARNESS] as { extensions: string[] };
    // Relative extension paths resolve against the role file's folder, as the engine bridge resolves them.
    const extensionPaths = piExtras.extensions.map((path) => resolve(dirname(role.path), path));
    expect(role.defaults.harness as string).toBe(PI_HARNESS);
    expect(extensionPaths).toContain(GATEWAY_EXTENSION);
  });

  test.each(WORKBENCH_KINDS)("workbench-%s is role coding plus its kind's prompt", async (kind) => {
    const coding = await loadRole(join(ROLES_DIR, "coding.role.md"));
    const workbench = await loadRole(join(ROLES_DIR, `workbench-${kind}.role.md`));
    const kindPrompt = join(WORKBENCH_PROMPTS_DIR, `${kind}.md`);
    await access(kindPrompt);

    expect(workbench.name).toBe(`workbench-${kind}`);
    expect(workbench.defaults).toEqual(coding.defaults);
    expect(workbench.tools).toEqual(coding.tools);
    expect(workbench.skills).toEqual(coding.skills);
    expect(workbench.harnessExtras[PI_HARNESS]).toEqual(coding.harnessExtras[PI_HARNESS]);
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

  test("the latex prompt reads the template sets from the lead line", async () => {
    const promptText = await readFile(join(WORKBENCH_PROMPTS_DIR, "latex.md"), "utf8");
    expect(promptText).toContain("`Templates: <absolute path>`");
  });
});
