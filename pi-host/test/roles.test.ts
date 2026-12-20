/** gigachad's role files (`roles/*.role.md`, contract role-files): each loads, and `coding` reaches pi-host's gateway. */
import { describe, expect, test } from "bun:test";
import { readdir } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { loadRole } from "harness-bridge";
import { GATEWAY_EXTENSION } from "../src/host/local/index.ts";

const ROLES_DIR = resolve(import.meta.dir, "../../roles");
const PI_HARNESS = "pi-bare";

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
    // Relative extension paths resolve against the role file's folder, as pi-host resolves them.
    const extensionPaths = piExtras.extensions.map((path) => resolve(dirname(role.path), path));
    expect(role.defaults.harness as string).toBe(PI_HARNESS);
    expect(extensionPaths).toContain(GATEWAY_EXTENSION);
  });
});
