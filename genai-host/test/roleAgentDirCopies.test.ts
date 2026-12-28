/** A role's `agentDirCopies`, read from the user's Pi agent dir: files, folders recursively, missing paths skipped. */
import { beforeEach, expect, test } from "bun:test";
import { mkdir, symlink, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { placeSetup, resolveThreadPlace } from "../src/engine/roleDefinition.ts";
import { setEnvironment, temporaryFolder } from "./support/fixtures.ts";

let scratch: string;
let agentDir: string;
let rolesDir: string;
let workspace: string;

beforeEach(async () => {
  scratch = temporaryFolder();
  agentDir = join(scratch, "agent");
  rolesDir = join(scratch, "roles");
  workspace = join(scratch, "workspace");
  await Promise.all([mkdir(agentDir), mkdir(rolesDir), mkdir(workspace)]);
  setEnvironment("PI_CODING_AGENT_DIR", agentDir);
});

/** `piBlock`: YAML lines indented under the role's pi-bare block. */
async function writeRole(piBlock: string[]): Promise<void> {
  const lines = ["---", "name: copier", "defaults:", "  harness: pi-bare", "  model: anthropic/test", "harness:", "  pi-bare:"];
  await writeFile(join(rolesDir, "copier.role.md"), [...lines, ...piBlock.map((line) => `    ${line}`), "---", ""].join("\n"));
}

async function sentExtras(): Promise<Record<string, unknown>> {
  const place = await resolveThreadPlace(workspace, "copier", {}, { rolesDirectory: rolesDir, globalPlaceFile: null });
  const { agent } = await placeSetup(place);
  return agent.extras as Record<string, unknown>;
}

test("listed files and directories become agentDirFiles; missing paths are skipped", async () => {
  await writeFile(join(agentDir, "ratios.json"), '{"a":1}');
  await mkdir(join(agentDir, "prune", "nested", "empty"), { recursive: true });
  await writeFile(join(agentDir, "prune", "settings.json"), "top");
  await writeFile(join(agentDir, "prune", "nested", "deep.txt"), "deep");
  await symlink(join(agentDir, "ratios.json"), join(agentDir, "prune", "link.json"));
  await writeRole(["agentDirCopies: [ratios.json, prune, missing]", "agentDirEntries: [factory]"]);

  const extras = await sentExtras();

  expect(extras.agentDirFiles).toEqual({
    "ratios.json": '{"a":1}',
    "prune/settings.json": "top",
    "prune/nested/deep.txt": "deep",
  });
  expect(extras).not.toHaveProperty("agentDirCopies");
  expect(extras.agentDirEntries).toEqual(["factory"]);
});

test("a block without agentDirCopies sends no agentDirFiles", async () => {
  await writeRole(["agentDirEntries: [factory]"]);

  const extras = await sentExtras();

  expect(extras).toEqual({ agentDirEntries: ["factory"] });
});
