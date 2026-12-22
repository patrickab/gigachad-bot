/**
 * `placeSetup` turns a resolved place's `agentDirCopies` into `agentDirFiles` read from the user's Pi agent dir
 * (`PI_CODING_AGENT_DIR`, contract pi-agent-dir-copies): files, directories recursively, missing paths skipped.
 */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdir, mkdtemp, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { placeSetup, resolveThreadPlace } from "../src/engine/roleDefinition.ts";

const savedAgentDir = process.env.PI_CODING_AGENT_DIR;
let scratch: string;
let agentDir: string;
let rolesDir: string;
let workspace: string;

beforeEach(async () => {
  scratch = await mkdtemp(join(tmpdir(), "role-agent-dir-copies-"));
  agentDir = join(scratch, "agent");
  rolesDir = join(scratch, "roles");
  workspace = join(scratch, "workspace");
  await Promise.all([mkdir(agentDir), mkdir(rolesDir), mkdir(workspace)]);
  process.env.PI_CODING_AGENT_DIR = agentDir;
});

afterEach(async () => {
  if (savedAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
  else process.env.PI_CODING_AGENT_DIR = savedAgentDir;
  await rm(scratch, { recursive: true, force: true });
});

/** Writes role `copier` whose pi-bare block holds `piBlock` (YAML lines indented under it). */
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
