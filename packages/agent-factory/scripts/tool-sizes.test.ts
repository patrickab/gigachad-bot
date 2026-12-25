/**
 * The tool size report as a developer runs it: a process with an empty home whose stdout has a total for every agent role.
 * A Pi member the extensions newly call, or a role without launcher values, makes the script fail here.
 */
import { expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { AGENT_ROLES } from "../src/agents/agent-roles.ts";

const SCRIPT_TIMEOUT_MS = 60_000;

test("the report names every agent role", async () => {
  const root = mkdtempSync(join(tmpdir(), "factory-tool-sizes-test-"));
  const homes = { HOME: join(root, "home"), PI_CODING_AGENT_DIR: join(root, "agent"), MEMORY_STORE_ROOT: join(root, "stores") };
  for (const dir of Object.values(homes)) mkdirSync(dir);
  try {
    const env = { ...process.env, ...homes };
    const script = Bun.spawn(["bun", join(import.meta.dir, "tool-sizes.ts")], { env, stdout: "pipe", stderr: "inherit" });
    const report = await new Response(script.stdout).text();
    expect(await script.exited).toBe(0);

    const reportedRoles = [...report.matchAll(/^## (.+)$/gm)].map(([, heading]) => heading);
    expect(reportedRoles).toEqual(expect.arrayContaining([...AGENT_ROLES]));
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}, SCRIPT_TIMEOUT_MS);
