/**
 * A coding thread's setup carries pi-context-prune and its settings from the role itself, without the user's global
 * place file: the pruner must not hang on a file outside the repository (it went missing with the move to places).
 */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import { placeSetup, resolveThreadPlace, ROLES_DIRECTORY } from "../src/engine/roleDefinition.ts";

const CONTEXT_PRUNE_EXTENSION = join(homedir(), ".pi/agent/git/github.com/patrickab/pi-context-prune/index.ts");
const PRUNE_SETTINGS = "context-prune/settings.json";
const TOOL_SERVER = { name: "gigachad" } as Parameters<typeof placeSetup>[1];

const savedAgentDir = process.env.PI_CODING_AGENT_DIR;
let scratch: string;

beforeEach(async () => {
  scratch = await mkdtemp(join(tmpdir(), "coding-context-prune-"));
  const agentDir = join(scratch, "agent");
  await mkdir(join(agentDir, "context-prune"), { recursive: true });
  await writeFile(join(agentDir, PRUNE_SETTINGS), '{"enabled":true}');
  process.env.PI_CODING_AGENT_DIR = agentDir;
});

afterEach(async () => {
  if (savedAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
  else process.env.PI_CODING_AGENT_DIR = savedAgentDir;
  await rm(scratch, { recursive: true, force: true });
});

test("a coding thread's setup loads pi-context-prune with a copy of its settings, no global place file needed", async () => {
  const place = await resolveThreadPlace(scratch, "coding", {}, { rolesDirectory: ROLES_DIRECTORY, globalPlaceFile: null });

  const { agent } = await placeSetup(place, TOOL_SERVER);

  const extras = agent.extras as { extensions: string[]; agentDirFiles: Record<string, string> };
  expect(extras.extensions).toContain(CONTEXT_PRUNE_EXTENSION);
  expect(extras.agentDirFiles).toEqual({ [PRUNE_SETTINGS]: '{"enabled":true}' });
});
