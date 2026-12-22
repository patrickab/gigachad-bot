/**
 * Contract thread-workspaces, section pi-host: the resolve route names the place's `worktree`, and a thread's
 * `contextFiles` deviation reaches its definition. Over a fake engine, fixture roles in a temp folder, no global place.
 */
import { afterEach, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentDefinition, Engine, HarnessId, SessionSummary } from "harness-bridge";
import { forkDefinition } from "../src/engine/forkDefinition.ts";
import { createEngineBridge } from "../src/engine/index.ts";

const HARNESS = "pi-bare" as HarnessId;

function roleFile(name: string, frontmatter = ""): string {
  return `---\nname: ${name}\n${frontmatter}defaults:\n  harness: ${HARNESS}\n  model: anthropic/role-model\ntools: [read]\n---\nYou work.`;
}

const folders: string[] = [];

afterEach(() => {
  for (const folder of folders.splice(0)) rmSync(folder, { recursive: true, force: true });
});

/** A bridge over roles `worker` and `isolated-worker` (`worktree: true`), recording every agent the engine gets. */
function world() {
  const folder = mkdtempSync(join(tmpdir(), "thread-worktree-"));
  folders.push(folder);
  const rolesDirectory = join(folder, "roles");
  const workspace = join(folder, "workspace");
  mkdirSync(rolesDirectory);
  mkdirSync(workspace);
  writeFileSync(join(rolesDirectory, "worker.role.md"), roleFile("worker"));
  writeFileSync(join(rolesDirectory, "isolated-worker.role.md"), roleFile("isolated-worker", "worktree: true\n"));

  const createdAgents: AgentDefinition[] = [];
  const engine = {
    async createSession(input: { model: string; agent: AgentDefinition }) {
      createdAgents.push(input.agent);
      return { id: "thread-1", harness: HARNESS, model: input.model, workspace } as unknown as SessionSummary;
    },
  } as unknown as Engine;
  const bridge = createEngineBridge({ connect: async () => engine, rolesDirectory, globalPlaceFile: null, pinnedModel: undefined });

  async function post(path: string, body: unknown): Promise<Response> {
    const url = new URL(`http://pi-host${path}`);
    return (await bridge.handle(new Request(url, { method: "POST", body: JSON.stringify(body) }), url))!;
  }
  return { folder, workspace, createdAgents, post };
}

test("the resolve route answers worktree true for a place that sets it and false otherwise", async () => {
  const thread = world();

  const answers = await Promise.all(
    ["isolated-worker", "worker"].map(async (role) => {
      const response = await thread.post("/engine/resolve", { workspace: thread.workspace, role });
      return ((await response.json()) as { worktree: boolean }).worktree;
    }),
  );

  expect(answers).toEqual([true, false]);
});

test("a thread created with a contextFiles deviation has that file's text in its definition", async () => {
  const thread = world();
  const contextFile = join(thread.folder, "workspace-note.md");
  writeFileSync(contextFile, "This session works in its own worktree.");

  const deviations = { contextFiles: [contextFile] };
  const response = await thread.post("/engine/call", { method: "createSession", args: [{ role: "worker", workspace: thread.workspace, deviations }] });

  expect(response.status).toBe(200);
  const definition = await forkDefinition(HARNESS, thread.createdAgents[0]!);
  expect(definition.systemPrompt).toContain("This session works in its own worktree.");
});

test("a contextFiles deviation that is not a list of absolute paths is refused as invalid input", async () => {
  const thread = world();

  const invalidValues = ["/one/file.md", [42], ["relative/file.md"], { path: "/one/file.md" }];
  const answers = await Promise.all(
    invalidValues.map(async (contextFiles) => {
      const response = await thread.post("/engine/resolve", { workspace: thread.workspace, role: "worker", deviations: { contextFiles } });
      const body = (await response.json()) as { error: { code: string } };
      return [response.status, body.error.code];
    }),
  );

  expect(answers).toEqual(invalidValues.map(() => [400, "invalid_input"]));
});
