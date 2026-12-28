/** Which role threads ask the engine bridge for a worktree of their own. */
import { expect, test } from "bun:test";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { AgentDefinition, Engine, HarnessId, SessionSummary } from "harness-bridge";
import { createEngineBridge } from "../src/engine/index.ts";
import { requestRoute, temporaryFolder } from "./support/fixtures.ts";

const HARNESS = "pi-bare" as HarnessId;

function roleFile(name: string, frontmatter = ""): string {
  return `---\nname: ${name}\n${frontmatter}defaults:\n  harness: ${HARNESS}\n  model: anthropic/role-model\ntools: [read]\n---\nYou work.`;
}

function world() {
  const folder = temporaryFolder();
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
  const bridge = createEngineBridge({ connect: async () => engine, rolesDirectory, globalPlaceFile: null, previewPin: null });

  const post = (path: string, body: unknown) => requestRoute(bridge.handle, path, body);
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

test("a thread created with a contextFiles deviation has that file in its definition", async () => {
  const thread = world();
  const contextFile = join(thread.folder, "workspace-note.md");
  writeFileSync(contextFile, "This session works in its own worktree.");

  const deviations = { contextFiles: [contextFile] };
  const response = await thread.post("/engine/call", { method: "createSession", args: [{ role: "worker", workspace: thread.workspace, deviations }] });

  expect(response.status).toBe(200);
  expect(thread.createdAgents[0]!.contextFiles).toContainEqual({ path: contextFile });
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
