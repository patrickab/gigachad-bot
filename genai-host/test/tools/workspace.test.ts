// The `review_fix_merge`, `merge_now`, `hold_merge` and `resume_merge` tools (src/tools/workspace.ts), and which roles offer them.
import { afterEach, expect, test } from "bun:test";
import { readdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { resolve } from "node:path";
import { resolveThreadPlace } from "../../src/engine/roleDefinition";
import { BackendError } from "../../src/tools/backend";
import type { WorkspaceActions } from "../../src/tools/deps";
import { workspaceTools } from "../../src/tools/workspace";
import { fakeToolDeps, startToolServer, TEST_SESSION, type TestToolServer } from "../support/toolServer";

const ROLES = resolve(import.meta.dir, "../../../roles");

let server: TestToolServer | undefined;
afterEach(() => server?.close());

async function start(workspaces: Partial<WorkspaceActions>): Promise<TestToolServer> {
  server = await startToolServer({ tools: workspaceTools(fakeToolDeps({ workspaces })) });
  return server;
}

test("review_fix_merge passes brief, work left and changelog entry on for the calling thread and refuses an empty brief", async () => {
  const calls: unknown[] = [];
  const { callTool } = await start({
    review: async (...call) => {
      calls.push(call);
      return { number: 2, limit: 3 };
    },
  });
  const input = { brief: " A form. ", after_merge: " Then the table. ", changelog: " - A form. " };
  expect((await callTool("review_fix_merge", input)).text).toStartWith("Review 2 of 3 started.");
  expect(await callTool("review_fix_merge", { brief: " ", after_merge: "" })).toMatchObject({ isError: true });
  expect(await callTool("review_fix_merge", { brief: "A form.", after_merge: " ", new_worktree: true })).toMatchObject({ isError: true });
  await callTool("review_fix_merge", { ...input, new_worktree: true });
  const request = { brief: "A form.", afterMerge: "Then the table.", newWorktree: false, changelog: "- A form." };
  expect(calls).toEqual([[TEST_SESSION, request], [TEST_SESSION, { ...request, newWorktree: true }]]);
});

test("hold_merge holds the merge of the calling thread", async () => {
  const held: unknown[] = [];
  const { callTool } = await start({ holdMerge: async (session) => void held.push(session) });
  expect((await callTool("hold_merge")).text).toStartWith("The merge is on hold");
  expect(held).toEqual([TEST_SESSION]);
});

test("resume_merge lifts the hold of the calling thread", async () => {
  const resumed: unknown[] = [];
  const { callTool } = await start({ resumeMerge: async (session) => void resumed.push(session) });
  expect((await callTool("resume_merge")).text).toStartWith("The merge is no longer on hold");
  expect(resumed).toEqual([TEST_SESSION]);
});

test("merge_now answers a refusal of the backend as an error", async () => {
  const { callTool } = await start({ mergeNow: () => Promise.reject(new BackendError(409, "still busy")) });
  expect(await callTool("merge_now")).toEqual({ isError: true, text: "still busy" });
});

test("exactly the roles that work in a workspace offer the tools", async () => {
  const roles = (await readdir(ROLES)).filter((file) => file.endsWith(".role.md")).map((file) => file.replace(".role.md", ""));
  const offers = await Promise.all(roles.map(async (role) => {
    const place = await resolveThreadPlace(tmpdir(), role, {}, { rolesDirectory: ROLES, globalPlaceFile: null });
    return [role, ["review_fix_merge", "merge_now", "hold_merge", "resume_merge"].filter((tool) => place.serverTools.gigachad?.includes(tool))] as const;
  }));
  expect(offers.filter(([, tools]) => tools.length > 0)).toEqual([["coding", ["review_fix_merge", "merge_now", "hold_merge", "resume_merge"]]]);
});
