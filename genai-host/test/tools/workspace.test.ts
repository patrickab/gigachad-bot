// The `review_fix_merge`, `merge_now`, `hold_merge`, `resume_merge` and `request_worktree` tools (src/tools/workspace.ts), and which roles offer them.
import { afterEach, expect, test } from "bun:test";
import { readdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { resolve } from "node:path";
import { resolveThreadPlace } from "../../src/engine/roleDefinition";
import { BackendError, createBackendClient } from "../../src/tools/backend";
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

test.each([
  { tool: "hold_merge", action: "holdMerge", answer: "The merge is on hold" },
  { tool: "resume_merge", action: "resumeMerge", answer: "The merge is no longer on hold" },
])("$tool reaches $action for the calling thread", async ({ tool, action, answer }) => {
  const sessions: unknown[] = [];
  const { callTool } = await start({ [action]: async (session: unknown) => void sessions.push(session) });
  expect((await callTool(tool)).text).toStartWith(answer);
  expect(sessions).toEqual([TEST_SESSION]);
});

test("merge_now merges the calling thread's workspace and no other, whatever session the input names", async () => {
  const merges: unknown[] = [];
  const { callTool } = await start({ mergeNow: async (...call) => void merges.push(call) });
  const answer = await callTool("merge_now", { changelog: " - A form. ", session: "session-other" });
  expect(answer.isError).toBeFalsy();
  expect(answer.text).toStartWith("The merge starts once your turn ends");
  expect(merges).toEqual([[TEST_SESSION, "- A form."]]);
});

test("merge_now answers a refusal of the backend as an error", async () => {
  const { callTool } = await start({ mergeNow: () => Promise.reject(new BackendError(409, "still busy")) });
  expect(await callTool("merge_now")).toEqual({ isError: true, text: "still busy" });
});

/** The backend's worktree route as contract reading-session gives it, answering `response`; `requests` holds path and body of each call. */
function fakeWorktreeRoute(response: () => Response) {
  const requests: unknown[] = [];
  const backend = Bun.serve({
    port: 0,
    hostname: "127.0.0.1",
    fetch: async (request) => {
      requests.push([request.method, new URL(request.url).pathname, await request.json()]);
      return response();
    },
  });
  const { requestWorktree } = createBackendClient("token", `http://127.0.0.1:${backend.port}`);
  return { requests, requestWorktree, [Symbol.asyncDispose]: () => backend.stop(true) };
}

test("request_worktree passes the task to the backend for the calling thread and refuses an empty one", async () => {
  await using route = fakeWorktreeRoute(() => new Response(null, { status: 204 }));
  const { callTool } = await start({ requestWorktree: route.requestWorktree });
  expect((await callTool("request_worktree", { task: " Add a form. " })).isError).toBeFalsy();
  expect(await callTool("request_worktree", { task: " " })).toMatchObject({ isError: true });
  expect(route.requests).toEqual([["POST", `/api/internal/tools/threads/${TEST_SESSION}/workspace/worktree`, { task: "Add a form." }]]);
});

test("request_worktree answers a refusal of the backend as an error", async () => {
  await using route = fakeWorktreeRoute(() => Response.json({ detail: "not reading" }, { status: 409 }));
  const { callTool } = await start({ requestWorktree: route.requestWorktree });
  const answer = await callTool("request_worktree", { task: "Add a form." });
  expect(answer.isError).toBe(true);
  expect(answer.text).toContain("not reading");
});

test("exactly the roles that work in a workspace offer the tools", async () => {
  const roles = (await readdir(ROLES)).filter((file) => file.endsWith(".role.md")).map((file) => file.replace(".role.md", ""));
  const offers = await Promise.all(roles.map(async (role) => {
    const place = await resolveThreadPlace(tmpdir(), role, {}, { rolesDirectory: ROLES, globalPlaceFile: null });
    return [role, ["review_fix_merge", "merge_now", "hold_merge", "resume_merge"].filter((tool) => place.serverTools.gigachad?.includes(tool))] as const;
  }));
  expect(offers.filter(([, tools]) => tools.length > 0)).toEqual([["coding", ["review_fix_merge", "merge_now", "hold_merge", "resume_merge"]]]);
});
