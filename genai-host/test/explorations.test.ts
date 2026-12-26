/** The Findings view's routes: the explorations of a repository, the overview of one, and the refusal of an unknown one. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { addFindings, reportFinding, startExploration } from "memory-store/exploration";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { handleExplorations } from "../src/explorations.ts";

let root: string;
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "genai-host-explorations-"));
  await startExploration("shop/explorations/locking", { goal: "Find lost writes", yardstick: "data loss", repository: "shop" }, { root });
});
afterEach(() => rm(root, { recursive: true, force: true }));

async function get(path: string): Promise<{ status: number; body: Record<string, unknown> }> {
  const url = new URL(path, "http://host");
  const response = (await handleExplorations(new Request(url), url, { root }))!;
  return { status: response.status, body: (await response.json()) as Record<string, unknown> };
}

test("lists a repository's explorations and shows the overview of one", async () => {
  expect(await get("/explorations?repository=shop")).toEqual({ status: 200, body: { explorations: ["shop/explorations/locking"] } });
  const { status, body } = await get("/explorations/overview?path=shop/explorations/locking");
  expect(status).toBe(200);
  expect(body.markdown).toContain("Find lost writes");
});

test("a session's request answers only explorations holding a finding it recorded", async () => {
  await addFindings("shop/explorations/locking", [{
    title: "Lock leaks", category: "bug", impact: "high", area: "store", problem: "p", evidence: [{ file: "store.ts", line: 1 }], boundary: [],
  }], "scout:1", { root });
  expect((await get("/explorations?repository=shop&session=absent&session=other")).body).toEqual({ explorations: [] });
  expect((await get("/explorations/overview?path=shop/explorations/locking&session=absent")).body.markdown).toContain("0 found");
  expect((await get("/explorations/overview?path=shop/explorations/locking")).body.markdown).toContain("1 found");
});

test("a finding a factory agent reported is listed and shown when only the chat of its plan is asked for", async () => {
  await reportFinding("shop", {
    title: "The gate hides its log", category: "friction", impact: "high", problem: "p", evidence: [{ file: "gates.sh", line: 1 }],
  }, { session: "factory-coder", chat: "plan-chat", by: "coder" }, { root });
  expect((await get("/explorations?repository=shop&session=plan-chat")).body).toEqual({ explorations: ["shop/explorations/reported"] });
  const { body } = await get("/explorations/overview?path=shop/explorations/reported&session=plan-chat");
  expect(body.markdown).toContain("The gate hides its log");
});

test("an unknown exploration is 404, any other path is not answered here", async () => {
  expect((await get("/explorations/overview?path=shop/explorations/absent")).status).toBe(404);
  expect((await get("/explorations/overview?path=../x")).status).toBe(400);
  expect(await get("/explorations?repository=.os")).toEqual({ status: 200, body: { explorations: [] } });
  const url = new URL("http://host/memory/tree");
  expect(await handleExplorations(new Request(url), url, { root })).toBeUndefined();
});
