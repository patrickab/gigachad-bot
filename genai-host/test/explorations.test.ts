/** The Findings routes: the panel, finding details, dismissal, reopening and clean-up, and their refusals. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { addFindings, applyExplainerReport, readFindings, reportFinding, startExploration } from "memory-store/exploration";
import { chmod, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { handleExplorations } from "../src/explorations.ts";

let root: string;
let configuredCli: string | undefined;
beforeEach(async () => {
  configuredCli = process.env.AGENT_FACTORY_CLI;
  root = await mkdtemp(join(tmpdir(), "genai-host-explorations-"));
  await startExploration("shop/explorations/locking", { goal: "Find lost writes", yardstick: "data loss", repository: "shop" }, { root });
});
afterEach(async () => {
  if (configuredCli === undefined) delete process.env.AGENT_FACTORY_CLI;
  else process.env.AGENT_FACTORY_CLI = configuredCli;
  await rm(root, { recursive: true, force: true });
});

async function get(path: string): Promise<{ status: number; body: Record<string, unknown> }> {
  const url = new URL(path, "http://host");
  const response = (await handleExplorations(new Request(url), url, { root }))!;
  return { status: response.status, body: (await response.json()) as Record<string, unknown> };
}

async function post(path: string, body: unknown): Promise<{ status: number; body: Record<string, unknown> }> {
  const url = new URL(path, "http://host");
  const request = new Request(url, { method: "POST", body: typeof body === "string" ? body : JSON.stringify(body) });
  const response = (await handleExplorations(request, url, { root }))!;
  return { status: response.status, body: (await response.json()) as Record<string, unknown> };
}

/** One finding in the exploration `locking` and one reported one, both seen by `plan-chat`. */
async function addTwoFindings() {
  const finding = { category: "bug", impact: "high" as const, problem: "p", evidence: [{ file: "store.ts", line: 1 }] };
  await addFindings("shop/explorations/locking", [{ ...finding, title: "Lock leaks", area: "store", boundary: [] }], "scout:1", { root });
  await reportFinding("shop", { ...finding, title: "Gate hides its log", category: "friction" }, { session: "coder", chat: "plan-chat", by: "coder" }, { root });
  const refOf = async (exploration: string) => ({ exploration, id: (await readFindings(exploration, { root }))[0]!.id });
  return { explored: await refOf("shop/explorations/locking"), reported: await refOf("shop/explorations/reported") };
}

test("the panel answers with repeated session and open parameters, narrowed to these sessions", async () => {
  // `reported` was recorded by a factory agent, so only the chat of its plan, `plan-chat`, finds it
  const { reported } = await addTwoFindings();
  const { status, body } = await get(`/explorations/panel?repository=shop&directory=${root}&session=absent&session=plan-chat&open=medium&open=closedByExplainer`);
  expect(status).toBe(200);
  expect(body).toMatchObject({
    scope: "own",
    important: { refs: [reported] },
    medium: { findings: [] },
    closedByExplainer: { findings: [] },
    explorations: [],
    explored: { refs: [] },
  });
});

test("details are answered for refs from two explorations, in the order asked", async () => {
  const { explored, reported } = await addTwoFindings();
  const { status, body } = await post("/explorations/details", { directory: root, findings: [reported, explored] });
  expect(status).toBe(200);
  expect(body.findings).toMatchObject([{ ...reported, title: "Gate hides its log" }, { ...explored, title: "Lock leaks" }]);
});

test("a dismissal is stored as the user's, and reopen opens it again", async () => {
  const { reported } = await addTwoFindings();
  expect(await post("/explorations/dismiss", { findings: [reported], reason: "wanted" })).toEqual({ status: 200, body: {} });
  const [finding] = await readFindings(reported.exploration, { root });
  expect(finding).toMatchObject({ resolution: "dropped", resolution_reason: "wanted", by: "user" });
  expect(await post("/explorations/reopen", { findings: [reported] })).toEqual({ status: 200, body: {} });
  expect((await readFindings(reported.exploration, { root }))[0]).toMatchObject({ resolution: null });
  expect((await post("/explorations/reopen", { findings: [reported] })).status).toBe(409);
});

test("reopen opens a finding the explainer closed as not real", async () => {
  const { reported } = await addTwoFindings();
  const run = { exploration: reported.exploration, kind: "explain" as const, ids: [reported.id], commit: "abcdef1" };
  await applyExplainerReport(run, { findings: [{ id: reported.id, outcome: "not-real", reason: "refuted" }] }, "explainer", { root });

  expect(await post("/explorations/reopen", { findings: [reported] })).toEqual({ status: 200, body: {} });
  const { body } = await get(`/explorations/panel?repository=shop&directory=${root}`);
  expect(body).toMatchObject({ important: { refs: [reported] }, closedByExplainer: { refs: [] } });
});

async function useFakeFactory(answer: object): Promise<{ argumentsFile: string }> {
  const command = join(root, "factory");
  const argumentsFile = join(root, "arguments");
  await Bun.write(command, `#!/bin/sh\nprintf '%s\\n' "$@" > '${argumentsFile}'\necho '${JSON.stringify(answer)}'\n`);
  await chmod(command, 0o755);
  process.env.AGENT_FACTORY_CLI = command;
  return { argumentsFile };
}

test("clean-up asks the factory for one of the directory's repository", async () => {
  const { argumentsFile } = await useFakeFactory({ result: { repo: "/work/shop" } });

  expect(await post("/explorations/clean-up", { repository: "shop", directory: "/work/shop" })).toEqual({ status: 200, body: {} });
  const [action, params] = (await Bun.file(argumentsFile).text()).split("\n");
  expect([action, JSON.parse(params!)]).toEqual(["explainers.cleanUp", { repo: "/work/shop" }]);
});

test("clean-up answers the factory's refusal with 409, a factory that cannot be started with 503", async () => {
  const refusal = { code: "refused", message: "the clean-up is not finished" };
  await useFakeFactory({ error: refusal });
  expect(await post("/explorations/clean-up", { repository: "shop", directory: "/work/shop" })).toEqual({ status: 409, body: refusal });

  process.env.AGENT_FACTORY_CLI = join(root, "missing");
  expect(await post("/explorations/clean-up", { repository: "shop", directory: "/work/shop" })).toEqual({
    status: 503, body: { code: "unavailable", message: expect.stringContaining("cannot start") },
  });
});

test("a malformed request is 400, an unknown finding 404", async () => {
  const unknown = { exploration: "shop/explorations/locking", id: "finding-9" };
  expect((await post("/explorations/details", "not json")).status).toBe(400);
  expect((await post("/explorations/dismiss", { findings: [{ id: "finding-9" }], reason: "" })).status).toBe(400);
  expect((await post("/explorations/clean-up", { repository: "shop" })).status).toBe(400);
  expect((await get(`/explorations/panel?repository=shop&directory=${root}&open=important`)).status).toBe(400);
  expect((await post("/explorations/details", { directory: root, findings: [unknown] })).status).toBe(404);
  expect((await post("/explorations/dismiss", { findings: [unknown], reason: "" })).status).toBe(404);
});

test("a body that is an array is refused as no JSON object", async () => {
  expect(await post("/explorations/details", [])).toEqual({ status: 400, body: { code: "invalid", message: "the body must be a JSON object" } });
});

test("a removed or unknown path is not answered here", async () => {
  for (const path of ["/explorations", "/explorations/overview", "/memory/tree"]) {
    const url = new URL(path, "http://host");
    expect(await handleExplorations(new Request(url), url, { root })).toBeUndefined();
  }
});
