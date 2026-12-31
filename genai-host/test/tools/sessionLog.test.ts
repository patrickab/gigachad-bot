// The `session_log` tool (src/tools/sessionLog.ts) against a recorded backend.
import { afterEach, beforeEach, expect, test } from "bun:test";
import type { BackendRequest } from "../../src/tools/backend";
import { sessionLogTools } from "../../src/tools/sessionLog";
import { fakeToolDeps, startToolServer, type TestToolServer } from "../support/toolServer";

let reports: unknown[];
let server: TestToolServer;

beforeEach(async () => {
  reports = [];
  const requestBackend = (async (method, _path, options) => method === "GET" ? TOPICS : void reports.push(options?.body)) as BackendRequest;
  server = await startToolServer({ tools: sessionLogTools(fakeToolDeps({ requestBackend })) });
});
afterEach(() => server.close());

const TOPICS = [{ title: "Speed", history: ["Runs take 127 s"], updatedAt: "2026-01-02T10:00:00Z" }];
const REPORT = { topic: "Release", status: "Shipped", history: ["Version 2 is out"] };
const DECISION = { code: "D1", question: "Ship it?", background: "Tests pass.", recommendation: "It is ready.", about: "plan-3" };

test("a report reaches the backend with every field, those left out empty", async () => {
  const result = await server.callTool("session_log", { ...REPORT, status: " Shipped ", decisions: [DECISION], settled: [{ code: "D0", answer: "Yes" }] });

  expect(result.isError).toBe(false);
  expect(reports).toEqual([{ ...REPORT, done: "", decisions: [{ ...DECISION, options: [] }], settled: [{ code: "D0", answer: "Yes" }] }]);
});

test.each([
  ["no status", { ...REPORT, status: " " }],
  ["no topic", { ...REPORT, topic: "" }],
  ["a settled decision without its answer", { ...REPORT, settled: [{ code: "D1" }] }],
  ["a decision without its question", { ...REPORT, status: "Stuck", decisions: [{ ...DECISION, question: "" }] }],
])("%s is refused and nothing is logged", async (_case, input) => {
  expect((await server.callTool("session_log", input)).isError).toBe(true);
  expect(reports).toEqual([]);
});

test("a question and its options become one plain line each, by which an answer is found", async () => {
  await server.callTool("session_log", { ...REPORT, status: "Stuck", decisions: [{ ...DECISION, question: "Ship\n `it`?", options: ["Now", "Next\nweek"] }] });

  expect(reports).toMatchObject([{ decisions: [{ question: "Ship it?", options: ["Now", "Next week"] }] }]);
});

test("an easy question needs nothing but its line", async () => {
  await server.callTool("session_log", { ...REPORT, decisions: [{ code: "D1", question: "Ship it?" }] });

  expect(reports).toMatchObject([{ decisions: [{ question: "Ship it?", background: "", options: [], recommendation: "" }] }]);
});

test("news is taken as a list of bullets and as a Markdown list", async () => {
  await server.callTool("session_log", { ...REPORT, done: ["First", "**Second**"] });
  await server.callTool("session_log", { ...REPORT, done: "- First\n- **Second**" });

  expect(reports).toMatchObject([{ done: "- First\n- **Second**" }, { done: "- First\n- **Second**" }]);
});

test("a report without its topic's history logs nothing and shows the lists to go on from", async () => {
  const result = await server.callTool("session_log", { topic: "Speed", status: "Runs take 90 s" });

  expect(JSON.stringify(result)).toContain("Runs take 127 s");
  expect(reports).toEqual([]);
});
