// The `session_log` tool (src/tools/sessionLog.ts) against a recorded backend.
import { afterEach, beforeEach, expect, test } from "bun:test";
import type { BackendRequest } from "../../src/tools/backend";
import { sessionLogTools } from "../../src/tools/sessionLog";
import { fakeToolDeps, startToolServer, type TestToolServer } from "../support/toolServer";

let reports: unknown[];
let server: TestToolServer;

beforeEach(async () => {
  reports = [];
  const requestBackend = (async (_method, _path, options) => void reports.push(options?.body)) as BackendRequest;
  server = await startToolServer({ tools: sessionLogTools(fakeToolDeps({ requestBackend })) });
});
afterEach(() => server.close());

const DECISION = { code: "D1", question: "Ship it?", background: "Tests pass.", recommendation: "It is ready.", about: "plan-3" };

test("a report reaches the backend with every field, those left out empty", async () => {
  const result = await server.callTool("session_log", { status: " Shipped ", decisions: [DECISION], settled: [{ code: "D0", answer: "Yes" }] });

  expect(result.isError).toBe(false);
  expect(reports).toEqual([{ status: "Shipped", done: "", decisions: [{ ...DECISION, options: [] }], settled: [{ code: "D0", answer: "Yes" }] }]);
});

test.each([
  ["no status", { status: " " }],
  ["a status that is no single sentence", { status: "x".repeat(121) }],
  ["a decision with a single option", { status: "Stuck", decisions: [{ ...DECISION, options: ["Now"] }] }],
  ["a settled decision without its answer", { status: "Going on", settled: [{ code: "D1" }] }],
  ["a decision without background", { status: "Stuck", decisions: [{ ...DECISION, background: "" }] }],
])("%s is refused and nothing is logged", async (_case, input) => {
  expect((await server.callTool("session_log", input)).isError).toBe(true);
  expect(reports).toEqual([]);
});

test("a question and its options become one plain line each, by which an answer is found", async () => {
  await server.callTool("session_log", { status: "Stuck", decisions: [{ ...DECISION, question: "Ship\n `it`?", options: ["Now", "Next\nweek"] }] });

  expect(reports).toMatchObject([{ decisions: [{ question: "Ship it?", options: ["Now", "Next week"] }] }]);
});
