// The shipped Pi tool hook extension against a stubbed Pi extension API: which calls ask, what they ask with, and
// how each answer blocks or lets the call run.
import { afterEach, describe, expect, test } from "bun:test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import toolHookExtension, {
  ALSO_TOOLS_FILE,
  TOOL_APPROVAL_TITLE,
  type ToolApprovalAnswer,
  type ToolApprovalRequest,
  type ToolHookExtensionApi,
} from "../../src/t3/toolHookExtension";

type ToolCallHandler = Parameters<ToolHookExtensionApi["on"]>[1];
type Asked = { title: string; request: ToolApprovalRequest };

const ALLOW: ToolApprovalAnswer = { allow: true };
const originalAgentDirectory = process.env.PI_CODING_AGENT_DIR;
const agentDirectories: string[] = [];

afterEach(async () => {
  if (originalAgentDirectory === undefined) delete process.env.PI_CODING_AGENT_DIR;
  else process.env.PI_CODING_AGENT_DIR = originalAgentDirectory;
  await Promise.all(agentDirectories.splice(0).map((directory) => rm(directory, { recursive: true, force: true })));
});

/** Loads the extension with an agent dir holding `alsoTools` (no file when omitted); answers every ask with `answer`. */
async function loadExtension(options: { alsoTools?: string[]; answer: string | undefined }) {
  const agentDirectory = await mkdtemp(join(tmpdir(), "tool-hook-extension-"));
  agentDirectories.push(agentDirectory);
  if (options.alsoTools !== undefined) {
    await writeFile(join(agentDirectory, ALSO_TOOLS_FILE), JSON.stringify({ alsoTools: options.alsoTools }));
  }
  process.env.PI_CODING_AGENT_DIR = agentDirectory;
  const handlers: ToolCallHandler[] = [];
  toolHookExtension({ on: (_event, handler) => handlers.push(handler) });
  expect(handlers).toHaveLength(1);
  const asked: Asked[] = [];
  const context = {
    ui: {
      input: async (title: string, placeholder?: string) => {
        asked.push({ title, request: JSON.parse(placeholder ?? "null") as ToolApprovalRequest });
        return options.answer;
      },
    },
  };
  const callTool = (toolName: string, input: unknown = {}) =>
    handlers[0]!({ toolCallId: `call-${toolName}`, toolName, input }, context);
  return { asked, callTool };
}

describe("toolHookExtension", () => {
  test("asks for write, edit, bash and unknown tools with the full input and tool call id", async () => {
    const { asked, callTool } = await loadExtension({ answer: JSON.stringify(ALLOW) });
    const longContent = "x".repeat(50_000);
    const calls = [
      { toolName: "write", input: { path: "a.txt", content: longContent } },
      { toolName: "edit", input: { path: "a.txt", edits: [{ oldText: "x", newText: "y" }] } },
      { toolName: "bash", input: { command: "rm -rf build" } },
      { toolName: "mcp__server__tool", input: { query: "q" } },
    ];

    for (const call of calls) expect(await callTool(call.toolName, call.input)).toBeUndefined();

    expect(asked).toEqual(
      calls.map((call) => ({
        title: TOOL_APPROVAL_TITLE,
        request: { toolCallId: `call-${call.toolName}`, toolName: call.toolName, input: call.input },
      })),
    );
  });

  test("skips the read-only built-ins unless alsoTools names them", async () => {
    const withoutConfig = await loadExtension({ answer: JSON.stringify(ALLOW) });
    for (const toolName of ["read", "grep", "find", "ls"]) await withoutConfig.callTool(toolName);
    expect(withoutConfig.asked).toEqual([]);

    const withRead = await loadExtension({ alsoTools: ["read"], answer: JSON.stringify(ALLOW) });
    for (const toolName of ["read", "grep", "find", "ls"]) await withRead.callTool(toolName);
    expect(withRead.asked.map((ask) => ask.request.toolName)).toEqual(["read"]);
  });

  test.each([
    ["a denial", JSON.stringify({ allow: false, reason: "outside\n  the root" }), "outside the root"],
    ["a cancelled request", undefined, "Tool call not approved: its approval request was cancelled"],
    ["an unreadable answer", "not json", "Tool call not approved: the approval answer was unreadable"],
  ])("blocks the call with a one-line reason on %s", async (_case, answer, reason) => {
    const { callTool } = await loadExtension({ answer });
    expect(await callTool("write", { path: "a.txt", content: "a" })).toEqual({ block: true, reason });
  });

  test("lets the call run on an allowance", async () => {
    const { callTool } = await loadExtension({ answer: JSON.stringify(ALLOW) });
    expect(await callTool("bash", { command: "ls" })).toBeUndefined();
  });
});
