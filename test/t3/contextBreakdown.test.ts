// The pure rules of the context breakdown (contract `thread-features`, adapter rules in `thread-features-adapter`):
// the estimate from a held definition, Pi's context-usage record replacing parts, and the conversation remainder.
import { describe, expect, test } from "bun:test";

import type { ContextUsage, Json } from "harness-bridge";

import type { HeldDefinition } from "../../src/t3/agentDefinition";
import { breakdownOf, readPiContextUsage, type PiContextReport } from "../../src/t3/contextBreakdown";

const USAGE: ContextUsage = { usedTokens: 1000, windowTokens: 200_000 };

/** Characters chosen so each part's estimate (ceil of characters / 4) is easy to read. */
const DEFINITION: HeldDefinition = {
  systemPrompt: "x".repeat(10),
  skills: [{ name: "abc", path: "/s/abc" }],
  tools: ["read", "bash"],
  mcpServers: [
    { name: "kit", url: "http://k" },
    { name: "my_kit", command: "/bin/true", args: [] },
  ],
  contextFiles: [
    { path: "/w/AGENTS.md", block: "y".repeat(40) },
    { path: "/w/CLAUDE.md", block: "z".repeat(9) },
  ],
};

/** The context-usage extension's widget output holding `categories`. */
function widgetOutput(categories: Json[]): Json {
  const event = { type: "context_usage", version: 1, breakdown: { tokens: 0, categories } };
  return { lines: [JSON.stringify(event)] };
}

const REPORT_OUTPUT = widgetOutput([
  { id: "system", tokens: 30, chars: 120, items: [{ name: "(untagged)", chars: 120 }] },
  { id: "skills", tokens: 5, chars: 20, items: [{ name: "abc", chars: 20 }] },
  { id: "contextFiles", tokens: 12, chars: 48, items: [{ name: "/w/AGENTS.md", chars: 48 }] },
  {
    id: "tools",
    tokens: 40,
    chars: 160,
    items: [
      { name: "read", chars: 40 },
      { name: "mcp__kit__search", chars: 40 },
      { name: "mcp__kit__fetch", chars: 20 },
      { name: "mcp__my_kit__run", chars: 60 },
    ],
  },
  { id: "messages", tokens: 500, chars: 2000 },
]);

describe("the estimate from a held definition", () => {
  const breakdown = breakdownOf(USAGE, DEFINITION, null)!;

  test.each([
    ["systemPrompt, skills' names and paths included", breakdown.systemPrompt, { tokens: Math.ceil(19 / 4), estimated: true }],
    ["builtinTools from the tool names", breakdown.builtinTools, { tokens: 2, estimated: true }],
  ])("%s", (_part, count, expected) => {
    expect(count).toEqual(expected);
  });

  test("one context file entry per file, in definition order, from its labelled block", () => {
    expect(breakdown.contextFiles).toEqual([
      { path: "/w/AGENTS.md", tokens: 10, estimated: true },
      { path: "/w/CLAUDE.md", tokens: 3, estimated: true },
    ]);
  });

  test("one MCP server entry per server, from its entry as JSON", () => {
    expect(breakdown.mcpServers).toEqual(
      DEFINITION.mcpServers.map((server) => ({
        name: server.name,
        tokens: Math.ceil(JSON.stringify(server).length / 4),
        estimated: true,
      })),
    );
  });

  test("usage is passed through and the conversation is the estimated remainder", () => {
    const partTokens = 5 + 2 + 10 + 3 + breakdown.mcpServers.reduce((total, server) => total + server.tokens, 0);
    expect(breakdown).toMatchObject({ usedTokens: 1000, windowTokens: 200_000 });
    expect(breakdown.conversation).toEqual({ tokens: 1000 - partTokens, estimated: true });
  });
});

describe("Pi's context-usage record", () => {
  const report = readPiContextUsage(REPORT_OUTPUT)!;
  const breakdown = breakdownOf(USAGE, DEFINITION, report)!;

  test("replaces the reported parts, system and skills as systemPrompt, MCP tools grouped by server", () => {
    expect(breakdown).toMatchObject({
      systemPrompt: { tokens: 35, estimated: false },
      contextFiles: [
        { path: "/w/AGENTS.md", tokens: 12, estimated: false },
        { path: "/w/CLAUDE.md", tokens: 3, estimated: true },
      ],
      builtinTools: { tokens: 10, estimated: false },
      mcpServers: [
        { name: "kit", tokens: 15, estimated: false },
        { name: "my_kit", tokens: 15, estimated: false },
      ],
    });
  });

  test("the conversation stays estimated while any part is", () => {
    expect(breakdown.conversation).toEqual({ tokens: 1000 - (35 + 12 + 3 + 10 + 15 + 15), estimated: true });
  });

  test("a fully reported breakdown has a reported conversation", () => {
    const definition: HeldDefinition = { ...DEFINITION, contextFiles: DEFINITION.contextFiles.slice(0, 1) };
    expect(breakdownOf(USAGE, definition, report)!.conversation).toEqual({ tokens: 1000 - 87, estimated: false });
  });

  test("a real Pi's project_instructions item leaves systemPrompt for the context files, split by their estimates", () => {
    const realPiReport = readPiContextUsage(
      widgetOutput([
        {
          id: "system",
          tokens: 46,
          chars: 184,
          items: [
            { name: "(untagged)", chars: 80 },
            { name: "project_instructions", chars: 104 },
          ],
        },
        { id: "skills", tokens: 5, chars: 20, items: [{ name: "abc", chars: 20 }] },
        { id: "contextFiles", tokens: 0, chars: 0, items: [] },
      ]),
    )!;
    const breakdown = breakdownOf(USAGE, DEFINITION, realPiReport)!;
    const estimatedMcpTokens = breakdownOf(USAGE, DEFINITION, null)!.mcpServers.reduce((total, server) => total + server.tokens, 0);

    expect(breakdown).toMatchObject({
      systemPrompt: { tokens: 51 - 26, estimated: false },
      contextFiles: [
        { path: "/w/AGENTS.md", tokens: 20, estimated: false },
        { path: "/w/CLAUDE.md", tokens: 6, estimated: false },
      ],
    });
    expect(breakdown.conversation.tokens).toBe(1000 - (51 + 2 + estimatedMcpTokens));
  });

  test("an MCP tool belongs to the longest matching server name", () => {
    const definition: HeldDefinition = {
      ...DEFINITION,
      mcpServers: [
        { name: "a", url: "http://a" },
        { name: "a__b", url: "http://ab" },
      ],
    };
    const toolsOnly = readPiContextUsage(
      widgetOutput([{ id: "tools", tokens: 10, chars: 40, items: [{ name: "mcp__a__b__run", chars: 40 }] }]),
    )!;

    expect(breakdownOf(USAGE, definition, toolsOnly)!.mcpServers).toEqual([
      { name: "a", tokens: Math.ceil(JSON.stringify(definition.mcpServers[0]).length / 4), estimated: true },
      { name: "a__b", tokens: 10, estimated: false },
    ]);
  });

  test("without a held definition the record alone names the parts", () => {
    expect(breakdownOf(USAGE, undefined, report)).toMatchObject({
      contextFiles: [{ path: "/w/AGENTS.md", tokens: 12, estimated: false }],
      builtinTools: { tokens: 10, estimated: false },
      mcpServers: [
        { name: "kit", tokens: 15, estimated: false },
        { name: "my_kit", tokens: 15, estimated: false },
      ],
    });
  });
});

test("the conversation is floored at 0 when the parts exceed the used tokens", () => {
  const breakdown = breakdownOf({ usedTokens: 0, windowTokens: null }, DEFINITION, null)!;
  expect(breakdown.conversation).toEqual({ tokens: 0, estimated: true });
});

test("neither a held definition nor a report gives no breakdown", () => {
  expect(breakdownOf(USAGE, undefined, null)).toBeNull();
});

describe("a malformed record leaves the estimate", () => {
  const estimate = breakdownOf(USAGE, DEFINITION, null);

  test.each<[string, Json | undefined]>([
    ["no output", undefined],
    ["no lines", { lines: null }],
    ["a line that is no JSON", { lines: ["{"] }],
    ["another event type", { lines: [JSON.stringify({ type: "other", version: 1, breakdown: { categories: [] } })] }],
    ["another version", { lines: [JSON.stringify({ type: "context_usage", version: 2, breakdown: { categories: [] } })] }],
    ["a category without counts", widgetOutput([{ id: "system" }])],
    ["an item without characters", widgetOutput([{ id: "tools", tokens: 1, chars: 4, items: [{ name: "read" }] }])],
  ])("%s", (_case, output) => {
    const report: PiContextReport | null = readPiContextUsage(output);
    expect(report).toBeNull();
    expect(breakdownOf(USAGE, DEFINITION, report)).toEqual(estimate);
  });
});
