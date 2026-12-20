// The pure rules of the context breakdown (contract `thread-features`, adapter rules in `thread-features-adapter` and
// `richer-shapes-adapter`): the estimate from a held definition and the session's transcript items, Pi's
// context-usage record replacing parts and detail field by field, and the conversation remainder.
import { describe, expect, test } from "bun:test";

import type { ContextUsage, ImageId, Json, NamedTokenCount, TranscriptItem, TurnId } from "harness-bridge";

import type { HeldDefinition } from "../../src/t3/agentDefinition";
import { breakdownOf, readPiContextUsage, type PiContextReport } from "../../src/t3/contextBreakdown";

const USAGE: ContextUsage = { usedTokens: 1000, windowTokens: 200_000 };
const NO_ITEMS: TranscriptItem[] = [];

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

/** The context-usage extension's widget output holding `categories` and `compaction`. */
function widgetOutput(categories: Json[], compaction?: Json): Json {
  const breakdown = { tokens: 0, categories, ...(compaction === undefined ? {} : { compaction }) };
  return { lines: [JSON.stringify({ type: "context_usage", version: 1, breakdown })] };
}

const REPORT_CATEGORIES: { id: string; [key: string]: Json }[] = [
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
];
const REPORT_OUTPUT = widgetOutput(REPORT_CATEGORIES);

function reportedCategory(id: string): Json {
  return REPORT_CATEGORIES.find((category) => category.id === id)!;
}

/** One item of each kind the conversation estimate counts, and one it does not. */
const ITEM_HEADER = { turn: "turn-1" as TurnId, at: "2025-01-01T00:00:00Z" };
const TRANSCRIPT_ITEMS: TranscriptItem[] = [
  {
    id: "user",
    ...ITEM_HEADER,
    type: "user",
    content: [
      { type: "text", text: "hello" },
      { type: "image", image: { id: "i" as ImageId, mimeType: "image/png" } },
    ],
  },
  { id: "assistant", ...ITEM_HEADER, type: "assistant", text: "hi there" },
  { id: "reasoning", ...ITEM_HEADER, type: "reasoning", text: "think" },
  { id: "call", ...ITEM_HEADER, type: "tool_call", callId: "c", name: "read", input: { path: "/a" } },
  { id: "result", ...ITEM_HEADER, type: "tool_result", callId: "c", output: "o".repeat(9), isError: false },
  { id: "notice", ...ITEM_HEADER, type: "notice", origin: { kind: "harness" }, level: "info", text: "x".repeat(100) },
];

function reportOf(categories: Json[], compaction?: Json): PiContextReport {
  return readPiContextUsage(widgetOutput(categories, compaction))!;
}

function tokensOf(rows: NamedTokenCount[] | undefined): number {
  return (rows ?? []).reduce((total, row) => total + row.tokens, 0);
}

describe("the estimate from a held definition", () => {
  const breakdown = breakdownOf(USAGE, DEFINITION, null, NO_ITEMS)!;

  test.each([
    ["systemPrompt, skills' names and paths included", breakdown.systemPrompt, { tokens: Math.ceil(19 / 4), estimated: true }],
    ["builtinTools from the tool names", breakdown.builtinTools, { tokens: 2, estimated: true }],
  ])("%s", (_part, count, expected) => {
    expect(count).toMatchObject(expected);
  });

  test("one context file entry per file, in definition order, from its labelled block", () => {
    expect(breakdown.contextFiles).toEqual([
      { path: "/w/AGENTS.md", tokens: 10, estimated: true },
      { path: "/w/CLAUDE.md", tokens: 3, estimated: true },
    ]);
  });

  test("one MCP server entry per server, from its entry as JSON, without tool rows", () => {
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

  test("one row per built-in tool and per skill, sharing out their part by characters, ties by name", () => {
    expect(breakdown.builtinTools.tools).toEqual([
      { name: "bash", tokens: 1, estimated: true },
      { name: "read", tokens: 1, estimated: true },
    ]);
    // systemPrompt's 5 tokens over 10 prompt characters and 9 skill characters: the skill keeps 2.
    expect(breakdown.skills).toEqual([{ name: "abc", tokens: 2, estimated: true }]);
  });

  test("estimated rows never sum above their part, though each name rounded up on its own would", () => {
    const definition: HeldDefinition = {
      ...DEFINITION,
      systemPrompt: "",
      tools: ["ls", "write"],
      skills: [...DEFINITION.skills, { name: "d", path: "/d" }],
    };
    const shortNames = breakdownOf(USAGE, definition, null, NO_ITEMS)!;

    expect(tokensOf(shortNames.builtinTools.tools)).toBeLessThanOrEqual(shortNames.builtinTools.tokens);
    expect(tokensOf(shortNames.skills)).toBeLessThanOrEqual(shortNames.systemPrompt.tokens);
  });

  test("a definition without tools or skills has no rows", () => {
    const bare = breakdownOf(USAGE, { ...DEFINITION, tools: [], skills: [] }, null, NO_ITEMS)!;
    expect(bare.builtinTools).not.toHaveProperty("tools");
    expect(bare).not.toHaveProperty("skills");
  });

  test("conversation parts count each kind of transcript item, other kinds not at all, and no other row", () => {
    expect(breakdownOf(USAGE, DEFINITION, null, TRANSCRIPT_ITEMS)!.conversationParts).toEqual({
      user: { tokens: 2, estimated: true },
      assistant: { tokens: 2, estimated: true },
      thinking: { tokens: 2, estimated: true },
      toolCalls: { tokens: Math.ceil(("read".length + JSON.stringify({ path: "/a" }).length) / 4), estimated: true },
      toolResults: { tokens: 3, estimated: true },
    });
  });

  test("before any turn every conversation part is 0 and no reserve is known", () => {
    const zero = { tokens: 0, estimated: true };
    expect(breakdown.conversationParts).toEqual({ user: zero, assistant: zero, thinking: zero, toolCalls: zero, toolResults: zero });
    expect(breakdown).not.toHaveProperty("compactionReserveTokens");
  });
});

describe("Pi's context-usage record", () => {
  const report = readPiContextUsage(REPORT_OUTPUT)!;
  const breakdown = breakdownOf(USAGE, DEFINITION, report, NO_ITEMS)!;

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
    expect(breakdownOf(USAGE, definition, report, NO_ITEMS)!.conversation).toEqual({ tokens: 1000 - 87, estimated: false });
  });

  test("a real Pi's project_instructions item leaves systemPrompt for the context files, split by their estimates", () => {
    const realPiReport = reportOf([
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
    ]);
    const breakdown = breakdownOf(USAGE, DEFINITION, realPiReport, NO_ITEMS)!;
    const estimatedMcpTokens = breakdownOf(USAGE, DEFINITION, null, NO_ITEMS)!.mcpServers.reduce(
      (total, server) => total + server.tokens,
      0,
    );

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
    const toolsOnly = reportOf([{ id: "tools", tokens: 10, chars: 40, items: [{ name: "mcp__a__b__run", chars: 40 }] }]);

    expect(breakdownOf(USAGE, definition, toolsOnly, NO_ITEMS)!.mcpServers).toEqual([
      { name: "a", tokens: Math.ceil(JSON.stringify(definition.mcpServers[0]).length / 4), estimated: true },
      { name: "a__b", tokens: 10, estimated: false, tools: [{ name: "run", tokens: 10, estimated: false }] },
    ]);
  });

  test("without a held definition the record alone names the parts", () => {
    expect(breakdownOf(USAGE, undefined, report, NO_ITEMS)).toMatchObject({
      contextFiles: [{ path: "/w/AGENTS.md", tokens: 12, estimated: false }],
      builtinTools: { tokens: 10, estimated: false },
      mcpServers: [
        { name: "kit", tokens: 15, estimated: false },
        { name: "my_kit", tokens: 15, estimated: false },
      ],
    });
  });

  test("rows per tool and per skill, MCP server prefix stripped, largest first, summing to at most their part", () => {
    expect(breakdown.builtinTools.tools).toEqual([{ name: "read", tokens: 10, estimated: false }]);
    expect(breakdown.mcpServers.map((server) => server.tools)).toEqual([
      [
        { name: "search", tokens: 10, estimated: false },
        { name: "fetch", tokens: 5, estimated: false },
      ],
      [{ name: "run", tokens: 15, estimated: false }],
    ]);
    expect(breakdown.skills).toEqual([{ name: "abc", tokens: 5, estimated: false }]);

    const parts: [NamedTokenCount[] | undefined, number][] = [
      [breakdown.builtinTools.tools, breakdown.builtinTools.tokens],
      ...breakdown.mcpServers.map((server): [NamedTokenCount[] | undefined, number] => [server.tools, server.tokens]),
      [breakdown.skills, breakdown.systemPrompt.tokens],
    ];
    for (const [rows, partTokens] of parts) expect(tokensOf(rows)).toBeLessThanOrEqual(partTokens);
  });

  test("conversation categories are the parts, summaries and other summed as other", () => {
    const conversationReport = reportOf([
      { id: "user", tokens: 10, chars: 40 },
      { id: "assistant", tokens: 20, chars: 80 },
      { id: "thinking", tokens: 0, chars: 0 },
      { id: "toolCalls", tokens: 3, chars: 12 },
      { id: "toolResults", tokens: 4, chars: 16 },
      { id: "summaries", tokens: 5, chars: 20 },
      { id: "other", tokens: 2, chars: 8 },
    ]);

    expect(breakdownOf(USAGE, DEFINITION, conversationReport, TRANSCRIPT_ITEMS)!.conversationParts).toEqual({
      user: { tokens: 10, estimated: false },
      assistant: { tokens: 20, estimated: false },
      thinking: { tokens: 0, estimated: false },
      toolCalls: { tokens: 3, estimated: false },
      toolResults: { tokens: 4, estimated: false },
      other: { tokens: 7, estimated: false },
    });
  });

  test("without summaries or other above 0 there is no other row, and a missing category is estimated", () => {
    const userOnly = reportOf([
      { id: "user", tokens: 10, chars: 40 },
      { id: "summaries", tokens: 0, chars: 0 },
    ]);
    const estimate = breakdownOf(USAGE, DEFINITION, null, TRANSCRIPT_ITEMS)!.conversationParts!;

    expect(breakdownOf(USAGE, DEFINITION, userOnly, TRANSCRIPT_ITEMS)!.conversationParts).toEqual({
      ...estimate,
      user: { tokens: 10, estimated: false },
    });
  });

  test.each<[string, Json | undefined, number | undefined]>([
    ["enabled compaction gives its reserve", { enabled: true, reserveTokens: 16_384 }, 16_384],
    ["disabled compaction gives none", { enabled: false, reserveTokens: 16_384 }, undefined],
    ["no compaction gives none", undefined, undefined],
    ["a malformed reserve gives none", { enabled: true, reserveTokens: "many" }, undefined],
  ])("%s", (_case, compaction, expected) => {
    const breakdown = breakdownOf(USAGE, DEFINITION, reportOf([], compaction), NO_ITEMS)!;
    expect(breakdown.compactionReserveTokens).toBe(expected);
  });

  test("each detail field the record does not report falls back to the estimate on its own", () => {
    const estimate = breakdownOf(USAGE, DEFINITION, null, TRANSCRIPT_ITEMS)!;
    const toolsOnly = breakdownOf(USAGE, DEFINITION, reportOf([reportedCategory("tools")]), TRANSCRIPT_ITEMS)!;
    const skillsOnly = breakdownOf(USAGE, DEFINITION, reportOf([reportedCategory("skills")]), TRANSCRIPT_ITEMS)!;

    expect(toolsOnly.skills).toEqual(estimate.skills);
    expect(toolsOnly.conversationParts).toEqual(estimate.conversationParts);
    expect(toolsOnly.builtinTools.tools).toEqual([{ name: "read", tokens: 10, estimated: false }]);
    expect(skillsOnly.builtinTools).toEqual(estimate.builtinTools);
    expect(skillsOnly.skills).toEqual([{ name: "abc", tokens: 5, estimated: false }]);
  });
});

test("the conversation is floored at 0 when the parts exceed the used tokens", () => {
  const breakdown = breakdownOf({ usedTokens: 0, windowTokens: null }, DEFINITION, null, NO_ITEMS)!;
  expect(breakdown.conversation).toEqual({ tokens: 0, estimated: true });
});

test("neither a held definition nor a report gives no breakdown", () => {
  expect(breakdownOf(USAGE, undefined, null, TRANSCRIPT_ITEMS)).toBeNull();
});

describe("a malformed record leaves the estimate", () => {
  const estimate = breakdownOf(USAGE, DEFINITION, null, TRANSCRIPT_ITEMS);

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
    expect(breakdownOf(USAGE, DEFINITION, report, TRANSCRIPT_ITEMS)).toEqual(estimate);
  });
});

test("measured built-in tools and listed MCP tools replace the estimates from names and definitions", () => {
  const breakdown = breakdownOf(USAGE, DEFINITION, null, NO_ITEMS, {
    builtinToolTokens: { read: 100, bash: 400 },
    mcpTools: new Map([["kit", [{ name: "small", characters: 8 }, { name: "big", characters: 40 }]]]),
  })!;
  expect(breakdown.builtinTools.tokens).toBe(500);
  expect(breakdown.builtinTools.tools?.map((row) => [row.name, row.tokens])).toEqual([["bash", 400], ["read", 100]]);
  const kit = breakdown.mcpServers.find((server) => server.name === "kit")!;
  expect(kit.tokens).toBe(12);
  expect(kit.tools?.map((row) => [row.name, row.tokens])).toEqual([["big", 10], ["small", 2]]);
  const unlisted = breakdown.mcpServers.find((server) => server.name === "my_kit")!;
  expect(unlisted.tools).toBeUndefined();
});
