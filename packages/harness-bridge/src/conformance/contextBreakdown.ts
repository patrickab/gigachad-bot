// Conformance suite: `contextBreakdown` splits a session's used tokens into the parts of its agent definition and
// the conversation: before any turn it is all zero tokens used with one entry per context file and MCP server of the
// definition, after a turn its `usedTokens` is what `contextUsage` answers with the parts within it and its detail
// (conversation split, rows per built-in tool and skill) is there for every harness, and after the harness reported
// its own context usage (scenario `reportContextUsage`) the reported parts and detail read `estimated: false`.
// Each test returns early when the subject's harness does not declare `contextUsage`: the capability suite covers
// that side. Usage may be recorded just after a turn ends, so the after-turn test waits for it. Uses the `Engine`
// contract only; the session's definition lists up to two of the subject's built-in tools (never `browser`, which
// adds an MCP server) and one skill written into its workspace.
import { describe, expect, test } from "bun:test";
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";

import type { AgentDefinition, BuiltinTool, ContextBreakdown, NamedTokenCount, SessionId } from "harness-bridge";

import { useEngine, useHarnessCapabilities, type ConformanceSubject, type ReportedContextUsage } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const USAGE_POLL_INTERVAL_MS = 100;
const USAGE_WAIT_MS = 10_000;
const CONTEXT_FILE_NAME = "BREAKDOWN.md";
const MCP_SERVER_NAME = "breakdown-kit";
const SKILL_NAME = "breakdown-skill";
const LISTED_TOOL_COUNT = 2;

export function registerContextBreakdownSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: context breakdown`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    const hasCapability = () => harnessCapabilities().has("contextUsage");

    /** A session whose definition has built-in tools, one skill and one context file (both in its workspace) and one MCP server. */
    const newSession = async (): Promise<{ id: SessionId; agent: AgentDefinition }> => {
      const workspace = await subject.workspace();
      const contextFile = join(workspace, CONTEXT_FILE_NAME);
      await writeFile(contextFile, "Answer briefly.\n");
      const skillDirectory = join(workspace, SKILL_NAME);
      await mkdir(skillDirectory);
      await writeFile(join(skillDirectory, "SKILL.md"), `---\nname: ${SKILL_NAME}\ndescription: A breakdown skill.\n---\n\nDo nothing.\n`);
      const tools = (Object.keys(subject.toolNames) as BuiltinTool[]).filter((tool) => tool !== "browser");
      const agent: AgentDefinition = {
        systemPrompt: "You are a test agent.",
        tools: tools.slice(0, LISTED_TOOL_COUNT),
        mcpServers: [{ name: MCP_SERVER_NAME, command: "/bin/true", args: [] }],
        skills: [{ name: SKILL_NAME, path: skillDirectory }],
        contextFiles: [{ path: contextFile }],
      };
      const session = await engine().createSession({ agent, harness: subject.harness, model: subject.model, workspace });
      return { id: session.id, agent };
    };

    const runTurn = async (id: SessionId, text: string) => {
      const turn = await engine().send(id, { message: [{ type: "text", text }] });
      expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });
    };

    test("before any turn the breakdown uses zero tokens and names each context file and MCP server", async () => {
      if (!hasCapability()) return;
      const { id, agent } = await newSession();

      const breakdown = await engine().contextBreakdown(id);

      expect(breakdown.usedTokens).toBe(0);
      expect(breakdown.conversation.tokens).toBe(0);
      expect(breakdown.contextFiles.map((file) => file.path)).toEqual(agent.contextFiles.map((file) => file.path));
      expect(breakdown.mcpServers.map((server) => server.name)).toEqual(agent.mcpServers.map((server) => server.name));
    });

    test(
      "after a turn the breakdown uses what contextUsage answers, splits the conversation within it and has rows for the definition's tools and skills",
      async () => {
        if (!hasCapability()) return;
        const { id, agent } = await newSession();
        await runTurn(id, subject.scenarios.reply("hello"));
        await usageRecorded(id);

        const breakdown = await engine().contextBreakdown(id);
        const usage = await engine().contextUsage(id);

        expect({ usedTokens: breakdown.usedTokens, windowTokens: breakdown.windowTokens }).toEqual(usage);
        const isConversationLeftOver = breakdown.conversation.tokens > 0;
        if (isConversationLeftOver) expect(totalTokensOf(breakdown)).toBeLessThanOrEqual(usage.usedTokens);
        expect(breakdown.conversationParts?.user.tokens).toBeGreaterThan(0);
        expect(breakdown.conversationParts?.assistant.tokens).toBeGreaterThan(0);
        expectRowsNaming(breakdown.builtinTools.tools, agent.tools, breakdown.builtinTools.tokens);
        expectRowsNaming(
          breakdown.skills,
          agent.skills.map((skill) => skill.name),
          breakdown.systemPrompt.tokens,
        );
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "after the harness reported its context usage the reported parts are not estimated",
      async () => {
        const reportContextUsage = subject.scenarios.reportContextUsage;
        if (!hasCapability() || reportContextUsage === undefined) return;
        const { id, agent } = await newSession();
        const report: ReportedContextUsage = {
          systemPrompt: 31,
          contextFiles: agent.contextFiles.map((file) => ({ path: file.path, tokens: 12 })),
          builtinTools: 20,
          builtinToolRows: [
            { name: "reported-small", tokens: 6 },
            { name: "reported-large", tokens: 14 },
          ],
          mcpServers: agent.mcpServers.map((server) => ({
            name: server.name,
            tokens: 9,
            tools: [
              { name: "fetch", tokens: 3 },
              { name: "search", tokens: 6 },
            ],
          })),
          skills: [{ name: SKILL_NAME, tokens: 11 }],
          conversation: { user: 7, assistant: 13, thinking: 2, toolCalls: 3, toolResults: 5, other: 4 },
          compactionReserveTokens: 16_384,
        };
        await runTurn(id, reportContextUsage(report));

        const breakdown = await engine().contextBreakdown(id);

        expect(breakdown).toMatchObject({
          systemPrompt: { tokens: report.systemPrompt, estimated: false },
          contextFiles: report.contextFiles.map((file) => ({ ...file, estimated: false })),
          builtinTools: {
            tokens: report.builtinTools,
            estimated: false,
            tools: reportedRowsLargestFirst(report.builtinToolRows!),
          },
          mcpServers: report.mcpServers.map((server) => ({
            name: server.name,
            tokens: server.tokens,
            estimated: false,
            tools: reportedRowsLargestFirst(server.tools!),
          })),
          skills: reportedRowsLargestFirst(report.skills!),
          conversationParts: {
            user: { tokens: 7, estimated: false },
            assistant: { tokens: 13, estimated: false },
            thinking: { tokens: 2, estimated: false },
            toolCalls: { tokens: 3, estimated: false },
            toolResults: { tokens: 5, estimated: false },
            other: { tokens: 4, estimated: false },
          },
          compactionReserveTokens: report.compactionReserveTokens,
        });
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "a later turn without a report keeps the reported prompt parts and estimates the conversation",
      async () => {
        const reportContextUsage = subject.scenarios.reportContextUsage;
        if (!hasCapability() || reportContextUsage === undefined) return;
        const { id } = await newSession();
        const report: ReportedContextUsage = {
          systemPrompt: 31,
          contextFiles: [],
          builtinTools: 20,
          builtinToolRows: [{ name: "reported", tokens: 20 }],
          mcpServers: [],
          skills: [],
          conversation: { user: 7001, assistant: 7002, thinking: 7003, toolCalls: 7004, toolResults: 7005, other: 7006 },
        };
        await runTurn(id, reportContextUsage(report));
        await runTurn(id, subject.scenarios.reply("hello"));

        const breakdown = await engine().contextBreakdown(id);

        expect(breakdown.systemPrompt).toEqual({ tokens: 31, estimated: false });
        expect(breakdown.builtinTools).toMatchObject({ tokens: 20, estimated: false });
        expect(breakdown.conversationParts!.user.estimated).toBe(true);
        expect(breakdown.conversationParts!.other).toBeUndefined();
      },
      TURN_TIMEOUT_MS,
    );

    /** Resolves once the session's context usage is above zero; fails after `USAGE_WAIT_MS`. */
    const usageRecorded = async (id: SessionId): Promise<void> => {
      const deadline = Date.now() + USAGE_WAIT_MS;
      while ((await engine().contextUsage(id)).usedTokens === 0) {
        if (Date.now() > deadline) throw new Error(`${subject.name}: no context usage recorded after the turn`);
        await Bun.sleep(USAGE_POLL_INTERVAL_MS);
      }
    };
  });
}

/**
 * Estimated rows name exactly `names`; reported rows (named by the harness) are at least there; either sums to at most
 * the part. No names (a subject without built-in tools): no rows.
 */
function expectRowsNaming(rows: NamedTokenCount[] | undefined, names: string[], partTokens: number): void {
  if (names.length === 0) {
    expect(rows).toBeUndefined();
    return;
  }
  expect(rows).toBeDefined();
  const isEstimated = rows!.every((row) => row.estimated);
  if (isEstimated) expect(rows!.map((row) => row.name).sort()).toEqual([...names].sort());
  else expect(rows!.length).toBeGreaterThan(0);
  expect(rows!.reduce((total, row) => total + row.tokens, 0)).toBeLessThanOrEqual(partTokens);
}

function reportedRowsLargestFirst(rows: { name: string; tokens: number }[]): NamedTokenCount[] {
  const sortedRows = [...rows].sort((first, second) => second.tokens - first.tokens);
  return sortedRows.map((row) => ({ ...row, estimated: false }));
}

function totalTokensOf(breakdown: ContextBreakdown): number {
  const parts = [
    breakdown.systemPrompt,
    ...breakdown.contextFiles,
    breakdown.builtinTools,
    ...breakdown.mcpServers,
    breakdown.conversation,
  ];
  return parts.reduce((total, part) => total + part.tokens, 0);
}
