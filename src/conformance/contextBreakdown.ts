// Conformance suite: `contextBreakdown` splits a session's used tokens into the parts of its agent definition and
// the conversation: before any turn it is all zero tokens used with one entry per context file and MCP server of the
// definition, after a turn its `usedTokens` is what `contextUsage` answers with the parts within it, and after the
// harness reported its own context usage (scenario `reportContextUsage`) the reported parts read `estimated: false`.
// Each test returns early when the subject's harness does not declare `contextUsage`: the capability suite covers
// that side. Usage may be recorded just after a turn ends, so the after-turn test waits for it. Uses the `Engine`
// contract only.
import { describe, expect, test } from "bun:test";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";

import type { AgentDefinition, ContextBreakdown, SessionId } from "harness-bridge";

import { useEngine, useHarnessCapabilities, type ConformanceSubject, type ReportedContextUsage } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const USAGE_POLL_INTERVAL_MS = 100;
const USAGE_WAIT_MS = 10_000;
const CONTEXT_FILE_NAME = "BREAKDOWN.md";
const MCP_SERVER_NAME = "breakdown-kit";

export function registerContextBreakdownSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: context breakdown`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    const hasCapability = () => harnessCapabilities().has("contextUsage");

    /** A session whose definition has one context file (written into its workspace) and one MCP server. */
    const newSession = async (): Promise<{ id: SessionId; agent: AgentDefinition }> => {
      const workspace = await subject.workspace();
      const contextFile = join(workspace, CONTEXT_FILE_NAME);
      await writeFile(contextFile, "Answer briefly.\n");
      const agent: AgentDefinition = {
        systemPrompt: "You are a test agent.",
        tools: [],
        mcpServers: [{ name: MCP_SERVER_NAME, command: "/bin/true", args: [] }],
        skills: [],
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
      "after a turn the breakdown uses what contextUsage answers and its parts stay within it",
      async () => {
        if (!hasCapability()) return;
        const { id } = await newSession();
        await runTurn(id, subject.scenarios.reply("hello"));
        await usageRecorded(id);

        const breakdown = await engine().contextBreakdown(id);
        const usage = await engine().contextUsage(id);

        expect({ usedTokens: breakdown.usedTokens, windowTokens: breakdown.windowTokens }).toEqual(usage);
        const isConversationLeftOver = breakdown.conversation.tokens > 0;
        if (isConversationLeftOver) expect(totalTokensOf(breakdown)).toBeLessThanOrEqual(usage.usedTokens);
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
          mcpServers: agent.mcpServers.map((server) => ({ name: server.name, tokens: 9 })),
        };
        await runTurn(id, reportContextUsage(report));

        expect(await engine().contextBreakdown(id)).toMatchObject({
          systemPrompt: { tokens: report.systemPrompt, estimated: false },
          contextFiles: report.contextFiles.map((file) => ({ ...file, estimated: false })),
          builtinTools: { tokens: report.builtinTools, estimated: false },
          mcpServers: report.mcpServers.map((server) => ({ ...server, estimated: false })),
        });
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
