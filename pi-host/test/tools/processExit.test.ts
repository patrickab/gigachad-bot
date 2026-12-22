/**
 * How the `terminal` tool reports a background process that ended (contract engine-choice, "A background process that
 * ended"): a UI-only `processExit` part for people, then injected context asking the agent to react; the wake line
 * only where the engine cannot take injected context. Real processes in tmux, through the tool's MCP endpoint.
 */
import { afterEach, describe, expect, test } from "bun:test";
import { spawnSync } from "node:child_process";
import { EngineError, type InjectedContext, type SessionId } from "harness-bridge";
import type { PublishedUiPart } from "../../src/tools/deps";
import { TEST_ROLE, TEST_SESSION } from "../support/toolServer";
import { callTerminal, cleanUpTerminals, logContaining, startTerminal, waitFor, type TerminalHarness } from "./terminalHarness";

/** Covers the five seconds a run without window and exit code counts as starting, before it is lost. */
const LOST_TEST_TIMEOUT_MS = 15_000;
const OUTPUT_LINE = "unique output line";

afterEach(cleanUpTerminals);

type ExitReport = { kind: "part"; part: PublishedUiPart } | { kind: "injection"; session: SessionId; context: InjectedContext; at: string };

/** A terminal whose exit reports are recorded in the order they happen. */
async function recordingTerminal(): Promise<{ harness: TerminalHarness; reports: ExitReport[] }> {
  const reports: ExitReport[] = [];
  const harness = await startTerminal({
    publishUiPart: async (part) => {
      reports.push({ kind: "part", part });
    },
    injectContext: async (session, context) => {
      reports.push({ kind: "injection", session, context, at: new Date().toISOString() });
    },
  });
  return { harness, reports };
}

const endings = [
  { way: "exit 0", command: `echo ${OUTPUT_LINE}; exit 0`, exit: "0", outcome: "success", isLost: false },
  { way: "a non-zero code", command: `echo ${OUTPUT_LINE}; exit 3`, exit: "3", outcome: "error", isLost: false },
  { way: "lost", command: `echo ${OUTPUT_LINE}; sleep 100`, exit: "lost", outcome: "error", isLost: true },
] as const;

describe("a process that ends by itself", () => {
  for (const ending of endings) {
    test(
      `${ending.way}: one processExit part, then one injection asking for a reaction`,
      async () => {
        const { harness, reports } = await recordingTerminal();
        await callTerminal(harness, { op: "start", name: "job", command: ending.command });
        if (ending.isLost) {
          await waitFor("the output", async () => (await callTerminal(harness, { op: "logs", name: "job" })).text.includes(OUTPUT_LINE));
          spawnSync("tmux", ["-S", harness.tmuxSocketPath, "kill-server"]);
        }

        await waitFor("the injection", () => reports.find((report) => report.kind === "injection"));
        await harness.processTools.poll();
        expect(reports.map((report) => report.kind)).toEqual(["part", "injection"]);
        const [published, injected] = reports as [Extract<ExitReport, { kind: "part" }>, Extract<ExitReport, { kind: "injection" }>];

        expect(published.part).toMatchObject({ session: TEST_SESSION, role: TEST_ROLE, tool: "terminal" });
        expect(published.part.content).toMatchObject({ type: "processExit", process: "agent-job", exit: ending.exit });
        expect((published.part.content as { output: string }).output).toContain(OUTPUT_LINE);
        expect(published.part.at <= injected.at).toBe(true);

        expect(injected.session).toBe(TEST_SESSION);
        expect(injected.context).toMatchObject({ react: true, source: { kind: "process", name: "agent-job" }, outcome: ending.outcome });
        expect(injected.context.summary).toContain("agent-job");
        expect(injected.context.summary).not.toContain("\n");
        expect(injected.context.text).not.toContain(OUTPUT_LINE);
        expect(harness.deps.wakes).toEqual([]);
      },
      ending.isLost ? LOST_TEST_TIMEOUT_MS : undefined,
    );
  }

  for (const code of ["unsupported", "not_found", "conflict"] as const) {
    test(`an injection rejected as ${code} falls back to the wake line`, async () => {
      const harness = await startTerminal({
        injectContext: async () => {
          throw new EngineError(code, "this session takes no injected context");
        },
      });
      await callTerminal(harness, { op: "start", name: "job", command: "exit 3" });

      const wake = await waitFor("the fallback wake", () => harness.deps.wakes[0]);
      expect(wake.session).toBe(TEST_SESSION);
      expect(wake.line).toContain("agent-job exited 3");
      expect(harness.deps.publishedUiParts).toHaveLength(1);
    });
  }

  test("the part's output is masked and the injection's text holds no output", async () => {
    const secretValue = "s3cr3t-value-42";
    const harness = await startTerminal({ secrets: { resolve: async () => secretValue } });
    await callTerminal(harness, { op: "start", name: "deploy", command: 'echo "token is $API_TOKEN"', secrets: { API_TOKEN: "DEPLOY_TOKEN" } });

    const injection = await waitFor("the injection", () => harness.deps.injections[0]);
    const { output } = harness.deps.publishedUiParts[0]!.content as { output: string };
    expect(output).toContain("token is [secret API_TOKEN]");
    expect(output).not.toContain(secretValue);
    expect(JSON.stringify(injection.context)).not.toContain("token is");
  });
});

describe("a process that does not end by itself", () => {
  test("a process the agent stopped publishes and injects nothing and wakes nobody", async () => {
    const harness = await startTerminal();
    await callTerminal(harness, { op: "start", name: "server", command: "echo up; sleep 100" });
    await logContaining(harness, "server", "up");
    await callTerminal(harness, { op: "stop", name: "server" });
    await harness.processTools.poll();

    expect(harness.deps.publishedUiParts).toEqual([]);
    expect(harness.deps.injections).toEqual([]);
    expect(harness.deps.wakes).toEqual([]);
  });

  test("a notify-pattern match still wakes while the process runs", async () => {
    const harness = await startTerminal();
    await callTerminal(harness, { op: "start", name: "server", command: "echo Listening on 1234; sleep 100", notify: "listening" });

    const wake = await waitFor("the notify wake", () => harness.deps.wakes[0]);
    expect(wake.line).toContain("still running");
    expect(harness.deps.injections).toEqual([]);
    await callTerminal(harness, { op: "stop", name: "server" });
  });
});
