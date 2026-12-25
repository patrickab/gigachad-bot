// Conformance suite: resource usage (`resourceUsage`) on a harness with the capability; `capabilities.ts` checks the
// refusal without it. Uses the `Engine` contract only. Where the machine cannot tell a session's CPU time apart (the
// figure is null) the counting itself is not checked.
import { describe, expect, test } from "bun:test";
import type { ResourceUsage, SessionId } from "harness-bridge";

import { pause, rejectionOf, textMessage, useEngine, useHarnessCapabilities, type ConformanceSubject } from "./subject";

const UNKNOWN_SESSION = "unknown-session" as SessionId;
const CHILD_CPU_MS = 1000;
const POLL_MS = 100;
const COUNT_TIMEOUT_MS = 30_000;

export function registerResourceUsageSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: resource usage`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);

    async function newSession(): Promise<SessionId> {
      const agent = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
      const workspace = await subject.workspace();
      const session = await engine().createSession({ agent, harness: subject.harness, model: subject.model, workspace });
      return session.id;
    }

    async function startTurn(session: SessionId, message: string): Promise<void> {
      await engine().send(session, { message: textMessage(message) });
    }

    async function runningUsage(session: SessionId): Promise<ResourceUsage> {
      const usage = await engine().resourceUsage(session);
      if (usage === null) throw new Error(`Session ${session} has no running process`);
      return usage;
    }

    const cpuMs = (usage: ResourceUsage) => usage.cpuUserMs! + usage.cpuSystemMs!;

    test("an unknown session rejects not_found", async () => {
      if (!harnessCapabilities().has("resourceUsage")) return;
      expect(await rejectionOf(engine().resourceUsage(UNKNOWN_SESSION))).toMatchObject({ code: "not_found" });
    });

    test("a session without a running process answers null", async () => {
      if (!harnessCapabilities().has("resourceUsage")) return;
      const session = await newSession();
      expect(await engine().resourceUsage(session)).toBeNull();

      if (subject.closeIdleProcess === undefined) return;
      const turn = await engine().send(session, { message: textMessage(subject.scenarios.reply("done")) });
      await engine().awaitTurn(turn);
      await subject.closeIdleProcess(session);
      expect(await engine().resourceUsage(session)).toBeNull();
    });

    test(
      "a running session counts a tool's child process and nothing of another session",
      async () => {
        const { childProcess, busy } = subject.scenarios;
        if (!harnessCapabilities().has("resourceUsage") || childProcess === undefined) return;
        const other = await newSession();
        const session = await newSession();
        try {
          await startTurn(other, busy());
          const otherBefore = await runningUsage(other);
          if (otherBefore.cpuUserMs === null) return;

          await startTurn(session, childProcess(CHILD_CPU_MS));
          let usage = await runningUsage(session);
          while (cpuMs(usage) < CHILD_CPU_MS) {
            await pause(POLL_MS);
            usage = await runningUsage(session);
          }

          const otherAfter = await runningUsage(other);
          expect(cpuMs(otherAfter) - cpuMs(otherBefore)).toBeLessThan(CHILD_CPU_MS);
          expect(usage.since > otherBefore.since).toBe(true);
        } finally {
          await Promise.all([engine().interrupt(session), engine().interrupt(other)]);
        }
      },
      COUNT_TIMEOUT_MS,
    );
  });
}
