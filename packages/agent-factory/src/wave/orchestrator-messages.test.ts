/** What a running turn of a wave's orchestrator takes of its pool messages (`takeNewMessages`, `betweenSteps`). */
import { afterEach, expect } from "bun:test";
import type { RunStep } from "harness-bridge";
import type { MessageId } from "harness-bridge/message-pools";
import { pointClientAt } from "../agents/message-client.ts";
import type { PendingMessage } from "../agents/message-host.ts";
import { postAddress } from "../agents/messages.ts";
import { betweenSteps, takeNewMessages } from "./orchestrator.ts";
import { createWave } from "./wave-store.ts";
import { caseDir, declaration, useWaveFixture } from "./wave-test-kit.ts";

const test = useWaveFixture();
const WAVE = "11111111-1111-4111-8111-111111111111";

afterEach(() => pointClientAt(null));

const pending = (id: string, author?: "owner"): PendingMessage => ({
  message: { id: id as MessageId, kind: "message", pool: `orchestrator/${WAVE}`, from: `post:supervisor/orchestrator/${WAVE}`, to: postAddress({ role: "orchestrator", wave: WAVE }), at: "2026-01-01T00:00:00.000Z", text: id, ...(author && { data: { author } }) },
  text: `text of ${id}`,
  summary: id,
  isLateReturn: false,
});

test("a running turn is given each message once, and an unreachable store costs it nothing", async () => {
  await createWave(declaration(WAVE, { repo: caseDir }));
  const atStart = pending("at-start");
  const given = [atStart];
  let waiting: PendingMessage[] | null = [atStart];
  const logged: string[] = [];
  pointClientAt({
    answer: async () => {
      if (waiting === null) throw new Error("no tool server");
      return waiting;
    },
  });
  const take = () => takeNewMessages(WAVE, given, (line) => logged.push(line));

  expect(await take()).toBeNull();
  waiting = [atStart, pending("rule"), pending("wish", "owner")];
  expect(await take()).toBe("### Message\n\ntext of rule\n\n### Message written by the owner\n\ntext of wish");
  expect(await take()).toBeNull();
  expect(given.map(({ message }) => String(message.id))).toEqual(["at-start", "rule", "wish"]);

  waiting = null;
  expect(await take()).toBeNull();
  expect(logged).toHaveLength(1);
});

test("a turn that called its hand-over takes no more messages", async () => {
  const afterStep = betweenSteps(async () => "a message", "orchestration_done");
  const step = (name: string) => ({ session: "s", turn: "t", calls: [{ callId: name, name: `mcp__factory__${name}`, isError: false }], run: { outputTokens: 1 } }) as unknown as RunStep;

  expect(await afterStep(step("factory"))).toEqual({ action: "continue", message: "a message" });
  expect(await afterStep(step("orchestration_done"))).toEqual({ action: "continue" });
  expect(await afterStep(step("factory"))).toEqual({ action: "continue" });
});
