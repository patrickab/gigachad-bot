// Conformance suite: run hooks (`createSession`'s `hooks`, `attachHooks`) on every subject.
// `onRunEnd` is checked against `awaitTurn` and the transcript's text, its `continue` and `stop` by the runs they start
// or drop, `onUsage` with the `reportUsage` scenario. `beforeTool` is refused where the harness lacks `toolHooks`;
// where it declares it, a path guard on the session's workspace (the consumer's allowed root) is checked through the
// `writeFile` and `readFile` scenarios, the files on disk, the transcript, the session's events and `pendingDialogs`;
// the subject's `toolHookLimits` name where its harness sees less of a call, as the contract allows.
// Busy turns are always interrupted before their test ends. Uses the `Engine` contract only.
import { describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { readFile, writeFile } from "node:fs/promises";
import { join, relative, resolve } from "node:path";

import {
  EngineError,
  type AgentDefinition,
  type Engine,
  type EngineEvent,
  type RunEnd,
  type RunEndDecision,
  type RunHooks,
  type RunUsage,
  type SessionId,
  type ToolCallRequest,
  type ToolDecision,
  type TranscriptItem,
  type TurnId,
  type UserContent,
} from "harness-bridge";

import { transcriptWhen, useEngine, useHarnessCapabilities, type ConformanceSubject } from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const UNKNOWN_SESSION = "unknown-session" as SessionId;
/** How long `onUsage` holds its call: long enough for further usage updates to arrive meanwhile. */
const USAGE_HOOK_HOLD_MS = 700;
/** Proving that no interrupt follows a throwing `onUsage` needs time: a `stop`'s interrupt lands well within this. */
const NO_INTERRUPT_GRACE_MS = 1_500;
const ALLOW_EVERY_TOOL: NonNullable<RunHooks["beforeTool"]> = { decide: () => ({ allow: true }) };
/** Spans lines, so its one-line form shows the engine collapsed it. */
const OUTSIDE_ROOT_REASON = "Writes outside\nthe allowed root are denied";
const OUTSIDE_ROOT_REASON_LINE = "Writes outside the allowed root are denied";
/** Content long enough that a summarized or truncated input would show. */
const LONG_CONTENT = `${"every line of this file must reach decide\n".repeat(200)}end`;
/** How long a call without a registered `decide` is watched to stay undecided. */
const UNDECIDED_WATCH_MS = 1_500;
const TRANSCRIPT_POLL_MS = 100;

function textMessage(text: string): UserContent[] {
  return [{ type: "text", text }];
}

function pause(milliseconds: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, milliseconds));
}

/** Entries recorded by a hook, awaited by count. */
class Recording<Entry> {
  readonly entries: Entry[] = [];
  private wakeWaiters: (() => void)[] = [];

  add(entry: Entry): void {
    this.entries.push(entry);
    for (const wake of this.wakeWaiters.splice(0)) wake();
  }

  async untilCount(count: number): Promise<Entry[]> {
    while (this.entries.length < count) await new Promise<void>((resolve) => this.wakeWaiters.push(resolve));
    return this.entries;
  }
}

/** Records every run end and answers the `index`th with `decisions[index]`, later ones `done`. */
function recordingRunEnds(decisions: RunEndDecision[] = []): { runEnds: Recording<RunEnd>; onRunEnd: RunHooks["onRunEnd"] } {
  const runEnds = new Recording<RunEnd>();
  const onRunEnd = (runEnd: RunEnd): RunEndDecision => {
    const decision = decisions[runEnds.entries.length] ?? { action: "done" };
    runEnds.add(runEnd);
    return decision;
  };
  return { runEnds, onRunEnd };
}

/** Whether every path a call writes lies inside `root`; `unknown` targets are not. */
function isInsideRoot(writes: ToolCallRequest["writes"], root: string): boolean {
  if (writes === "unknown") return false;
  return writes.every((path) => !relative(root, path).startsWith(".."));
}

/** A `beforeTool` that records every call and allows only writes inside `root`. */
function pathGuard(root: string, alsoTools?: string[]): { calls: Recording<ToolCallRequest>; beforeTool: NonNullable<RunHooks["beforeTool"]> } {
  const calls = new Recording<ToolCallRequest>();
  const decide = (call: ToolCallRequest): ToolDecision => {
    calls.add(call);
    return isInsideRoot(call.writes, root) ? { allow: true } : { allow: false, reason: OUTSIDE_ROOT_REASON };
  };
  return { calls, beforeTool: { alsoTools, decide } };
}

async function transcriptOf(engine: Engine, session: SessionId): Promise<TranscriptItem[]> {
  return (await engine.transcript(session)).items;
}

function itemsOfCall(items: TranscriptItem[], callId: string) {
  const call = items.find((item) => item.type === "tool_call" && item.callId === callId);
  const result = items.find((item) => item.type === "tool_result" && item.callId === callId);
  return {
    call: call as Extract<TranscriptItem, { type: "tool_call" }> | undefined,
    result: result as Extract<TranscriptItem, { type: "tool_result" }> | undefined,
  };
}

/** The session's events until `turn` ends, read from an iteration opened before the turn was sent. */
async function eventsUntilEnded(events: AsyncIterator<EngineEvent>, turn: TurnId): Promise<EngineEvent[]> {
  const seen: EngineEvent[] = [];
  while (true) {
    const step = await events.next();
    if (step.done) throw new Error(`The session's events ended before turn ${turn} ended`);
    seen.push(step.value);
    if (step.value.type === "turn.ended" && step.value.turn === turn) return seen;
  }
}

export function registerRunHookSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: run hooks`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);

    async function newSession(hooks?: RunHooks, workspace?: string): Promise<SessionId> {
      return newSessionOn(engine(), hooks, workspace ?? (await subject.workspace()));
    }

    async function newSessionOn(connection: Engine, hooks: RunHooks | undefined, workspace: string): Promise<SessionId> {
      const created = await connection.createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace,
        hooks,
      });
      return created.id;
    }

    function send(session: SessionId, text: string, delivery?: "queue"): Promise<TurnId> {
      return engine().send(session, { message: textMessage(text), delivery });
    }

    function readFileScenario(path: string): string {
      const readFileOf = subject.scenarios.readFile;
      if (readFileOf === undefined) throw new Error(`${subject.name} declares toolHooks but has no readFile scenario`);
      return readFileOf(path);
    }

    /** Resolves once the session's transcript shows a tool call. */
    async function untilToolCallShown(session: SessionId): Promise<void> {
      while (!(await transcriptOf(engine(), session)).some((item) => item.type === "tool_call")) {
        await pause(TRANSCRIPT_POLL_MS);
      }
    }

    test(
      "onRunEnd is called once per run end with the result awaitTurn answers and the run's final text",
      async () => {
        const { runEnds, onRunEnd } = recordingRunEnds();
        const session = await newSession({ onRunEnd });

        const answeredTurn = await send(session, subject.scenarios.reply("first answer"));
        const answeredResult = await engine().awaitTurn(answeredTurn);
        const silentTurn = await send(session, subject.scenarios.reply(""));
        const silentResult = await engine().awaitTurn(silentTurn);
        const failedTurn = await send(session, subject.scenarios.fail());
        const failedResult = await engine().awaitTurn(failedTurn);

        const ends = await runEnds.untilCount(3);
        expect(ends[0]).toEqual({ session, turn: answeredTurn, result: answeredResult, finalText: "first answer" });
        expect(ends[1]).toEqual({ session, turn: silentTurn, result: silentResult, finalText: null });
        expect(ends[2]).toMatchObject({ session, turn: failedTurn, result: failedResult });
        expect(ends).toHaveLength(3);
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "continue starts a new turn with the message and its end calls onRunEnd again",
      async () => {
        const continuation = subject.scenarios.reply("continued answer");
        const { runEnds, onRunEnd } = recordingRunEnds([{ action: "continue", message: continuation }]);
        const session = await newSession({ onRunEnd });

        const firstTurn = await send(session, subject.scenarios.reply("first answer"));
        const [first, continued] = await runEnds.untilCount(2);

        expect(first!.turn).toBe(firstTurn);
        expect(continued!.turn).not.toBe(firstTurn);
        expect(continued!.result.status).toBe("completed");
        expect(continued!.finalText).toBe("continued answer");
        expect(await engine().awaitTurn(continued!.turn)).toEqual(continued!.result);
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "stop drops a queued message and a later send still runs",
      async () => {
        if (!harnessCapabilities().has("queue")) return;
        const { runEnds, onRunEnd } = recordingRunEnds([{ action: "stop" }]);
        const session = await newSession({ onRunEnd });
        const runningTurn = await send(session, subject.scenarios.slowReply());
        // Busy, so only the stop can end it.
        const queuedTurn = await send(session, subject.scenarios.busy(), "queue");
        try {
          expect((await engine().awaitTurn(runningTurn)).status).toBe("completed");
          expect(await engine().awaitTurn(queuedTurn)).toEqual({ status: "interrupted" });
        } finally {
          await engine().interrupt(session);
        }
        expect((await runEnds.untilCount(1))[0]!.turn).toBe(runningTurn);
        expect((await engine().getSession(session)).status).toBe("idle");

        const laterTurn = await send(session, subject.scenarios.reply("after the stop"));
        expect((await engine().awaitTurn(laterTurn)).status).toBe("completed");
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "onUsage is called during the active run, one call at a time",
      async () => {
        const startedCalls = new Recording<RunUsage>();
        const finishedCalls = new Recording<RunUsage>();
        let runningCalls = 0;
        let mostRunningCalls = 0;
        const onUsage = async (usage: RunUsage) => {
          runningCalls += 1;
          mostRunningCalls = Math.max(mostRunningCalls, runningCalls);
          startedCalls.add(usage);
          await pause(USAGE_HOOK_HOLD_MS);
          runningCalls -= 1;
          finishedCalls.add(usage);
          return "continue" as const;
        };
        const session = await newSession({ onUsage });
        const turn = await send(session, subject.scenarios.reportUsage());
        try {
          await finishedCalls.untilCount(1);
        } finally {
          await engine().interrupt(session);
        }
        expect(await engine().awaitTurn(turn)).toEqual({ status: "interrupted" });
        while (finishedCalls.entries.length < startedCalls.entries.length) {
          await finishedCalls.untilCount(startedCalls.entries.length);
        }

        expect(mostRunningCalls).toBe(1);
        for (const usage of startedCalls.entries) {
          expect(usage).toMatchObject({ session, turn });
          if (harnessCapabilities().has("contextUsage")) expect(usage.context.usedTokens).toBeGreaterThan(0);
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "onUsage stop interrupts the run and onRunEnd follows with interrupted",
      async () => {
        const { runEnds, onRunEnd } = recordingRunEnds();
        const session = await newSession({ onRunEnd, onUsage: () => "stop" });
        const turn = await send(session, subject.scenarios.reportUsage());
        try {
          expect(await engine().awaitTurn(turn)).toEqual({ status: "interrupted" });
        } finally {
          await engine().interrupt(session);
        }
        expect((await runEnds.untilCount(1))[0]).toMatchObject({ turn, result: { status: "interrupted" } });
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "a throwing onUsage counts as continue",
      async () => {
        const failedCalls = new Recording<RunUsage>();
        const onUsage = (usage: RunUsage): never => {
          failedCalls.add(usage);
          throw new Error("usage hook failed");
        };
        const session = await newSession({ onUsage });
        const turn = await send(session, subject.scenarios.reportUsage());
        try {
          await failedCalls.untilCount(1);
          await pause(NO_INTERRUPT_GRACE_MS);
          expect((await engine().getSession(session)).status).toBe("running");
        } finally {
          await engine().interrupt(session);
        }
        expect(await engine().awaitTurn(turn)).toEqual({ status: "interrupted" });
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "a throwing onRunEnd counts as done: a queued message still runs",
      async () => {
        const failedCalls = new Recording<RunEnd>();
        const onRunEnd = (runEnd: RunEnd): never => {
          failedCalls.add(runEnd);
          throw new Error("run end hook failed");
        };
        const session = await newSession({ onRunEnd });
        const isQueueDeclared = harnessCapabilities().has("queue");
        const firstTurn = await send(session, subject.scenarios.slowReply());
        const queuedTurn = isQueueDeclared ? await send(session, subject.scenarios.reply("queued"), "queue") : undefined;

        expect((await engine().awaitTurn(firstTurn)).status).toBe("completed");
        if (queuedTurn !== undefined) expect((await engine().awaitTurn(queuedTurn)).status).toBe("completed");
        const ends = await failedCalls.untilCount(queuedTurn === undefined ? 1 : 2);
        expect(ends.map((end) => end.turn)).toEqual(queuedTurn === undefined ? [firstTurn] : [firstTurn, queuedTurn]);
        expect((await engine().getSession(session)).status).toBe("idle");
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "attachHooks on a second connection receives the next run end; it fails not_found for an unknown session",
      async () => {
        const session = await newSession();
        const second = await subject.connect();
        try {
          const { runEnds, onRunEnd } = recordingRunEnds();
          await second.attachHooks(session, { onRunEnd });
          const turn = await send(session, subject.scenarios.reply("seen by the second connection"));
          expect((await runEnds.untilCount(1))[0]).toMatchObject({ session, turn });

          const unknown = await rejectionOf(second.attachHooks(UNKNOWN_SESSION, { onRunEnd }));
          expect(unknown).toBeInstanceOf(EngineError);
          expect(unknown).toMatchObject({ code: "not_found" });
        } finally {
          await second.close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test("attachHooks with beforeTool on a session created without it fails invalid_input", async () => {
      const session = await newSession();
      const error = await rejectionOf(engine().attachHooks(session, { beforeTool: ALLOW_EVERY_TOOL }));
      expect(error).toBeInstanceOf(EngineError);
      expect(error).toMatchObject({ code: "invalid_input" });
    });

    test("createSession with beforeTool on a harness without toolHooks fails unsupported and leaves no session", async () => {
      if (harnessCapabilities().has("toolHooks")) return;
      const workspace = await subject.workspace();
      const creation = engine().createSession({
        agent: EMPTY_AGENT,
        harness: subject.harness,
        model: subject.model,
        workspace,
        hooks: { beforeTool: ALLOW_EVERY_TOOL },
      });
      const error = await rejectionOf(creation);
      expect(error).toBeInstanceOf(EngineError);
      expect(error).toMatchObject({ code: "unsupported", capability: "toolHooks" });
      expect((await engine().list({ workspace })).items).toEqual([]);
    });

    test(
      "beforeTool denies a write outside the allowed root and allows one inside, seeing each call whole",
      async () => {
        if (!harnessCapabilities().has("toolHooks")) return;
        const workspace = await subject.workspace();
        const { calls, beforeTool } = pathGuard(workspace);
        const session = await newSession({ beforeTool }, workspace);
        const outsidePath = `../outside-${crypto.randomUUID()}.txt`;

        const deniedTurn = await send(session, subject.scenarios.writeFile(outsidePath, LONG_CONTENT));
        expect((await engine().awaitTurn(deniedTurn)).status).toBe("completed");
        const allowedTurn = await send(session, subject.scenarios.writeFile("inside.txt", "landed"));
        expect((await engine().awaitTurn(allowedTurn)).status).toBe("completed");

        const [denied, allowed] = await calls.untilCount(2);
        expect(existsSync(resolve(workspace, outsidePath))).toBe(false);
        expect(await readFile(join(workspace, "inside.txt"), "utf8")).toBe("landed");
        expect(denied).toMatchObject({ session, turn: deniedTurn });
        expect(denied!.writes).toEqual([resolve(workspace, outsidePath)]);
        expect(allowed).toMatchObject({ session, turn: allowedTurn, writes: [join(workspace, "inside.txt")] });

        const transcript = await transcriptWhen(engine(), session, (items) => {
          const { result: deniedResult } = itemsOfCall(items, denied!.callId);
          const { result: allowedResult } = itemsOfCall(items, allowed!.callId);
          return deniedResult?.output !== "" && allowedResult !== undefined;
        });
        const deniedItems = itemsOfCall(transcript, denied!.callId);
        expect(deniedItems.call).toBeDefined();
        if (subject.toolHookLimits?.isFileCallSeenAsItem) {
          expect(denied!.name).toBe(deniedItems.call!.name);
          expect(JSON.stringify(denied!.input)).toContain(JSON.stringify(resolve(workspace, outsidePath)));
        } else {
          expect(denied!.name).toBe(subject.toolNames.write!);
          expect(JSON.stringify(denied!.input)).toContain(JSON.stringify(LONG_CONTENT));
        }
        expect(deniedItems.result).toMatchObject({ isError: true });
        expect(deniedItems.result!.output).toContain(OUTSIDE_ROOT_REASON_LINE);
        expect(itemsOfCall(transcript, allowed!.callId).result).toMatchObject({ isError: false });
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "a throwing decide denies the call: it does not run and its result is an error",
      async () => {
        if (!harnessCapabilities().has("toolHooks")) return;
        const workspace = await subject.workspace();
        const decide = (): never => {
          throw new Error("decide failed");
        };
        const session = await newSession({ beforeTool: { decide } }, workspace);

        const turn = await send(session, subject.scenarios.writeFile("never.txt", "never"));
        expect((await engine().awaitTurn(turn)).status).toBe("completed");

        expect(existsSync(join(workspace, "never.txt"))).toBe(false);
        const transcript = await transcriptWhen(engine(), session, (items) =>
          items.some((item) => item.type === "tool_result" && item.output !== ""),
        );
        const result = transcript.find((item) => item.type === "tool_result");
        expect(result).toMatchObject({ isError: true });
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "a read-only tool reaches decide only when alsoTools names it, or alsoTools naming it fails where it never asks",
      async () => {
        if (!harnessCapabilities().has("toolHooks")) return;
        const readToolName = subject.toolNames.read;
        if (readToolName === undefined) throw new Error(`${subject.name} declares toolHooks but names no read tool`);

        const ungatedWorkspace = await subject.workspace();
        await writeFile(join(ungatedWorkspace, "notes.txt"), "read me");
        const ungated = pathGuard(ungatedWorkspace);
        const ungatedSession = await newSession({ beforeTool: ungated.beforeTool }, ungatedWorkspace);
        const ungatedTurn = await send(ungatedSession, readFileScenario("notes.txt"));
        expect((await engine().awaitTurn(ungatedTurn)).status).toBe("completed");
        expect(ungated.calls.entries).toEqual([]);

        const gatedWorkspace = await subject.workspace();
        await writeFile(join(gatedWorkspace, "notes.txt"), "read me");
        const gated = pathGuard(gatedWorkspace, [readToolName]);
        if (subject.toolHookLimits?.isReadToolUngateable) {
          const error = await rejectionOf(newSession({ beforeTool: gated.beforeTool }, gatedWorkspace));
          expect(error).toBeInstanceOf(EngineError);
          expect(error).toMatchObject({ code: "unsupported", capability: "toolHooks" });
          expect((await engine().list({ workspace: gatedWorkspace })).items).toEqual([]);
          return;
        }
        const gatedSession = await newSession({ beforeTool: gated.beforeTool }, gatedWorkspace);
        const gatedTurn = await send(gatedSession, readFileScenario("notes.txt"));
        expect((await engine().awaitTurn(gatedTurn)).status).toBe("completed");
        expect(await gated.calls.untilCount(1)).toEqual([
          expect.objectContaining({ session: gatedSession, turn: gatedTurn, name: readToolName, writes: [] }),
        ]);
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "a call made while no decide is registered waits and is decided after attachHooks on a new connection",
      async () => {
        if (!harnessCapabilities().has("toolHooks")) return;
        const workspace = await subject.workspace();
        const creator = await subject.connect();
        const session = await newSessionOn(creator, { beforeTool: ALLOW_EVERY_TOOL }, workspace);
        await creator.close();

        const turn = await send(session, subject.scenarios.writeFile("waited.txt", "after the attach"));
        await untilToolCallShown(session);
        await pause(UNDECIDED_WATCH_MS);
        expect(existsSync(join(workspace, "waited.txt"))).toBe(false);
        expect((await engine().getSession(session)).status).toBe("running");

        const second = await subject.connect();
        try {
          const withoutBeforeTool = await rejectionOf(second.attachHooks(session, { onRunEnd: () => ({ action: "done" }) }));
          expect(withoutBeforeTool).toBeInstanceOf(EngineError);
          expect(withoutBeforeTool).toMatchObject({ code: "invalid_input" });

          const { calls, beforeTool } = pathGuard(workspace);
          await second.attachHooks(session, { beforeTool });
          expect((await engine().awaitTurn(turn)).status).toBe("completed");
          const [call] = await calls.untilCount(1);
          expect(await readFile(join(workspace, "waited.txt"), "utf8")).toBe("after the attach");
          expect(itemsOfCall(await transcriptOf(engine(), session), call!.callId).call).toBeDefined();
        } finally {
          await second.close();
        }
      },
      TURN_TIMEOUT_MS,
    );

    test(
      "the approval of a gated call shows in no dialog event, pending dialog or native item",
      async () => {
        if (!harnessCapabilities().has("toolHooks")) return;
        const workspace = await subject.workspace();
        const heldCalls = new Recording<ToolCallRequest>();
        let releaseCall: (decision: ToolDecision) => void = () => undefined;
        const decide = (call: ToolCallRequest) =>
          new Promise<ToolDecision>((resolveDecision) => {
            releaseCall = resolveDecision;
            heldCalls.add(call);
          });
        const session = await newSession({ beforeTool: { decide } }, workspace);
        const events = engine().events({ session })[Symbol.asyncIterator]();
        try {
          const turn = await send(session, subject.scenarios.writeFile("held.txt", "held"));
          const [heldCall] = await heldCalls.untilCount(1);
          if (harnessCapabilities().has("dialogs")) expect(await engine().pendingDialogs(session)).toEqual([]);
          releaseCall({ allow: true });

          const seen = await eventsUntilEnded(events, turn);
          expect(seen.filter((event) => event.type.startsWith("dialog."))).toEqual([]);
          const transcript = await transcriptOf(engine(), session);
          const isApprovalItem = (item: TranscriptItem) =>
            item.type === "native" && JSON.stringify(item.data).includes(heldCall!.callId);
          expect(transcript.filter(isApprovalItem)).toEqual([]);
          expect(await readFile(join(workspace, "held.txt"), "utf8")).toBe("held");
        } finally {
          await events.return?.();
        }
      },
      TURN_TIMEOUT_MS,
    );
  });
}

/** The rejection of `operation`; fails the test when it resolves. */
async function rejectionOf(operation: Promise<unknown>): Promise<unknown> {
  return operation.then(
    (value) => {
      throw new Error(`Expected a rejection, the operation resolved with ${JSON.stringify(value)}`);
    },
    (rejection: unknown) => rejection,
  );
}
