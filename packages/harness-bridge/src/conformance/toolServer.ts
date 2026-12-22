// Conformance suite: the tool server kit end to end through an engine. A session started with `runRole` from a role
// whose `serverTools` names one of a tool server's two tools lists exactly that tool, its call reaches the tool with
// the session's id and the role's name, the other tool is refused without running, a wake from the tool becomes a
// `context_injected` item of the session (a `user` item where the harness cannot inject context), and a tool's UI-only
// output reaches `onUiOnly` but no transcript item or session event.
// - Runs only when the subject has both scenarios `listServerTools` and `callServerTool`; the wake tests are gated by
//   the capability the server wakes through: `injectContext` where the harness declares it, else a `steer` send
// - Asserts nothing harness-specific: a tool call's name differs per harness (`mcp__<server>__<tool>` on Pi)
// Uses the `Engine` contract, `runRole` and `harness-bridge/tools` only; this is the one suite that loads the MCP SDK.
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  runRole,
  type EngineEvent,
  type Json,
  type Role,
  type SessionId,
  type TranscriptItem,
  type TurnId,
} from "harness-bridge";
import { createToolServer, type Tool, type ToolContext, type ToolServer, type UiOnlyPart } from "harness-bridge/tools";

import {
  transcriptWhen,
  useEngine,
  useHarnessCapabilities,
  type ConformanceScenarios,
  type ConformanceSubject,
} from "./subject";

const TURN_TIMEOUT_MS = 60_000;
const SERVER_NAME = "conformance-tools";
const ROLE_NAME = "conformance-tool-user";
const GRANTED_TOOL = "granted_tool";
const WITHHELD_TOOL = "withheld_tool";

type ToolScenarios = {
  listServerTools(server: string): string;
  callServerTool(server: string, tool: string, input: { [key: string]: Json }): string;
};

/** What a tool saw of one call. */
type ReceivedCall = { tool: string; session: SessionId; role: string; input: { [key: string]: Json } };

type GrantedInput = { marker: string; wake?: string };

export function registerToolServerSuite(subject: ConformanceSubject): void {
  if (!hasToolScenarios(subject.scenarios)) return;
  const scenarios = subject.scenarios;

  describe(`${subject.name}: tool server`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    const receivedCalls: ReceivedCall[] = [];
    const uiOnlyParts: UiOnlyPart[] = [];
    let server: ToolServer | undefined;

    beforeAll(async () => {
      server = await createToolServer({
        name: SERVER_NAME,
        engine: engine(),
        tools: [grantedTool(receivedCalls), withheldTool(receivedCalls)],
        onUiOnly: (part) => uiOnlyParts.push(part),
      });
    });
    afterAll(async () => {
      await server?.close();
    });

    /** A session started by `runRole` whose first turn lists the server's tools; answers the listed names. */
    const startSession = async (): Promise<{ session: SessionId; listedTools: Json }> => {
      const run = await runRole(engine(), toolUserRole(subject), {
        workspace: await subject.workspace(),
        task: scenarios.listServerTools(SERVER_NAME),
        toolServers: [server!],
      });
      const listedTools = JSON.parse(await run.handoff) as Json;
      return { session: run.session.id, listedTools };
    };

    const callTool = async (session: SessionId, tool: string, input: { [key: string]: Json }): Promise<TurnId> => {
      const text = scenarios.callServerTool(SERVER_NAME, tool, input);
      const turn = await engine().send(session, { message: [{ type: "text", text }] });
      expect(await engine().awaitTurn(turn)).toMatchObject({ status: "completed" });
      return turn;
    };

    const toolResultsOf = async (session: SessionId, turn: TurnId) => {
      const { items } = await engine().transcript(session);
      return items.filter((item): item is ToolResultItem => item.type === "tool_result" && item.turn === turn);
    };

    test("the session lists exactly the tool its role names", async () => {
      const { listedTools } = await startSession();

      expect(listedTools).toEqual([GRANTED_TOOL]);
    }, TURN_TIMEOUT_MS);

    test("a call reaches the tool with the session and the role, and its text is the tool result", async () => {
      const { session } = await startSession();
      const input: GrantedInput = { marker: uniqueMarker("call") };

      const turn = await callTool(session, GRANTED_TOOL, input);

      expect(receivedCalls.filter((call) => call.input.marker === input.marker)).toEqual([
        { tool: GRANTED_TOOL, session, role: ROLE_NAME, input },
      ]);
      const results = await toolResultsOf(session, turn);
      expect(results.map(({ output, isError }) => ({ output, isError }))).toEqual([
        { output: grantedOutput(input.marker), isError: false },
      ]);
    }, TURN_TIMEOUT_MS);

    test("a call of a tool the role does not name is refused without running", async () => {
      const { session } = await startSession();
      const input = { marker: uniqueMarker("withheld") };

      const turn = await callTool(session, WITHHELD_TOOL, input);

      expect(receivedCalls.filter((call) => call.input.marker === input.marker)).toEqual([]);
      const results = await toolResultsOf(session, turn);
      expect(results.map((result) => result.isError)).toEqual([true]);
    }, TURN_TIMEOUT_MS);

    /** Calls the granted tool with a wake line; answers the line once its item arrived and every turn has ended. */
    const wakeFromTool = async (session: SessionId, isWakeItem: (item: TranscriptItem, line: string) => boolean) => {
      const line = uniqueMarker("wake-line");
      const events = engine().events({ session })[Symbol.asyncIterator]();
      try {
        await callTool(session, GRANTED_TOOL, { marker: uniqueMarker("wake"), wake: line });
        await untilItemAndTurnsEnded(events, (item) => isWakeItem(item, line), line);
      } finally {
        await events.return?.();
      }
      return line;
    };

    test("a wake from the tool becomes injected context with the line, not a user item", async () => {
      if (!harnessCapabilities().has("injectContext")) return;
      const { session } = await startSession();

      const line = await wakeFromTool(session, isInjectionOf);

      const items = await transcriptWhen(engine(), session, (all) => all.some((item) => isInjectionOf(item, line)));
      expect(items.filter((item) => isInjectionOf(item, line))).toMatchObject([
        { summary: line, outcome: "info", source: { kind: "toolServer", server: SERVER_NAME }, react: true },
      ]);
      expect(items.filter((item) => isUserItemOf(item, line))).toEqual([]);
    }, TURN_TIMEOUT_MS);

    test("a wake from the tool becomes a user item with the line where the harness cannot inject context", async () => {
      const capabilities = harnessCapabilities();
      if (!capabilities.has("steer") || capabilities.has("injectContext")) return;
      const { session } = await startSession();

      const line = await wakeFromTool(session, isUserItemOf);

      const items = await transcriptWhen(engine(), session, (all) => all.some((item) => isUserItemOf(item, line)));
      expect(items.filter((item) => isUserItemOf(item, line))).not.toEqual([]);
    }, TURN_TIMEOUT_MS);

    test("a UI-only output reaches onUiOnly and no transcript item or event of the session", async () => {
      const { session } = await startSession();
      const input: GrantedInput = { marker: uniqueMarker("ui-only") };
      const events = engine().events({ session })[Symbol.asyncIterator]();
      let sessionEvents: EngineEvent[];
      try {
        const turn = await callTool(session, GRANTED_TOOL, input);
        sessionEvents = await eventsUntilTurnEnded(events, turn);
      } finally {
        await events.return?.();
      }

      const uiOnlyContent = uiOnlyContentOf(input.marker);
      const parts = uiOnlyParts.filter((part) => part.session === session);
      expect(parts).toMatchObject([{ session, role: ROLE_NAME, tool: GRANTED_TOOL, content: uiOnlyContent }]);
      const { items } = await engine().transcript(session);
      const uiOnlyMarker = String(uiOnlyContent.uiOnlyMarker);
      expect(items.filter((item) => JSON.stringify(item).includes(uiOnlyMarker))).toEqual([]);
      expect(sessionEvents.filter((event) => JSON.stringify(event).includes(uiOnlyMarker))).toEqual([]);
    }, TURN_TIMEOUT_MS);
  });
}

function hasToolScenarios(scenarios: ConformanceScenarios): scenarios is ConformanceScenarios & ToolScenarios {
  return scenarios.listServerTools !== undefined && scenarios.callServerTool !== undefined;
}

type ToolResultItem = Extract<TranscriptItem, { type: "tool_result" }>;
type UserItem = Extract<TranscriptItem, { type: "user" }>;

/** A role that may use only the granted tool of the suite's server. */
function toolUserRole(subject: ConformanceSubject): Role<string> {
  return {
    name: ROLE_NAME,
    path: join(tmpdir(), `${ROLE_NAME}.md`),
    defaults: { harness: subject.harness, model: subject.model },
    hasHandoff: false,
    systemPrompt: "",
    tools: [],
    mcpServers: [],
    skills: [],
    contextFiles: [],
    handoffSchema: null,
    harnessExtras: {},
    serverTools: { [SERVER_NAME]: [GRANTED_TOOL] },
  };
}

/** Records the call, wakes the session with `input.wake` when given, and returns UI-only output beside its text. */
function grantedTool(receivedCalls: ReceivedCall[]): Tool {
  return {
    name: GRANTED_TOOL,
    description: "The tool the conformance role may call.",
    inputSchema: { type: "object", properties: { marker: { type: "string" }, wake: { type: "string" } } },
    async call(input, context) {
      receivedCalls.push(receivedCall(GRANTED_TOOL, input, context));
      if (typeof input.wake === "string") await context.wake(input.wake);
      const marker = String(input.marker);
      return { text: grantedOutput(marker), uiOnly: uiOnlyContentOf(marker) };
    },
  };
}

function withheldTool(receivedCalls: ReceivedCall[]): Tool {
  return {
    name: WITHHELD_TOOL,
    description: "A tool the conformance role does not name.",
    inputSchema: { type: "object", properties: { marker: { type: "string" } } },
    async call(input, context) {
      receivedCalls.push(receivedCall(WITHHELD_TOOL, input, context));
      return { text: "withheld tool ran" };
    },
  };
}

function receivedCall(tool: string, input: { [key: string]: Json }, context: ToolContext): ReceivedCall {
  return { tool, session: context.session, role: context.role, input };
}

function grantedOutput(marker: string): string {
  return `granted tool answered ${marker}`;
}

function uiOnlyContentOf(marker: string): { [key: string]: Json } {
  return { uiOnlyMarker: `ui-only-content-${marker}` };
}

function uniqueMarker(purpose: string): string {
  return `${purpose}-${crypto.randomUUID().slice(0, 8)}`;
}

function userTextOf(item: UserItem): string {
  return item.content.map((part) => (part.type === "text" ? part.text : "")).join("");
}

function isUserItemOf(item: TranscriptItem, line: string): boolean {
  return item.type === "user" && userTextOf(item) === line;
}

function isInjectionOf(item: TranscriptItem, line: string): boolean {
  return item.type === "context_injected" && item.text === line;
}

/** Every event of the stream up to and including `turn.ended` of `turn`. */
async function eventsUntilTurnEnded(events: AsyncIterator<EngineEvent>, turn: TurnId): Promise<EngineEvent[]> {
  const collected: EngineEvent[] = [];
  while (true) {
    const step = await events.next();
    if (step.done) throw new Error(`The events ended before turn ${turn} did`);
    collected.push(step.value);
    if (step.value.type === "turn.ended" && step.value.turn === turn) return collected;
  }
}

/** Reads the stream until an item `isWanted` accepts was seen and every turn it started has ended. */
async function untilItemAndTurnsEnded(
  events: AsyncIterator<EngineEvent>,
  isWanted: (item: TranscriptItem) => boolean,
  line: string,
): Promise<void> {
  const runningTurns = new Set<TurnId>();
  let isLineSeen = false;
  while (!isLineSeen || runningTurns.size > 0) {
    const step = await events.next();
    if (step.done) throw new Error(`The events ended before the wake item with '${line}' arrived`);
    const event = step.value;
    if (event.type === "turn.started") runningTurns.add(event.turn);
    if (event.type === "turn.ended") runningTurns.delete(event.turn);
    const isItemEvent = event.type === "item.added" || event.type === "item.updated";
    if (isItemEvent && isWanted(event.item)) isLineSeen = true;
  }
}
