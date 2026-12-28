// Conformance suite of the tool server kit through an engine: a role's session gets the tools the role names, their
// calls reach the server, and a tool can wake the session.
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
import { createToolServer, type Tool, type ToolContext, type ToolServer } from "harness-bridge/tools";

import {
  transcriptOf,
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

type ReceivedCall = { tool: string; session: SessionId; role: string; input: { [key: string]: Json } };

type GrantedInput = { marker: string; wake?: string };

export function registerToolServerSuite(subject: ConformanceSubject): void {
  if (!hasToolScenarios(subject.scenarios)) return;
  const scenarios = subject.scenarios;

  describe(`${subject.name}: tool server`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);
    const receivedCalls: ReceivedCall[] = [];
    let server: ToolServer | undefined;

    beforeAll(async () => {
      server = await createToolServer({
        name: SERVER_NAME,
        engine: engine(),
        tools: [grantedTool(receivedCalls), withheldTool(receivedCalls)],
      });
    });
    afterAll(async () => {
      await server?.close();
    });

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

      const items = await transcriptOf(engine(), session);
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

      const items = await transcriptOf(engine(), session);
      expect(items.filter((item) => isUserItemOf(item, line))).not.toEqual([]);
    }, TURN_TIMEOUT_MS);
  });
}

function hasToolScenarios(scenarios: ConformanceScenarios): scenarios is ConformanceScenarios & ToolScenarios {
  return scenarios.listServerTools !== undefined && scenarios.callServerTool !== undefined;
}

type ToolResultItem = Extract<TranscriptItem, { type: "tool_result" }>;
type UserItem = Extract<TranscriptItem, { type: "user" }>;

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

function grantedTool(receivedCalls: ReceivedCall[]): Tool {
  return {
    name: GRANTED_TOOL,
    description: "The tool the conformance role may call.",
    inputSchema: { type: "object", properties: { marker: { type: "string" }, wake: { type: "string" } } },
    async call(input, context) {
      receivedCalls.push(receivedCall(GRANTED_TOOL, input, context));
      if (typeof input.wake === "string") await context.wake(input.wake);
      return { text: grantedOutput(String(input.marker)) };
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
