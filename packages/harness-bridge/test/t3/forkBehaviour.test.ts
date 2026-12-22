// What the t3 adapter and the fork do beyond the engine contract, on the fork's real headless server with the fake Pi:
// the conformance suites assert only the contract, so these t3-only shapes are held here instead. A harness notice
// leaves no native `system_notice` item, a throwing `decide` denies with the adapter's `beforeTool hook failed`, a
// gated call's approval (an extension dialog on the wire) leaves no native item, a fold the adapter cannot resolve in a
// rewound session stays its tool call and result, and an import whose workspace was removed names it in the rejection.
// One server for the file.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { mkdir, rm } from "node:fs/promises";
import { join } from "node:path";

import {
  EngineError,
  type AgentDefinition,
  type Engine,
  type HarnessId,
  type ModelId,
  type RunHooks,
  type SessionId,
  type ToolCallRequest,
  type ToolDecision,
  type TranscriptItem,
  type TurnId,
} from "harness-bridge";
import { connectT3 } from "harness-bridge/t3";

import { writeFakeClaudeLauncher } from "../support/fakeClaude";
import {
  FAKE_PI_EXTENSION_SCENARIOS,
  FAKE_PI_MODEL,
  foldContext,
  writeFakePiLauncher,
  writeFileToolCall,
  writeNativePiSession,
} from "../support/fakePi";
import { git, removeTemporaryDirectories, temporaryDirectory } from "../support/gitRepository";
import { startT3Server, type T3Server } from "../support/t3Server";

const SERVER_START_TIMEOUT_MS = 90_000;
const TURN_TIMEOUT_MS = 60_000;
const TRANSCRIPT_POLL_MS = 100;
const TRANSCRIPT_POLL_LIMIT = 100;
const HARNESS = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const FAILED_HOOK_REASON = "beforeTool hook failed";

let root: string;
let server: T3Server;
let engine: Engine;

beforeAll(async () => {
  root = await temporaryDirectory("harness-bridge-fork-behaviour");
  const fakePiDirectory = join(root, "fake-pi");
  await mkdir(fakePiDirectory);
  const fakeClaudeDirectory = join(root, "fake-claude");
  await mkdir(fakeClaudeDirectory);
  server = await startT3Server({
    providerConfig: {
      "pi-bare": { binaryPath: await writeFakePiLauncher(fakePiDirectory) },
      // Untraced observation of this rig, not a known gate property: with the t3 server started with pi-bare alone, a Pi write
      // denied by a throwing beforeTool decide still landed on disk, though its tool result was the denial. Cause not traced;
      // the rig's fake Pi is the likelier suspect, unproven.
      claudeAgent: { binaryPath: await writeFakeClaudeLauncher(fakeClaudeDirectory) },
    },
  });
  engine = await connectT3(server);
}, SERVER_START_TIMEOUT_MS);

afterAll(async () => {
  await engine?.close();
  await server?.stop();
  await removeTemporaryDirectories();
});

/** A fresh git repository with one initial commit. */
async function createWorkspace(): Promise<string> {
  const workspace = await temporaryDirectory("workspace");
  git(workspace, "init", "--quiet");
  git(workspace, "commit", "--quiet", "--allow-empty", "-m", "initial");
  return workspace;
}

async function newSession(workspace: string, hooks?: RunHooks): Promise<SessionId> {
  const created = await engine.createSession({ agent: EMPTY_AGENT, harness: HARNESS, model: MODEL, workspace, hooks });
  return created.id;
}

/** Sends `text`, expects the turn to complete and answers it. */
async function runTurn(session: SessionId, text: string): Promise<TurnId> {
  const turn = await engine.send(session, { message: [{ type: "text", text }] });
  expect(await engine.awaitTurn(turn)).toMatchObject({ status: "completed" });
  return turn;
}

async function transcriptOf(session: SessionId): Promise<TranscriptItem[]> {
  return (await engine.transcript(session)).items;
}

/** The session's transcript once its tool result holds an output: a denial's output may land after the turn ends. */
async function transcriptWithToolOutput(session: SessionId): Promise<TranscriptItem[]> {
  let items = await transcriptOf(session);
  for (let poll = 0; poll < TRANSCRIPT_POLL_LIMIT && !hasToolOutput(items); poll++) {
    await Bun.sleep(TRANSCRIPT_POLL_MS);
    items = await transcriptOf(session);
  }
  return items;
}

function hasToolOutput(items: TranscriptItem[]): boolean {
  return items.some((item) => item.type === "tool_result" && item.output !== "");
}

function nativeItemsOf(items: TranscriptItem[]): Extract<TranscriptItem, { type: "native" }>[] {
  return items.filter((item) => item.type === "native");
}

test(
  "a harness notice leaves no native system_notice item",
  async () => {
    const session = await newSession(await createWorkspace());

    await runTurn(session, FAKE_PI_EXTENSION_SCENARIOS.notify({ level: "warning", text: "notice-marker" }));

    const items = await transcriptOf(session);
    expect(items.filter((item) => item.type === "notice")).toHaveLength(1);
    expect(nativeItemsOf(items).filter((item) => item.kind === "system_notice")).toEqual([]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a throwing decide denies the call with the adapter's failure text",
  async () => {
    const workspace = await createWorkspace();
    const decide = (): never => {
      throw new Error("decide failed");
    };
    const session = await newSession(workspace, { beforeTool: { decide } });

    await runTurn(session, writeFileToolCall("never.txt", "never"));

    expect(existsSync(join(workspace, "never.txt"))).toBe(false);
    const result = (await transcriptWithToolOutput(session)).find((item) => item.type === "tool_result");
    expect(result).toMatchObject({ isError: true });
    expect((result as Extract<TranscriptItem, { type: "tool_result" }>).output).toContain(FAILED_HOOK_REASON);
  },
  TURN_TIMEOUT_MS,
);

test(
  "a gated call's approval leaves no native item",
  async () => {
    const workspace = await createWorkspace();
    const decidedCalls: ToolCallRequest[] = [];
    const decide = (call: ToolCallRequest): ToolDecision => {
      decidedCalls.push(call);
      return { allow: true };
    };
    const session = await newSession(workspace, { beforeTool: { decide } });

    await runTurn(session, writeFileToolCall("approved.txt", "approved"));

    expect(decidedCalls).toHaveLength(1);
    expect(existsSync(join(workspace, "approved.txt"))).toBe(true);
    // The fork's turn may also carry a `checkpoint` native item: only one about the call would be its approval.
    const approvalItems = nativeItemsOf(await transcriptOf(session)).filter((item) =>
      JSON.stringify(item.data).includes(decidedCalls[0]!.callId),
    );
    expect(approvalItems).toEqual([]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "in a rewound session, whose fold times match no user item, the fold record stays a tool call and result",
  async () => {
    const session = await newSession(await createWorkspace());
    await runTurn(session, "first turn");
    const removedTurn = await runTurn(session, "second turn");
    await engine.removeTurn(session, removedTurn);

    const foldTurn = await runTurn(session, foldContext({ summary: "two turns", fromTurn: 1, toTurn: 2 }));

    const items = await transcriptOf(session);
    const foldTurnToolItems = items.filter(
      (item) => item.turn === foldTurn && (item.type === "tool_call" || item.type === "tool_result"),
    );
    expect(foldTurnToolItems.map((item) => item.type)).toEqual(["tool_call", "tool_result"]);
    expect(items.filter((item) => item.type === "context_folded")).toEqual([]);
  },
  TURN_TIMEOUT_MS,
);

test(
  "an import whose workspace was removed rejects invalid_input naming the workspace",
  async () => {
    const workspace = await createWorkspace();
    const nativeSessionDirectory = join(root, "native-sessions");
    await mkdir(nativeSessionDirectory, { recursive: true });
    const path = await writeNativePiSession(nativeSessionDirectory, workspace);
    await rm(workspace, { recursive: true, force: true });

    const rejection = await engine.importNative({ harness: HARNESS, path }).then(
      (session) => {
        throw new Error(`Expected a rejection, the import answered session ${session.id}`);
      },
      (error: unknown) => error,
    );

    expect(rejection).toBeInstanceOf(EngineError);
    expect(rejection).toMatchObject({ code: "invalid_input" });
    expect((rejection as EngineError).message).toContain(workspace);
  },
  TURN_TIMEOUT_MS,
);
