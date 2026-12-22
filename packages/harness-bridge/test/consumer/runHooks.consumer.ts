// Consumer type-check fixture for contract `run-hooks`, checked by `bun run types` only (never run).
// Imports from `harness-bridge` and `harness-bridge/t3` alone, the way agent-factory does: builds a `RunHooks`, passes
// it to `createSession` and `attachHooks`, narrows `ToolDecision`, `RunEndDecision` and `writes` exhaustively and uses
// `toolHooks` as a `Capability`.
import type {
  AgentDefinition,
  Awaitable,
  Capability,
  ContextUsage,
  HarnessId,
  Json,
  ModelId,
  RunEnd,
  RunEndDecision,
  RunHooks,
  RunUsage,
  SessionId,
  ToolCallRequest,
  ToolDecision,
  TurnId,
  TurnResult,
  TurnUsage,
  UsageDecision,
} from "harness-bridge";
import { connectT3 } from "harness-bridge/t3";

const TOOL_HOOKS: Capability = "toolHooks";
const OUTPUT_TOKEN_LIMIT = 100_000;

function assertNever(value: never): never {
  throw new Error(`unhandled variant ${JSON.stringify(value)}`);
}

function describeWrites(writes: ToolCallRequest["writes"]): string {
  if (writes === "unknown") return "writes unknown targets";
  return `writes ${writes.join(", ")}`;
}

function describeDecision(decision: ToolDecision): string {
  switch (decision.allow) {
    case true:
      return "allowed";
    case false:
      return `denied: ${decision.reason}`;
    default:
      return assertNever(decision);
  }
}

function describeRunEndDecision(decision: RunEndDecision): string {
  switch (decision.action) {
    case "done":
      return "done";
    case "continue":
      return `continue with ${decision.message}`;
    case "stop":
      return "stop";
    default:
      return assertNever(decision);
  }
}

function describeCall(call: ToolCallRequest): string {
  const session: SessionId = call.session;
  const turn: TurnId = call.turn;
  const input: Json = call.input;
  return `${session} ${turn} ${call.callId} ${call.name} ${JSON.stringify(input)}`;
}

function isInsideWorkspace(call: ToolCallRequest, workspace: string): boolean {
  return call.writes !== "unknown" && call.writes.every((path) => path.startsWith(workspace));
}

function buildHooks(workspace: string): RunHooks {
  return {
    beforeTool: {
      alsoTools: ["read"],
      decide(call: ToolCallRequest): Awaitable<ToolDecision> {
        const decision: ToolDecision = isInsideWorkspace(call, workspace)
          ? { allow: true }
          : { allow: false, reason: `${describeWrites(call.writes)} outside ${workspace}` };
        void [describeCall(call), describeDecision(decision)];
        return decision;
      },
    },
    async onRunEnd(run: RunEnd): Promise<RunEndDecision> {
      const result: TurnResult = run.result;
      const finalText: string | null = run.finalText;
      const decision: RunEndDecision =
        result.status === "completed" && finalText === null ? { action: "continue", message: "Report what you did." } : { action: "done" };
      void describeRunEndDecision(decision);
      return decision;
    },
    onUsage(usage: RunUsage): UsageDecision {
      const run: TurnUsage = usage.run;
      const context: ContextUsage = usage.context;
      void context.windowTokens;
      return run.outputTokens > OUTPUT_TOKEN_LIMIT ? "stop" : "continue";
    },
  };
}

export async function registersHooks(url: string, token: string, workspace: string, agent: AgentDefinition): Promise<void> {
  const engine = await connectT3({ url, token });
  const harness = (await engine.harnesses()).find((candidate) => candidate.capabilities.has(TOOL_HOOKS));
  if (harness === undefined) return;
  const hooks = buildHooks(workspace);
  const session = await engine.createSession({
    agent,
    harness: harness.id as HarnessId,
    model: harness.models[0]!.id as ModelId,
    workspace,
    hooks,
  });
  await engine.attachHooks(session.id, hooks);
  await engine.attachHooks(session.id, { onRunEnd: () => ({ action: "stop" }) });
  await engine.close();
}
