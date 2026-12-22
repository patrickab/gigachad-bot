// Replacing a t3 session's agent definition (`setAgent`); declares no capability: `setAgent` needs none.
// - The session's harness (read from its thread) validates and translates the definition exactly as at `createSession`,
//   before anything reaches the fork; the PUT then replaces the stored definition and this connection's held one
// - The fork reads a thread's definition at every open of its harness process: a running process keeps its setup,
//   the next one loads the new definition. The PUT starts nothing and emits no event, so an equal definition changes
//   nothing observable
// - Gating is fixed for the session's lifetime: a session created with `beforeTool` keeps its tool gate. On pi-bare the
//   gate lives in the definition and needs the `alsoTools` it was created with, which only the creating connection
//   holds (the fork cannot give it back): another connection rejects `unsupported` / `toolHooks` rather than store an
//   ungated definition. Claude's gate is its runtime mode, so any connection can replace a gated Claude definition
// Works with `engine.ts` (delegates here), `agentDefinition.ts` (validation, translation, held definitions and gates),
// `runHooks.ts` (what gates a session) and `turnControl.ts` (the thread's projection).
import type { AgentDefinition, HarnessId, SessionId } from "harness-bridge";

import { translateDefinition, type ThreadDefinitions } from "./agentDefinition";
import { unsupported } from "./errors";
import { gatedAgent, isGatedThread, isToolGateInDefinition, type ToolGate } from "./runHooks";
import { projectionOf } from "./turnControl";
import type { Wire } from "./wire";
import type { T3Thread } from "./wireTypes";

export async function setAgent(
  wire: Wire,
  definitions: ThreadDefinitions,
  id: SessionId,
  agent: AgentDefinition,
): Promise<void> {
  const { thread } = await projectionOf(wire, id);
  const harness = thread.providerInstanceId as HarnessId;
  const toolGate = toolGateToKeep(thread, harness, definitions);
  const definition = await translateDefinition(harness, gatedAgent(agent, harness, toolGate));
  await definitions.put(id, definition, toolGate);
}

/** The tool gate a gated session's new definition must carry again; `undefined` where it carries none. */
function toolGateToKeep(thread: T3Thread, harness: HarnessId, definitions: ThreadDefinitions): ToolGate | undefined {
  if (!isGatedThread(thread)) return undefined;
  const toolGate = definitions.heldToolGateOf(thread.id);
  if (toolGate === undefined && isToolGateInDefinition(harness)) {
    throw unsupported(
      "toolHooks",
      `session ${thread.id} was created with beforeTool on another connection, so this one cannot rebuild its tool gate`,
    );
  }
  return toolGate;
}
