// `runRole`: starts a session from a `Role` on any `Engine` and answers it with the role's handoff (contract `role-files`).
// - Harness and capabilities are checked through `engine.harnesses()` before `createSession`, so a refused run leaves
//   no session behind
// - The `AgentDefinition` comes from `resolveLayers` (src/places/merge.ts) over the one role layer plus the run's
//   harness/model/thinking as the thread's deviations, so it is built from the role alone (prefix stays cacheable);
//   task and briefing travel only in the first turn's `send`
// - `resolveLayers` dedups by identity, so an item a role lists twice (a context file, tool or extras list item) is
//   sent once, where the pre-places definition sent it twice
// - With `run.places` the role sits between the global and project layers (`resolveRoleInPlaces`), the run's
//   harness/model/thinking winning over `places.deviations`, and the Pi extras are completed (`places/piExtras.ts`); without it no global or
//   project file is read and the extras go to the engine as the role writes them
// - Tool servers (contract `tool-server`): one grant per server of the resolved `serverTools`, issued before
//   `createSession` (its MCP entry joins the definition after the role's own), bound to the session before the first
//   `send`, revoked when `createSession`, a bind or that `send` rejects; a server is used only through its `ToolServer` type
// - `run.adaptAgent` has the last word on the definition; its throwing revokes the grants like a rejected `createSession`
// - The turn's final message is the handoff; only when that is missing or invalid is the agent asked for it again
//   (`awaitHandoff`), so a slip in the format does not lose the run's work
// - `handoff` is marked handled at creation: a rejection the caller awaits late raises no unhandled rejection
// Works with `role.ts` (types, `RoleRunError`) and the engine contract; never validates the output again.
import {
  EngineError,
  type AgentDefinition,
  type Awaitable,
  type Capability,
  type Engine,
  type HandoffResult,
  type Harness,
  type HarnessId,
  type JsonSchema,
  type SessionId,
  type TranscriptItem,
  type TurnId,
  type TurnResult,
  type TurnUsage,
  type UserContent,
} from "../contract";
import type { PlaceLayer } from "../places/layer";
import { emptyLayer, resolveLayers, roleLayer } from "../places/merge";
import { resolveRoleInPlaces } from "../places/resolvePlace";
import type { ResolvedPlace } from "../places/types";
import type { ToolGrant, ToolServer } from "../tools/types";
import { RoleRunError, type Role, type RoleRun, type RoleRunInput } from "./role";

export async function runRole<H>(engine: Engine, role: Role<H>, run: RoleRunInput): Promise<RoleRun<H>> {
  const place = await resolveRunPlace(role, run);
  const { harness, model, thinking } = place;

  await requireHarness(engine, harness, role.hasHandoff);
  const grants = issueGrants(role.name, place.serverTools, run.toolServers ?? []);
  const resolvedAgent: AgentDefinition = {
    ...place.definition,
    mcpServers: [...place.definition.mcpServers, ...grants.map((grant) => grant.mcpServer)],
  };
  const { session, turn } = await revokeOnFailure(grants, async () => {
    const session = await engine.createSession({
      agent: run.adaptAgent?.(resolvedAgent) ?? resolvedAgent,
      harness,
      model,
      workspace: run.workspace,
      ...(thinking === undefined ? {} : { thinking }),
      ...(run.title === undefined ? {} : { title: run.title }),
      ...(run.visibility === undefined ? {} : { visibility: run.visibility }),
      ...(run.hooks === undefined ? {} : { hooks: run.hooks }),
    });
    await Promise.all(grants.map((grant) => grant.bind(session.id)));
    const turn = await engine.send(session.id, {
      message: firstTurnMessage(run),
      ...(role.handoffSchema === null ? {} : { outputSchema: role.handoffSchema }),
    });
    return { session, turn };
  });

  const handoff = settleHandoff<H>(engine, session.id, turn, role, run.onHandoffUsage);
  handoff.catch(() => {});
  return { session, handoff };
}

async function resolveRunPlace(role: Role, run: RoleRunInput): Promise<Omit<ResolvedPlace, "layers" | "version">> {
  const { harness, model, thinking } = run;
  if (run.places === undefined) {
    const runDeviations: PlaceLayer = { ...emptyLayer({ place: "thread" }), harness, model, thinking };
    return resolveLayers([roleLayer(role), runDeviations], run.workspace);
  }
  const { deviations, ...options } = run.places;
  const runOverrides = {
    ...(harness === undefined ? {} : { harness }),
    ...(model === undefined ? {} : { model }),
    ...(thinking === undefined ? {} : { thinking }),
  };
  return resolveRoleInPlaces(role, run.workspace, { ...deviations, ...runOverrides }, options);
}

async function requireHarness(engine: Engine, harnessId: HarnessId, needsStructuredOutput: boolean): Promise<void> {
  const harnesses = await engine.harnesses();
  const harness = harnesses.find((candidate) => candidate.id === harnessId);
  if (harness === undefined) {
    throw new EngineError("invalid_input", `Unknown harness ${harnessId}`);
  }
  if (needsStructuredOutput) requireCapability(harness, "structuredOutput");
}

function requireCapability(harness: Harness, capability: Capability): void {
  if (!harness.capabilities.has(capability)) {
    throw new EngineError("unsupported", `Harness ${harness.id} does not support ${capability}`, capability);
  }
}

/** One grant per server of `serverTools`, in its order; a server missing from `toolServers` rejects. */
function issueGrants(
  roleName: string,
  serverTools: { [serverName: string]: string[] },
  toolServers: readonly ToolServer[],
): ToolGrant[] {
  const servedTools = Object.entries(serverTools).map(([serverName, tools]) => {
    const server = toolServers.find((candidate) => candidate.name === serverName);
    if (server === undefined) {
      throw new EngineError("invalid_input", `Role ${roleName} names tool server ${serverName}, which is not running`);
    }
    return { server, tools };
  });
  return servedTools.map(({ server, tools }) => server.issue({ role: roleName, tools }));
}

/** Revoke every grant when `startRun` rejects, then pass its rejection on unchanged. */
async function revokeOnFailure<Started>(grants: readonly ToolGrant[], startRun: () => Promise<Started>): Promise<Started> {
  try {
    return await startRun();
  } catch (error) {
    // Settled, not all: a revoke fails for the same reason as a bind (the state file), and would hide the cause.
    await Promise.allSettled(grants.map((grant) => grant.revoke()));
    throw error;
  }
}

function firstTurnMessage(run: RoleRunInput): UserContent[] {
  const texts = run.briefing === undefined ? [run.task] : [run.briefing, run.task];
  return texts.map((text) => ({ type: "text", text }));
}

/**
 * The result of a turn sent with `schema` as its output schema. A turn whose output is missing or invalid completes with
 * the value `Engine.handoff` gives, `usage` null as a failed turn reports none; it stays failed when that gives none
 * either. `onUsage` gets what asking cost.
 */
export async function awaitHandoff(
  engine: Engine,
  session: SessionId,
  turn: TurnId,
  schema: JsonSchema,
  onUsage?: (usage: TurnUsage) => Awaitable<void>,
): Promise<TurnResult> {
  const result = await engine.awaitTurn(turn);
  if (result.status !== "failed" || result.reason === "error") return result;
  let asked: HandoffResult;
  try {
    asked = await engine.handoff(session, { schema });
  } catch (error) {
    // A harness without the capability, a service that went away: the turn's own failure is the answer.
    if (error instanceof EngineError) return result;
    throw error;
  }
  if (asked.usage !== null) await onUsage?.(asked.usage);
  return asked.status === "completed" ? { status: "completed", output: asked.output, usage: null } : result;
}

async function settleHandoff<H>(
  engine: Engine,
  session: SessionId,
  turn: TurnId,
  { hasHandoff, handoffSchema }: Role<H>,
  onUsage: RoleRunInput["onHandoffUsage"],
): Promise<H> {
  const result = await (handoffSchema === null ? engine.awaitTurn(turn) : awaitHandoff(engine, session, turn, handoffSchema, onUsage));
  if (result.status === "interrupted") {
    throw new RoleRunError("interrupted", session, `Turn ${turn} was interrupted`);
  }
  if (result.status === "failed") {
    const code = result.reason === "error" ? "failed" : "handoff_invalid";
    throw new RoleRunError(code, session, result.message);
  }
  // The handoff schema types the output as `H`; without a schema `H` is the role's text answer.
  if (hasHandoff) return result.output as H;
  return (await lastAssistantText(engine, session, turn)) as H;
}

async function lastAssistantText(engine: Engine, session: SessionId, turn: TurnId): Promise<string> {
  let lastText = "";
  let page = await engine.transcript(session);
  while (true) {
    for (const item of page.items) {
      if (isAssistantItemOf(item, turn)) lastText = item.text;
    }
    if (page.nextCursor === null) return lastText;
    page = await engine.transcript(session, { cursor: page.nextCursor });
  }
}

function isAssistantItemOf(item: TranscriptItem, turn: TurnId): item is TranscriptItem & { type: "assistant" } {
  return item.type === "assistant" && item.turn === turn;
}
