// Runs a role as an agent session on any engine and answers with its handoff.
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

/**
 * Starts a session of `role` and sends it briefing and task as its first message.
 * - A harness, capability or tool server that does not fit rejects before a session exists
 * - `handoff` settles when the first turn ended: the role's typed handoff, or the turn's last text for a role without
 *   one. It rejects `RoleRunError`
 */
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
  // A caller may await it late: a rejection until then must not count as unhandled.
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
    await Promise.all(grants.map(revokeOrLog));
    throw error;
  }
}

async function revokeOrLog(grant: ToolGrant): Promise<void> {
  try {
    await grant.revoke();
  } catch (error) {
    console.error(`The grant for tool server ${grant.mcpServer.name} stays valid, revoking it failed: ${(error as Error).message}`);
  }
}

function firstTurnMessage(run: RoleRunInput): UserContent[] {
  const texts = run.briefing === undefined ? [run.task] : [run.briefing, run.task];
  return texts.map((text) => ({ type: "text", text }));
}

/**
 * The result of a turn sent with `schema` as its output schema. When the output is missing or invalid, the agent is
 * asked for it once more; the turn stays failed when it gives none then either, or when asking fails.
 * `onUsage` gets what asking cost.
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
    if (!(error instanceof EngineError)) throw error;
    if (error.capability === "handoff") return result;
    return { ...result, message: `${result.message} (asking for it again failed: ${error.message})` };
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
