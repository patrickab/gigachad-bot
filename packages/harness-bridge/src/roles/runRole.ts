// Runs a role as an agent session on any engine and answers the session at once and its first turn's result later.
import {
  EngineError,
  type AgentDefinition,
  type Engine,
  type HarnessId,
} from "../contract";
import type { PlaceLayer } from "../places/layer";
import { emptyLayer, resolveLayers, roleLayer } from "../places/merge";
import type { ToolGrant } from "../tools/types";
import type { GrantingToolServer, Role, RoleRun, RoleRunInput } from "./role";

/**
 * Starts a session of `role` and sends it the task as its first message. A harness or tool server that does not fit
 * rejects before a session exists.
 */
export async function runRole(engine: Engine, role: Role, run: RoleRunInput): Promise<RoleRun> {
  const runLayer: PlaceLayer = {
    ...emptyLayer({ place: "thread" }),
    harness: run.harness,
    model: run.model,
    thinking: run.thinking,
  };
  const place = await resolveLayers([roleLayer(role), runLayer], run.workspace);
  const { harness, model, thinking } = place;

  await requireHarness(engine, harness);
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
    const turn = await engine.send(session.id, { message: [{ type: "text", text: run.task }] });
    return { session, turn };
  });

  const handoff = engine.awaitTurn(turn);
  // A caller may await it late: a rejection until then must not count as unhandled.
  handoff.catch(() => {});
  return { session, handoff };
}

async function requireHarness(engine: Engine, harnessId: HarnessId): Promise<void> {
  const harnesses = await engine.harnesses();
  const isKnown = harnesses.some((candidate) => candidate.id === harnessId);
  if (!isKnown) throw new EngineError("invalid_input", `Unknown harness ${harnessId}`);
}

function issueGrants(
  roleName: string,
  serverTools: { [serverName: string]: string[] },
  toolServers: readonly GrantingToolServer[],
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
