/**
 * A thread's grants on agent-factory's tool server, issued, bound and revoked through the `factory` CLI. Bound grants
 * are recorded in `statePath`, token included, so that a thread can be handed the same one again.
 */
import { EngineError, type McpServer, type SessionId } from "harness-bridge";
import type { ToolGrant } from "harness-bridge/tools";
import { FactoryCliError, runFactoryCli } from "../factoryCli.ts";
import { isRecord, jsonFileRecord, type JsonFileRecord } from "../json.ts";

/** Agent-factory's tool server, as named in a role's `serverTools` and in its MCP entry. */
export const FACTORY_SERVER = "factory";

export const FACTORY_GRANTS_FILE = "factory-grants.json";

/** Answers the action's `result`; a refusal or broken CLI rejects with an `EngineError`. */
export type FactoryCli = (action: string, params: Record<string, unknown>) => Promise<unknown>;

/**
 * A thread's tool grant, bound with `engineSession`, the engine's id of the thread (default `session`). A gigachad
 * `ToolGrant` is one too: its tool server needs no engine id and ignores it.
 */
export type ThreadGrant = Omit<ToolGrant, "bind"> & { bind(session: SessionId, engineSession?: SessionId): Promise<void> };

export type FactoryGrants = {
  /** Issue a grant for `role` on `tools`; bind it to the new session or revoke it. */
  issue(request: { role: string; tools: readonly string[] }): Promise<ThreadGrant>;
  /** The grant last bound to `session` as served by `engineSession`; undefined when none is recorded with its entry. */
  latestBound(session: SessionId, engineSession?: SessionId): Promise<{ mcpServer: McpServer; tools: readonly string[] } | undefined>;
  /**
   * Revoke the grants of a deleted `session` if one is recorded, then those whose revocation failed at an earlier
   * deletion; a failure is logged and leaves them recorded for the next one, the deletion stands.
   */
  revokeSession(session: SessionId): Promise<void>;
};

// Stored format: `mcpServer` is missing in old records, `engineSession` is only set when it differs from `session`
type BoundGrant = {
  grant: string;
  session: SessionId;
  engineSession?: SessionId;
  tools: string[];
  mcpServer?: McpServer;
  isThreadDeleted?: true;
};

/** Without `statePath` the bound grants are forgotten on restart. */
export function createFactoryGrants(runCli: FactoryCli = callFactoryCli, statePath?: string): FactoryGrants {
  const record = boundGrantRecord(statePath);
  const keepOnly = (isKept: (bound: BoundGrant) => boolean) =>
    record.change((grants) => grants.splice(0, grants.length, ...grants.filter(isKept)));
  return {
    async issue(request) {
      const tools = [...request.tools];
      const result = await runCli("grants.issue", { role: request.role, tools });
      const { grant, mcpServer } = issuedGrant(result);
      return {
        mcpServer,
        async bind(session, engineSession) {
          const isServedElsewhere = engineSession !== undefined && engineSession !== session;
          const served = isServedElsewhere ? { engineSession } : {};
          await runCli("grants.bind", { grant, session, ...served });
          await record.change((grants) => grants.push({ grant, session, ...served, tools, mcpServer }));
        },
        async revoke() {
          await runCli("grants.revoke", { grant });
          // A factory of an older release or a restarted tool server keeps a bound grant: a deleted thread's is still revoked by session
          await keepOnly((bound) => bound.grant !== grant || bound.isThreadDeleted === true);
        },
      };
    },
    async latestBound(session, engineSession = session) {
      const isCurrent = (grant: BoundGrant) =>
        grant.session === session && (grant.engineSession ?? grant.session) === engineSession && grant.mcpServer !== undefined;
      const bound = (await record.value()).findLast(isCurrent);
      return bound && { mcpServer: bound.mcpServer!, tools: bound.tools };
    },
    async revokeSession(session) {
      const deletedGrants = (await record.value()).filter((bound) => bound.session === session);
      if (deletedGrants.length === 0) return;
      try {
        await record.change(() => deletedGrants.forEach((bound) => (bound.isThreadDeleted = true)));
        const deletedSessions = (await record.value()).filter((bound) => bound.isThreadDeleted).map((bound) => bound.session);
        // This thread first, and the first failure ends the round: a hanging CLI holds a deletion for one timeout only
        for (const deleted of new Set([session, ...deletedSessions])) {
          await runCli("grants.revoke", { session: deleted });
          await keepOnly((bound) => bound.session !== deleted);
        }
      } catch (error) {
        console.warn(`deleted ${session}: factory grants.revoke failed, tried again at the next deletion`, error);
      }
    },
  };
}

function boundGrantRecord(statePath: string | undefined): JsonFileRecord<BoundGrant[]> {
  return jsonFileRecord(statePath, {
    empty: () => [],
    fromJson(json, path) {
      if (!Array.isArray(json) || !json.every(isBoundGrant)) throw new Error(`${path} is no list of bound factory grants`);
      return json;
    },
    toJson: (grants) => grants,
  });
}

function isBoundGrant(value: unknown): value is BoundGrant {
  if (!isRecord(value)) return false;
  const isToolList = Array.isArray(value.tools) && value.tools.every((tool) => typeof tool === "string");
  const isEntryValid = value.mcpServer === undefined || isMcpEntry(value.mcpServer);
  const isEngineSessionValid = value.engineSession === undefined || typeof value.engineSession === "string";
  return typeof value.grant === "string" && typeof value.session === "string" && isToolList && isEntryValid && isEngineSessionValid;
}

function isMcpEntry(value: unknown): boolean {
  return isRecord(value) && typeof value.name === "string" && typeof value.url === "string";
}

function issuedGrant(result: unknown): { grant: string; mcpServer: McpServer } {
  const mcpServer = isRecord(result) ? result.mcpServer : undefined;
  if (!isRecord(result) || typeof result.grant !== "string" || !isMcpEntry(mcpServer)) {
    // The answer may hold the token: name its fields, never its values
    const fields = isRecord(result) ? Object.keys(result).join(", ") : typeof result;
    throw new EngineError("unavailable", `factory grants.issue answered no {grant, mcpServer}, only: ${fields}`);
  }
  return { grant: result.grant, mcpServer: mcpServer as McpServer };
}

export async function callFactoryCli(action: string, params: Record<string, unknown>): Promise<unknown> {
  try {
    return await runFactoryCli(action, params);
  } catch (error) {
    if (!(error instanceof FactoryCliError)) throw error;
    const message = `factory ${action} refused ${error.code}: ${error.message}`;
    throw new EngineError(error.code === "invalid" ? "invalid_input" : "unavailable", message);
  }
}
