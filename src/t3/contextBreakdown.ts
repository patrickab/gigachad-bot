// A session's context breakdown on the t3 fork (`contextBreakdown`, capability `contextUsage`): finds what the
// breakdown is made from and hands it to the mapping both adapters share (`src/contextBreakdown.ts`, which holds the
// rules of the parts, the estimates and the reported numbers).
// - `usedTokens` / `windowTokens` are what `contextUsage` answers
// - The definition is the held one (`ThreadDefinitions`, only the definitions this connection PUT)
// - Pi's context-usage extension widget reaches the fork as record `pi.widget/context_usage`: the latest of the runs not
//   rolled back counts
// - Known sizes: the built-in tools measured per driver (`BUILTIN_TOOL_TOKENS_BY_DRIVER`) and the tools each HTTP MCP
//   server of the held definition lists
// - Without a held definition the parts come from the record alone; with neither it rejects `unsupported`
//   (`contextUsage`), as `fork` does for a session of another connection
// - The fork is read only in `contextBreakdown`; `breakdownOf` / `readPiContextUsage` are re-exported for its tests
// Works with `engine.ts` (delegates here), `turnControl.ts` (the capability check), `contextUsage.ts` (the usage),
// `transcript.ts` (the session's items) and `agentDefinition.ts` (the held definitions).
import type { BuiltinTool, Capability, ContextBreakdown, HarnessId, Json, SessionId } from "harness-bridge";

import {
  breakdownOf,
  CONTEXT_USAGE_WIDGET_KEY,
  readPiContextUsage,
  type KnownSizes,
  type PiContextReport,
} from "../contextBreakdown";
import type { McpToolSize } from "../tools/listTools";
import { driverKindOf, type HeldDefinition, type ThreadDefinitions } from "./agentDefinition";
import { contextUsage } from "./contextUsage";
import { translatingWireErrors, unsupported } from "./errors";
import { mapStoredItems, storedTranscript } from "./transcript";
import { requireSessionCapability, type HarnessCapabilities } from "./turnControl";
import type { Wire } from "./wire";
import type { T3Run } from "./wireTypes";

export { breakdownOf, readPiContextUsage, type PiContextReport };

export const CAPABILITIES: ReadonlySet<Capability> = new Set();

/**
 * What enabling each built-in tool adds to a session's context, per driver, in tokens. The definitions live inside the
 * harness, so the adapter cannot read them: measured as the difference in used tokens between a bare session with only
 * that tool and one with none (Claude Code 2.x, claude-haiku-4-5). Pi reports its tools itself.
 */
const BUILTIN_TOOL_TOKENS_BY_DRIVER: Readonly<Partial<Record<string, Partial<Record<BuiltinTool, number>>>>> = {
  claudeAgent: {
    read: 1421,
    write: 921,
    edit: 1089,
    bash: 4080,
    grep: 1743,
    find: 910,
    web_fetch: 1247,
    web_search: 1351,
  },
};

const CONTEXT_USAGE_TOOL_NAME = `pi.widget/${CONTEXT_USAGE_WIDGET_KEY}`;

/** A fork turn item, as far as finding the latest context-usage record reads it. */
type T3RecordItem = { id: string; runId: string | null; type: string; toolName?: string | null; updatedAt: string };

export async function contextBreakdown(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  definitions: ThreadDefinitions,
  id: SessionId,
): Promise<ContextBreakdown> {
  const thread = await requireSessionCapability(wire, capabilitiesOf, id, "contextUsage");
  const [usage, report, storedItems] = await Promise.all([
    contextUsage(wire, id),
    latestPiContextReport(wire, id),
    storedTranscript(wire, id),
  ]);
  const harness = thread.providerInstanceId as HarnessId;
  const transcriptItems = mapStoredItems(storedItems, harness);
  const held = definitions.held(id);
  const sizes = held === undefined ? {} : await knownSizes(harness, held);
  const breakdown = breakdownOf(usage, held, report, transcriptItems, sizes);
  if (breakdown === null) {
    throw unsupported(
      "contextUsage",
      `session ${id} was not created through this connection and its harness reported no context parts`,
    );
  }
  return breakdown;
}

/** The measured built-in tool sizes of `harness` and the tools each HTTP MCP server of `definition` lists. */
async function knownSizes(harness: HarnessId, definition: HeldDefinition): Promise<KnownSizes> {
  const driverKind = driverKindOf(harness);
  const httpServers = definition.mcpServers.filter((server): server is Extract<typeof server, { url: string }> => "url" in server);
  const mcpTools = new Map<string, McpToolSize[]>();
  if (httpServers.length > 0) {
    const { listMcpToolSizes } = await import("../tools/listTools");
    const listings = await Promise.all(httpServers.map((server) => listMcpToolSizes(server)));
    httpServers.forEach((server, index) => {
      const listing = listings[index];
      if (listing !== null && listing !== undefined) mcpTools.set(server.name, listing);
    });
  }
  return {
    ...(driverKind === undefined ? {} : { builtinToolTokens: BUILTIN_TOOL_TOKENS_BY_DRIVER[driverKind] }),
    mcpTools,
  };
}

/** The report of the session's latest context-usage record outside rolled back runs; `null` when there is none. */
async function latestPiContextReport(wire: Wire, id: SessionId): Promise<PiContextReport | null> {
  const { turnItems, runs } = await translatingWireErrors(
    wire.call<{ turnItems: T3RecordItem[]; runs: Pick<T3Run, "id" | "status">[] }>(
      "orchestration.getThreadProjection",
      { threadId: id, fields: ["turnItems", "runs"] },
    ),
  );
  const rolledBackRunIds = new Set(runs.filter((run) => run.status === "rolled_back").map((run) => run.id));
  const isRolledBack = (item: T3RecordItem) => item.runId !== null && rolledBackRunIds.has(item.runId);
  const records = turnItems.filter((item) => item.toolName === CONTEXT_USAGE_TOOL_NAME && !isRolledBack(item));
  const latest = records.reduce<T3RecordItem | null>(
    (current, item) => (current === null || Date.parse(item.updatedAt) >= Date.parse(current.updatedAt) ? item : current),
    null,
  );
  if (latest === null) return null;
  // The projection withholds tool outputs; the whole item carries it.
  const { item } = await translatingWireErrors(
    wire.call<{ item: { output?: Json } }>("orchestration.getTurnItem", { threadId: id, itemId: latest.id }),
  );
  return readPiContextUsage(item.output);
}
