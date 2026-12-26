/**
 * Registers the map tools (`actions/map-tools.ts`) in a Pi session: a task's `map_read` and `map_write`, a supervisor's
 * `map_read`.
 * - The supervisor's registers hidden until the user asks for the factory, then direct; a task's always direct
 */
import type { ExtensionAPI, ExtensionContext, ToolExposure } from "@earendil-works/pi-coding-agent";
import { headCommit } from "memory-store/repo-map";
import { toolError } from "../actions/factory-call.ts";
import { MAP_TOOL_SPECS, mapLocation, SUPERVISOR_MAP_READ, type MapTool, type MapToolContext, type MapToolName } from "../actions/map-tools.ts";

type MapContextOf<Context = MapToolContext> = (ctx: ExtensionContext) => Promise<Context>;
/** Registers one map tool under `name`; `context` is asked at every call; `exposure` defaults to direct. */
type MapToolRegistration<Context = MapToolContext> = (
  pi: ExtensionAPI,
  name: MapToolName,
  context: MapContextOf<Context>,
  exposure?: ToolExposure,
) => void;

/** `tool`'s registration: its schema's type reaches `run`. */
function mapTool<Params, Context>({ run, ...definition }: MapTool<Params, Context>): MapToolRegistration<Context> {
  return (pi, name, context, exposure) =>
    pi.registerTool({
      name,
      exposure: exposure ?? "direct",
      ...definition,
      async execute(_toolCallId, params: Params, _signal, _onUpdate, ctx) {
        try {
          return await run(params, await context(ctx));
        } catch (error) {
          return toolError(`${name}: ${error instanceof Error ? error.message : String(error)}`);
        }
      },
    });
}

const TOOLS: Record<MapToolName, MapToolRegistration> = {
  map_read: mapTool(MAP_TOOL_SPECS.map_read),
  map_write: mapTool(MAP_TOOL_SPECS.map_write),
};

/** Registers the map tools `names`; `context` is asked at every call. */
export function registerMapTools(pi: ExtensionAPI, names: readonly MapToolName[], context: MapContextOf): void {
  for (const name of names) TOOLS[name](pi, name, context);
}

const registerRead = mapTool(SUPERVISOR_MAP_READ);

/** A supervisor session's read-only `map_read`: the repository its cwd is a checkout of, at HEAD. */
export function registerSupervisorMapRead(pi: ExtensionAPI, exposure: ToolExposure = "direct"): void {
  registerRead(pi, "map_read", async (ctx) => mapLocation(ctx.cwd, await headCommit(ctx.cwd)), exposure);
}
