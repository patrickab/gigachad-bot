// The one place where place layers become a definition (contract `places`, "Merge rules" and "Provenance"; shapes of
// contract `places-internals`). Works on `PlaceLayer` values only: it reads no place or role file, only the existence
// of `workspace:` context files.
// - Layers arrive lowest first; nearest wins for scalars, lists are additive by identity (a repeated item keeps its
//   first position and takes the highest layer's value), and a layer's `hide` removes items of lower layers only
//   - `"*"` hides every item inherited at that point, each recorded as if named; not in `hide.harness`
// - `mcpTools` sets the tools of the merged MCP server of that name (`-` and `_` alike, as for connector names),
//   whichever layer brought the server; one for a server nobody brought has no effect here (`resolvePlace` reports an
//   agent's)
// - `worktree` resolves `false` when no layer sets it
// - `resolveLayers` builds the definition for one harness with provenance; `flattenLayers` merges a role chain or an
//   agent's layers into one layer whose `hide` still applies to the places below it; both share `mergeList` and `mergeHarnessExtras`
// - Context file positions follow the place order (adjacent role layers are one place: their global lists, then
//   their harness lists), not the layer order
// Used by `runRole` (one role layer plus the run's own harness/model/thinking) and by `resolvePlace`.
import { resolve } from "node:path";
import { isSameConnectorName } from "../connectors/connector";
import type { AgentDefinition, BuiltinTool, HarnessId, Json, McpServer, ModelId, ThinkingLevel } from "../contract";
import type { Role } from "../roles/role";
import { expandHome } from "./expandHome";
import type { ContextFileRef, PlaceLayer } from "./layer";
import { PlaceError, type PlaceHide, type PlaceSource, type ProvenanceEntry, type ResolvedPlace } from "./types";
import { isPlainObject } from "../values";

const WORKSPACE_PREFIX = "workspace:";
const HIDE_ALL = "*";
const HIDE_LIST_KINDS = ["tools", "mcpServers", "skills", "contextFiles"] as const;

type Skill = PlaceLayer["skills"][number];
type ServerTool = { server: string; tool: string };
type SetValue<T> = { value: T; from: PlaceSource };

/** One item of a merged list; `introducedAt` is the index of the layer it last entered the list at. */
type MergedItem<T> = { identity: string; value: T; from: PlaceSource; introducedAt: number };
type HiddenItem = { identity: string; from: PlaceSource; hiddenBy: PlaceSource };
type MergedList<T> = { items: MergedItem<T>[]; hidden: HiddenItem[] };

/** The identities a layer hides, given the items it inherits. */
type HiddenIdentities<T> = (inherited: MergedItem<T>[]) => string[];
/** One layer's part of a list: what it hides of lower layers, then the items it lists. */
type ListContribution<T> = {
  source: PlaceSource;
  hiddenIdentities: HiddenIdentities<T>;
  items: { identity: string; value: T }[];
};

type MergedLayers = {
  role?: SetValue<string>;
  harness?: SetValue<HarnessId>;
  model?: SetValue<ModelId>;
  thinking?: SetValue<ThinkingLevel>;
  worktree?: SetValue<boolean>;
  systemPrompt?: SetValue<string>;
  tools: MergedList<BuiltinTool>;
  mcpServers: MergedList<McpServer>;
  serverTools: MergedList<ServerTool>;
  /** Tool names per MCP server, of the highest layer naming the server. */
  mcpTools: Map<string, string[]>;
  skills: MergedList<Skill>;
};

/**
 * Merge layers given in precedence order (lowest first) and build the definition for the resolved harness.
 * Layers of `source.place === "role"` standing next to each other are one place for the context file order.
 * Throws `PlaceError` `invalid` (path: `workspace`) when no layer sets harness or model.
 */
export async function resolveLayers(
  layers: PlaceLayer[],
  workspace: string,
): Promise<Omit<ResolvedPlace, "layers" | "version">> {
  const merged = mergeLayers(layers);
  const { harness, model, thinking, worktree, systemPrompt } = merged;
  if (harness === undefined || model === undefined) {
    const issues = [
      ...(harness === undefined ? ["defaults.harness: no place sets a harness"] : []),
      ...(model === undefined ? ["defaults.model: no place sets a model"] : []),
    ];
    throw new PlaceError("invalid", workspace, issues);
  }
  const contextFiles = await mergeDefinitionContextFiles(layers, harness.value, workspace);
  const extras = mergeHarnessExtras(layers, harness.value);

  const definition: AgentDefinition = {
    systemPrompt: systemPrompt?.value ?? "",
    tools: valuesOf(merged.tools),
    mcpServers: valuesOf(merged.mcpServers).map((server) => limitTools(server, merged.mcpTools)),
    skills: valuesOf(merged.skills),
    contextFiles: contextFiles.items.map((item) => ({ path: item.identity })),
    ...(extras.value === undefined ? {} : { extras: extras.value }),
  };
  const provenance: ProvenanceEntry[] = [
    ...valueProvenance("harness", harness),
    ...valueProvenance("model", model),
    ...valueProvenance("thinking", thinking),
    ...valueProvenance("worktree", worktree),
    ...valueProvenance("systemPrompt", systemPrompt),
    ...listProvenance("tools", merged.tools),
    ...listProvenance("mcpServers", merged.mcpServers),
    ...listProvenance("serverTools", merged.serverTools),
    ...listProvenance("skills", merged.skills),
    ...listProvenance("contextFiles", contextFiles),
    ...extras.provenance,
  ];
  return {
    harness: harness.value,
    model: model.value,
    ...(thinking === undefined ? {} : { thinking: thinking.value }),
    worktree: worktree?.value ?? false,
    definition,
    serverTools: groupServerTools(valuesOf(merged.serverTools)),
    provenance,
  };
}

/** Merge the layers of one place (a role's chain, base first, or an agent's) into one with the last layer's `source`: `hide` is what they hide of lower places. No workspace is known: `workspace` context files compare by their relative path. */
export function flattenLayers(layers: PlaceLayer[]): PlaceLayer {
  const top = layers.at(-1);
  if (top === undefined) throw new Error("flattenLayers needs at least one layer");
  const merged = mergeLayers(layers);
  const contextHarnessIds = new Set(layers.flatMap((layer) => Object.keys(layer.harnessContextFiles)));
  const extrasHarnessIds = new Set(layers.flatMap((layer) => Object.keys(layer.harnessExtras)));

  const harnessContextFiles: PlaceLayer["harnessContextFiles"] = {};
  for (const harnessId of contextHarnessIds) {
    const files = valuesOf(mergeContextFiles(layers, (layer) => layer.harnessContextFiles[harnessId] ?? [], null));
    if (files.length > 0) harnessContextFiles[harnessId] = files;
  }
  const harnessExtras: PlaceLayer["harnessExtras"] = {};
  for (const harnessId of extrasHarnessIds) {
    harnessExtras[harnessId] = mergeHarnessExtras(layers, harnessId).value!;
  }

  return {
    ...emptyLayer(top.source),
    ...(merged.role === undefined ? {} : { role: merged.role.value }),
    ...(merged.harness === undefined ? {} : { harness: merged.harness.value }),
    ...(merged.model === undefined ? {} : { model: merged.model.value }),
    ...(merged.thinking === undefined ? {} : { thinking: merged.thinking.value }),
    ...(merged.worktree === undefined ? {} : { worktree: merged.worktree.value }),
    ...(merged.systemPrompt === undefined ? {} : { systemPrompt: merged.systemPrompt.value }),
    tools: valuesOf(merged.tools),
    mcpServers: valuesOf(merged.mcpServers),
    serverTools: groupServerTools(valuesOf(merged.serverTools)),
    ...(merged.mcpTools.size === 0 ? {} : { mcpTools: Object.fromEntries(merged.mcpTools) }),
    skills: valuesOf(merged.skills),
    contextFiles: valuesOf(mergeContextFiles(layers, (layer) => layer.contextFiles, null)),
    harnessContextFiles,
    harnessExtras,
    hide: unionHides(layers.map((layer) => layer.hide)),
  };
}

/** A `Role` as the one role layer it is (`source`: `{ place: "role", path: role.path, name: role.name }`). */
export function roleLayer(role: Role): PlaceLayer {
  const { harness, model, thinking } = role.defaults;
  return {
    source: { place: "role", path: role.path, name: role.name },
    harness,
    model,
    ...(thinking === undefined ? {} : { thinking }),
    ...(role.worktree === undefined ? {} : { worktree: role.worktree }),
    ...(role.systemPrompt === "" ? {} : { systemPrompt: role.systemPrompt }),
    tools: [...role.tools],
    mcpServers: [...role.mcpServers],
    serverTools: Object.fromEntries(Object.entries(role.serverTools).map(([server, tools]) => [server, [...tools]])),
    skills: [...role.skills],
    contextFiles: [...role.contextFiles],
    harnessContextFiles: Object.fromEntries(
      Object.entries(role.harnessContextFiles ?? {}).map(([harnessId, files]) => [harnessId, [...files]]),
    ),
    harnessExtras: { ...role.harnessExtras },
    hide: role.hide ?? {},
  };
}

/** A layer that sets nothing, hides nothing and lists nothing. */
export function emptyLayer(source: PlaceSource): PlaceLayer {
  return {
    source,
    tools: [],
    mcpServers: [],
    serverTools: {},
    skills: [],
    contextFiles: [],
    harnessContextFiles: {},
    harnessExtras: {},
    hide: {},
  };
}

/** The harness-independent part of the merge, shared by `resolveLayers` and `flattenLayers`. */
function mergeLayers(layers: PlaceLayer[]): MergedLayers {
  return {
    role: nearest(layers, (layer) => layer.role),
    harness: nearest(layers, (layer) => layer.harness),
    model: nearest(layers, (layer) => layer.model),
    thinking: nearest(layers, (layer) => layer.thinking),
    worktree: nearest(layers, (layer) => layer.worktree),
    systemPrompt: nearest(layers, (layer) => layer.systemPrompt),
    tools: mergeList(
      layers.map((layer) => contribution(layer, namedOrAll(layer.hide.tools), layer.tools, (tool) => tool)),
    ),
    mcpServers: mergeList(
      layers.map((layer) =>
        contribution(layer, namedOrAll(layer.hide.mcpServers), layer.mcpServers, (server) => server.name),
      ),
    ),
    serverTools: mergeList(
      layers.map((layer) =>
        contribution(
          layer,
          namedOrAllServerTools(layer.hide.serverTools),
          serverToolsOf(layer.serverTools),
          serverToolIdentity,
        ),
      ),
    ),
    mcpTools: new Map(layers.flatMap((layer) => Object.entries(layer.mcpTools ?? {}))),
    skills: mergeList(
      layers.map((layer) => contribution(layer, namedOrAll(layer.hide.skills), layer.skills, (skill) => skill.name)),
    ),
  };
}

function limitTools(server: McpServer, mcpTools: Map<string, string[]>): McpServer {
  const tools = [...mcpTools].findLast(([name]) => isSameConnectorName(name, server.name))?.[1];
  return tools === undefined ? server : { ...server, tools };
}

function nearest<T>(layers: PlaceLayer[], valueOf: (layer: PlaceLayer) => T | undefined): SetValue<T> | undefined {
  for (const layer of layers.toReversed()) {
    const value = valueOf(layer);
    if (value !== undefined) return { value, from: layer.source };
  }
  return undefined;
}

function contribution<T>(
  layer: PlaceLayer,
  hiddenIdentities: HiddenIdentities<T>,
  items: readonly T[],
  identityOf: (item: T) => string,
): ListContribution<T> {
  return {
    source: layer.source,
    hiddenIdentities,
    items: items.map((item) => ({ identity: identityOf(item), value: item })),
  };
}

/** The hidden names, `"*"` standing for every inherited item. */
function namedOrAll<T>(names: readonly string[] = []): HiddenIdentities<T> {
  return (inherited) =>
    names.flatMap((name) => (name === HIDE_ALL ? inherited.map((item) => item.identity) : [name]));
}

/** The hidden tools per server, `"*"` standing for every inherited tool of its server. */
function namedOrAllServerTools(serverTools: PlaceHide["serverTools"] = {}): HiddenIdentities<ServerTool> {
  return (inherited) =>
    serverToolsOf(serverTools).flatMap((hidden) => {
      if (hidden.tool !== HIDE_ALL) return [serverToolIdentity(hidden)];
      return inherited.filter((item) => item.value.server === hidden.server).map((item) => item.identity);
    });
}

/** Merge one additive list over the layers, lowest first: each layer hides inherited items, then adds its own. */
function mergeList<T>(contributions: ListContribution<T>[]): MergedList<T> {
  const present = new Map<string, MergedItem<T>>();
  const hidden = new Map<string, HiddenItem>();
  contributions.forEach(({ source, hiddenIdentities, items }, layerIndex) => {
    for (const identity of hiddenIdentities([...present.values()])) {
      const inherited = present.get(identity);
      if (inherited === undefined) continue;
      present.delete(identity);
      hidden.set(identity, { identity, from: inherited.from, hiddenBy: source });
    }
    for (const { identity, value } of items) {
      const introducedAt = present.get(identity)?.introducedAt ?? layerIndex;
      hidden.delete(identity);
      present.set(identity, { identity, value, from: source, introducedAt });
    }
  });
  return { items: [...present.values()], hidden: [...hidden.values()] };
}

function valuesOf<T>(list: MergedList<T>): T[] {
  return list.items.map((item) => item.value);
}

function serverToolsOf(serverTools: { [server: string]: string[] }): ServerTool[] {
  return Object.entries(serverTools).flatMap(([server, tools]) => tools.map((tool) => ({ server, tool })));
}

function serverToolIdentity({ server, tool }: ServerTool): string {
  return `${server}/${tool}`;
}

/** Tool names per server, servers in the order of their first remaining tool; a server with none left is absent. */
function groupServerTools(serverTools: ServerTool[]): { [server: string]: string[] } {
  const grouped: { [server: string]: string[] } = {};
  for (const { server, tool } of serverTools) (grouped[server] ??= []).push(tool);
  return grouped;
}

/** `workspace` null: a workspace file's identity is its `workspace:` form, else its absolute path. */
function contextFileIdentity(file: ContextFileRef, workspace: string | null): string {
  if (file.root === "role") return file.path;
  return workspace === null ? `${WORKSPACE_PREFIX}${file.path}` : resolve(workspace, file.path);
}

function hiddenContextFileIdentity(entry: string, workspace: string | null): string {
  const isWorkspaceEntry = entry.startsWith(WORKSPACE_PREFIX) && workspace !== null;
  return isWorkspaceEntry ? resolve(workspace, entry.slice(WORKSPACE_PREFIX.length)) : entry;
}

function mergeContextFiles(
  layers: PlaceLayer[],
  filesOf: (layer: PlaceLayer) => readonly ContextFileRef[],
  workspace: string | null,
): MergedList<ContextFileRef> {
  return mergeList(
    layers.map((layer) =>
      contribution(
        layer,
        namedOrAll(layer.hide.contextFiles?.map((entry) => hiddenContextFileIdentity(entry, workspace))),
        filesOf(layer),
        (file) => contextFileIdentity(file, workspace),
      ),
    ),
  );
}

/** The definition's context files in place order; a `workspace:` file absent from the workspace is left out. */
async function mergeDefinitionContextFiles(
  layers: PlaceLayer[],
  harness: HarnessId,
  workspace: string,
): Promise<MergedList<ContextFileRef>> {
  const filesOf = (layer: PlaceLayer) => [...layer.contextFiles, ...(layer.harnessContextFiles[harness] ?? [])];
  const merged = mergeContextFiles(layers, filesOf, workspace);

  const placeOrder = contextFilePlaceOrder(layers, harness, workspace);
  const positionOf = (item: MergedItem<ContextFileRef>) =>
    placeOrder.findIndex((entry) => entry.identity === item.identity && entry.layerIndex >= item.introducedAt);
  const ordered = merged.items.toSorted((first, second) => positionOf(first) - positionOf(second));

  const isPresent = await Promise.all(
    ordered.map((item) => item.value.root === "role" || Bun.file(item.identity).exists()),
  );
  return { items: ordered.filter((_, index) => isPresent[index]), hidden: merged.hidden };
}

/** Every listed context file with its layer, per place: the place's global lists, then its `harness` lists. */
function contextFilePlaceOrder(
  layers: PlaceLayer[],
  harness: HarnessId,
  workspace: string,
): { identity: string; layerIndex: number }[] {
  const listed = (layerIndexes: number[], filesOf: (layer: PlaceLayer) => readonly ContextFileRef[]) =>
    layerIndexes.flatMap((layerIndex) =>
      filesOf(layers[layerIndex]!).map((file) => ({ identity: contextFileIdentity(file, workspace), layerIndex })),
    );
  return placeGroups(layers).flatMap((group) => [
    ...listed(group, (layer) => layer.contextFiles),
    ...listed(group, (layer) => layer.harnessContextFiles[harness] ?? []),
  ]);
}

/** Layer indexes per place: adjacent role layers form one place, every other layer its own. */
function placeGroups(layers: PlaceLayer[]): number[][] {
  const groups: number[][] = [];
  layers.forEach((layer, layerIndex) => {
    const previousGroup = groups.at(-1);
    const previousLayer = layers[layerIndex - 1];
    const continuesRolePlace = layer.source.place === "role" && previousLayer?.source.place === "role";
    if (continuesRolePlace && previousGroup !== undefined) previousGroup.push(layerIndex);
    else groups.push([layerIndex]);
  });
  return groups;
}

/**
 * One harness's merged extras: a mapping merges per key (list keys additive with `hide.harness`, others nearest
 * wins); when any layer's block is not a mapping, the highest block wins whole and has no provenance.
 */
function mergeHarnessExtras(
  layers: PlaceLayer[],
  harness: string,
): { value?: Json; provenance: ProvenanceEntry[] } {
  const setters = layers.filter((layer) => Object.hasOwn(layer.harnessExtras, harness));
  const blocks = setters.map((layer) => layer.harnessExtras[harness]!);
  if (blocks.length === 0) return { provenance: [] };
  if (!blocks.every((block) => isPlainObject(block))) return { value: blocks.at(-1)!, provenance: [] };

  const keys = new Set(blocks.flatMap((block) => Object.keys(block)));
  const value: { [key: string]: Json } = {};
  const provenance: ProvenanceEntry[] = [];
  for (const key of keys) {
    const field = `extras.${key}` as const;
    const valueOf = (layer: PlaceLayer) => (layer.harnessExtras[harness] as { [key: string]: Json } | undefined)?.[key];
    const settersOfKey = layers.filter((layer) => valueOf(layer) !== undefined);
    const isListKey = settersOfKey.every((layer) => Array.isArray(valueOf(layer)));
    if (!isListKey) {
      const winner = nearest(layers, valueOf)!;
      value[key] = winner.value;
      provenance.push(...valueProvenance(field, winner));
      continue;
    }
    const merged = mergeList(
      layers.map((layer) =>
        contribution(
          layer,
          () => layer.hide.harness?.[harness]?.[key]?.map(extrasItemIdentity) ?? [],
          (valueOf(layer) ?? []) as Json[],
          extrasItemIdentity,
        ),
      ),
    );
    value[key] = valuesOf(merged);
    provenance.push(...listProvenance(field, merged));
  }
  return { value, provenance };
}

/** A string with a leading `~` expanded to home (hide entries are such strings too); any other item its JSON. */
function extrasItemIdentity(item: Json): string {
  return typeof item === "string" ? expandHome(item) : JSON.stringify(item);
}

function valueProvenance(field: ProvenanceEntry["field"], set: SetValue<unknown> | undefined): ProvenanceEntry[] {
  return set === undefined ? [] : [{ field, from: set.from }];
}

function listProvenance(field: ProvenanceEntry["field"], list: MergedList<unknown>): ProvenanceEntry[] {
  return [
    ...list.items.map(({ identity, from }) => ({ field, item: identity, from })),
    ...list.hidden.map(({ identity, from, hiddenBy }) => ({ field, item: identity, from, hiddenBy })),
  ];
}

function unionHides(hides: PlaceHide[]): PlaceHide {
  const union: PlaceHide = {};
  for (const hide of hides) {
    for (const kind of HIDE_LIST_KINDS) appendUnique(union, kind, hide[kind]);
    for (const [server, tools] of Object.entries(hide.serverTools ?? {})) appendUnique((union.serverTools ??= {}), server, tools);
    for (const [harnessId, lists] of Object.entries(hide.harness ?? {})) {
      const unionLists = ((union.harness ??= {})[harnessId] ??= {});
      for (const [key, items] of Object.entries(lists)) appendUnique(unionLists, key, items);
    }
  }
  return union;
}

function appendUnique<K extends string>(target: { [key in K]?: string[] }, key: K, items: string[] | undefined): void {
  if (items === undefined) return;
  target[key] = [...new Set([...(target[key] ?? []), ...items])];
}
