// `resolvePlace` (contract `places`): gathers a thread's layers, merges them and stamps the result with its config version.
// - Layers, lowest first: the global file (on disk), the picked role's include chain (base first), the project file (as
//   committed on the default branch), the agent (`options.agent`, asked of its registry), the thread's deviations
// - The agent's layers are one place: they are flattened to one layer, and what one of them hides never removes what
//   another lists, whatever their order. They are asked for the harness the other layers
//   set, so an agent sets neither harness nor role
// - The role pick: the highest of thread, project and global that sets `role:`; a role picked by the project file
//   is read as committed for every file of its chain inside that repository, any other role file from disk
// - The config version hashes each layer's bytes as read (deviations in a canonical, key-sorted form) and nothing
//   else: no paths, so a linked worktree shares its main checkout's version, and no referenced file's content
//   - Exception: an agent's layer hashes the agent, its layers and the text of its context files, the prompts it names
//   - Running threads compare against stored versions: what is hashed without an agent must not change
// - `deviations: {}` is a thread layer (empty) and `undefined` is none: the two differ in `layers` and `version`
// - `resolveRoleInPlaces` serves `runRole`: a loaded `Role` stands in for the role layer, no `role:` pick applies. Its
//   definition is completed for the engine (`piExtras.ts`); `resolvePlace` answers the extras as the files write them
// Works with `layerFile.ts` (parsing, role chains), `projectFile.ts` (git), `merge.ts` (the one merge); never writes.
import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import { basename, isAbsolute, join, relative } from "node:path";
import type { AgentId, AgentIssue } from "../agents/types";
import { isSameConnectorName } from "../connectors/connector";
import type { HarnessId } from "../contract";
import { RoleError, type Role } from "../roles/role";
import type { ContextFileRef, PlaceLayer } from "./layer";
import { readRoleChain, parsePlaceFile } from "./layerFile";
import { emptyLayer, flattenLayers, resolveLayers, roleLayer } from "./merge";
import { completedDefinition } from "./piExtras";
import { findProjectPlaceFile, readCommittedFile, type CommittedFile } from "./projectFile";
import { isPlainObject } from "../values";
import {
  PlaceError,
  type ConfigVersion,
  type PlaceSource,
  type ResolvedPlace,
  type ResolveOptions,
  type ThreadDeviations,
} from "./types";

const DEFAULT_GLOBAL_FILE = join(homedir(), ".config", "agents", "place.md");
const WORKSPACE_PREFIX = "workspace:";

/** A layer with the bytes the config version hashes for it. */
type ReadLayer = { layer: PlaceLayer; versionInput: string };
type ProjectPlace = { file: CommittedFile; read: ReadLayer };
type AgentPlace = { read: ReadLayer; name: string; issues: AgentIssue[] };

export async function resolvePlace(
  cwd: string,
  deviations?: ThreadDeviations,
  options: ResolveOptions = {},
): Promise<ResolvedPlace> {
  const global = await readGlobalPlace(options.globalFile);
  const project = options.project === false ? null : await readProjectPlace(cwd);
  const thread = deviations === undefined ? null : threadPlace(deviations);
  const role = await readPickedRole(global, project, thread);

  const belowAgent = [global, ...role, project?.read ?? null].filter((read) => read !== null);
  const agent = options.agent === undefined ? null : await readAgentPlace(options.agent, belowAgent, thread, cwd);

  const readLayers = [...belowAgent, agent?.read ?? null, thread].filter((read) => read !== null);
  const layers = readLayers.map((read) => read.layer);
  const resolved = await resolveLayers(layers, cwd);
  return {
    ...resolved,
    layers: layers.map((layer) => layer.source),
    version: configVersion(readLayers),
    ...(agent === null
      ? {}
      : { agentName: agent.name, issues: [...agent.issues, ...unappliedMcpTools(agent.read.layer, resolved)] }),
  };
}

/** `runRole`'s place: `role` as the role layer between the global and project layers, `deviations` on top; no `role:` pick applies. The definition is ready for the engine but for tool server grants. */
export async function resolveRoleInPlaces(
  role: Role,
  cwd: string,
  deviations: ThreadDeviations,
  options: ResolveOptions,
): Promise<Omit<ResolvedPlace, "layers" | "version">> {
  const global = await readGlobalPlace(options.globalFile);
  const project = options.project === false ? null : await readProjectPlace(cwd);
  const layers = [global?.layer, roleLayer(role), project?.read.layer, threadPlace(deviations).layer];
  const resolved = await resolveLayers(
    layers.filter((layer) => layer !== undefined),
    cwd,
  );
  return { ...resolved, definition: await completedDefinition(resolved) };
}

async function readGlobalPlace(globalFile: string | null | undefined): Promise<ReadLayer | null> {
  if (globalFile === null) return null;
  const path = globalFile ?? DEFAULT_GLOBAL_FILE;
  const text = await readTextFromDisk(path, (issue) => new PlaceError("unreadable", path, [issue]));
  if (text === null) return null;
  return { layer: await parsePlaceFile(text, { place: "global", path }), versionInput: text };
}

async function readProjectPlace(cwd: string): Promise<ProjectPlace | null> {
  const file = await findProjectPlaceFile(cwd);
  if (file === null) return null;
  const layer = await parsePlaceFile(file.text, { place: "project", path: file.path, commit: file.commit });
  return { file, read: { layer, versionInput: file.text } };
}

function threadPlace(deviations: ThreadDeviations): ReadLayer {
  return { layer: deviationsLayer(deviations, { place: "thread" }), versionInput: canonicalJson(deviations) };
}

/** The agent's layers as one, for the harness the layers around it set. */
async function readAgentPlace(
  { ref, registry }: NonNullable<ResolveOptions["agent"]>,
  belowAgent: ReadLayer[],
  thread: ReadLayer | null,
  cwd: string,
): Promise<AgentPlace> {
  const harness = thread?.layer.harness ?? nearestHarness(belowAgent);
  if (harness === undefined) throw new PlaceError("invalid", cwd, ["defaults.harness: no place sets a harness"]);

  const { agent, layers, issues } = await registry.resolve(ref, harness);
  const source: PlaceSource = { place: "agent", id: ref.id, version: ref.version };
  const layer = flattenAgentLayers(layers.map((deviations) => deviationsLayer(deviations, source)), source);
  const contextFileTexts = await readAgentContextFiles(layer, ref.id);
  const read = { layer, versionInput: canonicalJson({ ref, agent, layers, contextFileTexts }) };
  return { read, name: agent.name, issues };
}

/** The agent's layers as one: all hides come before all items, so they reach only the places below the agent. */
function flattenAgentLayers(layers: PlaceLayer[], source: PlaceSource): PlaceLayer {
  const hides = layers.map((layer) => ({ ...emptyLayer(source), hide: layer.hide }));
  const items = layers.map((layer) => ({ ...layer, hide: {} }));
  return flattenLayers([emptyLayer(source), ...hides, ...items]);
}

/** The texts of the agent's context files; workspace files stay out of the version, as for every other layer. */
function readAgentContextFiles({ contextFiles }: PlaceLayer, agentId: AgentId): Promise<string[]> {
  const agentFiles = contextFiles.filter((file) => file.root === "role");
  return Promise.all(
    agentFiles.map(async ({ path }) => {
      const text = await readTextFromDisk(path, (issue) => new PlaceError("invalid", agentId, [`${path}: ${issue}`]));
      if (text === null) throw new PlaceError("invalid", agentId, [`${path}: file does not exist`]);
      return text;
    }),
  );
}

function nearestHarness(readLayers: ReadLayer[]): HarnessId | undefined {
  return readLayers.findLast((read) => read.layer.harness !== undefined)?.layer.harness;
}

/** One issue per MCP server whose tools the agent names and the resolved thread does not have. */
function unappliedMcpTools(agentLayer: PlaceLayer, { definition }: Pick<ResolvedPlace, "definition">): AgentIssue[] {
  const isPresent = (name: string) => definition.mcpServers.some((server) => isSameConnectorName(server.name, name));
  const absentServers = Object.keys(agentLayer.mcpTools ?? {}).filter((name) => !isPresent(name));
  return absentServers.map((server) => ({
    kind: "unapplied",
    field: "tools",
    text: `The agent names tools of ${server}, which this thread does not have.`,
  }));
}

/** The picked role's chain, one layer per file, base first; none when no layer picks a role. */
async function readPickedRole(
  global: ReadLayer | null,
  project: ProjectPlace | null,
  thread: ReadLayer | null,
): Promise<ReadLayer[]> {
  const pickedByThread = thread?.layer.role;
  const pickedByProject = project?.read.layer.role;
  const rolePath = pickedByThread ?? pickedByProject ?? global?.layer.role;
  if (rolePath === undefined) return [];

  const isPickedByProject = pickedByThread === undefined && pickedByProject !== undefined;
  const readText = isPickedByProject ? committedOrDiskReader(project!.file) : readRoleTextFromDisk;
  const chain = await readRoleChain(rolePath, pickedRoleMustExist(readText));
  return chain.layers.map((layer, index) => ({ layer, versionInput: chain.texts[index]! }));
}

/** `readText` whose first read, the picked role itself, rejects `PlaceError` `not_found` when the file is missing; a missing base stays the chain's `RoleError`. */
function pickedRoleMustExist(readText: (path: string) => Promise<string | null>): (path: string) => Promise<string | null> {
  let isPickedRoleRead = false;
  return async (path) => {
    const text = await readText(path);
    const isPickedRoleMissing = !isPickedRoleRead && text === null;
    isPickedRoleRead = true;
    if (isPickedRoleMissing) throw new PlaceError("not_found", path, ["role: the picked role file does not exist"]);
    return text;
  };
}

/** Reads files inside the project's repository as committed at its default branch commit, any other from disk. */
function committedOrDiskReader(projectFile: CommittedFile): (path: string) => Promise<string | null> {
  return (path) => {
    const pathInRepo = relative(projectFile.repoRoot, path);
    const isInRepository = pathInRepo !== "" && !pathInRepo.startsWith("..") && !isAbsolute(pathInRepo);
    if (isInRepository) return readCommittedFile(projectFile.repoRoot, projectFile.commit, path);
    return readRoleTextFromDisk(path);
  };
}

function readRoleTextFromDisk(path: string): Promise<string | null> {
  return readTextFromDisk(path, (issue) => new RoleError("invalid", path, [issue]));
}

/** The file's text; `null` when it does not exist. */
async function readTextFromDisk(path: string, unreadable: (issue: string) => Error): Promise<string | null> {
  try {
    return await readFile(path, "utf8");
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    const isMissing = code === "ENOENT" || code === "ENOTDIR";
    if (isMissing) return null;
    throw unreadable(`file cannot be read: ${error instanceof Error ? error.message : String(error)}`);
  }
}

function deviationsLayer(deviations: ThreadDeviations, source: PlaceSource): PlaceLayer {
  const { role, harness, model, thinking, worktree, systemPrompt, mcpTools } = deviations;
  const harnessBlocks = Object.entries(deviations.harnessBlocks ?? {});
  const harnessContextFiles = harnessBlocks.flatMap(([harnessId, block]) =>
    block.contextFiles === undefined ? [] : [[harnessId, block.contextFiles.map(contextFileRef)] as const],
  );
  const harnessExtras = harnessBlocks.flatMap(([harnessId, block]) =>
    block.extras === undefined ? [] : [[harnessId, block.extras] as const],
  );
  return {
    ...emptyLayer(source),
    ...(role === undefined ? {} : { role }),
    ...(harness === undefined ? {} : { harness }),
    ...(model === undefined ? {} : { model }),
    ...(thinking === undefined ? {} : { thinking }),
    ...(worktree === undefined ? {} : { worktree }),
    ...(systemPrompt === undefined || systemPrompt === "" ? {} : { systemPrompt }),
    tools: deviations.tools ?? [],
    mcpServers: deviations.mcpServers ?? [],
    serverTools: deviations.serverTools ?? {},
    ...(mcpTools === undefined ? {} : { mcpTools }),
    skills: (deviations.skills ?? []).map((path) => ({ name: basename(path), path })),
    contextFiles: (deviations.contextFiles ?? []).map(contextFileRef),
    harnessContextFiles: Object.fromEntries(harnessContextFiles),
    harnessExtras: Object.fromEntries(harnessExtras),
    hide: deviations.hide ?? {},
  };
}

/** `workspace:<path>` stays relative to the workspace; any other entry is an absolute path. */
function contextFileRef(entry: string): ContextFileRef {
  if (entry.startsWith(WORKSPACE_PREFIX)) return { root: "workspace", path: entry.slice(WORKSPACE_PREFIX.length) };
  return { root: "role", path: entry };
}

function configVersion(readLayers: ReadLayer[]): ConfigVersion {
  const hashed = JSON.stringify(readLayers.map((read) => [read.layer.source.place, read.versionInput]));
  return new Bun.CryptoHasher("sha256").update(hashed).digest("hex") as ConfigVersion;
}

/** JSON with every mapping's keys sorted, so key order never changes the text. */
function canonicalJson(value: unknown): string {
  return JSON.stringify(value, (_key, nested: unknown) => {
    if (!isPlainObject(nested)) return nested;
    const sortedEntries = Object.entries(nested).toSorted(([first], [second]) => (first < second ? -1 : 1));
    return Object.fromEntries(sortedEntries);
  });
}
