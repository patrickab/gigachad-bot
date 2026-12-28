// Works out the full setup of an agent thread in a folder from the global place file, a role, the project's place file,
// the agent the thread is and the thread's own deviations, each winning over those before it.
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
import { checkedAgentDirCopies, completedDefinition } from "./piExtras";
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

/** `versionInput`: what the config version covers of the layer. */
type ReadLayer = { layer: PlaceLayer; versionInput: string };
type ProjectPlace = { file: CommittedFile; read: ReadLayer };
type AgentPlace = { read: ReadLayer; name: string; issues: AgentIssue[] };

/**
 * The setup of a thread in `cwd`. The role is the one the highest of thread, project and global file names; the project
 * file and a role it names in its own repository are read as committed on the default branch.
 * The definition's extras stay as the files write them: `completedDefinition` makes them ready for the engine.
 */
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

/** As `resolvePlace` with `role` instead of the one the files name. The definition is ready for the engine but for tool server grants. */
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

/** The texts of the agent's context files, except those of the workspace. */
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

/** One issue per MCP server whose tools the agent names but the thread does not have. */
function unappliedMcpTools(agentLayer: PlaceLayer, { definition }: Pick<ResolvedPlace, "definition">): AgentIssue[] {
  const isPresent = (name: string) => definition.mcpServers.some((server) => isSameConnectorName(server.name, name));
  const absentServers = Object.keys(agentLayer.mcpTools ?? {}).filter((name) => !isPresent(name));
  return absentServers.map((server) => ({
    kind: "unapplied",
    field: "tools",
    text: `The agent names tools of ${server}, which this thread does not have.`,
  }));
}

/** One layer per file of the role, base first; none when no layer names a role. */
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

/** `readText` that rejects `PlaceError` `not_found` when the first file it is asked for, the picked role, is missing. */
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

/** Reads files inside the project's repository as committed, any other from disk. */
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

/** null when the file does not exist. */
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
  for (const [, extras] of harnessExtras) checkedAgentDirCopies(extras);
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

function contextFileRef(entry: string): ContextFileRef {
  if (entry.startsWith(WORKSPACE_PREFIX)) return { root: "workspace", path: entry.slice(WORKSPACE_PREFIX.length) };
  return { root: "role", path: entry };
}

// Threads keep their version: another hashed text makes every stored one look changed.
function configVersion(readLayers: ReadLayer[]): ConfigVersion {
  const hashed = JSON.stringify(readLayers.map((read) => [read.layer.source.place, read.versionInput]));
  return new Bun.CryptoHasher("sha256").update(hashed).digest("hex") as ConfigVersion;
}

/** JSON with the keys of every mapping sorted. */
function canonicalJson(value: unknown): string {
  return JSON.stringify(value, (_key, nested: unknown) => {
    if (!isPlainObject(nested)) return nested;
    const sortedEntries = Object.entries(nested).toSorted(([first], [second]) => (first < second ? -1 : 1));
    return Object.fromEntries(sortedEntries);
  });
}
