// `openLibrary` (contract `agent-library`): installs, previews, updates, lists and removes agents, skills and connectors,
// and is itself a source of agents (id `library`), skills and connectors.
// - Every install records a new library version; superseded and removed ones stay, so a ref that names one keeps working
// - An installed agent names what its bundle brought by the name it got here and with `version`; what it names beyond
//   that stays as written
// - Names: a taken one gets a number. Connectors of one name and connection are one: a newcomer takes the existing
//   definition, an update brings its own and the latest install is the one listed
// - An update keeps the item's name, and the names of what the bundle brought before while nobody else has them: a
//   connector's login hangs on its name. An installed connector keeps its name even when its connection changes while a
//   bundle still holds the old one under that name; the lists then show the latest install
// - A preview reads the content where it lies and writes nothing
// Works with `storage.ts` (index, copied content, lock), `claudeFormats.ts` (the outside formats read by default),
// `../agents/layerKinds.ts` (the check of an agent) and `../connectors/connector.ts` (the check of a connector, when two
// are the same).
import { randomUUID } from "node:crypto";
import { readFile, stat } from "node:fs/promises";
import { homedir } from "node:os";
import { basename, isAbsolute, join, resolve } from "node:path";
import { builtinLayerKinds, checkAgent } from "../agents/layerKinds";
import type { AgentId, AgentIssue, AgentLayers, GeneralAgent, LayerRef } from "../agents/types";
import { isSameConnectorName, parseConnector, sameConnection, type Connector } from "../connectors/connector";
import { EngineError } from "../contract";
import { splitFrontmatter } from "../places/layerFile";
import { PlaceError } from "../places/types";
import { claudeFormats } from "./claudeFormats";
import {
  libraryStorage,
  type HeldConnector,
  type HeldSkill,
  type InstalledItem,
  type InstalledVersion,
  type LibraryIndex,
} from "./storage";
import type { AgentFormat, InstallContent, Library, LibraryItem, LibraryItemKind, LibraryOrigin } from "./types";

const SOURCE_ID = "library";
const DEFAULT_DIRECTORY = join(homedir(), ".local/share/gigachad/library");
const SKILL_FILE = "SKILL.md";
/** For their check of a value alone, which depends on no option. */
const CHECKED_KINDS = builtinLayerKinds({ harnesses: [] });

/** `directory`: by default the machine's library; `formats` (default: Claude's): the first that knows a path reads it. */
export type LibraryOptions = { directory?: string; formats?: readonly AgentFormat[] };

/** Content as read and checked, under the names it has outside the library. */
type ReadContent = Pick<InstalledVersion, "description" | "agent" | "unapplied"> & {
  name: string;
  skills: { name: string; path: string }[];
  connectors: Connector[];
};

export function openLibrary(options: LibraryOptions = {}): Library {
  const storage = libraryStorage(resolve(options.directory ?? DEFAULT_DIRECTORY));
  const formats = options.formats ?? claudeFormats;

  return {
    id: SOURCE_ID,

    async list() {
      const items = installedItems(await storage.readIndex()).map(libraryItem);
      return items.sort((left, right) => left.name.localeCompare(right.name));
    },

    async preview(content, origin) {
      await checkInput(content, origin);
      const index = await storage.readIndex();
      const current = itemInVersion(index, content.kind, origin);
      const item = current ?? itemAfterInstall(index, content.kind, origin, await readContent(content, formats));
      const { id: _, ...previewed } = libraryItem(item);
      return previewed;
    },

    async install(content, origin) {
      await checkInput(content, origin);
      return storage.changeIndex(async (index, copyContent) => {
        const current = itemInVersion(index, content.kind, origin);
        if (current !== undefined) return { index, result: libraryItem(current) };

        const ownContent =
          content.kind === "connector" ? content : { ...content, path: await copyContent(content.path) };
        const item = itemAfterInstall(index, content.kind, origin, await readContent(ownContent, formats));
        const otherItems = index.items.filter(({ id }) => id !== item.id);
        return { index: { ...index, items: [...otherItems, item] }, result: libraryItem(item) };
      });
    },

    async remove(id) {
      await storage.changeIndex(async (index) => {
        const isKnown = installedItems(index).some((item) => item.id === id);
        if (!isKnown) throw new EngineError("not_found", `The library has no item ${id}`);
        const items = index.items.map((item) => (item.id === id ? { ...item, isRemoved: true } : item));
        return { index: { ...index, items }, result: undefined };
      });
    },

    async listAgents() {
      return installedItems(await storage.readIndex()).flatMap(({ agentId, versions }) => {
        const { version, agent, origin, unapplied } = versions.at(-1)!;
        if (agentId === null || agent === null) return [];
        return [{ ref: { id: agentId, version }, agent, origin: origin.label, issues: unappliedIssues(unapplied) }];
      });
    },

    async readAgent(ref) {
      const { items } = await storage.readIndex().catch((error: Error) => {
        throw new PlaceError("unreadable", ref.id, [error.message]);
      });
      const item = items.find(({ agentId }) => agentId === ref.id);
      const read = item?.versions.find(({ version }) => version === ref.version);
      if (!read?.agent) return null;
      return { agent: read.agent, issues: unappliedIssues(read.unapplied) };
    },

    async findSkill(ref) {
      const skills = searchedVersions(await storage.readIndex(), ref).flatMap((version) => version.skills);
      const skill = skills.find((held) => held.name === ref.name && isAskedVersion(held.version, ref));
      return skill === undefined ? null : { name: skill.name, path: skill.path };
    },

    async listConnectors() {
      return listedConnectors(await storage.readIndex());
    },

    async findConnector(ref) {
      const index = await storage.readIndex();
      if (ref.version === undefined) {
        return listedConnectors(index).find(({ name }) => isSameConnectorName(name, ref.name)) ?? null;
      }
      const connectors = searchedVersions(index, ref).flatMap((version) => version.connectors);
      const found = connectors.find(
        ({ connector, version }) => isSameConnectorName(connector.name, ref.name) && isAskedVersion(version, ref),
      );
      return found?.connector ?? null;
    },
  };
}

// What the index holds

function installedItems(index: LibraryIndex): InstalledItem[] {
  return index.items.filter(({ isRemoved }) => !isRemoved);
}

/** For a ref without a version the current ones, else every version ever installed. */
function searchedVersions(index: LibraryIndex, ref: LayerRef): InstalledVersion[] {
  if (ref.version === undefined) return installedItems(index).map(({ versions }) => versions.at(-1)!);
  return index.items.flatMap(({ versions }) => versions);
}

function isAskedVersion(version: string, ref: LayerRef): boolean {
  return ref.version === undefined || ref.version === version;
}

/** One per name: of several holders the one installed last. */
function listedConnectors(index: LibraryIndex): Connector[] {
  const held = installedItems(index).flatMap(({ versions }) => versions.at(-1)!.connectors);
  const connectors = held.map(({ connector }) => connector);
  return connectors.filter(
    ({ name }, position) => !connectors.slice(position + 1).some((later) => isSameConnectorName(later.name, name)),
  );
}

/** Also a removed one: installed again, it is the same item. */
function itemOf(index: LibraryIndex, kind: LibraryItemKind, origin: LibraryOrigin): InstalledItem | undefined {
  return index.items.find((item) => {
    const { catalogue, entry } = item.versions.at(-1)!.origin;
    return item.kind === kind && catalogue === origin.catalogue && entry === origin.entry;
  });
}

/** The item when it is installed in exactly the version of `origin`. */
function itemInVersion(index: LibraryIndex, kind: LibraryItemKind, origin: LibraryOrigin): InstalledItem | undefined {
  const item = itemOf(index, kind, origin);
  const isInstalledVersion = item?.isRemoved === false && item.versions.at(-1)!.origin.version === origin.version;
  return isInstalledVersion ? item : undefined;
}

function libraryItem({ id, kind, name, agentId, versions }: InstalledItem): LibraryItem {
  const { description, origin, skills, connectors, unapplied } = versions.at(-1)!;
  const needsLogin = kind === "connector" && connectors[0]!.connector.signIn.type !== "none";
  const contains = {
    skills: skills.map((skill) => skill.name),
    connectors: connectors.map(({ connector }) => connector.name),
  };
  return {
    id,
    kind,
    name,
    description,
    origin,
    contains: kind === "agent" ? contains : { skills: [], connectors: [] },
    unapplied,
    login: needsLogin ? `connector:${name}` : null,
    agent: agentId,
  };
}

function unappliedIssues(unapplied: InstalledVersion["unapplied"]): AgentIssue[] {
  return unapplied.map(({ field, text }) => ({ kind: "unapplied", field, text }));
}

// What an install records

/** The item with `content` as its new current version, under the names it gets beside everything else installed. */
function itemAfterInstall(
  index: LibraryIndex,
  kind: LibraryItemKind,
  origin: LibraryOrigin,
  content: ReadContent,
): InstalledItem {
  const previous = itemOf(index, kind, origin);
  const version = randomUUID();
  const others = installedItems(index).filter((item) => item !== previous).map(({ versions }) => versions.at(-1)!);
  const skills = namedSkills(content.skills, version, previous, others);
  const connectors = namedConnectors(content.connectors, version, previous, others);

  const agentName = previous?.name ?? content.name;
  const agent = content.agent && {
    ...content.agent,
    name: agentName,
    layers: fixedLayers(content.agent.layers, skills, connectors),
  };
  const { description, unapplied } = content;
  return {
    id: previous?.id ?? randomUUID(),
    kind,
    name: skillOrConnectorName(kind, skills, connectors) ?? agentName,
    agentId: agent && (previous?.agentId ?? newAgentId(index, agentName)),
    isRemoved: false,
    versions: [...(previous?.versions ?? []), { version, origin, description, agent, skills, connectors, unapplied }],
  };
}

function skillOrConnectorName(
  kind: LibraryItemKind,
  skills: HeldSkill[],
  connectors: HeldConnector[],
): string | undefined {
  if (kind === "skill") return skills[0]!.name;
  if (kind === "connector") return connectors[0]!.connector.name;
  return undefined;
}

function namedSkills(
  brought: ReadContent["skills"],
  version: string,
  previous: InstalledItem | undefined,
  others: InstalledVersion[],
): HeldSkill[] {
  const taken = others.flatMap(({ skills }) => skills.map(({ name }) => name));
  return brought.map(({ name: sourceName, path }) => {
    const kept = keptEntry(previous, sourceName, ({ skills }) => skills);
    const name = freeName([kept?.name, sourceName], (candidate) => !taken.includes(candidate));
    taken.push(name);
    return { sourceName, name, version, path };
  });
}

function namedConnectors(
  brought: Connector[],
  version: string,
  previous: InstalledItem | undefined,
  others: InstalledVersion[],
): HeldConnector[] {
  const taken = others.flatMap(({ connectors }) => connectors);
  return brought.map((connector) => {
    const kept = keptEntry(previous, connector.name, ({ connectors }) => connectors);
    const isUpdate = kept !== undefined && previous?.isRemoved === false;
    const holdersOf = (name: string) => taken.filter((held) => isSameConnectorName(held.connector.name, name));
    const isUsable = (name: string) => holdersOf(name).every((held) => sameConnection(held.connector, connector));

    const isInstalledByItself = isUpdate && previous?.kind === "connector";
    const name = isInstalledByItself
      ? kept.connector.name
      : freeName([kept?.connector.name, connector.name], isUsable);
    const existing = isUpdate ? undefined : holdersOf(name).at(-1);
    const held = existing
      ? { ...existing, sourceName: connector.name }
      : { sourceName: connector.name, version, connector: { ...connector, name } };
    taken.push(held);
    return held;
  });
}

/** What the item held for `sourceName` in its latest version; a skill or connector item holds only itself. */
function keptEntry<Held extends { sourceName: string }>(
  previous: InstalledItem | undefined,
  sourceName: string,
  heldBy: (version: InstalledVersion) => Held[],
): Held | undefined {
  if (previous === undefined) return undefined;
  const held = heldBy(previous.versions.at(-1)!);
  return previous.kind === "agent" ? held.find((entry) => entry.sourceName === sourceName) : held[0];
}

/** The first of `wanted` that is free, else the last of them with the lowest free number from 2 on. */
function freeName(wanted: [string | undefined, string], isFree: (name: string) => boolean): string {
  const free = wanted.find((name) => name !== undefined && isFree(name));
  if (free !== undefined) return free;
  let number = 2;
  while (!isFree(`${wanted[1]}-${number}`)) number += 1;
  return `${wanted[1]}-${number}`;
}

/** Of no agent ever installed, as refs of removed ones stay readable. */
function newAgentId(index: LibraryIndex, name: string): AgentId {
  const namePart = name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "agent";
  const isFree = (id: string) => index.items.every(({ agentId }) => agentId !== id);
  return freeName([undefined, `${SOURCE_ID}:${namePart}`], isFree) as AgentId;
}

/** `layers` with everything the bundle brought under the name it got, fixed to its version. */
function fixedLayers(layers: AgentLayers, skills: HeldSkill[], connectors: HeldConnector[]): AgentLayers {
  const connectorNamed = (name: string) =>
    connectors.find(({ sourceName }) => sourceName === name) ??
    connectors.find(({ sourceName }) => isSameConnectorName(sourceName, name));

  const fixedSkill = (ref: LayerRef): LayerRef => {
    const held = skills.find(({ sourceName }) => sourceName === ref.name);
    return held === undefined ? ref : { name: held.name, version: held.version };
  };
  const fixedConnector = (ref: LayerRef): LayerRef => {
    const held = connectorNamed(ref.name);
    return held === undefined ? ref : { name: held.connector.name, version: held.version };
  };
  const fixedTool = (tool: string): string => {
    const [connectorName, ...toolName] = tool.split("/");
    const held = toolName.length === 0 ? undefined : connectorNamed(connectorName!);
    return held === undefined ? tool : [held.connector.name, ...toolName].join("/");
  };

  return {
    ...layers,
    ...(layers.skills && { skills: layers.skills.map(fixedSkill) }),
    ...(layers.connectors && { connectors: layers.connectors.map(fixedConnector) }),
    ...(layers.tools && { tools: layers.tools.map(fixedTool) }),
  };
}

// Reading content

async function checkInput(content: InstallContent, origin: LibraryOrigin): Promise<void> {
  const isIdentified = [origin.catalogue, origin.entry, origin.version].every((part) => part !== "");
  if (!isIdentified) throw invalidInput("An origin needs a catalogue, an entry and a version");
  if (content.kind === "connector") return;
  if (!isAbsolute(content.path)) throw invalidInput(`The path must be absolute, got ${content.path}`);
  if (!(await pathExists(content.path))) throw new EngineError("not_found", `${content.path} does not exist`);
}

async function readContent(content: InstallContent, formats: readonly AgentFormat[]): Promise<ReadContent> {
  switch (content.kind) {
    case "agent":
      return readAgentContent(content.path, formats);
    case "skill":
      return readSkillContent(content.path);
    case "connector": {
      const connector = parseConnector(content.connector);
      const { name, description } = connector;
      return { name, description, agent: null, skills: [], connectors: [connector], unapplied: [] };
    }
  }
}

async function readAgentContent(path: string, formats: readonly AgentFormat[]): Promise<ReadContent> {
  for (const format of formats) {
    const read = await format.read(path);
    if (read === null) continue;

    const { agent, skills, unapplied } = read;
    const { problems } = checkAgent(agent, CHECKED_KINDS);
    if (problems.length > 0) throw invalidInput(`Invalid agent: ${problems.join("; ")}`);
    const connectors = read.connectors.map(parseConnector);
    refuseRepeatedName("skills", skills);
    refuseRepeatedName("connectors", connectors);
    const { name, description } = agent;
    return { name, description, agent, skills, connectors, unapplied };
  }
  throw invalidInput(`${basename(path)} is no agent of a known format`);
}

/** The agent could not say which of the two it names. */
function refuseRepeatedName(kind: string, brought: { name: string }[]): void {
  const names = brought.map(({ name }) => name);
  const repeated = names.find((name, position) => names.indexOf(name) !== position);
  if (repeated !== undefined) throw invalidInput(`Invalid agent: it brings two ${kind} named "${repeated}"`);
}

/** A skill without a name is called like its folder. */
async function readSkillContent(path: string): Promise<ReadContent> {
  const skillFile = join(path, SKILL_FILE);
  if (!(await pathExists(skillFile))) throw invalidInput(`${basename(path)} holds no ${SKILL_FILE}`);

  const invalidSkill = (problems: string[]) => invalidInput(`Invalid skill: ${problems.join("; ")}`);
  const { frontmatter } = splitFrontmatter(await readFile(skillFile, "utf8"), "agent", invalidSkill);
  const { name = basename(path), description } = frontmatter;
  if (!isFilledString(name)) throw invalidSkill(["name: must be a non-empty string"]);
  if (!isFilledString(description)) throw invalidSkill(["description: required, must be a non-empty string"]);
  return { name, description, agent: null, skills: [{ name, path }], connectors: [], unapplied: [] };
}

async function pathExists(path: string): Promise<boolean> {
  try {
    await stat(path);
    return true;
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code === "ENOENT" || code === "ENOTDIR") return false;
    throw new EngineError("unavailable", `${path} cannot be read: ${(error as Error).message}`);
  }
}

function isFilledString(value: unknown): value is string {
  return typeof value === "string" && value.trim() !== "";
}

function invalidInput(message: string): EngineError {
  return new EngineError("invalid_input", message);
}
