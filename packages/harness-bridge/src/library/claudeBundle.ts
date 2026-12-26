// Claude's plugin bundle (a folder with `.claude-plugin/plugin.json`) as one general agent with the skills and connectors
// it brings (contract `agent-library`).
// - One agent file: the agent takes its prompt and layers. None or several: the prompt comes from the bundle's description
// - Several agent files and all commands stay files: the prompt lists their paths, to be read when a task fits
// - Files are never rewritten; the prompt says which folder `${CLAUDE_PLUGIN_ROOT}` stands for where one read later uses it
// - Whatever else the bundle holds is an `unapplied` entry, once per kind; facts about the bundle (version, author, …)
//   are none, since they have no effect in Claude either
// - A place plugin.json names outside the bundle is not read
// Works with `claudeAgentFile.ts` (frontmatter, layers) and `claudeMcpServers.ts` (connectors).
import { readdir, readFile, stat } from "node:fs/promises";
import { basename, dirname, isAbsolute, join, relative, resolve } from "node:path";
import { isSameConnectorName, sameConnection, type Connector } from "../connectors/connector";
import { EngineError } from "../contract";
import { isPlainObject, parsedJson } from "../values";
import {
  claudeLayers,
  isFilledString,
  isInheritedModel,
  parseClaudeFile,
  type AgentFormatResult,
  type ClaudeFile,
  type UnappliedField,
} from "./claudeAgentFile";
import { BUNDLE_FOLDER_VARIABLE, claudeConnectors, withBundleFolder } from "./claudeMcpServers";

const MANIFEST = join(".claude-plugin", "plugin.json");
const SKILL_FILE = "SKILL.md";
const READ_MANIFEST_FIELDS = ["name", "description", "agents", "skills", "commands", "mcpServers"];
const DESCRIPTIVE_MANIFEST_FIELDS = [
  "$schema",
  "displayName",
  "version",
  "author",
  "homepage",
  "repository",
  "license",
  "keywords",
];

/** Where a bundle keeps kinds that have no effect here, next to the field of plugin.json for the same kind. */
const PLACES_WITHOUT_EFFECT = {
  hooks: "hooks",
  ".lsp.json": "lspServers",
  "output-styles": "outputStyles",
  monitors: "monitors",
  themes: "themes",
  workflows: "workflows",
  bin: "bin",
  "settings.json": "settings",
};
const KIND_TEXTS = new Map([
  ["hooks", "The bundle's hooks do not run here."],
  ["lspServers", "The bundle's language servers are not started here."],
  ["outputStyles", "The bundle's output styles have no effect here."],
  ["workflows", "The bundle's workflows cannot be run here."],
  ["userConfig", "The settings the bundle asks for cannot be filled in here."],
  ["dependencies", "The other bundles this one needs are not installed with it."],
]);

type Bundle = { folder: string; name: string; description: string | null; manifest: Record<string, unknown> };
/**
 * An agent or command file, or a skill's SKILL.md; `text` is the whole file. `unreadable`: why its frontmatter cannot be
 * read, `fields` and `body` are empty then.
 */
type InstructionFile = ClaudeFile & { path: string; name: string; text: string; unreadable: EngineError | null };
type Skill = AgentFormatResult["skills"][number];

export async function readClaudeBundle(path: string): Promise<AgentFormatResult | null> {
  const folder = resolve(path);
  const bundle = await readManifest(folder);
  if (bundle === null) return null;

  const unapplied: UnappliedField[] = [];
  const agentFiles = await readAgentFiles(bundle, unapplied);
  const commands = await readCommands(bundle, unapplied);
  const skills = await findSkills(bundle, unapplied);
  const connectors = await readConnectors(bundle, unapplied);
  unapplied.push(...(await kindsWithoutEffect(bundle)));
  refuseEmptyBundle(bundle, [agentFiles, commands, skills, connectors], unapplied);

  const onlyAgent = agentFiles.length === 1 ? agentFiles[0] : undefined;
  // Its tools and model are not known, and running it without its limits is not what the bundle says.
  if (onlyAgent !== undefined && onlyAgent.unreadable !== null) throw onlyAgent.unreadable;
  const listedAgents = onlyAgent === undefined ? agentFiles : [];
  const connectorNames = connectors.map(({ name }) => name);
  const own = claudeLayers(onlyAgent?.fields ?? {}, connectorNames);
  const description = bundle.description ?? contentsOf({ agentFiles, commands, skills, connectors });
  const prompt = await promptOf({
    folder,
    opening: onlyAgent?.body || description,
    agents: listedAgents,
    commands,
    skills,
  });

  const layers = {
    ...own.layers,
    ...(skills.length > 0 && { skills: skills.map(({ name }) => ({ name })) }),
    ...(connectors.length > 0 && { connectors: connectorNames.map((name) => ({ name })) }),
  };
  return {
    agent: { name: bundle.name, description, prompt, layers },
    skills,
    connectors,
    unapplied: [...own.unapplied, ...fieldsOfListedFiles([...listedAgents, ...commands]), ...unapplied],
  };
}

async function readManifest(folder: string): Promise<Bundle | null> {
  const path = join(folder, MANIFEST);
  if (!(await exists(path))) return null;
  const manifest = parsedJson(await readFile(path, "utf8"));
  if (!isPlainObject(manifest)) throw new EngineError("invalid_input", `The bundle's ${MANIFEST} is no JSON object`);
  const { name, description } = manifest;
  if (!isFilledString(name)) throw new EngineError("invalid_input", `The bundle's ${MANIFEST} lacks a name`);
  return { folder, name, description: isFilledString(description) ? description : null, manifest };
}

async function readAgentFiles(bundle: Bundle, unapplied: UnappliedField[]): Promise<InstructionFile[]> {
  const paths = await markdownFiles(await placesOf(bundle, "agents", "agents", bundle.manifest.agents, unapplied));
  const agentFiles: InstructionFile[] = [];
  for (const path of paths) {
    const file = await readInstructionFile(path);
    if (file !== null) agentFiles.push(file);
    else unapplied.push({ field: "agents", text: `"${basename(path)}" has no frontmatter, so it is no agent and is left out.` });
  }
  return agentFiles;
}

/** A command may do without frontmatter. */
async function readCommands(bundle: Bundle, unapplied: UnappliedField[]): Promise<InstructionFile[]> {
  const paths = await markdownFiles(await placesOf(bundle, "commands", "commands", bundle.manifest.commands, unapplied));
  return Promise.all(
    paths.map(async (path) => {
      const file = await readInstructionFile(path);
      if (file !== null) return file;
      const text = await readFile(path, "utf8");
      return { path, name: basename(path, ".md"), text, fields: {}, body: text, unreadable: null };
    }),
  );
}

async function findSkills(bundle: Bundle, unapplied: UnappliedField[]): Promise<Skill[]> {
  const places = await placesOf(bundle, "skills", "skills", bundle.manifest.skills, unapplied);
  const ownSkillFile = join(bundle.folder, SKILL_FILE);
  if (await exists(ownSkillFile)) places.push(ownSkillFile);
  const files = await filesIn(places, (path) => basename(path) === SKILL_FILE);
  const folders = files.map((file) => dirname(file));
  const isPartOf = (path: string, skill: string) => skill !== path && skill !== bundle.folder && isInside(path, skill);
  const outermostFolders = folders.filter((path) => !folders.some((other) => isPartOf(path, other)));

  const skills: Skill[] = [];
  for (const path of outermostFolders) {
    const file = await readInstructionFile(join(path, SKILL_FILE));
    const writtenName = file?.fields.name;
    const name = isFilledString(writtenName) ? writtenName : basename(path === bundle.folder ? bundle.name : path);
    const isTaken = skills.some((skill) => skill.name === name);
    if (isTaken) unapplied.push({ field: "skills", text: `The bundle holds two skills "${name}"; the second is left out.` });
    else skills.push({ name, path });
  }
  return skills;
}

async function readConnectors(bundle: Bundle, unapplied: UnappliedField[]): Promise<Connector[]> {
  const written = listOf(bundle.manifest.mcpServers);
  const namedPlaces = written.filter((item) => !isPlainObject(item));
  const paths = await placesOf(bundle, "mcpServers", ".mcp.json", namedPlaces, unapplied);
  const fromFiles = await Promise.all(paths.map(async (path) => parsedJson(await readFile(path, "utf8"))));
  const definitions = [...fromFiles, ...written.filter((item) => isPlainObject(item))];

  const owner = { folder: bundle.folder, description: bundle.description ?? "" };
  const connectors: Connector[] = [];
  for (const connector of definitions.flatMap((servers) => claudeConnectors(servers, owner, unapplied))) {
    const sameName = connectors.find((other) => isSameConnectorName(other.name, connector.name));
    if (sameName === undefined) connectors.push(connector);
    else if (!sameConnection(sameName, connector)) {
      const text = `The bundle holds two MCP servers "${connector.name}"; the second is left out.`;
      unapplied.push({ field: `mcpServers.${connector.name}`, text });
    }
  }
  return connectors;
}

async function kindsWithoutEffect({ folder, manifest }: Bundle): Promise<UnappliedField[]> {
  const knownFields = [...READ_MANIFEST_FIELDS, ...DESCRIPTIVE_MANIFEST_FIELDS];
  const kinds = new Set(Object.keys(manifest).filter((field) => !knownFields.includes(field)));
  for (const [place, kind] of Object.entries(PLACES_WITHOUT_EFFECT)) {
    if (await exists(join(folder, place))) kinds.add(kind);
  }
  return [...kinds].map((kind) => {
    return { field: kind, text: KIND_TEXTS.get(kind) ?? `The bundle's "${kind}" has no effect here.` };
  });
}

function refuseEmptyBundle({ name }: Bundle, contents: unknown[][], unapplied: UnappliedField[]): void {
  if (contents.some((items) => items.length > 0)) return;
  const reasons = unapplied.map(({ text }) => ` ${text}`).join("");
  const message = `The bundle "${name}" holds no agent, skill, command or connector that can be used here.${reasons}`;
  throw new EngineError("invalid_input", message);
}

/** One entry per field over all `files`, whose fields have no effect as the prompt only lists them; one per unreadable file. */
function fieldsOfListedFiles(files: InstructionFile[]): UnappliedField[] {
  const counts = new Map<string, number>();
  for (const { fields } of files) {
    const { name: _name, description: _description, ...others } = fields;
    if (isInheritedModel(others.model)) delete others.model;
    for (const field of Object.keys(others)) counts.set(field, (counts.get(field) ?? 0) + 1);
  }
  const fields = [...counts].map(([field, count]) => {
    const holders = count === 1 ? "one agent or command file" : `${count} agent and command files`;
    return { field, text: `The field "${field}" in ${holders} of the bundle has no effect here.` };
  });
  const unreadableFiles = files.filter(({ unreadable }) => unreadable !== null);
  const unreadable = unreadableFiles.map(({ path }) => {
    const text = `The frontmatter of "${basename(path)}" cannot be read, so its fields have no effect here.`;
    return { field: basename(path), text };
  });
  return [...fields, ...unreadable];
}

type PromptParts = {
  folder: string;
  opening: string;
  agents: InstructionFile[];
  commands: InstructionFile[];
  skills: Skill[];
};

async function promptOf({ folder, opening, agents, commands, skills }: PromptParts): Promise<string> {
  const sections = [
    opening,
    ...listing("Specialists", "Each file holds the instructions of a specialist", agents),
    ...listing("Commands", "Each file holds the steps of a command", commands),
  ];
  const prompt = withBundleFolder(sections.join("\n\n"), folder);

  const skillFiles = await markdownFiles(skills.map(({ path }) => path));
  const skillTexts = await Promise.all(skillFiles.map((path) => readFile(path, "utf8")));
  const textsReadLater = [...agents.map(({ text }) => text), ...commands.map(({ text }) => text), ...skillTexts];
  const isFolderNamedLater = textsReadLater.some((text) => withBundleFolder(text, folder) !== text);
  if (!isFolderNamedLater) return prompt;
  return `${prompt}\n\nIn the files and skills you read, \`${BUNDLE_FOLDER_VARIABLE}\` stands for the folder \`${folder}\`.`;
}

function listing(title: string, meaning: string, files: InstructionFile[]): string[] {
  if (files.length === 0) return [];
  const lines = files.map(({ name, path, fields }) => {
    const description = isFilledString(fields.description) ? `: ${fields.description.trim().replace(/\s+/g, " ")}` : "";
    return `- ${name} (\`${path}\`)${description}`;
  });
  return [`## ${title}\n\n${meaning}. When a task fits one, read its file and follow it.\n\n${lines.join("\n")}`];
}

/** One sentence for a bundle without a description. */
function contentsOf(contents: {
  agentFiles: InstructionFile[];
  commands: InstructionFile[];
  skills: Skill[];
  connectors: Connector[];
}): string {
  const named = [
    { kind: "agents", items: contents.agentFiles },
    { kind: "commands", items: contents.commands },
    { kind: "skills", items: contents.skills },
    { kind: "connectors", items: contents.connectors },
  ].filter(({ items }) => items.length > 0);
  const parts = named.map(({ kind, items }) => `the ${kind} ${items.map(({ name }) => name).join(", ")}`);
  return `Brings ${parts.join("; ")}.`;
}

/** null: no frontmatter. */
async function readInstructionFile(path: string): Promise<InstructionFile | null> {
  const text = await readFile(path, "utf8");
  const fallbackName = basename(path, ".md");
  try {
    const file = parseClaudeFile(text, path);
    if (file === null) return null;
    const { name } = file.fields;
    return { ...file, path, text, name: isFilledString(name) ? name : fallbackName, unreadable: null };
  } catch (error) {
    if (!(error instanceof EngineError)) throw error;
    return { fields: {}, body: "", path, text, name: fallbackName, unreadable: error };
  }
}

/** The existing places of one kind: the default one and those plugin.json names; any other is an `unapplied` entry. */
async function placesOf(
  { folder }: Bundle,
  field: string,
  defaultPlace: string,
  named: unknown,
  unapplied: UnappliedField[],
): Promise<string[]> {
  const defaultPath = join(folder, defaultPlace);
  const places = new Set((await exists(defaultPath)) ? [defaultPath] : []);
  for (const place of listOf(named)) {
    const path = typeof place === "string" ? resolve(folder, withBundleFolder(place, folder)) : null;
    const isUsable = path !== null && isInside(path, folder) && (await exists(path));
    if (isUsable) places.add(path);
    else {
      const written = typeof place === "string" ? `"${place}"` : "an entry that is no path";
      unapplied.push({ field, text: `The bundle names ${written} for its ${field}, which is no place in the bundle.` });
    }
  }
  return [...places];
}

function markdownFiles(places: string[]): Promise<string[]> {
  return filesIn(places, (path) => path.endsWith(".md"));
}

/** Absolute paths of the files at or below `places` that match, each once. */
async function filesIn(places: string[], matches: (path: string) => boolean): Promise<string[]> {
  const files = new Set<string>();
  for (const place of places) {
    const isFolder = (await stat(place)).isDirectory();
    const paths = isFolder ? (await readdir(place, { recursive: true })).sort().map((path) => join(place, path)) : [place];
    for (const path of paths.filter(matches)) {
      if ((await stat(path)).isFile()) files.add(path);
    }
  }
  return [...files];
}

/** `value` as a list: a single one alone, none for an absent one. */
function listOf(value: unknown): unknown[] {
  if (value === undefined || value === null) return [];
  return Array.isArray(value) ? value : [value];
}

function isInside(path: string, folder: string): boolean {
  const fromFolder = relative(folder, path);
  return fromFolder !== ".." && !fromFolder.startsWith("../") && !isAbsolute(fromFolder);
}

async function exists(path: string): Promise<boolean> {
  return stat(path).then(() => true, () => false);
}
