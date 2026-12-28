// Reads agents in the owner's format: one Markdown file `<name>.md` per agent, its prompt below frontmatter that holds
// name, description and layers.
import { readFileSync } from "node:fs";
import { readdir, readFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { EngineError, type Json, type ModelId } from "../contract";
import { readFrontmatter } from "../places/frontmatter";
import { OWNER_AGENTS_FOLDER } from "../places/ownerFolders";
import { PlaceError } from "../places/types";
import { readSkill } from "../skills/skills";
import { agentProblems, type UncheckedAgent } from "./layerKinds";
import type { AgentId, AgentRef, AgentSource, GeneralAgent } from "./types";

const SOURCE_ID = "own";
const AGENT_FILE = /^([a-z0-9][a-z0-9-]*)\.md$/;

type AgentFile = { ref: AgentRef; path: string };

/** `directory`: the agents' folder, by default the owner's; `skillLibrary`: as `readSkill` takes it. */
export type OwnAgentSourceOptions = { directory?: string; skillLibrary?: string };

/** Throws `PlaceError` naming every problem of the file. */
export function loadAgentFile(path: string): GeneralAgent {
  const absolutePath = resolve(path);
  let text: string;
  try {
    text = readFileSync(absolutePath, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") {
      throw new PlaceError("not_found", absolutePath, [`${absolutePath} does not exist`]);
    }
    throw unreadableFile(absolutePath, absolutePath, error);
  }
  return checkedAgent(text, absolutePath);
}

/**
 * The owner's agents and skills, read anew at every call. They have no versions. A listing logs and leaves out a broken
 * file; reading that one agent rejects `PlaceError`.
 */
export function ownAgentSource(options: OwnAgentSourceOptions = {}): AgentSource {
  const directory = options.directory ?? OWNER_AGENTS_FOLDER;
  return {
    id: SOURCE_ID,
    async listAgents() {
      const files = await agentFiles(directory);
      const agents = await Promise.all(files.map(readListedAgent));
      return agents.filter((entry) => entry !== null).map((entry) => ({ ...entry, origin: null, issues: [] }));
    },
    async readAgent(ref) {
      if (ref.version !== null) return null;
      const file = (await agentFiles(directory)).find((candidate) => candidate.ref.id === ref.id);
      const agent = file === undefined ? null : await readAgentFile(file);
      return agent === null ? null : { agent, issues: [] };
    },
    async findSkill(ref) {
      if (ref.version !== undefined) return null;
      try {
        const skill = await readSkill(ref.name, options.skillLibrary);
        return { name: skill.name, path: skill.directory };
      } catch (error) {
        if (error instanceof EngineError && error.code === "not_found") return null;
        throw error;
      }
    },
  };
}

async function agentFiles(directory: string): Promise<AgentFile[]> {
  const fileNames = await unlessMissing(readdir(directory));
  return (fileNames ?? []).sort().flatMap((fileName) => {
    const name = AGENT_FILE.exec(fileName)?.[1];
    if (name === undefined) return [];
    const id = `${SOURCE_ID}:${name}` as AgentId;
    return [{ ref: { id, version: null }, path: join(directory, fileName) }];
  });
}

async function readListedAgent(file: AgentFile): Promise<{ ref: AgentRef; agent: GeneralAgent } | null> {
  try {
    const agent = await readAgentFile(file);
    return agent === null ? null : { ref: file.ref, agent };
  } catch (error) {
    console.error(`Agent file ${file.path} is left out: ${(error as Error).message}`);
    return null;
  }
}

/** null when the file is gone. */
async function readAgentFile({ ref, path }: AgentFile): Promise<GeneralAgent | null> {
  let text: string | null;
  try {
    text = await unlessMissing(readFile(path, "utf8"));
  } catch (error) {
    throw unreadableFile(ref.id, path, error);
  }
  return text === null ? null : checkedAgent(text, ref.id);
}

function unreadableFile(errorSubject: string, path: string, error: unknown): PlaceError {
  return new PlaceError("unreadable", errorSubject, [`${path} cannot be read: ${(error as Error).message}`]);
}

/** `errorSubject`: what a `PlaceError` names, the agent's id or the file's path. */
function checkedAgent(text: string, errorSubject: string): GeneralAgent {
  const agent = parseAgent(text, errorSubject);
  const problems = agentProblems(agent);
  if (problems.length > 0) throw new PlaceError("invalid", errorSubject, problems);
  return agent as GeneralAgent;
}

function parseAgent(text: string, errorSubject: string): UncheckedAgent {
  const { fields, body } = readFrontmatter(text, (issues) => new PlaceError("invalid", errorSubject, issues));
  const { name, description, ...layers } = fields as { [key: string]: Json };
  const writtenLayers = Object.entries(layers).filter(([, value]) => value !== null);
  return {
    name,
    description,
    prompt: body.trim(),
    layers: Object.fromEntries(writtenLayers.map(([kind, value]) => [kind, layerValue(kind, value)])),
  };
}

/** The full form of what a file may write shorter: a model as text, skills and connectors as names. */
function layerValue(kind: string, value: Json): Json {
  if (kind === "model" && typeof value === "string") {
    return value.includes("/") ? { id: value as ModelId } : { alias: value };
  }
  const isNameList = (kind === "skills" || kind === "connectors") && Array.isArray(value);
  if (isNameList) return value.map((item) => (typeof item === "string" ? { name: item } : item));
  return value;
}

/** null when the path does not exist. */
async function unlessMissing<Result>(read: Promise<Result>): Promise<Result | null> {
  try {
    return await read;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw error;
  }
}
