// The owner's file format of an agent (contract `agent-definition`): `ownAgentSource` reads the owner's agents, one
// `<name>.md` per agent, and the skills of the owner's skill library; `loadAgentFile` reads one file of that format
// from any path, synchronously. Both parse and check alike. Reads only, anew at every call, so an edit counts at once.
// - A file's short forms (`model` as a string, `skills` and `connectors` as names) become the definition's shapes; any
//   other key is kept as read. A key written without a value counts as left out, as in role and place files
// - Listing logs and leaves out a broken file; reading that one agent rejects with every problem of the file
// - Nothing here has a version: a ref that names one is unknown to this source
// Works with `layerKinds.ts` (the check of an agent), `../places/layerFile.ts` (the frontmatter split) and
// `../skills/skills.ts` (the library).
import { readFileSync } from "node:fs";
import { readdir, readFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join, resolve } from "node:path";
import { EngineError, type Json, type ModelId } from "../contract";
import { splitFrontmatter } from "../places/layerFile";
import { PlaceError } from "../places/types";
import { readSkill } from "../skills/skills";
import { builtinLayerKinds, checkAgent } from "./layerKinds";
import type { AgentId, AgentLayers, AgentRef, AgentSource, GeneralAgent } from "./types";

const SOURCE_ID = "own";
const DEFAULT_DIRECTORY = join(homedir(), ".os/chezmoi/dot_agents/agents");
const AGENT_FILE = /^([a-z0-9][a-z0-9-]*)\.md$/;
/** For their check of a value alone, which depends on no option. */
const CHECKED_KINDS = builtinLayerKinds({ harnesses: [] });

type AgentFile = { ref: AgentRef; path: string };

/** `directory`: the agents' folder, by default the owner's; `skillLibrary`: as `readSkill` takes it. */
export type OwnAgentSourceOptions = { directory?: string; skillLibrary?: string };

/** The agent of one file in the owner's file format. */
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

export function ownAgentSource(options: OwnAgentSourceOptions = {}): AgentSource {
  const directory = options.directory ?? DEFAULT_DIRECTORY;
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

/** null when the file is gone; `PlaceError` when it cannot be read or is no valid agent. */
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
  const { problems } = checkAgent(agent, CHECKED_KINDS);
  if (problems.length > 0) throw new PlaceError("invalid", errorSubject, problems);
  return agent;
}

/** The agent as the file writes it: `checkAgent` still has to prove its fields. */
function parseAgent(text: string, errorSubject: string): GeneralAgent {
  const invalid = (issues: string[]) => new PlaceError("invalid", errorSubject, issues);
  const { frontmatter, body } = splitFrontmatter(text, "agent", invalid);
  const { name, description, ...layers } = frontmatter as { [key: string]: Json };
  const writtenLayers = Object.entries(layers).filter(([, value]) => value !== null);
  return {
    name: name as string,
    description: description as string,
    prompt: body.trim(),
    layers: Object.fromEntries(writtenLayers.map(([kind, value]) => [kind, layerValue(kind, value)])) as AgentLayers,
  };
}

/** The definition's shape of a value the file writes shorter; a value of another type stays for the check to refuse. */
function layerValue(kind: string, value: Json): Json {
  if (kind === "model" && typeof value === "string") {
    return value.includes("/") ? { id: value as ModelId } : { alias: value };
  }
  const isNameList = (kind === "skills" || kind === "connectors") && Array.isArray(value);
  if (isNameList) return value.map((item) => (typeof item === "string" ? { name: item } : item));
  return value;
}

/** What `read` answers, null when its path does not exist. */
async function unlessMissing<Result>(read: Promise<Result>): Promise<Result | null> {
  try {
    return await read;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw error;
  }
}
