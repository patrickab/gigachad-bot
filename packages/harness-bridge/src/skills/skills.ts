// The user's own skill library: skills a person calls by name, which no agent session loads and no model is told of.
// - One folder per skill holding a `SKILL.md`, directly under the library folder; anything else there is ignored
// - Read from disk at every call, so an edit counts at once; no session and no harness is involved
// - A skill's name is its frontmatter `name`, else its folder's name; of two skills with one name the first folder wins
// - A `SKILL.md` without readable frontmatter stays usable: named after its folder, without a description
// - A skill that cannot be read is logged and left out: it never takes the others with it
// - The library is chezmoi's source, whose helper files carry source names (`dot_gitignore`, `executable_run.sh`): a skill's
//   `directory` is therefore its deployed copy, where the files are named as the skill's text names them
import { readdir, readFile, stat } from "node:fs/promises";
import { homedir } from "node:os";
import { basename, join } from "node:path";
import { EngineError } from "../contract";

/** Where the user keeps the skills (their dotfiles' source, not the copies deployed to the harnesses). */
const DEFAULT_LIBRARY = join(homedir(), ".os/chezmoi/dot_agents/skills");
/** Where chezmoi deploys the default library. */
const DEPLOYED_LIBRARY = join(homedir(), ".agents/skills");
const SKILL_FILE = "SKILL.md";
const FRONTMATTER = /^---\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)/;

export type SkillSummary = { name: string; description: string | null };

/** `path` is the library's file; `directory` is what relative paths in `content` refer to; `content` is the skill's text without its frontmatter. */
export type Skill = SkillSummary & { path: string; directory: string; content: string };

/** The library's skills by name; empty when the library folder does not exist. */
export async function listSkills(library = DEFAULT_LIBRARY): Promise<SkillSummary[]> {
  const skills = await loadLibrary(library);
  return skills.map(({ name, description }) => ({ name, description }));
}

/**
 * The skill called `name`; `EngineError` `not_found` when the library has none.
 * Its `directory` is its folder under `deployed`, or the library's own while it is not deployed.
 */
export async function readSkill(
  name: string,
  library = DEFAULT_LIBRARY,
  deployed = library === DEFAULT_LIBRARY ? DEPLOYED_LIBRARY : library,
): Promise<Skill> {
  const skill = (await loadLibrary(library)).find((candidate) => candidate.name === name);
  if (skill === undefined) throw new EngineError("not_found", `No skill "${name}" in ${library}`);
  const copy = join(deployed, basename(skill.directory));
  return (await isFile(join(copy, SKILL_FILE))) ? { ...skill, directory: copy } : skill;
}

async function isFile(path: string): Promise<boolean> {
  return stat(path).then((entry) => entry.isFile(), () => false);
}

async function loadLibrary(library: string): Promise<Skill[]> {
  const folders = (await unlessMissing(readdir(library))) ?? [];
  const loaded = await Promise.all(folders.sort().map((folder) => loadSkill(library, folder)));
  const byName = new Map<string, Skill>();
  for (const skill of loaded) {
    if (skill !== null && !byName.has(skill.name)) byName.set(skill.name, skill);
  }
  return [...byName.values()].sort((left, right) => left.name.localeCompare(right.name));
}

async function loadSkill(library: string, folder: string): Promise<Skill | null> {
  const directory = join(library, folder);
  const path = join(directory, SKILL_FILE);
  let text: string | null;
  try {
    text = await unlessMissing(readFile(path, "utf8"));
  } catch (error) {
    console.error(`Skill ${path} could not be read: ${(error as Error).message}`);
    return null;
  }
  if (text === null) return null;
  const { name, description } = frontmatterOf(text);
  return {
    name: textOr(name, folder),
    description: textOr(description, null),
    path,
    directory,
    content: text.replace(FRONTMATTER, "").trim(),
  };
}

function frontmatterOf(text: string): Record<string, unknown> {
  const yaml = FRONTMATTER.exec(text)?.[1];
  if (yaml === undefined) return {};
  try {
    const parsed: unknown = Bun.YAML.parse(yaml);
    return typeof parsed === "object" && parsed !== null ? (parsed as Record<string, unknown>) : {};
  } catch {
    return {};
  }
}

function textOr<Fallback>(value: unknown, fallback: Fallback): string | Fallback {
  return typeof value === "string" && value.trim() !== "" ? value.trim() : fallback;
}

/** What `read` answers, null when its path does not exist (or runs through a file). */
async function unlessMissing<Result>(read: Promise<Result>): Promise<Result | null> {
  try {
    return await read;
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code === "ENOENT" || code === "ENOTDIR") return null;
    throw error;
  }
}
