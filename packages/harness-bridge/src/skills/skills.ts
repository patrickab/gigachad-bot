// The user's own skill library, whose skills a person lists and calls by name. A skill is a folder with a `SKILL.md`;
// one that cannot be read is logged and left out.
import { readdir, readFile, stat } from "node:fs/promises";
import { basename, join } from "node:path";
import { EngineError } from "../contract";
import { parseFrontmatter, splitFrontmatter } from "../places/frontmatter";
import { OWNER_DEPLOYED_SKILLS_FOLDER, OWNER_SKILLS_FOLDER } from "../places/ownerFolders";

const SKILL_FILE = "SKILL.md";

export type SkillSummary = { name: string; description: string | null };

/** `path`: the skill's file; `directory`: where relative paths in `content` start; `content`: the text below the frontmatter. */
export type Skill = SkillSummary & { path: string; directory: string; content: string };

/** The library's skills by name; empty when the library folder does not exist. */
export async function listSkills(library = OWNER_SKILLS_FOLDER): Promise<SkillSummary[]> {
  const skills = await loadLibrary(library);
  return skills.map(({ name, description }) => ({ name, description }));
}

/**
 * The skill called `name`: that of its frontmatter, else its folder's. Rejects `not_found` when the library has none.
 * `directory` is its folder below `deployed`, or the library's own while it is not deployed.
 */
export async function readSkill(
  name: string,
  library = OWNER_SKILLS_FOLDER,
  deployed = library === OWNER_SKILLS_FOLDER ? OWNER_DEPLOYED_SKILLS_FOLDER : library,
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
  const file = splitFrontmatter(text);
  const { name, description } = file === null ? {} : readableFields(file.yaml);
  return {
    name: textOr(name, folder),
    description: textOr(description, null),
    path,
    directory,
    content: (file?.body ?? text).trim(),
  };
}

/** None when `yaml` is broken: the skill stays usable under its folder's name. */
function readableFields(yaml: string): Record<string, unknown> {
  try {
    return parseFrontmatter(yaml);
  } catch {
    return {};
  }
}

function textOr<Fallback>(value: unknown, fallback: Fallback): string | Fallback {
  return typeof value === "string" && value.trim() !== "" ? value.trim() : fallback;
}

/** null when the path does not exist or runs through a file. */
async function unlessMissing<Result>(read: Promise<Result>): Promise<Result | null> {
  try {
    return await read;
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code === "ENOENT" || code === "ENOTDIR") return null;
    throw error;
  }
}
