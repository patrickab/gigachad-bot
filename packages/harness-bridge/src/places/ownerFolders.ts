// Where the owner keeps agents, prompts and skills: the folders read when a caller names no other.
import { homedir } from "node:os";
import { join } from "node:path";

/** The source folder of chezmoi, which deploys it to `~/.agents` with helper files under other names. */
const SOURCE_FOLDER = join(homedir(), ".os/chezmoi/dot_agents");

export const OWNER_AGENTS_FOLDER = join(SOURCE_FOLDER, "agents");
export const OWNER_PROMPTS_FOLDER = join(SOURCE_FOLDER, "prompts");
export const OWNER_SKILLS_FOLDER = join(SOURCE_FOLDER, "skills");
export const OWNER_DEPLOYED_SKILLS_FOLDER = join(homedir(), ".agents/skills");
