/**
 * The factory's own prompt fragments, one string constant each. Which role gets which, in which order, is declared in
 * the role table (`agent-roles.ts`); the owner's fragments are configured files (`agentConfig().prompts`) that `compose`
 * puts first.
 * - A fragment is a file under `protocol/`, read as this module loads: `<role>.md` is what the factory adds to that
 *   agent's definition (`agents/<role>.md` at the repository's root, `agent-definitions.ts`), any other file a concern
 *   several roles share. Definitions are not read here: every Pi session loads this module
 * - Text stands here only where code needs its value too
 * - A child starts with `--no-context-files`: Pi's own discovery gives every role the whole global prompt, the part
 *   written for a user too. So a role reads exactly its declared fragments, and the repository's `AGENTS.md` reaches it
 *   from there
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { ScoutLength } from "./subagents.ts";

const PROTOCOL_DIR = join(import.meta.dirname, "..", "..", "protocol");

const protocolText = (name: string): string => readFileSync(join(PROTOCOL_DIR, `${name}.md`), "utf8").trim();

// Shared by several roles
export const PROMPT_HAND_OVER = protocolText("hand-over");
export const PROMPT_ASKING = protocolText("asking");
export const PROMPT_MAP = protocolText("map");
export const PROMPT_EFFORT = protocolText("effort");
export const PROMPT_CONTRACTS = protocolText("contracts");
export const PROMPT_GOAL_LINKS = protocolText("goal-links");
/** For every role with a shell. */
export const PROMPT_NO_FULL_SUITES = protocolText("test-suites");
/** For the roles that never write. Their `bash` runs any command: this text and `role-child.ts`'s put-back hold the rule. */
export const PROMPT_READ_ONLY_SHELL = protocolText("read-only-shell");
/** For whoever works on a task, in the fast lane too. */
export const PROMPT_EVERY_TASK = protocolText("every-task");
/** For whoever works on a task outside the fast lane. */
export const PROMPT_TASK_AGENT = protocolText("task-agent");

// One role's or lane's own
export const PROMPT_CODER = protocolText("coder");
export const PROMPT_FAST_LANE = protocolText("fast-lane");
export const PROMPT_REVIEWER = protocolText("reviewer");
export const PROMPT_ARCHITECT = protocolText("architect");
export const PROMPT_COMMITTER = protocolText("committer");
export const PROMPT_SCOUT = protocolText("scout");
/** For a scout that may write the map. */
export const PROMPT_SCOUT_NOTES = protocolText("scout-notes");

/** The folder of a task's worktree for the coder's scratch and probe files; git ignores all of it. */
export const SCRATCH_FOLDER = ".factory-scratch";
if (!PROMPT_CODER.includes(`\`${SCRATCH_FOLDER}/\``)) throw new Error(`${join(PROTOCOL_DIR, "coder.md")} does not name the scratch folder ${SCRATCH_FOLDER}/`);

/**
 * Which tier a coder gets: the one wording, for the orchestrator's prompt and for the `model` field of a wave's task.
 * It names the tiers `roles.coder` allows (a repository's `factory.yaml`): change both together.
 */
export const PROMPT_CODER_TIERS =
  "For coders use small tier by default for straight-forward tasks. Big tier only makes sense when subagents themselves face heavy ambiguity, cross-file tradeoffs or difficult/complicated tasks. For UI/UX always use big tier";

/** The orchestrator's protocol, then the choice of a task's tier. */
export const PROMPT_ORCHESTRATOR = `${protocolText("orchestrator")}

### The tier of a task's coder (its \`model\`)

- ${PROMPT_CODER_TIERS}`;

/** The line every role's map parts carry. */
export const MAP_READ_LINE = "`map_read` gives more of the map: the views of directories and files at the level of detail you choose, or every file below a directory. The ID in brackets after a directory stands for its path in such a call.";

/** The line every coder's first message ends with. */
export const CODER_REQUEST_LINE = "This request names what to read; read no other documentation. Ignore diagnostics about lines you did not change.";

/**
 * The scout report's sections in order, as `PROMPT_SCOUT` asks for them. The first `SCOUT_REPORT_HEAD_COUNT` form its
 * head (RESULT, ANSWERS): the supervisor's notice carries only the head, the later ones stay in the report file.
 */
export const SCOUT_REPORT_SECTIONS = [{ name: "RESULT" }, { name: "ANSWERS" }, { name: "MISSING" }, { name: "DECISIONS" }, { name: "KEY FACTS" }, { name: "FILES" }] as const;
const missingSection = SCOUT_REPORT_SECTIONS.find(({ name }) => !PROMPT_SCOUT.includes(`\n${name}\n`));
if (missingSection !== undefined) throw new Error(`${join(PROTOCOL_DIR, "scout.md")} asks for no report section ${missingSection.name}`);
export const SCOUT_REPORT_HEAD_COUNT = 2;
/** The report's last section, appended by the scout runner from its written log, never asked of the model. */
export const SCOUT_MEMORY_SECTION = "MEMORY";

const BRIEF_REPORT_WORDS = "about 300 words in all";
const NORMAL_REPORT_WORDS = "about 800 words in all";
const FULL_REPORT_BUDGET = "Full: the complete report, untruncated: every answer, fact and file the concern needs.";

/** The report budget of each scout length: it follows the questions, so `PROMPT_SCOUT` stays a shared cache prefix. */
export const SCOUT_REPORT_BUDGETS: Record<ScoutLength, string> = {
  brief: `Brief: RESULT in at most three sentences, each answer in at most two lines, each later section at most five items, the most important first; ${BRIEF_REPORT_WORDS}.`,
  normal: `Normal: RESULT in at most five sentences, each answer in a short paragraph, in the later sections only the items the caller needs; ${NORMAL_REPORT_WORDS}.`,
  full: FULL_REPORT_BUDGET,
};

/** The same for a report in a form of its caller's: the length alone, as the usual sections are not asked for. */
export const SCOUT_FORM_REPORT_BUDGETS: Record<ScoutLength, string> = {
  brief: `Brief: ${BRIEF_REPORT_WORDS}.`,
  normal: `Normal: ${NORMAL_REPORT_WORDS}.`,
  full: FULL_REPORT_BUDGET,
};

/** The scout's closing line, the last part of its first message. */
export const SCOUT_BRIEF_INSTRUCTION = "The text above is your brief as a scout: follow it and, as the last thing you do, hand over the report it describes with `submit_report`.";
