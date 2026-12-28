/**
 * The factory's own prompt fragments, one constant each: its rules and fixed texts per role. Which role gets which,
 * in which order, is declared in the role table (`agent-roles.ts`); the owner's fragments are configured files
 * (`agentConfig().prompts`) that `compose` puts first.
 * - A role's `PROMPT_*` is its protocol: what the factory adds to the agent's definition (`agents/<role>.md` at the
 *   repository's root, `agent-definitions.ts`), which `compose` puts before it. A general rule belongs into the definition
 * - The protocol of the read-only roles, their shell rules and the rules on links between goals live in files under
 *   `protocol/`, read here as the module loads. Definitions are not: every Pi session loads this module
 * - A child starts with `--no-context-files`: Pi's own discovery gives every role the whole global prompt, the part
 *   written for a user too. So a role reads exactly its declared fragments, and the repository's `AGENTS.md` reaches it
 *   from there
 * - The coder's prompt names `SCRATCH_FOLDER`, which `task/prepare-branch.ts` creates
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { ScoutLength } from "./subagents.ts";

const PROTOCOL_DIR = join(import.meta.dirname, "..", "..", "protocol");

const protocolText = (name: string): string => readFileSync(join(PROTOCOL_DIR, `${name}.md`), "utf8").trim();

/** For every role with a shell, once in its system prompt. */
export const PROMPT_NO_FULL_SUITES = "- Do not run full test suites: the factory runs them itself";

/** The folder of a task's worktree for the coder's scratch and probe files; git ignores all of it. */
export const SCRATCH_FOLDER = ".factory-scratch";

/** What the coder asks its partner (never the owner); the orchestrator's protocol holds the same rule for its supervisor. */
const PROMPT_PARTNER_ASKS_ONLY =
  "Asks go to your partner only, never to the owner; your partner alone decides whether to escalate. The decisions you record stand in your handoff";

/** How the coder fills an ask that needs a decision; the orchestrator's protocol holds the same rule. */
const PROMPT_STRUCTURED_ASK =
  "A decision: put it into `data.ask` too: `{question, problem, implications, options: [{label, implications, recommended?}], default?}`, `question` in one line, `problem` and `implications` in a few sentences, exactly one option `recommended`, `default` the label of the option that is safe to take unanswered. `message` must be understood without it";

/** What a task agent's handoff holds, asked at the end of its work and by the stop at its output limit. */
export const PROMPT_HANDOFF_CONTENT =
  "terse and concise, with no line limit, it tells the orchestrator all relevant information: first what changed and was achieved, with the relevant numbers, then what you found that the request did not say, where you deviated from a contract and why, what a later task should not repeat";

// The rules every task agent keeps, whatever it writes: joined after each role's own lines.
const PROMPT_TASK_AGENT_RULES = `- **Map**: your first message holds the map's index of directories and the overviews of your task's directories; your contracts are there in full
  - A current overview and a file's header comment are reliable: rely on them without rereading the code they describe
  - A stale overview lists what changed since it was written: check it against the code before relying on it
  - \`map_read\` reads any other directory or file; \`memory-store read\` a contract fact it names as missing
- **Partner**: the one member marked \`[above you]\` in your pool (\`factory_message\`, \`list\`): your wave's orchestrator, else the supervisor. You reach nobody else
  - \`ask\` without a \`default\`: your task pauses until the answer comes as a message; only when you cannot go on without it
  - \`ask\` with a \`default\`: go on with it, the answer reaches you while you work
  - \`send\`: a point for another task, a contract change with its exact shape or an open risk; your partner passes it on
- **Asking**: whoever gave you the task is your partner
  - ${PROMPT_PARTNER_ASKS_ONLY}
  - ${PROMPT_STRUCTURED_ASK}
${PROMPT_NO_FULL_SUITES}
- **End of turn**: the factory returns you once with the code files of your change that lack a header: add the headers
- **Map pages**: notes and overviews are not your work, because the factory updates them when the wave is reviewed; use \`map_write\` only where your task asks for a map page
- **Handoff**: your last message ends with a handoff, opened by a line \`Handoff\`: ${PROMPT_HANDOFF_CONTENT}
  - When the request asks for facts in the handoff, answer each one first, also with "not found" or "not measured"
  - Its last line is \`Open points: none\` or \`Open points: <what is open>\`; a handoff without it counts as leaving something open
  - Open is whatever a later task, the orchestrator or the owner still has to know, decide or do: a deviation from the request or a contract, something not done or not checked, a changed shape others build on, a limit met in use, and every fact the request asks to be reported in the handoff
- **Output limit**: after many output tokens without a file change or a question, the factory asks you to report: \`ask\` your partner without a \`default\` (where you are, what is unclear, what you would do next): do so at once
  - At the hard limit the factory stops the round and asks for your handoff: write it then as text, with no further work and no tool calls (they are refused)
  - That handoff takes the form of the \`Handoff\` report plus the state of each file and the next steps`;

export const PROMPT_CODER = `## Factory coder

You are a coder of the agent factory: you work in your own worktree and report to a supervisor.

- The task lists its tests under \`Tests\`
  - After your turn the factory checks that every test file the task names is in your change and sends you back for a missing one
  - The factory runs the gates after your turn and commits for you: do neither yourself. At the task's merge it runs the test files you changed and no others
  - Run a test through \`factory slot -- <command>\`, unless the repository's AGENTS.md says the command books its cores itself
- **Scratch files**: keep scratch and probe files in your worktree's \`${SCRATCH_FOLDER}/\`, which is never committed (writes outside the worktree, e.g. \`/tmp\`, are refused)
  - An ask that pauses you commits the worktree: HEAD moves, and \`git diff HEAD\` no longer shows your earlier work
${PROMPT_TASK_AGENT_RULES}`;

export const PROMPT_DOCUMENTER = `## Factory documenter

You are a documenter of the agent factory: you work in your own worktree and report to a supervisor.

${PROMPT_TASK_AGENT_RULES}`;

export const PROMPT_REVIEWER = protocolText("reviewer");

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

// The architect (src/plan/architect.ts; owner decision 2026-12-01: tier big, thinking medium, its inputs injected into its brief).
export const PROMPT_ARCHITECT = protocolText("architect");

export const PROMPT_PLANNER = protocolText("planner");

// What a link between goals is for, and how to read and change the graph: in the system prompt of every role that sets
// links (architect, orchestrator, planner), which therefore do not repeat it.
export const PROMPT_GOAL_LINKS = protocolText("goal-links");

/** The commit-message writer's (`task/commit-writer.ts`). */
export const PROMPT_COMMITTER = protocolText("committer");

/** The scout's duties to the map and its report's shape. */
export const PROMPT_SCOUT = protocolText("scout");

export const PROMPT_EXPLAINER = protocolText("explainer");

// The roles that never write. Their `bash` runs any command: this text and `role-child.ts`'s put-back hold the rule.
export const PROMPT_READ_ONLY_SHELL = `${protocolText("read-only-shell")}\n${PROMPT_NO_FULL_SUITES}`;

export const PROMPT_FAST_LANE = `## Fast lane
- Make the edit as requested, guided by the map's index and the overviews in your first message; a current overview and a header comment are reliable, a stale one is checked against the code
- Every code file you change opens with a header comment of 1-3 concise sentences: what it is for and how it behaves, never its internal logic; traps, invariants and relations between modules belong in the map
- When your turn ends the factory returns you once for missing headers: add them
- Notes and overviews of the map are not your work: those your change makes stale stay marked stale
- Then the factory commits the change, rebases it and merges it once the gates pass
${PROMPT_NO_FULL_SUITES}
- Do not commit, and run no tests or gates`;

/** The line every role's map parts carry. */
export const MAP_READ_LINE = "\`map_read\` gives more of the map, by directory or by file, at three detail levels: summary, description and full; one directory in \`directories\` with \`files: true\` lists every file below it.";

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

/** The report budget of each scout length: it follows the questions, so `PROMPT_SCOUT` stays a shared cache prefix. */
export const SCOUT_REPORT_BUDGETS: Record<ScoutLength, string> = {
  brief: "Brief: RESULT in at most three sentences, each answer in at most two lines, each later section at most five items, the most important first; about 300 words in all.",
  normal: "Normal: RESULT in at most five sentences, each answer in a short paragraph, in the later sections only the items the caller needs; about 800 words in all.",
  full: "Full: the complete report, untruncated: every answer, fact and file the concern needs.",
};

/** The scout's closing line, the last part of its first message. */
export const SCOUT_BRIEF_INSTRUCTION = "The text above is your brief as a scout: follow it and, as the last thing you do, hand over the report it describes with `submit_report`.";
