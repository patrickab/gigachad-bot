/**
 * The one role table: `ROLES` holds per agent role its launch contexts, its tools and its plan value; every role list of the factory derives from it, so a new role is one row plus its tools module.
 * - `compose` (`context-launcher.ts`) renders a row's context parts after the role's configured fragment files
 *   (`agentConfig().prompts`/`fastPrompts`)
 * - A row's key order is `AGENT_ROLES`' order
 * - A row's `findingCategories` are its role's own, beside the repository's: the factory owns how its agents report
 * - A row's `system` is what follows the role's definition (`agents/<role>.md`, `agent-definitions.ts`), which `compose`
 *   puts before it: the role's protocol, then the shared fragments it gets. An engine thread gets the whole composed
 *   prompt and these rows' tools (`thread-agent.ts`): a row is the one list of a role's tools, on Pi and on a thread
 * - A read-only role's built-in tools are its definition's. Its `otherTools` is a getter: a definition is read when
 *   its role's tools are asked for, never while a module loads, so no code of module scope may read `otherTools`
 * - Imports only `node:`, `prompts.ts`, `agent-definitions.ts`, `settings.ts` (the agent configuration) and types: the
 *   scout runner and the coder's pi load it
 * - Tool names are literals: the modules registering them import the launchers, which import this module
 * - Which extensions load and which of their tools readers see or nobody sees is configuration (`agentConfig`), not code
 */
import { join } from "node:path";
import type { FindingCategories } from "memory-store/report-finding";
import type { ContextPart } from "./context-launcher.ts";
import {
  CODER_REQUEST_LINE,
  MAP_READ_LINE,
  PROMPT_ARCHITECT,
  PROMPT_ASKING,
  PROMPT_CODER,
  PROMPT_COMMITTER,
  PROMPT_CONTRACTS,
  PROMPT_EFFORT,
  PROMPT_EVERY_TASK,
  PROMPT_EXPLAINER,
  PROMPT_FAST_LANE,
  PROMPT_GOAL_LINKS,
  PROMPT_HAND_OVER,
  PROMPT_MAP,
  PROMPT_NO_FULL_SUITES,
  PROMPT_ORCHESTRATOR,
  PROMPT_PLANNER,
  PROMPT_READ_ONLY_SHELL,
  PROMPT_REVIEWER,
  PROMPT_SCOUT,
  PROMPT_TASK_AGENT,
  SCOUT_BRIEF_INSTRUCTION,
} from "./prompts.ts";
import { agentDefinition } from "./agent-definitions.ts";
import { agentConfig } from "../base/settings.ts";
import { AGENT_VALUE, type AgentValueName } from "../base/agent-values.ts";

/**
 * - `actions`: the `factory` tool's actions the role may call; literals (`as const`, `satisfies`), which `actions/factory-tool.ts` checks are actions
 * - `factoryTools`: tools of factory extensions the role sees; holds "factory" exactly when it has actions
 * - `otherTools`: tools of pi and other extensions; "every-loaded" = every loaded non-factory, non-hidden tool; a list
 *   gets the configured reading tools beside it
 */
export interface RoleTools {
  actions: readonly string[];
  factoryTools: readonly string[];
  otherTools: readonly string[] | "every-loaded";
}

/**
 * - `system`: the system prompt after the role's definition
 * - `fastSystem`: the whole system prompt of a fast-lane task, for the roles a task runs as
 * - `firstMessages`: the first message per context role: the role's own, plus a message kind where it differs
 * - `planValue`: the agent value naming the role's plan store; without one, a coder kind's plan is its task's
 * - `findingCategories`: what only this role may report a finding as; a name the repository declares too fails the launch
 */
export interface RoleRow {
  system: readonly ContextPart[];
  fastSystem?: readonly ContextPart[];
  firstMessages: Readonly<Record<string, readonly ContextPart[]>>;
  tools: RoleTools;
  planValue?: AgentValueName;
  findingCategories?: FindingCategories;
}

const REPOSITORY_RULES: ContextPart = { file: ["AGENTS.md", "CLAUDE.md"], heading: "## The repository's rules ({file})" };
const MAP_INDEX: ContextPart = { input: "mapIndex", heading: "## The map's index" };
const TASK_MAP_VIEWS: ContextPart = { input: "mapViews", heading: "## The map of your directories" };
const GOAL_MAP_VIEWS: ContextPart = { input: "mapViews", heading: "## The map of the goal's directories" };
const ROLE_PROMPT: ContextPart = { input: "rolePrompt" };
const WRITER_INSTRUCTIONS: ContextPart = { input: "writerInstructions", heading: "## The repository's instructions for file notes" };

const TASK_FIRST: readonly ContextPart[] = [MAP_INDEX, TASK_MAP_VIEWS, MAP_READ_LINE, { input: "contracts" }, { input: "request", heading: "## Your task" }, CODER_REQUEST_LINE];
const READ_ONLY_SHELL: readonly ContextPart[] = [PROMPT_READ_ONLY_SHELL, PROMPT_NO_FULL_SUITES];
const TASK_SYSTEM: readonly ContextPart[] = [PROMPT_TASK_AGENT, PROMPT_ASKING, PROMPT_MAP, PROMPT_NO_FULL_SUITES, PROMPT_EVERY_TASK, PROMPT_HAND_OVER, REPOSITORY_RULES];
const FAST_SYSTEM: readonly ContextPart[] = [PROMPT_FAST_LANE, PROMPT_MAP, PROMPT_NO_FULL_SUITES, PROMPT_EVERY_TASK, PROMPT_HAND_OVER, REPOSITORY_RULES];

// pi-context-prune's tools: only the long-lived orchestrator prunes its context; the other roles' sessions are short
export const PRUNING_TOOLS = ["context_prune", "context_fold", "context_tree_query"];
// What a role looks up about any wave and its tasks
const TASK_READS = ["tasks.get", "tasks.diff", "waves.get"] as const;
// A user extension's tool stays visible to the roles that edit files
const EDITING_TOOLS = {
  actions: [...TASK_READS] as const,
  factoryTools: ["factory", "report_finding", "map_read", "map_write", "intercom", "app", "browser", "coder_done", "commit_message"],
  otherTools: "every-loaded",
} satisfies RoleTools;
const SCOUT_TOOLS = {
  actions: [],
  factoryTools: ["git", "map_read", "map_write", "report_finding", "submit_report"],
  get otherTools(): string[] {
    return agentDefinition("scout").layers.tools;
  },
} satisfies RoleTools;
// No report_finding and no map_write: what it finds is its report
const EXPLAINER_TOOLS = {
  actions: [],
  factoryTools: ["git", "map_read", "submit_report"],
  get otherTools(): string[] {
    return agentDefinition("explainer").layers.tools;
  },
} satisfies RoleTools;
// It reads every wave; its other task and wave actions act on its own wave only (`factory-tool.ts`)
const ORCHESTRATOR_TOOLS = {
  actions: ["waves.add", "tasks.update", "tasks.retry", "tasks.cancel", "tasks.message", ...TASK_READS, "graph.get", "graph.goal", "graph.apply"] as const,
  factoryTools: ["factory", "spawn_subagent", "report_finding", "contract_write", "map_read", "intercom", "app", "browser", "orchestration_done", "rule_on_findings", "wave_changelog"],
  get otherTools(): string[] {
    return [...agentDefinition("orchestrator").layers.tools, ...PRUNING_TOOLS];
  },
} satisfies RoleTools;
// The diff is in its prompt: it only reads, and has no shell
const COMMITTER_TOOLS = {
  actions: [],
  factoryTools: ["commit_message"],
  get otherTools(): string[] {
    return agentDefinition("committer").layers.tools;
  },
} satisfies RoleTools;
const ARCHITECT_TOOLS = {
  actions: [...TASK_READS, "waves.list", "graph.get", "graph.goal", "graph.apply"] as const,
  factoryTools: ["factory", "map_read", "contract_write", "report_finding", "intercom", "architect_done"],
  get otherTools(): string[] {
    return agentDefinition("architect").layers.tools;
  },
} satisfies RoleTools;
const PLANNER_TOOLS = {
  actions: [...TASK_READS, "waves.list", "graph.get", "graph.goal", "graph.apply"] as const,
  factoryTools: ["factory", "map_read", "intercom", "planner_done"],
  get otherTools(): string[] {
    return agentDefinition("planner").layers.tools;
  },
} satisfies RoleTools;
const REVIEWER_TOOLS = {
  actions: [],
  factoryTools: ["read_diff", "map_read", "app", "browser", "report_finding", "notify_supervisor", "intercom", "submit_verdict"],
  get otherTools(): string[] {
    return agentDefinition("reviewer").layers.tools;
  },
} satisfies RoleTools;

export const ROLES = {
  coder: {
    system: [PROMPT_CODER, PROMPT_EFFORT, ...TASK_SYSTEM],
    fastSystem: FAST_SYSTEM,
    firstMessages: { coder: TASK_FIRST },
    tools: EDITING_TOOLS,
  },
  documenter: {
    system: TASK_SYSTEM,
    fastSystem: FAST_SYSTEM,
    firstMessages: { documenter: TASK_FIRST },
    tools: EDITING_TOOLS,
  },
  reviewer: {
    system: [PROMPT_REVIEWER, PROMPT_MAP, ...READ_ONLY_SHELL, PROMPT_HAND_OVER, ROLE_PROMPT, REPOSITORY_RULES],
    firstMessages: {
      reviewer: [
        MAP_INDEX,
        TASK_MAP_VIEWS,
        MAP_READ_LINE,
        { input: "contracts" },
        { input: "request", heading: "## The task's request" },
        { input: "followUps", heading: "## The supervisor's messages to the task (part of the task: they win over the request where they differ)" },
        { input: "handoff", heading: "## The coder's handoff (its claims: check them against the diff)" },
        { input: "gates" },
        { input: "flaky" },
        { input: "instruction" },
      ],
      "reviewer-fit": [
        MAP_INDEX,
        TASK_MAP_VIEWS,
        MAP_READ_LINE,
        { input: "contracts" },
        { input: "goal", heading: "## The wave's goal" },
        { input: "request", heading: "## The wave's request" },
        { input: "tasks", heading: "## The wave's tasks" },
        { input: "gates" },
        { input: "flaky" },
        { input: "instruction" },
      ],
    },
    tools: REVIEWER_TOOLS,
    planValue: AGENT_VALUE.reviewPlan,
  },
  scout: {
    system: [PROMPT_SCOUT, PROMPT_MAP, ...READ_ONLY_SHELL, PROMPT_HAND_OVER, REPOSITORY_RULES],
    firstMessages: {
      scout: [
        MAP_INDEX,
        TASK_MAP_VIEWS,
        MAP_READ_LINE,
        WRITER_INSTRUCTIONS,
        { input: "paths" },
        { input: "concern", heading: "## Concern" },
        { input: "questions", heading: "## Questions" },
        { input: "budget", heading: "## Report budget" },
        SCOUT_BRIEF_INSTRUCTION,
      ],
    },
    tools: SCOUT_TOOLS,
    planValue: AGENT_VALUE.scoutPlan,
  },
  explainer: {
    system: [PROMPT_EXPLAINER, PROMPT_MAP, ...READ_ONLY_SHELL, PROMPT_HAND_OVER, REPOSITORY_RULES],
    firstMessages: {
      explainer: [
        MAP_INDEX,
        TASK_MAP_VIEWS,
        MAP_READ_LINE,
        { input: "concern", heading: "## Concern" },
        { input: "questions", heading: "## Questions" },
      ],
    },
    tools: EXPLAINER_TOOLS,
    planValue: AGENT_VALUE.scoutPlan,
  },
  orchestrator: {
    system: [
      PROMPT_ORCHESTRATOR,
      PROMPT_CONTRACTS,
      PROMPT_EFFORT,
      PROMPT_ASKING,
      ...READ_ONLY_SHELL,
      PROMPT_GOAL_LINKS,
      PROMPT_HAND_OVER,
      ROLE_PROMPT,
      REPOSITORY_RULES,
      PROMPT_MAP,
      MAP_INDEX,
      MAP_READ_LINE,
    ],
    firstMessages: {
      orchestrator: [
        { input: "surroundings", heading: "## The waves around yours" },
        { input: "ownContracts", heading: "## Your contracts" },
        { input: "header" },
        { input: "goal", heading: "## Goal" },
        GOAL_MAP_VIEWS,
        { input: "specifications" },
        { input: "why", heading: "## Why you get this turn" },
        { input: "goalBefore", heading: "## The goal before (your last finished turn was given it)" },
        { input: "tasks", heading: "## The wave's tasks" },
        { input: "running", heading: "## What runs now" },
        { input: "scouts", heading: "## The plan's scouts" },
        { input: "instruction" },
      ],
    },
    tools: ORCHESTRATOR_TOOLS,
    planValue: AGENT_VALUE.orchestratorPlan,
  },
  architect: {
    system: [PROMPT_ARCHITECT, PROMPT_CONTRACTS, PROMPT_EFFORT, ...READ_ONLY_SHELL, PROMPT_GOAL_LINKS, PROMPT_HAND_OVER, ROLE_PROMPT, REPOSITORY_RULES],
    firstMessages: {
      architect: [
        MAP_INDEX,
        GOAL_MAP_VIEWS,
        MAP_READ_LINE,
        { input: "planDocument", heading: "## The plan" },
        { input: "planContracts", heading: "## The plan's contracts" },
        { input: "openGraph", heading: "## The graph of open plans" },
        { input: "header" },
        { input: "instruction" },
      ],
    },
    tools: ARCHITECT_TOOLS,
    planValue: AGENT_VALUE.architectPlan,
  },
  planner: {
    system: [PROMPT_PLANNER, ...READ_ONLY_SHELL, PROMPT_GOAL_LINKS, PROMPT_HAND_OVER, REPOSITORY_RULES],
    firstMessages: {
      planner: [
        MAP_INDEX,
        MAP_READ_LINE,
        { input: "openGraph", heading: "## The graph of open plans" },
        { input: "goalTexts", heading: "## The goals of the asked plans" },
        { input: "messages", heading: "## The messages to you" },
        { input: "header" },
        { input: "request", heading: "## The request" },
        { input: "instruction" },
      ],
    },
    tools: PLANNER_TOOLS,
  },
  committer: {
    system: [PROMPT_COMMITTER, PROMPT_HAND_OVER],
    firstMessages: { committer: [{ input: "diff", heading: "## The change" }, { input: "instruction" }] },
    tools: COMMITTER_TOOLS,
  },
} satisfies Record<string, RoleRow>;

export type AgentRole = keyof typeof ROLES;
export const AGENT_ROLES = Object.keys(ROLES) as AgentRole[];

/** One launch context: a role, or a role's message kind where its first message differs. */
export type ContextRole = { [Role in AgentRole]: keyof (typeof ROLES)[Role]["firstMessages"] & string }[AgentRole];

/** A role that sees tools: an agent role, or the user's own pi. */
export type ToolRole = AgentRole | "supervisor";

/**
 * The user's own pi: it loads the plugin directly, without the visibility filter.
 * The rest is reached by `help {about}` and the CLI; it holds every action the factory calls itself as "supervisor".
 * The `factory` tool leaves out the repair-marked ones (`offeredActions`); they stay callable.
 */
export const SUPERVISOR_TOOLS = {
  actions: [
    "tasks.list",
    "tasks.get",
    "tasks.diff",
    "tasks.start",
    "tasks.retry",
    "tasks.cancel",
    "tasks.message",
    "tasks.wait",
    "waves.start",
    "waves.add",
    "waves.get",
    "waves.list",
    "waves.retry",
    "waves.cancel",
    "waves.message",
    "waves.table",
    "insights",
    "brainstorm.open",
    "graph.get",
    "graph.goal",
    "graph.apply",
    "planner.start",
    "planner.get",
    "contracts.apply",
    "decisions.list",
    "decisions.record",
    "help",
    "map.agentView",
    "tasks.update",
    "waves.update",
    "plans.finish",
    "plans.get",
    "points.close",
    "plans.report",
    "scouts.start",
    "scouts.get",
    "release.status",
    "release.promote",
    "workspaces.open",
    "workspaces.get",
    "workspaces.list",
    "workspaces.sync",
    "workspaces.land",
    "workspaces.review",
    "workspaces.commitMessage",
    "workspaces.changelog",
    "workspaces.rename",
    "workspaces.release",
  ] as const,
  factoryTools: ["factory", "spawn_subagent", "brainstorm", "intercom"],
  otherTools: "every-loaded",
} satisfies RoleTools;

/** Actions the user's own pi may call but its `factory` tool does not list: agents hardly ever need them, the app and the CLI do. */
export const SUPERVISOR_UNLISTED: ReadonlySet<string> = new Set([
  "scouts.start",
  ...["open", "sync", "land", "review", "commitMessage", "changelog", "rename", "release"].map((name) => `workspaces.${name}`),
]);

/** The factory tools a thread of `role` is granted from the tool server. */
export function threadServerTools(role: AgentRole): string[] {
  return ROLES[role].tools.factoryTools;
}

/** The tools and `factory` actions a role may use. */
export function roleTools(role: ToolRole): RoleTools {
  if (role === "supervisor") return SUPERVISOR_TOOLS;
  // A role from the environment (the CLI's) is unchecked
  if (!Object.hasOwn(ROLES, role)) throw new Error(`No tool role: ${String(role)}`);
  return ROLES[role].tools;
}

/** The prompt cache retention that `stats/cold-resumes.ts` assumes for every agent; it sets none. */
export const CACHE_RETENTION: "short" | "long" = "short";

/** Every factory tool. */
export const FACTORY_TOOLS: ReadonlySet<string> = new Set([
  ...AGENT_ROLES.flatMap((role) => ROLES[role].tools.factoryTools),
  ...SUPERVISOR_TOOLS.factoryTools,
]);

/** The subset of `loaded` that the role's model sees; the configured hidden tools never. */
export function visibleTools(role: AgentRole, loaded: readonly string[]): string[] {
  const { factoryTools, otherTools } = ROLES[role].tools;
  const { readingTools, hiddenTools } = agentConfig();
  const isShown = (name: string) => loaded.includes(name) && !hiddenTools.includes(name);
  const everyLoaded = (name: string) => !FACTORY_TOOLS.has(name) && !PRUNING_TOOLS.includes(name) && isShown(name);
  const visibleOthers = otherTools === "every-loaded" ? loaded.filter(everyLoaded) : [...new Set([...otherTools, ...readingTools])].filter(isShown);
  return [...factoryTools.filter((name) => loaded.includes(name)), ...visibleOthers];
}
