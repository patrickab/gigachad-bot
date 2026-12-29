/**
 * The names of the values the factory hands to an agent's tools, hooks and shell, and their readers: from the file
 * `ASSIGNMENT_ENV` names, which for an engine thread's tool call (`agent-call.ts`) and shell (`pi/thread-shell.ts`) is
 * the thread record (`agents/tool-server.ts`). Without `ASSIGNMENT_ENV` (a user's own Pi session) there are no agent
 * values.
 * - A new value goes into `AGENT_VALUE`: only a name listed there is kept from a child process (`agentChildEnv`)
 * - Running threads and stored assignments hold the strings: they never change
 * Consumes: the file `ASSIGNMENT_ENV` names. Provides: `AGENT_VALUE`, `agentValue` and friends.
 */
import { readFileSync } from "node:fs";
import { ASSIGNMENT_ENV } from "./thread-record.ts";
import { FactoryError } from "./util.ts";

export const AGENT_VALUE = {
  agentRole: "FACTORY_AGENT_ROLE",
  /** `1` in the values of a runner's agent: it holds a task's session. */
  taskSession: "FACTORY_TASK_SESSION",
  /** Hooks and tools find their task by `readTask(value)`. */
  taskId: "FACTORY_TASK_ID",
  /** A wave task's wave, which its runner pokes when it ends with the task at rest. */
  taskWave: "FACTORY_TASK_WAVE",
  taskLock: "FACTORY_TASK_LOCK",
  sessionId: "PI_SESSION_ID",
  /** The commit a reviewed change starts at. */
  base: "FACTORY_BASE",
  orchestratorPlan: "FACTORY_ORCHESTRATOR_PLAN",
  orchestratorWave: "FACTORY_ORCHESTRATOR_WAVE",
  orchestratorWorktree: "FACTORY_ORCHESTRATOR_WORKTREE",
  architectPlan: "FACTORY_ARCHITECT_PLAN",
  /** The id of the architect's turn. */
  architectRun: "FACTORY_ARCHITECT_RUN",
  plannerRun: "FACTORY_PLANNER_RUN",
  /** The primary checkout of the repository whose brainstorm the planner works on. */
  plannerRepo: "FACTORY_PLANNER_REPO",
  reviewWave: "FACTORY_REVIEW_WAVE",
  reviewTask: "FACTORY_REVIEW_TASK",
  reviewPlan: "FACTORY_REVIEW_PLAN",
  /** The workspace a workspace's reviewer works for: the owner of the folders it borrows. */
  reviewWorkspace: "FACTORY_REVIEW_WORKSPACE",
  reviewDiff: "FACTORY_REVIEW_DIFF",
  reviewPreviewUrl: "FACTORY_REVIEW_PREVIEW_URL",
  reviewBrowserSession: "FACTORY_REVIEW_BROWSER_SESSION",
  reviewScreenshots: "FACTORY_REVIEW_SCREENSHOTS",
  /** Set on a scout's runner and child: a scout starts no scout. */
  scoutId: "FACTORY_SCOUT_ID",
  scoutDir: "FACTORY_SCOUT_DIR",
  scoutMapStore: "FACTORY_SCOUT_MAP_STORE",
  /** The commit a scout stamps facts with. */
  scoutCommit: "FACTORY_SCOUT_COMMIT",
  /** The store of the plan the scout was sent for; unset without a plan. */
  scoutPlan: "FACTORY_SCOUT_PLAN",
} as const;

export type AgentValueName = (typeof AGENT_VALUE)[keyof typeof AGENT_VALUE];

/** Every variable name an agent's tools or hooks read as an agent value. */
export const AGENT_VALUE_NAMES: readonly AgentValueName[] = Object.values(AGENT_VALUE);

interface AssignmentFile {
  values: Record<string, string>;
}

/** The current assignment; null while the file is missing. */
function readAssignment(path: string): AssignmentFile | null {
  let text: string;
  try {
    text = readFileSync(path, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw new Error(`Cannot read assignment file ${path}: ${(error as Error).message}`);
  }
  try {
    const assignment = JSON.parse(text) as AssignmentFile;
    if (typeof assignment.values !== "object" || assignment.values === null) throw new Error("no values object");
    return assignment;
  } catch (error) {
    throw new Error(`Malformed assignment file ${path}: ${(error as Error).message}`);
  }
}

export function agentValue(name: AgentValueName): string | undefined {
  const path = process.env[ASSIGNMENT_ENV];
  if (!path) return undefined;
  return readAssignment(path)?.values[name];
}

/** The value `name`; refused when the calling agent has none. */
export function requiredAgentValue(name: AgentValueName): string {
  const value = agentValue(name);
  if (!value) throw new FactoryError("refused", `the calling agent lacks its value ${name}`);
  return value;
}

/** Whether this pi runs a scout: a scout starts no scout. */
export function isScoutPi(): boolean {
  return agentValue(AGENT_VALUE.scoutId) !== undefined;
}

/** Every current value, for the environment of a child process. */
export function agentValues(): Record<string, string> {
  const path = process.env[ASSIGNMENT_ENV];
  if (!path) return {};
  return { ...readAssignment(path)?.values };
}

/** The environment of a child process an extension starts: the pi's own, its agent values from the assignment. */
export function agentChildEnv(): Record<string, string | undefined> {
  const env: Record<string, string | undefined> = { ...process.env };
  for (const name of AGENT_VALUE_NAMES) delete env[name];
  return { ...env, ...agentValues() };
}
