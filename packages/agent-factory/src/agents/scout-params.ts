/**
 * What a scout call takes and how agents are told of it: the parameters of `scouts.start`, and the `scout` tool's name and description.
 * - The action (`actions/actions-scouts.ts`) and the `scout` tools (`actions/scout-tool.ts`, `pi/scout-tool.ts`) build their
 *   schemas from the same `SCOUT_START_PARAMS`, so a tool cannot offer what the action does not take
 * - Loads next to nothing: every Pi session registers the tool at its start
 */
import { arr, bool, obj, oneOf, opt, str } from "harness-bridge/schema";
import type { Tier } from "../answers.ts";
import type { AgentRole } from "./agent-roles.ts";

/** The agent roles a scout runs as. */
export const SCOUT_ROLES = ["scout", "explainer"] as const satisfies readonly AgentRole[];
export type ScoutRole = (typeof SCOUT_ROLES)[number];

/** How long a scout's report may be; each has its budget text (`SCOUT_REPORT_BUDGETS`). */
export const SCOUT_LENGTHS = ["brief", "normal", "full"] as const;
export type ScoutLength = (typeof SCOUT_LENGTHS)[number];

/** The tiers the supervisor may pick for its scouts. */
export const SUPERVISOR_SCOUT_TIERS = ["mini", "small"] as const satisfies readonly Tier[];

export const SCOUT_START_PARAMS = {
  concern: str({ description: "What the scout finds out" }),
  role: opt(oneOf(SCOUT_ROLES, { description: "scout (default) or explainer, which checks and explains what its concern gives it" })),
  questions: opt(arr(str({ minLength: 1 }), { description: "Questions the report answers" })),
  wait: opt(bool({ description: "true: answer with the report (15 minutes at the latest); default: answer at once" })),
  writes: opt(arr(str({ minLength: 1 }), { description: 'Directories whose overview the scout may write (repository-relative, "" the root); default none' })),
  length: opt(oneOf(SCOUT_LENGTHS, { description: "How long the report may be: brief, normal (default) or full (complete, untruncated)" })),
  repo: opt(str({ description: "The directory the scout explores. Default: the current directory" })),
  tier: opt(oneOf(SUPERVISOR_SCOUT_TIERS, { description: "Supervisor only: mini for lookups, small (default) when the answer needs judgement" })),
};
/** The schema of a `scouts.start` call, as its action checks it. */
export const SCOUT_START_SCHEMA = obj(SCOUT_START_PARAMS);

export const SCOUT_TOOL_NAME = "scout";

export const SCOUT_TOOL_DESCRIPTION = [
  "Send a read-only scout into your working directory: it answers a concern (and questions) from the repository's map, explores where the map is not current, writes the notes of the files it reads, may write the overviews of the directories you give it (writes) and reports RESULT (the answer) / ANSWERS (one per question), then MISSING / DECISIONS / KEY FACTS / FILES / MEMORY (the map entries it wrote or confirmed).",
  "- length: brief, normal (default) or full (complete, untruncated); a supervisor's factory report carries RESULT and ANSWERS and names the report file for the rest",
  "- wait: true returns the report, after 15 minutes at the latest with what it wrote so far; wait: false returns its id at once and the report follows: to a coder as a message before its turn ends, to a supervisor as a factory report",
  "- At most four of yours run at once, more queue",
  "- A concern a scout of the same repository is working on is joined, whoever started it: you get that scout's report",
  "- tier: mini for lookups (where a key, a label, a style value or a docs line lives); small (default) when the answer needs judgement",
].join("\n");
