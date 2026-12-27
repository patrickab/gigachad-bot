/**
 * What is special to starting each type of subagent (an agent that takes one task and returns one report), one entry of
 * `SUBAGENTS` per type, and the call that starts one: the parameters of `scouts.start` and the `spawn_subagent` tool's name
 * and description.
 * - The action (`actions/actions-scouts.ts`), the tools (`spawn-subagent-tool.ts` in `actions/` and `pi/`), the stored record
 *   (`scouts.ts`) and the runner (`scout-runner.ts`) read the entries: a further type is a further entry and its role row
 * - What an agent is (description, prompt, built-in tools) stands in its definition (`agent-definitions.ts`), what the
 *   factory adds in its protocol (`prompts.ts`) and role row (`agent-roles.ts`)
 * - The texts that hold the definitions' descriptions are built when asked for: one faulty definition must not stop a Pi
 *   session or a factory command at load
 * - `subagentParams` (`scouts.ts`) checks a call's `params` against its type's entry; the call's schema leaves them open
 * - Loads next to nothing: every Pi session registers the tool at its start
 */
import { PlaceError } from "harness-bridge";
import { arr, bool, map, obj, oneOf, opt, type Properties, type Schema, type Static, type StaticObject, str, unknown } from "harness-bridge/schema";
import type { Tier } from "../answers.ts";
import { agentDefinition } from "./agent-definitions.ts";
import type { AgentRole } from "./agent-roles.ts";

/** How long a scout's report may be; each has its budget text (`SCOUT_REPORT_BUDGETS`). */
export const SCOUT_LENGTHS = ["brief", "normal", "full"] as const;
export type ScoutLength = (typeof SCOUT_LENGTHS)[number];

/** The tiers the supervisor may pick, for the types whose entry allows it. */
export const SUPERVISOR_SCOUT_TIERS = ["mini", "small"] as const satisfies readonly Tier[];

export interface SubagentDefinition {
  /** What only the factory knows about its report: follows the definition's description in the model's line of the type. */
  reportForm: string;
  /** The parameters the type takes beside its task. */
  params: Properties;
  /** Whether the supervisor may pick its tier. */
  mayPickTier: boolean;
  /** What its report must hold: the output schema of its run. */
  report: Schema<{ report: string }>;
}

/** The parameters of every type that say how a call is made: no part of the agent's brief or of its record, and not a factory agent's to give. */
export const CALL_PARAMS = {
  wait: opt(bool({ description: "true: answer with the report (15 minutes at the latest); default: answer at once" })),
  repo: opt(str({ description: "The directory it explores. Default: the current directory" })),
};
const QUESTIONS = opt(arr(str({ minLength: 1 }), { description: "Questions the report answers" }));

export const SUBAGENTS = {
  scout: {
    reportForm:
      "It answers from the map, explores where that is not current, writes notes of the files it reads and reports RESULT / ANSWERS (one per question), MISSING / DECISIONS / KEY FACTS / FILES / MEMORY (map entries it wrote or confirmed).",
    params: {
      questions: QUESTIONS,
      length: opt(oneOf(SCOUT_LENGTHS, { description: "How long the report may be: brief, normal (default) or full (complete, untruncated)" })),
      writes: opt(arr(str({ minLength: 1 }), { description: 'Directories whose overview the scout may write (repository-relative, "." the root); default none' })),
      ...CALL_PARAMS,
    },
    mayPickTier: true,
    report: obj({ report: str({ description: "The report: its sections in order, each name alone on its line" }) }),
  },
  explainer: {
    reportForm: "It writes no map; its task, the whole brief, says the report's form.",
    params: { questions: QUESTIONS, ...CALL_PARAMS },
    mayPickTier: false,
    report: obj({ report: str({ description: "The whole answer the brief asks for, in its form" }) }),
  },
} satisfies Partial<Record<AgentRole, SubagentDefinition>>;

export type SubagentType = keyof typeof SUBAGENTS;
export const SUBAGENT_TYPES = Object.keys(SUBAGENTS) as SubagentType[];

type ParamsOf<Type extends SubagentType> = (typeof SUBAGENTS)[Type]["params"];
type ParamNames = { [Type in SubagentType]: keyof ParamsOf<Type> }[SubagentType];
type SchemaOfParam<Name extends ParamNames> = { [Type in SubagentType]: ParamsOf<Type> extends Record<Name, infer Param> ? Param : never }[SubagentType];

/** The parameters of any type; which of them a type takes stands in its entry. */
export type SubagentParams = Partial<StaticObject<{ [Name in ParamNames]: SchemaOfParam<Name> }>>;
/** What the agent's record keeps of them. */
export type SubagentTaskParams = Omit<SubagentParams, keyof typeof CALL_PARAMS>;
export type SubagentReport = Static<SubagentDefinition["report"]>;

const typesThat = (isMeant: (definition: SubagentDefinition) => boolean): string => SUBAGENT_TYPES.filter((type) => isMeant(SUBAGENTS[type])).join(", ");

export const SUBAGENT_START_PARAMS = {
  type: oneOf(SUBAGENT_TYPES, { description: "Which agent does the task" }),
  task: str({ description: "What it finds out" }),
  tier: opt(oneOf(SUPERVISOR_SCOUT_TIERS, { description: `Supervisor only, for ${typesThat(({ mayPickTier }) => mayPickTier)}: mini for lookups (where a key, a label or a docs line lives), small (default) when the answer needs judgement` })),
  params: opt(map(unknown(), { description: "Parameters of the type" })),
};

function paramForm(schema: Schema): string {
  if (Array.isArray(schema.enum)) return schema.enum.join(" | ");
  if (schema.type === "array") return `${paramForm(schema.items as Schema)}[]`;
  return String(schema.type);
}

/** One line per type, then one per parameter: its form, the types that take it when not all do, what it means. `without`: parameters left out. */
export function describeSubagents(without: Properties = {}): string {
  const allParams: Properties = Object.assign({}, ...SUBAGENT_TYPES.map((type) => SUBAGENTS[type].params));
  const typeLines = SUBAGENT_TYPES.map((type) => `- ${type}: ${agentDefinition(type).description} ${SUBAGENTS[type].reportForm}`);
  const paramLines = Object.entries(allParams)
    .filter(([name]) => !Object.hasOwn(without, name))
    .map(([name, param]) => {
      const schema = "schema" in param ? (param.schema as Schema) : param;
      const takers = typesThat(({ params }) => Object.hasOwn(params, name));
      const only = takers === SUBAGENT_TYPES.join(", ") ? "" : `, only ${takers}`;
      return `- ${name} (${paramForm(schema)}${only}): ${schema.description}`;
    });
  return ["Types:", ...typeLines, "`params`, all optional:", ...paramLines].join("\n");
}

/** `describeSubagents`, or which definition is faulty: for a text whose failure would take the other actions or tools with it. */
export function describeSubagentsOrFault(without?: Properties): string {
  try {
    return describeSubagents(without);
  } catch (error) {
    if (!(error instanceof PlaceError)) throw error;
    return `Types: not described, ${error.message}`;
  }
}

export const SPAWN_SUBAGENT_TOOL_NAME = "spawn_subagent";

/** The supervisor's form; a factory agent is not offered `tier` and `CALL_PARAMS`. */
export function describeSpawnSubagentTool(): string {
  return [
    "Give a read-only agent one task in your working directory; it returns one report.",
    describeSubagents(),
    "Rules:",
    "- wait: true returns after 15 minutes at the latest, then with what it wrote so far; else you get its id at once and the report follows by itself, cut to its head with the file for the rest",
    "- At most four of yours run at once, more queue",
    "- A task an agent of the same type is working on in the same repository is joined, whoever started it: you get that agent's report",
  ].join("\n");
}
