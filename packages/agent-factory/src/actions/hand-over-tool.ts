/**
 * The tools an agent thread hands over its result with, one per contract of `agent-definitions/contracts`, and what only
 * the receiver of a contract can check. A thread is listed and checked with the contract version it was started with;
 * an accepted call is stored with its session (`agents/hand-over.ts`) and does nothing else.
 */
import { AGENT_CONTRACTS, ORCHESTRATION_DONE, PLANNER_DONE, readStored, type AgentContract, type OrchestrationDone, type PlannerDone } from "agent-definitions/contracts";
import { takeHandOver, type HandOverCheck } from "../agents/hand-over.ts";
import { readThreadRecord, threadContract } from "../agents/tool-server.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { FactoryError } from "../base/util.ts";
import { requireBrainstorm } from "../plan/brainstorm.ts";
import { checkOrchestration } from "../wave/orchestration-closing.ts";
import type { AgentTool } from "./agent-tools.ts";

/** Each id in `goals` is a specification of the repository's brainstorm. */
const checkPlannerDone: HandOverCheck<PlannerDone> = async ({ goal_conflicts }, { values }) => {
  if (goal_conflicts.length === 0) return;
  const specifications = await requireBrainstorm(values[AGENT_VALUE.plannerRepo]!).logs.specification.state();
  const knownIds = new Set(specifications.map(({ id }) => id));
  const unknownGoals = goal_conflicts.flatMap(({ goals }, conflictIndex) =>
    goals.flatMap((goal, goalIndex) => (knownIds.has(goal) ? [] : [`goal_conflicts.${conflictIndex}.goals.${goalIndex}: ${goal} is no specification of the repository's brainstorm`])),
  );
  if (unknownGoals.length > 0) throw new FactoryError("invalid", unknownGoals.join("; "));
};

const checkOrchestrationDone: HandOverCheck<OrchestrationDone> = (closing, { values }) =>
  checkOrchestration(closing, { wave: values[AGENT_VALUE.orchestratorWave]!, plan: values[AGENT_VALUE.orchestratorPlan]! });

/** `check` under its contract's name; it gets the value of an older thread as the contract reads it now. */
function checkOf<T>(contract: AgentContract<T>, check: HandOverCheck<T>): [string, HandOverCheck<unknown>] {
  return [contract.name, (value, context) => check(readStored(contract, value), context)];
}

/** The checks of the receivers no schema can express, by contract name; a contract without one has none. */
export const HAND_OVER_CHECKS: ReadonlyMap<string, HandOverCheck<unknown>> = new Map([checkOf(PLANNER_DONE, checkPlannerDone), checkOf(ORCHESTRATION_DONE, checkOrchestrationDone)]);

function handOverTool(contract: AgentContract<unknown>): AgentTool {
  const { name, description, schema } = contract;
  return {
    name,
    label: name,
    description,
    promptSnippet: description,
    parameters: schema,
    inOrder: true,
    async listingFor(_role, session) {
      const record = session === undefined ? null : await readThreadRecord(session);
      const listed = threadContract(record, name) ?? contract;
      return { description: listed.description, parameters: listed.schema };
    },
    async execute(params, { sessionId }) {
      const record = await readThreadRecord(sessionId);
      const startedWith = threadContract(record, name);
      if (record?.session === undefined || startedWith === undefined) throw new FactoryError("refused", "this thread was started without the tool");
      const { values } = record;
      const { isAccepted, text } = await takeHandOver(record.session, startedWith, params, (value, given) => HAND_OVER_CHECKS.get(name)?.(value, { values, given }));
      return { text: `${name}: ${text}`, isError: !isAccepted };
    },
  };
}

export const HAND_OVER_TOOLS: readonly AgentTool[] = Object.values(AGENT_CONTRACTS).map(handOverTool);
