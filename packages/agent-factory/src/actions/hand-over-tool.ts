/**
 * The tools an agent thread hands over its result with, one per contract of `agent-definitions/contracts`, and what only
 * the receiver of a contract can check. A thread is listed and checked with the contract version it was started with;
 * an accepted call is stored with its session (`agents/hand-over.ts`) and does nothing else.
 */
import {
  AGENT_CONTRACTS,
  ARCHITECT_DONE,
  CODER_DONE,
  COMMIT_MESSAGE,
  ORCHESTRATION_DONE,
  PLANNER_DONE,
  RULE_ON_FINDINGS,
  SUBMIT_REPORT,
  SUBMIT_VERDICT,
  WAVE_CHANGELOG,
  type AgentContract,
} from "agent-definitions/contracts";
import { checkOf, takeHandOver, type HandOverCheck } from "../agents/hand-over.ts";
import { checkSubmitReport } from "../agents/scouts.ts";
import { readThreadRecord, threadContract } from "../agents/tool-server.ts";
import { FactoryError } from "../base/util.ts";
import { checkArchitectDone } from "../plan/architecture-result.ts";
import { checkPlannerDone } from "../plan/planner.ts";
import { checkCoderDone } from "../task/coder-hand-over.ts";
import { requireCommitMessage } from "../task/commitmsg.ts";
import { checkSubmitVerdict } from "../task/reviewer.ts";
import { checkRuleOnFindings } from "../wave/finding-rulings.ts";
import { checkOrchestrationDone } from "../wave/orchestration-closing.ts";
import { checkWaveChangelog } from "../wave/orchestrator.ts";
import type { AgentTool } from "./agent-tools.ts";

/** The checks of the receivers no schema can express, by contract name; a contract without one has none. */
export const HAND_OVER_CHECKS: ReadonlyMap<string, HandOverCheck<unknown>> = new Map([
  [ARCHITECT_DONE.name, checkArchitectDone],
  [CODER_DONE.name, checkCoderDone],
  [COMMIT_MESSAGE.name, checkOf(COMMIT_MESSAGE, requireCommitMessage)],
  [ORCHESTRATION_DONE.name, checkOrchestrationDone],
  [PLANNER_DONE.name, checkPlannerDone],
  [RULE_ON_FINDINGS.name, checkRuleOnFindings],
  [SUBMIT_REPORT.name, checkSubmitReport],
  [SUBMIT_VERDICT.name, checkSubmitVerdict],
  [WAVE_CHANGELOG.name, checkWaveChangelog],
]);

function handOverTool(contract: AgentContract<unknown>): AgentTool {
  const { name, description, schema } = contract;
  return {
    name,
    description,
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
