/**
 * The tools an agent thread hands over its result with, one per contract of `agent-definitions/contracts`, and what only
 * the receiver of a contract can check. A thread is listed and checked with the contract version it was started with;
 * an accepted call is stored with its session (`agents/hand-over.ts`) and does nothing else.
 */
import { AGENT_CONTRACTS, CODER_DONE, COMMIT_MESSAGE, ORCHESTRATION_DONE, PLANNER_DONE, type AgentContract, type CoderDone } from "agent-definitions/contracts";
import { checkOf, takeHandOver, type HandOverCheck } from "../agents/hand-over.ts";
import { readThreadRecord, threadContract } from "../agents/tool-server.ts";
import { FactoryError } from "../base/util.ts";
import { checkPlannerDone } from "../plan/planner.ts";
import { requireCommitMessage } from "../task/commitmsg.ts";
import { checkOrchestrationDone } from "../wave/orchestration-closing.ts";
import type { AgentTool } from "./agent-tools.ts";

/** What a turn that expects `coder_done` gives its check: the ids of the points the task was given, and whether its round was stopped at the output limit. */
export type CoderDoneGiven = { findings: string[]; isStopped: boolean };

/** Each answered finding is one the task was given, answered once; a stopped round says what is unfinished. */
const checkCoderDone: HandOverCheck<CoderDone> = ({ findings = [], unfinished }, { given }) => {
  const { findings: givenIds, isStopped } = given as CoderDoneGiven;
  const validIds = givenIds.length === 0 ? "you were given none: leave findings out" : `the valid ids are ${givenIds.join(", ")}`;
  const answeredIds = findings.map(({ finding }) => finding);
  const faults = answeredIds.flatMap((id, index) => {
    const place = `findings.${index}.finding: ${id}`;
    if (!givenIds.includes(id)) return [`${place} was not given; ${validIds}`];
    return answeredIds.indexOf(id) < index ? [`${place} is named twice; ${validIds}`] : [];
  });
  if (isStopped && unfinished === undefined) faults.push("unfinished: required, as your work was stopped at the output limit");
  if (faults.length > 0) throw new FactoryError("invalid", faults.join("; "));
};

/** The checks of the receivers no schema can express, by contract name; a contract without one has none. */
export const HAND_OVER_CHECKS: ReadonlyMap<string, HandOverCheck<unknown>> = new Map([
  [PLANNER_DONE.name, checkPlannerDone],
  [CODER_DONE.name, checkOf(CODER_DONE, checkCoderDone)],
  [COMMIT_MESSAGE.name, checkOf(COMMIT_MESSAGE, requireCommitMessage)],
  [ORCHESTRATION_DONE.name, checkOrchestrationDone],
]);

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
