/** The architect's receiver check of `architect_done`: it refuses a blank decision, a contract the plan's store does not hold and a missing or invalid commit message of the plan. */
import { ARCHITECT_DONE } from "agent-definitions/contracts";
import { checkOf } from "../agents/hand-over.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { FactoryError } from "../base/util.ts";
import { requireLandingCommit } from "../task/commitmsg.ts";
import { contractKind } from "../wave/contracts.ts";
import { decisionEntries } from "../wave/orchestration-closing.ts";

export const checkArchitectDone = checkOf(ARCHITECT_DONE, async ({ decisions, specifications, commit }, { values }) => {
  decisionEntries(decisions, ARCHITECT_DONE.name);
  const store = values[AGENT_VALUE.architectPlan]!;
  for (const { provides, consumes } of specifications) {
    for (const name of [...provides, ...consumes]) {
      if ((await contractKind(store, name)) === null) throw new FactoryError("invalid", `${ARCHITECT_DONE.name}: the store ${store} has no contract ${name}; write it with contract_write first`);
    }
  }
  if (commit === undefined) throw new FactoryError("invalid", `${ARCHITECT_DONE.name}: commit is missing; give the title and body of the commit that lands the plan`);
  requireLandingCommit(`${ARCHITECT_DONE.name}: commit`, commit);
});
