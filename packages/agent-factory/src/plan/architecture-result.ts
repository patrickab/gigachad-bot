/** The architect's receiver check of `architect_done`: it refuses a blank decision and a contract the plan's store does not hold. */
import { ARCHITECT_DONE } from "agent-definitions/contracts";
import { checkOf } from "../agents/hand-over.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { FactoryError } from "../base/util.ts";
import { contractKind } from "../wave/contracts.ts";
import { decisionEntries } from "../wave/orchestration-closing.ts";

export const checkArchitectDone = checkOf(ARCHITECT_DONE, async ({ decisions, specifications }, { values }) => {
  decisionEntries(decisions, ARCHITECT_DONE.name);
  const store = values[AGENT_VALUE.architectPlan]!;
  for (const { provides, consumes } of specifications) {
    for (const name of [...provides, ...consumes]) {
      if ((await contractKind(store, name)) === null) throw new FactoryError("invalid", `${ARCHITECT_DONE.name}: the store ${store} has no contract ${name}; write it with contract_write first`);
    }
  }
});
