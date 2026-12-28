/** What a wave's orchestrator decides on review findings whose rejection the reviewer did not accept. */
import { arr, obj, type Static } from "harness-bridge/schema";
import type { AgentContract } from "./contract.ts";
import { findingRuling } from "./shapes.ts";

const RULE_ON_FINDINGS_SCHEMA = obj({
  rulings: arr(findingRuling, { description: "Your ruling on each disputed finding your turn lists, each exactly once; code closes the finding or sends it back to be fixed" }),
});

export type RuleOnFindings = Static<typeof RULE_ON_FINDINGS_SCHEMA>;

export const RULE_ON_FINDINGS: AgentContract<RuleOnFindings> = {
  name: "rule_on_findings",
  description: "Hand over your rulings on the disputed review findings your turn lists. Call it as the last thing you do.",
  schema: RULE_ON_FINDINGS_SCHEMA,
};
