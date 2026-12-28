/** What an exploring scout answers with: the findings about the code it wants recorded. */
import { arr, obj, type Static } from "harness-bridge/schema";
import type { AgentContract } from "./contract.ts";
import { codeFinding } from "./shapes.ts";

const CODE_FINDINGS_SCHEMA = obj({
  findings: arr(codeFinding, { description: "The problems you found, an empty list when there is nothing to record" }),
});

export type CodeFindings = Static<typeof CODE_FINDINGS_SCHEMA>;

export const CODE_FINDINGS: AgentContract<CodeFindings> = {
  name: "code_findings",
  description: "The findings about the code that your exploration records.",
  schema: CODE_FINDINGS_SCHEMA,
};
