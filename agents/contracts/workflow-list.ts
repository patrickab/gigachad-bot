/** What the scout that lists a repository's workflows answers with. */
import { arr, obj, type Static } from "harness-bridge/schema";
import type { AgentContract } from "./contract.ts";
import { filledText } from "./shapes.ts";

export const MAX_WORKFLOWS = 20;

const workflow = obj({
  name: filledText("Short, in the words of who triggers it, and used only once in the list"),
  description: filledText("One or two sentences, from the trigger to the stored or shown result"),
  paths: arr(filledText("A tracked file relative to the repository's root, no directory"), {
    minItems: 1,
    description: "The file it starts in, then the main files it runs through; when your brief limits the scope, at least one lies in it",
  }),
});

const WORKFLOW_LIST_SCHEMA = obj({
  workflows: arr(workflow, {
    maxItems: MAX_WORKFLOWS,
    description: "The workflows that matter most, the weightiest first; an empty list when there is none",
  }),
});

export type WorkflowList = Static<typeof WORKFLOW_LIST_SCHEMA>;

export const WORKFLOW_LIST: AgentContract<WorkflowList> = {
  name: "workflow_list",
  description: "The workflows of the repository: what a user or an agent really triggers, from the trigger to the result.",
  schema: WORKFLOW_LIST_SCHEMA,
};
