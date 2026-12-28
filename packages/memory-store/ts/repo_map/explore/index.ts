/** The exploring passes of `repo-map populate` in the order they run: the one list a new pass is added to. */
import { decouplingPass } from "./decoupling-pass.ts";
import { explainPass } from "./explain-pass.ts";
import type { ExploringPass } from "./types.ts";
import { workflowPass } from "./workflow-pass.ts";

// The explainers come last, so that they see what every finder of the run found
export const EXPLORING_PASSES: readonly ExploringPass[] = [workflowPass, decouplingPass, explainPass];
