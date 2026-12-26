/**
 * The exploring passes of `repo-map populate`: the one list a new pass is added to.
 *
 * - Consumes the passes of ./workflow-pass.ts, ./decoupling-pass.ts and ./explain-pass.ts
 * - Provides `EXPLORING_PASSES` to ../populate/populate.ts and ../cli/populate.ts, which run, plan, report and offer them in this order
 * - The explainers come last, so that they see what every finder of the run found
 */
import { decouplingPass } from "./decoupling-pass.ts";
import { explainPass } from "./explain-pass.ts";
import type { ExploringPass } from "./types.ts";
import { workflowPass } from "./workflow-pass.ts";

export const EXPLORING_PASSES: readonly ExploringPass[] = [workflowPass, decouplingPass, explainPass];
