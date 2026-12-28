/**
 * Shapes shared by the exploration during a map check: recorded scout jobs, what an exploring pass is, and options, plans
 * and outcomes of the workflow, decoupling and explain passes (no behaviour).
 *
 * - ExplorationJob and Workflow are stored as JSON in the map's store, so changing one changes what earlier records mean
 * - `exploration` is always the memory_store path of an exploration of the plugin memory-store/exploration
 * - Consumes an agent's answer, the scout engine's request and run (type only) and the map's resolved store (type only)
 * - Provides the shapes to the other modules of ts/explore and to `repo-map populate`
 */
import type { AgentAnswer } from "../../plugin-kit.ts";
import type { ScoutRequest } from "../scouting/scout-rounds.ts";
import type { ScoutRun } from "../scouting/types.ts";
import type { ResolvedStore } from "../store.ts";

export interface Workflow {
  name: string;
  description: string;
  /** Where it starts and the main files it runs through. */
  paths: string[];
}

/** What one scout works on. */
export type ExplorationJob =
  | { kind: "workflow-list"; scope: string[] }
  | { kind: "workflow"; workflow: Workflow }
  /** `.` is the root. */
  | { kind: "decoupling"; folders: string[] }
  /** `commit`: HEAD of the checkout when its explainer started. */
  | { kind: "explain"; findingIds: string[]; commit: string }
  /** Stored by earlier versions; nothing collects it any more. */
  | { kind: "judge"; findingIds: string[] };

export interface StartedScout {
  scoutId: string;
  exploration: string;
  job: ExplorationJob;
}

export interface SettledScout extends StartedScout {
  /** Why its report was unusable, else null. */
  failure: string | null;
  /** Of a workflow-list, else empty. */
  workflows: Workflow[];
}

/** What a pass supplies to run its scouts as recorded jobs. `paths` are the scout engine's keys: a workflow's name, folders, finding ids, or the workflow list's label. */
export interface RecordedPass {
  repositoryDir: string;
  factoryCommand: string;
  store: ResolvedStore;
  exploration: string;
  /** refusedBefore: path -> why an earlier scout's result did not count. */
  prepare(paths: readonly string[], deliveryDirectory: string, refusedBefore: ReadonlyMap<string, string>): Promise<ScoutRequest>;
  jobOf(paths: readonly string[]): ExplorationJob;
  /** Stores what the scout left; throws an Error when it is unusable. Must bear a second call with the same answer. */
  accept(job: ExplorationJob, given: AgentAnswer, scoutId: string): Promise<AcceptedReport>;
}

export interface AcceptedReport {
  /** Path -> reason. */
  missed: Map<string, string>;
  workflows: Workflow[];
}

export interface RecordedOutcome {
  done: string[];
  /** Path -> reason. */
  missed: Map<string, string>;
  /** Those of `missed` whose scout may still run: no other scout may take them in this run. */
  stillRunning: string[];
  scoutRuns: ScoutRun[];
}

export interface LeftOver {
  name: string;
  reason: string;
}

export interface WorkflowOutcome {
  /** Set: no workflow was explored that is not on a kept list. */
  listFailure: string | null;
  explored: string[];
  alreadyExplored: string[];
  unexplored: LeftOver[];
  /** Findings added to the exploration. */
  findingCount: number;
  scoutRuns: ScoutRun[];
}

export interface WorkflowPlan {
  /** Null: a scout lists them first. */
  workflows: string[] | null;
  alreadyExplored: string[];
}

/** The lists hold folders. */
export interface DecouplingOutcome {
  examined: string[];
  alreadyExamined: string[];
  unexamined: LeftOver[];
  /** Findings added to the exploration. */
  findingCount: number;
  scoutRuns: ScoutRun[];
}

export interface DecouplingPlan {
  /** Folders, one group per scout. */
  groups: string[][];
  alreadyExamined: string[];
}

/** The lists hold finding ids. */
export interface ExplainOutcome {
  confirmed: string[];
  rejected: string[];
  duplicates: string[];
  /** Resolved as fixed, obsolete or dropped. */
  closed: string[];
  unchecked: LeftOver[];
  scoutRuns: ScoutRun[];
}

export interface ExplainPlan {
  /** Finding ids, one group per explainer. */
  groups: string[][];
}

export interface ExplorePassOptions {
  repositoryDir: string;
  factoryCommand: string;
  workDirectory: string;
  /** Files and directories, each with everything below; empty = the whole repository. */
  scope: readonly string[];
  exploration: string;
}

/** Planning starts no scout and writes nothing. */
export type ExplorePlanOptions = Omit<ExplorePassOptions, "factoryCommand" | "workDirectory">;

/** What `--only` calls the exploring passes. */
export type ExploringPassName = "workflows" | "decoupling" | "explain";

/** One pass of ./index.ts. A caller that goes over the list hands each plan and outcome back to the pass it came from. */
export interface ExploringPass<Plan = unknown, Outcome = unknown> {
  name: ExploringPassName;
  run(options: ExplorePassOptions): Promise<Outcome>;
  /** What `run` would do now; works before the exploration is started. */
  plan(options: ExplorePlanOptions): Promise<Plan>;
  /** Whether nothing is left over for a later run. */
  isComplete(outcome: Outcome): boolean;
  /** Its section in the listing of a dry run. */
  planLines(plan: Plan): string[];
  /** Its section in the report of a run. */
  outcomeLines(outcome: Outcome, wallTimeSeconds: number): string[];
}
