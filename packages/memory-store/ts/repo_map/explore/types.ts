/**
 * Shapes shared by the exploration during a map check: recorded scout jobs, and options, plans and outcomes of the
 * workflow, decoupling and judge passes (no behaviour).
 *
 * - ExplorationJob and Workflow are stored as JSON in the map's store, so changing one changes what earlier records mean
 * - `exploration` is always the memory_store path of an exploration of the plugin memory-store/exploration
 * - Consumes the scout engine's request and run (type only) and the map's resolved store (type only)
 * - Provides the shapes to the other modules of ts/explore and to `repo-map populate`
 */
import type { ScoutRequest } from "../populate/scout-rounds.ts";
import type { ScoutRun } from "../populate/types.ts";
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
  /** Stores what the report holds; throws an Error when it is unusable. Must bear a second call with the same report. */
  accept(job: ExplorationJob, report: string, scoutId: string): Promise<AcceptedReport>;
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
export interface JudgeOutcome {
  confirmed: string[];
  rejected: string[];
  duplicates: string[];
  unjudged: LeftOver[];
  scoutRuns: ScoutRun[];
}

export interface JudgePlan {
  /** Finding ids, one group per judge. */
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
