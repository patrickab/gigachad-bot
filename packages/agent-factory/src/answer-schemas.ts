/**
 * The factory's answers as schemas, one per answer shape: the factory's own code uses their `Static` type.
 * `scripts/sync-factory-answers.sh` generates the backend's Python models and the published types in
 * `generated-answers.ts` from the two lists at the end (contract generated-models); rerun it after a change.
 */
import { earlierFinding, finding, findingRuling, readEntry, reads, severity } from "agent-definitions/contracts";
import { arr, bool, int, lit, nullable, num, obj, oneOf, opt, type Schema, str, union } from "harness-bridge/schema";
import { WORKSPACE_ACTIONS } from "./answers.ts";

export const workspaceTargetsSchema = obj(
  {
    current: nullable(str()),
    branches: arr(str()),
    noWorktree: opt(
      nullable(oneOf(["unconfigured", "off"]), {
        description:
          'Why a session gets no worktree here: no committed `factory.yaml`, or one with `worktree: false` ("off", then `branches` is empty); null when it gets one, absent in an answer of an older release.',
      }),
    ),
  },
  { description: "The branches a workspace can fork from and land on; `current` is the one it takes when none is named." },
);

const workspaceConflictSchema = obj({
  files: arr(str()),
  target: str(),
  since: opt(str({ description: "The proven target commit it was found with, the same until it is resolved or grows; absent for markers alone." })),
  toldFiles: opt(arr(str(), { description: "The files the factory told a running agent itself, resolved ones included; absent when none." })),
});

const workspaceStateSchema = oneOf(["open", "conflict", "landing", "reviewing", "landed", "released"]);
const workspaceActionNameSchema = oneOf(WORKSPACE_ACTIONS);

const workspaceLandedSchema = obj({
  ok: lit(true),
  commit: str(),
  detail: opt(str({ description: "Set only when `branch` stays with work that did not land, or what follows the landing (push, `hooks.after_land`) failed." })),
});
const workspaceLandFailureSchema = obj({
  ok: lit(false),
  reason: oneOf(["conflict", "gates", "message", "empty", "moved", "failed"], {
    description:
      "`message`: no commit message is stored and no thread gave one; `failed`: any other refusal (a git operation in progress, uncommitted protected paths, the primary checkout's files collide); `detail` says what and the way out.",
  }),
  detail: str(),
});

const reviewBrief = opt(str({ description: "The user's intent as the outside agent wrote it for this review; absent when it gave none." }));
const workspaceReviewRunningSchema = obj({ state: lit("running"), brief: reviewBrief });
const workspaceReviewDoneSchema = obj({
  state: lit("done"),
  verdict: oneOf(["approve", "changes"]),
  findings: arr(str()),
  typedFindings: opt(arr(finding, { description: "The findings in full; absent for a review an older release recorded." })),
  earlier: opt(
    arr(earlierFinding, {
      description: "What the reviewer said of the earlier findings; empty when it was asked for none, absent in an answer of an older release.",
    }),
  ),
  failure: opt(nullable(str(), { description: "Why the review failed, so that nothing was judged; null when it did not, absent in an answer of an older release." })),
  brief: reviewBrief,
  reviewedTree: opt(str({ description: "The git tree the review judged, open work included; absent for a review an older release recorded." })),
});

const workspaceFixTaskSchema = obj({ id: str(), title: str() }, { description: "The factory task that repairs the target after a failed full run." });
const workspaceFullRunSchema = obj(
  {
    proof: opt(str({ description: "The proof's id; absent in an answer of an older release." })),
    state: oneOf(["running", "passed", "failed", "error"], {
      description:
        "`failed`: a gate failed. `error`: the run itself broke (environment, worktree, interrupted runner): no fix task. A flaky pass is `passed`.",
    }),
    failing: nullable(str(), { description: "The command of the failed gate, or what broke; null while running or passed." }),
    fixTask: nullable(workspaceFixTaskSchema, { description: "The task that repairs the target; null unless `failed`, and when its start failed." }),
  },
  { description: "The full gates on the landed commit." },
);

/** The fields of a workspace that the backend reads and passes on to the browser as they are. */
const workspaceBaseFields = {
  id: str({ description: "Opaque, stable, unique per machine." }),
  repo: str({ description: "The repository's name as `repos.list` knows it." }),
  title: str(),
  branch: str(),
  target: str({ description: "The branch it forked from and lands on." }),
  path: nullable(str(), { description: "The absolute worktree path the outside agent works in; null once released." }),
  state: workspaceStateSchema,
  startCommit: opt(
    str({
      description: "The commit its branch started on, kept when a released workspace is gone on with; absent in one opened by an older release.",
    }),
  ),
  behind: int({ description: "Commits on `target` not yet merged in." }),
  fullRun: opt(
    nullable(workspaceFullRunSchema, {
      description:
        "Null before the landing and when the repository has no `merge_gates`, absent in an answer of an older release. It moves on after `state` is `landed`.",
    }),
  ),
};
/** All fields of a workspace the backend reads; the published view has them too. */
const workspaceFields = {
  ...workspaceBaseFields,
  conflict: nullable(workspaceConflictSchema, {
    description: "Set while the worktree holds conflict markers from a sync, or the branch's commits conflict with `target`.",
  }),
  lastLand: nullable(union([workspaceLandedSchema, workspaceLandFailureSchema])),
  review: nullable(union([workspaceReviewRunningSchema, workspaceReviewDoneSchema])),
};
const workspaceBaseSchema = obj(workspaceBaseFields, { description: "What a workspace of the factory and one shown in the browser have in common." });
const readWorkspaceSchema = obj(workspaceFields, { description: "A workspace as the factory reports it, without what only its other clients read." });
const workspaceViewSchema = obj(
  {
    ...workspaceFields,
    owner: nullable(str(), { description: "The opaque caller handle given at open (e.g. a thread id); the factory never interprets it." }),
    base: str({ description: "The commit of `target` last merged in." }),
    commitMessage: opt(str({ description: "The stored commit message, committed as it is by the landing; absent while none is stored." })),
    createdAt: str(),
    lastActiveAt: str({
      description: "Always `createdAt`; nobody reads it. Kept for the same reason as `releasesAt`: both go with the next break of `workspaces.get`.",
    }),
    releasesAt: nullable(str(), {
      description:
        "Always null: a workspace never ends by its age. Kept because removing a path raises the answer's version, which an older client refuses.",
    }),
    actions: arr(workspaceActionNameSchema, {
      description: "The actions its state accepts now; `workspaces.land` and `workspaces.release` still answer `busy` while an agent's turn runs.",
    }),
    cost: num({ description: "Dollars of the agents the workspace caused (the reviewer, and its thread when the landing asks it for the commit message)." }),
  },
  { description: "The answer of `workspaces.get`, versioned as `workspaces.get` in `ANSWER_VERSIONS` though it carries no `version`." },
);

const readWorkspacesListSchema = obj({ workspaces: arr(readWorkspaceSchema) });
const workspacesListAnswerSchema = obj(
  { version: int(), workspaces: arr(workspaceViewSchema) },
  { description: "The answer of `workspaces.list`: released workspaces excluded; `version` is `workspaces.get`'s." },
);

const syncConflict = nullable(workspaceConflictSchema);
const readWorkspaceSyncSchema = obj({ conflict: syncConflict });
const workspaceSyncSchema = obj(
  {
    merged: int(),
    base: str(),
    conflict: syncConflict,
    reinstalled: arr(str(), { description: "The package directories reinstalled." }),
  },
  { description: "The answer of `workspaces.sync`." },
);

export const gateTestsSchema = obj(
  {
    done: int(),
    total: int(),
    unit: str({ description: "What is counted: `tests`, `test files`, or `%` when only a share is known." }),
  },
  { description: "What the running gate did of its tests." },
);
/** The file `gate-progress/<id>.json` in the factory home (contract gate-progress). */
export const gateProgressSchema = obj(
  {
    gates: arr(str(), { description: "Every gate as its command line, in the order they run." }),
    finished: int({ description: "How many of the gates are done." }),
    startedAt: nullable(str(), { description: "When the next gate started; null while it waits for cores, or when none is left." }),
    usualMs: arr(nullable(num()), { description: "How long each gate usually takes; null when no run of it is on record." }),
    tookMs: arr(nullable(num()), { description: "How long each finished gate took; null when it was not seen running." }),
    tests: nullable(gateTestsSchema),
    status: nullable(str(), { description: "What the landing does while no gate runs, e.g. `queued for merge, 2 ahead`." }),
  },
  { description: "How far the gates of a landing or full run are." },
);

// Of the answers below the backend reads only these fields; each action proves that its answer fits.

export const registeredRepositoriesSchema = obj({
  repos: arr(str(), { description: "Primary checkout paths." }),
  with_brainstorm: opt(arr(str(), { description: "Those of `repos` that have a brainstorm; absent in answers of older releases." })),
});

const duePlanSchema = obj({
  plan: str(),
  declared: arr(str()),
  error: nullable(str(), { description: "Why its start failed; null when it started." }),
});
export const duePlansSchema = obj({ due: arr(duePlanSchema) }, { description: "The answer of `plans.start` when no plan is named." });

const listedTaskSchema = obj({ id: str() });
export const listedTasksSchema = obj({ tasks: arr(listedTaskSchema) });

const taskBranchSettingsSchema = obj({ branch: str({ description: "The branch the task merges into." }) });
export const taskLocationSchema = obj(
  {
    id: str(),
    repo: str(),
    branch: str(),
    state: nullable(str()),
    merged: nullable(str()),
    wave: opt(nullable(str())),
    settings: nullable(taskBranchSettingsSchema, { description: "Null until the task started." }),
  },
  { description: "Where a task's code is, of the answer of `tasks.get`." },
);

export const taskDiffBaseSchema = obj({
  base: opt(str({ description: "The commit the diff starts at; absent in an answer of an older release." })),
});

export const removedTaskSchema = obj({ removed: str({ description: "The removed task's id." }) });

const decisionCardSchema = obj({ title: str(), text: opt(str()), answers: opt(str()) });
const decisionOnBehalfSchema = obj({ what: str(), alternative: opt(str()) });
const listedDecisionSchema = obj({ at: str(), card: opt(decisionCardSchema), onBehalf: opt(decisionOnBehalfSchema) });
export const listedDecisionsSchema = obj({ decisions: arr(listedDecisionSchema) });

// The work graph: `work` of `brainstorm.get` (contract work-graph-answer). No Python code reads it.

const workKindSchema = oneOf(["plan", "wave", "task"]);
const workStateSchema = oneOf(["draft", "parked", "waiting", "ready", "running", "done", "cancelled", "stuck"], {
  description: `draft: a plan the owner has not approved. parked: such a plan set aside by the owner.
waiting: starts by itself once every \`after\` link is fulfilled, or once what \`waitingFor\` names is there. Also a started
wave whose tasks are done and which only its links keep from its review and merge.
ready: nothing left to wait for, not started yet (short-lived). running: started, not final.
done: a landed plan, a merged wave, a merged task. cancelled: final without result.
stuck: does not go on by itself (a failed landing, a refused start, a blocked wave, a blocked task, or waiting
behind a dependency that is cancelled, deleted or stuck).`,
});
const workCauseSchema = oneOf(
  [
    "dependency", "gate_proof", "cores", "work_folder", "start_pending", "dependency_stuck", "dependency_lost", "runner_ended", "child_stuck",
    "child_cancelled", "landing_failed", "architect_failed", "start_refused", "repository_missing", "conflict", "gates_failed", "dirty_checkout",
    "infrastructure", "review_failed", "rejected", "rounds_used_up", "output_limit", "stopped", "merge_failed", "main_checkout_changed", "other",
  ],
  {
    description: `Why a node waits or is stuck. The set grows: for a cause a reader does not know, and for \`other\`, \`why\` says it.
dependency: it waits for what goes on by itself. dependency_stuck: something it waits for is stuck or blocked.
dependency_lost: something it waits for was cancelled, deleted or is gone; named before a stuck one, that before any other.
gate_proof, cores, work_folder: what \`waitingFor\` names. start_pending: nothing holds it back, its start is still to come.
runner_ended: its process died. child_stuck: waves or tasks under it stand still.
child_cancelled: no wave of the plan is open, and a specification has only cancelled ones.
architect_failed: the plan's architect failed or was cut off too often. repository_missing: the folder of a repository still to land is gone.
rejected: the wave's fix tasks are used up without an approval. The others name why a wave or task is blocked.`,
  },
);
const workLinkSchema = obj(
  { id: str(), reason: nullable(str()), fulfilled: bool() },
  {
    description: `\`fulfilled\`: the dependency no longer holds the node back; for a wave, no longer its next step (its start, then its merge).
\`reason\`: the text stored with the link between the goals; null without one and for tasks.`,
  },
);
const workActionSchema = oneOf(["approve", "withdraw", "edit_links", "park", "unpark"], {
  description: "What the owner may do to the node now through `brainstorm.call`. `edit_links`: only in answers of older releases, no node offers it.",
});
const workProgressSchema = obj({ done: num(), total: num() }, { description: "Parts finished of parts known." });
const workNodeSchema = obj({
  kind: workKindSchema,
  id: str(),
  title: str(),
  state: workStateSchema,
  why: nullable(str(), {
    description: "One sentence for the owner on what a `stuck` node needs or a `waiting` node waits for; null when the state says it all.",
  }),
  cause: opt(
    nullable(workCauseSchema, { description: "Set exactly when `state` is `waiting` or `stuck`, else null; absent in an answer of an older release." }),
  ),
  waitsFor: opt(
    arr(str(), {
      description:
        "The ids of the nodes of this graph it directly waits for now, `[]` when none; what is no node is named in `why` alone. Absent in an answer of an older release.",
    }),
  ),
  waitingFor: opt(
    oneOf(["proof", "cores", "pi-slot"], {
      description: "Only on a `waiting` wave or task that waits for no `after` link: a gate proof, cores or a work folder. Absent otherwise.",
    }),
  ),
  progress: nullable(workProgressSchema, { description: "Null while no part is known." }),
  parent: nullable(str(), { description: "The id of the node that holds it: null for a plan, a plan for a wave, a wave for a task." }),
  after: arr(workLinkSchema, {
    description: `What it waits for, in stored order. A plan names plans, a task tasks of its wave, a wave its upstream waves: also of
other plans, and ones that are no node of this graph. An upstream without a wave stands in \`why\` alone.`,
  }),
  actions: arr(workActionSchema, { description: "Empty for waves and tasks." }),
});
const workGraphSchema = obj({ nodes: arr(workNodeSchema) });

/** What Python code reads, by class name. */
export const PYTHON_MODELS: { readonly [className: string]: Schema } = {
  WorkspaceTargets: workspaceTargetsSchema,
  WorkspaceState: workspaceStateSchema,
  RecordedConflict: workspaceConflictSchema,
  WorkspaceLanded: workspaceLandedSchema,
  WorkspaceLandFailure: workspaceLandFailureSchema,
  WorkspaceReviewRunning: workspaceReviewRunningSchema,
  WorkspaceReviewDone: workspaceReviewDoneSchema,
  WorkspaceFixTask: workspaceFixTaskSchema,
  WorkspaceFullRun: workspaceFullRunSchema,
  WorkspaceBase: workspaceBaseSchema,
  Workspace: readWorkspaceSchema,
  WorkspacesListAnswer: readWorkspacesListSchema,
  WorkspaceSync: readWorkspaceSyncSchema,
  GateTests: gateTestsSchema,
  GateProgress: gateProgressSchema,
  RegisteredRepositories: registeredRepositoriesSchema,
  DuePlan: duePlanSchema,
  DuePlans: duePlansSchema,
  ListedTask: listedTaskSchema,
  ListedTasks: listedTasksSchema,
  TaskBranchSettings: taskBranchSettingsSchema,
  TaskLocation: taskLocationSchema,
  TaskDiffBase: taskDiffBaseSchema,
  RemovedTask: removedTaskSchema,
  DecisionCard: decisionCardSchema,
  DecisionOnBehalf: decisionOnBehalfSchema,
  ListedDecision: listedDecisionSchema,
  ListedDecisions: listedDecisionsSchema,
};

/** The published answer types that have a schema, by type name. */
export const PUBLISHED_TYPES: { readonly [typeName: string]: Schema } = {
  Severity: severity,
  Finding: finding,
  EarlierFinding: earlierFinding,
  FindingRuling: findingRuling,
  ReadEntry: readEntry,
  Reads: reads,
  WorkspaceState: workspaceStateSchema,
  WorkspaceActionName: workspaceActionNameSchema,
  WorkspaceConflict: workspaceConflictSchema,
  WorkspaceLanded: workspaceLandedSchema,
  WorkspaceLandFailure: workspaceLandFailureSchema,
  WorkspaceReviewRunning: workspaceReviewRunningSchema,
  WorkspaceReviewDone: workspaceReviewDoneSchema,
  WorkspaceFixTask: workspaceFixTaskSchema,
  WorkspaceFullRun: workspaceFullRunSchema,
  WorkspaceView: workspaceViewSchema,
  WorkspacesListAnswer: workspacesListAnswerSchema,
  WorkspaceSync: workspaceSyncSchema,
  WorkKind: workKindSchema,
  WorkState: workStateSchema,
  WorkCause: workCauseSchema,
  WorkLink: workLinkSchema,
  WorkAction: workActionSchema,
  WorkProgress: workProgressSchema,
  WorkNode: workNodeSchema,
  WorkGraph: workGraphSchema,
};
