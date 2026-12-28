// The one parser of the factory answers `waves.list`, `brainstorm.get` (whole or slim), `brainstorm.details`, `plans.get`, `insights`, `release.status`, `tasks.list`
// `scouts.get` and `map.agentView` (contract factory-answer-parser):
// an answer this frontend does not understand becomes one problem line instead of a render crash.
// - Checks the version first, then the shape: every key the published types (`agent-factory/answers`) reach, by kind only
//   (a literal union is its primitive kind, never membership); unknown keys are ignored, `unknown` values unchecked
// - `waves.list` read with `parts` holds only those: the parts asked for must be there, any other may be absent
// - The check tables are typed `Spec<T>` of the answer types: a key they miss, or one the committed snapshot adds, fails `types`
// - Brainstorm items are checked against `BrainstormFields` (lib/domain/brainstorm.ts): meta required, record fields optional
//   (an item written before a field existed lacks it), a present one checked by kind; never throws, whatever the value
// - For the hooks that read these answers and their stored copies (useSessionWaves, useFactoryTasks, useBrainstorm,
//   AgentPage), the factory's analytics and agent docs pages and its release indicator (features/factory/panel/FactoryRelease.tsx)
// - `release.status` and `tasks.list` are typed by ./factory.ts's aliases; `tasks.list` checks only the fields of a listed task's row

import {
  CONTEXT_PART_KINDS, GATE_KINDS, MODEL_ROLES, PROVIDER_EVENT_KINDS, RUNTIME_PARTS, TASK_ROLES, type AgentLaunch, type ScoutAnswer, type AgentRow,
  type AgentType, type ArchitectView, type ComparedGroup, type MapAgentView, type BrainstormItem as FactoryBrainstormItem, type BrainstormSettledPlan, type FiveNumbers, type Insights, type InsightSummary,
  type MachineInsight, type MachineUsage, type Spread, type TaskTime, type UsageSum,
  type OrchestratorView, type PlanView, type WavesListPart, WAVES_LIST_FULL_PARTS, type WaveListRow, type RoleContext, type RoleInsight, type RuntimeBreakdown, type SpecificationOutcome,
  type TreeRow, type TypeTotal, type Unknown, type Usage, type WaveComparison, type WaveMeasures, type WaveView, type WorkGraph, type WorkNode,
} from "agent-factory/answers"
import type { Brainstorm, BrainstormDetails, BrainstormFeedback, BrainstormGraphNode, BrainstormPoint } from "./brainstorm"
import type { FactoryPlan, FactoryPromotion, FactoryReleaseStatus, FactoryTaskList, FactoryWaveList, FactoryWaveListParts } from "./factory"

export type FactoryAnswerAction =
  | "waves.list" | "brainstorm.get" | "brainstorm.details" | "plans.get" | "insights" | "release.status" | "tasks.list" | "scouts.get" | "map.agentView"
/** The `insights` answer; `standstills` is absent in the answer of a release before it, which the published type does not say. */
export type FactoryInsights = Omit<Insights, "standstills"> & Partial<Pick<Insights, "standstills">>
/** What each action's parser returns. */
export interface FactoryAnswers {
  "waves.list": FactoryWaveListParts; "brainstorm.get": Brainstorm; "brainstorm.details": BrainstormDetails
  "plans.get": FactoryPlan; insights: FactoryInsights
  "release.status": FactoryReleaseStatus; "tasks.list": FactoryTaskList; "scouts.get": ScoutAnswer; "map.agentView": MapAgentView
}
/** The answer version this frontend understands, per action. */
export const KNOWN_ANSWER_VERSIONS: Record<FactoryAnswerAction, number> = {
  "waves.list": 1, "brainstorm.get": 1, "brainstorm.details": 2, "plans.get": 1, insights: 1, "release.status": 1, "tasks.list": 1,
  "scouts.get": 1, "map.agentView": 1,
}
export type ParsedAnswer<T> = { ok: true; answer: T } | { ok: false; problem: string }

// The check table's type, derived from the answer type so the type checker ties every table to its type.

type ValueKind = "string" | "number" | "boolean" | "object" | "array" | "null"
type KindOf<T> = T extends string ? "string" : T extends number ? "number" : T extends boolean ? "boolean"
  : T extends readonly unknown[] ? "array" : "object"
type KindTypes = { string: string; number: number; boolean: boolean; array: readonly unknown[]; object: object }
type IsUnion<T, Whole = T> = T extends unknown ? ([Whole] extends [T] ? false : true) : never
/** The keys a type names, without its index signatures (a brainstorm item's `Record<string, unknown>`). */
type NamedKey<K> = string extends K ? never : number extends K ? never : K

/** Whether a type names no key and only has a string index: a record by id. */
type IsDictionary<T> = string extends keyof T ? ([keyof { [K in keyof T as NamedKey<K>]: true }] extends [never] ? true : false) : false

/** The fields of an object type: an optional key's check wrapped in `optional`. */
type FieldSpecs<T> = {
  [K in keyof T as NamedKey<K>]-?: Partial<Pick<T, K>> extends Pick<T, K> ? { optional: Spec<Exclude<T[K], undefined>> } : Spec<T[K]>
}
/** One kind's check; an object union must be discriminated by `kind`. */
type SingleKindSpec<T> =
  [T] extends [string] ? "string"
  : [T] extends [number] ? "number"
  : [T] extends [boolean] ? "boolean"
  : [T] extends [readonly (infer Element)[]] ? { array: Spec<Element> }
  : IsDictionary<T> extends true ? { values: Spec<T[keyof T]> }
  : IsUnion<T> extends false ? { fields: FieldSpecs<T> }
  : [T] extends [{ kind: string }] ? { byKind: { [V in T["kind"]]: FieldSpecs<Extract<T, { kind: V }>> } }
  : never
/** How a value of type `T` is checked. */
type Spec<T> =
  unknown extends T ? "unknown"
  : null extends T ? { nullable: Spec<Exclude<T, null>> }
  : IsUnion<KindOf<T>> extends false ? SingleKindSpec<T>
  : { mixed: { [K in KindOf<T>]: SingleKindSpec<Extract<T, KindTypes[K]>> } }

type AnySpec =
  | "string" | "number" | "boolean" | "unknown"
  | { nullable: AnySpec }
  | { array: AnySpec }
  | { values: AnySpec }
  | { mixed: Partial<Record<ValueKind, AnySpec>> }
  | { fields: AnyFields }
  | { byKind: Record<string, AnyFields> }
type AnyFields = Record<string, AnySpec | { optional: AnySpec }>

// The check tables, one per type the answers share, in the order of the types' keys.

const USAGE: Spec<Usage> = {
  fields: { input: "number", output: "number", cacheRead: "number", cacheWrite: "number", cost: "number" },
}
const AGENT_LAUNCH: Spec<AgentLaunch> = { fields: { tier: "string", model: "string", thinking: { nullable: "string" } } }
const UNKNOWN: Spec<Unknown> = { fields: { kind: "string", id: "string", why: "string" } }
const STRINGS = { array: "string" } as const
/** An answer's `version`: absent counts as 1 (contract answer-version); `answerVersionProblem` compares it first. */
const VERSION = { optional: "number" } as const
const FINDING_FIELDS = { file: "string", line: { nullable: "number" }, text: "string" } as const

const AGENT_ROW: Spec<AgentRow> = {
  fields: {
    id: "string", type: "string", origin: { nullable: "string" }, plan: { nullable: "string" }, wave: { nullable: "string" },
    task: { nullable: "string" }, started: "string", time: { nullable: "number" }, usage: { nullable: USAGE },
    firstTurn: { nullable: USAGE }, active: "boolean", agent: { nullable: AGENT_LAUNCH }, tag: { nullable: "string" },
    context: { nullable: "number" }, cacheHit: { nullable: "number" }, status: "string", name: "string", description: "string",
    sessionIds: STRINGS,
  },
}

const WAVE: Spec<WaveView> = {
  fields: {
    id: "string", repo: "string", tag: "string", plan: { nullable: "string" }, title: "string",
    request: { optional: "string" }, goal: { optional: "string" }, thinking: { optional: "string" },
    specifications: { optional: STRINGS }, branch: "string", target: "string", proof: { optional: "string" },
    dependencies: { optional: { array: { fields: { repo: "string", commit: "string" } } } },
    origin: { nullable: "string" }, createdAt: "string", after: STRINGS, stackedOn: STRINGS, stage: "string", stages: STRINGS,
    reason: { nullable: "string" }, detail: { nullable: "string" }, running: "boolean", interrupted: "boolean",
    standstill: {
      optional: {
        nullable: {
          fields: {
            cause: "string", tasks: STRINGS, since: "string", reason: "string", next: "string",
            waiting: { array: { fields: { id: "string", tag: "string" } } },
          },
        },
      },
    },
    stuck: "boolean",
    unreachable: { optional: STRINGS }, attention: "boolean", waitingForSlot: { optional: "string" },
    tasks: {
      array: {
        fields: {
          key: "string", title: "string", after: STRINGS, stackedOn: STRINGS, model: { optional: "string" }, role: "string",
          taskId: { nullable: "string" }, sessionId: { nullable: "string" }, state: "string", interrupted: "boolean",
          usage: { nullable: USAGE }, context: { nullable: "number" }, time: "number", id: "string", merged: { nullable: "string" },
        },
      },
    },
    scouts: {
      array: {
        fields: { id: "string", concern: "string", state: "string", usage: { nullable: USAGE }, context: { nullable: "number" } },
      },
    },
    counts: { fields: { total: "number", done: "number" } },
    reviews: {
      array: {
        fields: {
          round: "number", commit: { optional: "string" }, scope: { optional: "string" }, at: "string", sessionId: { nullable: "string" }, agent: AGENT_LAUNCH, verdict: "string", status: "string",
          findings: { array: { fields: { ...FINDING_FIELDS, severity: "string", unchanged: { optional: "boolean" } } } },
          uiChecks: {
            optional: {
              array: { fields: { check: "string", result: "string", screenshot: { optional: "string" }, detail: { optional: "string" } } },
            },
          },
          report: { optional: "string" },
          usage: USAGE, wallMs: "number",
        },
      },
    },
    minors: { array: { fields: { ...FINDING_FIELDS, round: "number", task: { optional: "string" } } } },
    notes: {
      array: { fields: { kind: "string", text: "string", task: "string", point: { optional: "string" } } },
    },
    gates: {
      array: {
        fields: {
          at: "string", phase: "string", passed: "boolean", wallMs: "number", log: { nullable: "string" },
          flaky: { optional: STRINGS },
        },
      },
    },
    merge: {
      nullable: {
        fields: {
          at: "string", from: "string", to: "string", ref: { optional: "string" }, commits: { optional: "number" },
          subjects: { optional: STRINGS }, files: { optional: "number" }, config: { optional: "boolean" },
        },
      },
    },
    points: { nullable: { fields: { fixed: "number", left: "number", open: "number", planOpen: "number" } } },
    updates: { array: { fields: { at: "string", key: { nullable: "string" }, fields: STRINGS } } },
    usage: { nullable: USAGE },
    time: {
      fields: { coding: "number", gates: "number", review: "number", merge: "number", waiting: "number", total: "number" },
    },
    timeouts: { array: { fields: { at: "string", what: "string", ms: "number" } } },
    silentSince: { nullable: "string" },
    actions: STRINGS,
    findings: {
      optional: {
        array: {
          fields: {
            id: "string", category: "string", impact: "string", title: "string", task: { nullable: "string" },
          },
        },
      },
    },
  },
}

const ORCHESTRATOR: Spec<OrchestratorView> = {
  fields: {
    wave: "string", tag: "string", plan: "string", agent: { nullable: AGENT_LAUNCH }, usage: { nullable: USAGE },
    context: { nullable: "number" }, time: "number",
    doing: { nullable: { mixed: { string: "string", object: { fields: { task: "string" } } } } },
    contracts: { array: { fields: { name: "string", op: "unknown" } } },
    tasks: { array: { fields: { key: "string", title: "string" } } },
    questions: { array: { fields: { task: "string", question: "string", answer: "string" } } },
  },
}

const ARCHITECT: Spec<ArchitectView> = {
  fields: {
    agent: { nullable: AGENT_LAUNCH }, usage: { nullable: USAGE }, context: { nullable: "number" },
    firstTurn: { nullable: USAGE }, time: { nullable: "number" },
    turns: {
      array: {
        fields: {
          id: "string", at: "string", origin: { nullable: "string" }, state: "string", error: { nullable: "string" },
          specifications: {
            array: { fields: { specification: "string", provides: STRINGS, consumes: STRINGS } },
          },
        },
      },
    },
  },
}

const PLAN_AGENTS: Spec<PlanView> = {
  fields: { plan: "string", architect: { nullable: ARCHITECT }, usage: { nullable: USAGE }, agents: { array: AGENT_ROW } },
}

// A getter, because a tree row holds tree rows: the table refers to itself only when it is read.
const TREE_ROW: Spec<TreeRow> = {
  fields: {
    id: "string", kind: "string", mark: { nullable: "string" }, time: { nullable: "number" }, context: { nullable: "number" },
    tier: { nullable: "string" }, count: { nullable: { fields: { done: "number", total: "number", of: "string" } } },
    type: { nullable: "string" }, name: "string", prefix: "string", description: "string", step: "string", facts: STRINGS,
    cost: { nullable: "number" }, status: "string", open: "boolean",
    detail: { nullable: { fields: { kind: "string", id: "string" } } },
    map: {
      nullable: {
        fields: {
          pagesDelivered: "number", pagesCurrent: "number", pagesCited: "number", confirms: "number", replacements: "number",
          refusedWrites: "number",
        },
      },
    },
    rows: { get array() { return TREE_ROW } },
  },
}

const WINDOW = {
  byKind: { all: { kind: "string" }, listed: { kind: "string", ms: "number" }, plans: { kind: "string", n: "number" } },
} as const
const TYPE_TOTAL: Spec<TypeTotal> = {
  fields: { type: "string", count: "number", cost: { nullable: "number" }, time: { nullable: "number" } },
}

const ITEM_META: FieldSpecs<FactoryBrainstormItem> = { id: "string", seq: "number", at: "string", by: "string" }
const FROM = { from: STRINGS } as const
type OptionalFields<F> = { [K in keyof F]: { optional: F[K] } }
/** A log's item check: its meta required, every field of its record optional. */
function itemFields<F extends Record<string, AnySpec>>(recordFields: F): typeof ITEM_META & { sessions: { optional: typeof STRINGS } } & OptionalFields<F> {
  const optionalEntries = Object.entries(recordFields).map(([key, spec]) => [key, { optional: spec }])
  return { ...ITEM_META, sessions: { optional: STRINGS }, ...(Object.fromEntries(optionalEntries) as OptionalFields<F>) }
}
/** An older factory's node lacks `span` and `commit`, and its tokens the cache kinds (`BrainstormGraphNode`). */
const GRAPH_NODE: Spec<BrainstormGraphNode> = {
  fields: {
    kind: "string", id: "string", title: "string", state: { nullable: "string" }, status: "string",
    cost: { nullable: "number" },
    tokens: {
      nullable: { fields: { input: "number", output: "number", cacheRead: { optional: "number" }, cacheWrite: { optional: "number" } } },
    },
    ...FROM,
    missing: STRINGS, needsOwner: "boolean", needsOwnerCount: { optional: "number" },
    agent: {
      optional: {
        fields: {
          role: "string", tier: { nullable: "string" }, model: { nullable: "string" }, thinking: { nullable: "string" },
          cacheShare: { nullable: "number" }, handle: "string", sessionIds: STRINGS,
        },
      },
    },
    span: { optional: { nullable: { fields: { start: "string", end: { nullable: "string" } } } } },
    commit: { optional: { fields: { hash: "string", title: "string" } } },
  },
}

const WORK_LINKS = { array: { fields: { id: "string", reason: { nullable: "string" }, fulfilled: "boolean" } } } as const
const WORK_NODE: Spec<WorkNode> = {
  fields: {
    kind: "string", id: "string", title: "string", state: "string", why: { nullable: "string" }, waitingFor: { optional: "string" },
    progress: { nullable: { fields: { done: "number", total: "number" } } }, parent: { nullable: "string" },
    after: WORK_LINKS, actions: STRINGS,
  },
}
const WORK_GRAPH: Spec<WorkGraph> = { fields: { nodes: { array: WORK_NODE } } }

const POINT: Spec<BrainstormPoint> = {
  fields: itemFields({
    key: "string", kind: "string", state: "string", text: "string", file: "string", line: "number",
    waveId: "string", wave: "string", task: "string", why: "string", ...FROM,
  }),
}
const FEEDBACK: Spec<BrainstormFeedback> = {
  fields: itemFields({
    kind: "string", what: "string", cost: "string", suggestion: "string", task: "string", wave: "string", ...FROM,
  }),
}
const SETTLED_PLAN: Spec<BrainstormSettledPlan> = {
  fields: {
    key: "string", span: { nullable: { fields: { start: "string", end: { nullable: "string" } } } },
    tasksDone: "number", tasksTotal: "number", openPoints: "number",
    tokens: { nullable: { fields: { input: "number", output: "number", cacheWrite: "number", cacheRead: "number" } } },
    cost: { nullable: "number" },
  },
}

/** A log's check: its items' meta and the fields its record declares (`BrainstormFields`). */
const BRAINSTORM: Spec<Brainstorm> = {
  fields: {
    version: VERSION, repo: "string", store: "string",
    logs: {
      fields: {
        idea: {
          fields: {
            seq: "number",
            items: { array: { fields: itemFields({ title: "string", text: "string", priority: "number", parked: "string", ...FROM }) } },
          },
        },
        question: {
          fields: { seq: "number", items: { array: { fields: itemFields({ title: "string", text: "string", ...FROM }) } } },
        },
        decision: {
          fields: {
            seq: "number",
            items: { array: { fields: itemFields({ title: "string", text: "string", priority: "number", ...FROM }) } },
          },
        },
        plan: {
          fields: {
            seq: "number",
            items: {
              array: {
                fields: itemFields({
                  plan_name: "string", approved: "string", architect: "string", factory_plans: STRINGS, priority: "number", ...FROM,
                  after: STRINGS, parked: "string",
                }),
              },
            },
          },
        },
        specification: {
          fields: {
            seq: "number",
            items: {
              array: {
                fields: itemFields({
                  plan_name: "string", title: "string", repo: "string", today: STRINGS, requirements: STRINGS,
                  constraints: STRINGS, priority: "number", ...FROM,
                }),
              },
            },
          },
        },
        point: { fields: { seq: "number", items: { array: POINT } } },
        feedback: { fields: { seq: "number", items: { array: FEEDBACK } } },
      },
    },
    graph: { fields: { nodes: { array: GRAPH_NODE }, roots: STRINGS } },
    work: { optional: WORK_GRAPH },
    settledPlans: { optional: { values: SETTLED_PLAN } },
  },
}

const BRAINSTORM_DETAILS: Spec<BrainstormDetails> = {
  fields: {
    version: "number",
    plans: {
      values: {
        fields: {
          key: "string",
          part: {
            fields: {
              graphNodes: { array: GRAPH_NODE }, workNodes: { array: WORK_NODE }, points: { array: POINT }, feedback: { array: FEEDBACK },
            },
          },
        },
      },
    },
  },
}

const WAVE_LIST_ROW: Spec<WaveListRow> = {
  fields: {
    id: "string", tag: "string", repo: "string", title: "string", stage: "string", reason: { nullable: "string" }, running: "boolean",
    interrupted: "boolean", attention: "boolean", counts: { fields: { total: "number", done: "number" } },
    origin: { optional: { nullable: "string" } }, createdAt: { optional: "string" }, usage: { optional: { nullable: USAGE } },
    endedAt: { optional: { nullable: "string" } }, tasks: { array: { fields: { id: "string", state: "string" } } },
  },
}
/** The parts of `waves.list` as checked: its brainstorm's items narrowed like `brainstorm.get`'s. */
type CheckedWaveListParts = Required<Omit<FactoryWaveListParts, "version" | "brainstorm">> & { brainstorm: Brainstorm | null }
const WAVE_LIST_PARTS: FieldSpecs<CheckedWaveListParts> = {
  waves: { array: WAVE },
  orchestrators: { array: ORCHESTRATOR },
  plans: { array: PLAN_AGENTS },
  tree: {
    fields: {
      header: {
        fields: {
          active: "number", cost: { nullable: "number" },
          perTask: {
            fields: {
              window: WINDOW, plans: "number", tasks: "number", cost: { nullable: "number" },
              allInCost: { nullable: "number" }, time: { nullable: "number" }, throughput: { nullable: "number" },
            },
          },
        },
      },
      now: { array: TREE_ROW }, plans: { array: TREE_ROW }, history: { array: TREE_ROW }, unknown: { array: UNKNOWN },
    },
  },
  agents: { fields: { rows: { array: AGENT_ROW }, window: WINDOW, foot: { array: TYPE_TOTAL }, totals: { array: TYPE_TOTAL } } },
  brainstormRef: { nullable: { fields: { repo: "string", store: "string" } } },
  brainstorm: { nullable: BRAINSTORM },
  waveRows: { array: WAVE_LIST_ROW },
  activeAgents: { array: AGENT_ROW },
  cost: { nullable: "number" },
}

/** The check of a `waves.list` answer read with `parts`: those are required, the others only checked when there. */
function waveListSpec(parts: readonly WavesListPart[]): AnySpec {
  const fields = Object.entries(WAVE_LIST_PARTS).map(([part, spec]) => [part, (parts as readonly string[]).includes(part) ? spec : { optional: spec }])
  return { fields: { version: VERSION, ...Object.fromEntries(fields) } }
}

const PLAN: Spec<FactoryPlan> = {
  fields: {
    version: VERSION,
    plan: "string",
    standing: { fields: { state: "string", why: { nullable: "string" }, after: WORK_LINKS } },
    specifications: {
      array: {
        fields: {
          id: "string", title: "string", repo: "string", today: STRINGS, requirements: STRINGS, constraints: STRINGS, ...FROM,
          cost: { nullable: "number" }, waves: STRINGS,
        },
      },
    },
    waves: {
      array: {
        fields: {
          id: "string", tag: "string", title: "string", stage: "string", specifications: STRINGS, cost: { nullable: "number" },
          tasks: {
            array: {
              fields: { key: "string", title: "string", state: "string", commit: { nullable: "string" }, files: STRINGS },
            },
          },
        },
      },
    },
    unknown: { array: UNKNOWN },
    stage: "string",
    landed: {
      nullable: {
        fields: { target: "string", commit: "string", at: "string", wavesReadAt: { optional: "string" }, foundOnTarget: { optional: "boolean" } },
      },
    },
    landingFailure: { nullable: { fields: { reason: "string", at: "string" } } },
    minorsWaves: STRINGS,
  },
}

/** A field per key of `keys`, each checked by `spec`: the check of a `Record` or `Partial<Record>` over a key list. */
function keyedFields<K extends string, S>(keys: readonly K[], spec: S): Record<K, S> {
  return Object.fromEntries(keys.map((key) => [key, spec])) as Record<K, S>
}

const AGENT_TYPES: readonly AgentType[] = [...new Set<AgentType>([...MODEL_ROLES, ...TASK_ROLES])]
const NULLABLE_NUMBER = { nullable: "number" } as const
const FIVE_NUMBERS: Spec<FiveNumbers> = {
  fields: { min: "number", q1: "number", median: "number", q3: "number", max: "number", n: "number" },
}
const WAVE_FIELDS = { wave: "string", tag: "string" } as const

const ROLE_INSIGHT: Spec<RoleInsight> = {
  fields: {
    agents: "number",
    input: { fields: { total: "number", cacheRead: "number", cacheWrite: "number", uncached: "number" } },
    output: { fields: { total: "number", reasoning: "number", toolArguments: "number", text: "number" } },
    cost: NULLABLE_NUMBER,
    tokensByKind: { fields: { uncached: "number", cacheRead: "number", cacheWrite: "number", output: "number", reasoning: "number" } },
    wallMs: { fields: { sum: NULLABLE_NUMBER, median: NULLABLE_NUMBER } },
    turns: "number", failedCalls: "number", probes: "number",
    box: { fields: { cost: { nullable: FIVE_NUMBERS }, wallMs: { nullable: FIVE_NUMBERS }, output: { nullable: FIVE_NUMBERS } } },
    outliers: {
      array: {
        fields: { metric: "string", agent: "string", ...WAVE_FIELDS, value: "number", roleMedian: "number", threshold: "number" },
      },
    },
  },
}
const ROLE_CONTEXT: Spec<RoleContext> = {
  fields: {
    tokens: { fields: { uncached: "number", cacheRead: "number", output: "number" } },
    medianPerAgent: { nullable: { fields: { uncached: "number", cacheRead: "number", output: "number" } } },
    cacheShare: NULLABLE_NUMBER,
    launch: {
      nullable: {
        fields: {
          launches: "number",
          chars: { fields: keyedFields(CONTEXT_PART_KINDS, "number" as const) },
          share: { fields: keyedFields(CONTEXT_PART_KINDS, NULLABLE_NUMBER) },
        },
      },
    },
  },
}
const RUNTIME_BREAKDOWN: Spec<RuntimeBreakdown> = {
  fields: {
    wallMs: "number",
    parts: { fields: keyedFields(RUNTIME_PARTS, { fields: { ms: "number", share: NULLABLE_NUMBER } } as const) },
    gates: { fields: keyedFields(GATE_KINDS, { optional: { fields: { runs: "number", failed: "number", queueMs: "number", runMs: "number" } } } as const) },
    steps: { array: { fields: { name: "string", runs: "number", ms: "number" } } },
  },
}
const SPECIFICATION_OUTCOME: Spec<SpecificationOutcome> = {
  fields: {
    plan: "string", id: "string",
    inputs: {
      nullable: {
        fields: {
          at: "string", requirements: "number", textChars: "number", estimate: { nullable: "string" },
          repo: {
            fields: {
              sourceFiles: "number", sourceChars: "number",
              map: { fields: { unexplored: "number", stale: "number", check: "number", current: "number" } },
            },
          },
        },
      },
    },
    waves: "number", tasks: "number", rounds: "number", cost: NULLABLE_NUMBER, durationMs: NULLABLE_NUMBER,
  },
}

const MACHINE_USAGE: Spec<MachineUsage> = {
  fields: {
    cpuUserMs: NULLABLE_NUMBER, cpuSystemMs: NULLABLE_NUMBER, cpuStalledMs: NULLABLE_NUMBER, memoryPeakBytes: NULLABLE_NUMBER,
    pidsPeak: NULLABLE_NUMBER,
  },
}
const USAGE_SUM: Spec<UsageSum> = { fields: { count: "number", unmeasured: "number", usage: MACHINE_USAGE } }
const SPREAD: Spec<Spread> = { fields: { median: NULLABLE_NUMBER, p95: NULLABLE_NUMBER } }
const MACHINE_INSIGHT: Spec<MachineInsight> = {
  fields: {
    machine: { nullable: "string" },
    commands: {
      array: {
        fields: {
          use: { nullable: "string" }, command: "string", runs: "number", unmeasured: "number", runsPerHour: NULLABLE_NUMBER,
          cpuUserMs: NULLABLE_NUMBER, cpuSystemMs: NULLABLE_NUMBER, cpuStalledMs: NULLABLE_NUMBER, coresUsed: SPREAD,
          memoryPeakBytes: NULLABLE_NUMBER, pidsPeak: NULLABLE_NUMBER, coreWaitMs: SPREAD,
        },
      },
    },
    roles: { fields: keyedFields(AGENT_TYPES, { optional: USAGE_SUM }) },
    tasks: {
      array: {
        fields: { wave: { nullable: "string" }, task: "string", key: { nullable: "string" }, agents: USAGE_SUM, commands: USAGE_SUM },
      },
    },
    waves: { array: { fields: { wave: "string", tag: { nullable: "string" }, agents: USAGE_SUM, commands: USAGE_SUM } } },
    stalled: { fields: { cpu: NULLABLE_NUMBER, heavyCpu: NULLABLE_NUMBER, agentsCpu: NULLABLE_NUMBER, memory: NULLABLE_NUMBER } },
    pressure: {
      array: {
        fields: {
          at: "string", cpuStalledShare: NULLABLE_NUMBER, heavyCpuStalledShare: NULLABLE_NUMBER, agentsCpuStalledShare: NULLABLE_NUMBER,
          memoryStalledShare: NULLABLE_NUMBER, memoryAvailableBytes: NULLABLE_NUMBER, agentsRunning: NULLABLE_NUMBER,
          heavyCommands: NULLABLE_NUMBER,
        },
      },
    },
    samples: "number", recorderCpuMs: NULLABLE_NUMBER,
  },
}
const TASK_TIME: Spec<TaskTime> = {
  fields: {
    wave: "string", key: "string", queuedMs: NULLABLE_NUMBER, modelMs: NULLABLE_NUMBER, toolsMs: NULLABLE_NUMBER,
    testsMs: NULLABLE_NUMBER, reviewMs: NULLABLE_NUMBER,
    rounds: {
      array: {
        fields: {
          round: "number", cause: "string", startedAt: { nullable: "string" }, endedAt: { nullable: "string" },
          agentCpuMs: NULLABLE_NUMBER, commandCpuMs: NULLABLE_NUMBER, cost: NULLABLE_NUMBER, discarded: "boolean",
        },
      },
    },
    discarded: {
      fields: { rounds: "number", agentCpuMs: NULLABLE_NUMBER, commandCpuMs: NULLABLE_NUMBER, cost: NULLABLE_NUMBER },
    },
  },
}

const SUMMARY_WAVES = { array: { fields: { ...WAVE_FIELDS, figure: "string" } } } as const
const INSIGHT_SUMMARY: Spec<InsightSummary> = {
  fields: {
    from: "string", baselineFrom: "string", recentTasks: "number", baselineTasks: "number", isTooSmall: "boolean", isBaselineTooSmall: "boolean",
    findings: { array: { fields: { key: "string", tone: "string", title: "string", detail: "string", waves: SUMMARY_WAVES } } },
    days: {
      array: { fields: { day: "string", tasks: "number", costPerTask: NULLABLE_NUMBER, taskMs: NULLABLE_NUMBER, sentBackShare: NULLABLE_NUMBER } },
    },
    costliest: SUMMARY_WAVES,
  },
}

const WAKE_UPS = { array: { fields: { reason: "string", count: "number", acted: "number", cost: NULLABLE_NUMBER } } } as const
const SCOPED_REVIEWS = { array: { fields: { scope: "string", count: "number", cost: NULLABLE_NUMBER, ms: "number" } } } as const
const WAVE_MEASURES: Spec<WaveMeasures> = {
  fields: {
    ...WAVE_FIELDS, plan: "string", release: { nullable: "string" }, releases: STRINGS, coderModels: STRINGS,
    startedAt: { nullable: "string" }, mergedAt: { nullable: "string" }, startToMergeMs: NULLABLE_NUMBER, queuedMs: "number",
    mergeHoldMs: "number", workMs: NULLABLE_NUMBER, cost: NULLABLE_NUMBER, orchestratorCost: NULLABLE_NUMBER, reviewCost: NULLABLE_NUMBER,
    wakeUps: { nullable: WAKE_UPS }, reviews: SCOPED_REVIEWS,
  },
}
const NULLABLE_FIVE_NUMBERS = { nullable: FIVE_NUMBERS } as const
const COMPARED_GROUP: Spec<ComparedGroup> = {
  fields: {
    coderModels: { nullable: STRINGS }, waves: "number",
    startToMergeMs: NULLABLE_FIVE_NUMBERS, workMs: NULLABLE_FIVE_NUMBERS, queuedMs: NULLABLE_FIVE_NUMBERS, mergeHoldMs: NULLABLE_FIVE_NUMBERS,
    cost: NULLABLE_FIVE_NUMBERS, orchestratorCost: NULLABLE_FIVE_NUMBERS, reviewCost: NULLABLE_FIVE_NUMBERS,
    wakeUps: { nullable: { fields: { waves: "number", byReason: WAKE_UPS } } }, reviews: SCOPED_REVIEWS,
  },
}
const WAVE_COMPARISON: Spec<WaveComparison> = {
  fields: {
    split: { fields: { at: "string", release: { nullable: "string" } } },
    before: { array: COMPARED_GROUP }, after: { array: COMPARED_GROUP }, leftOut: STRINGS,
  },
}

// `version` is required here: the insights type declares it, unlike the older answers' optional one.
const INSIGHTS: Spec<FactoryInsights> = {
  fields: {
    version: "number",
    scope: { byKind: { all: { kind: "string" }, wave: { kind: "string", wave: "string", tag: "string", plan: "string" } } },
    at: "string", waves: "number", estimated: "string",
    totals: { fields: { cost: NULLABLE_NUMBER, wallMs: NULLABLE_NUMBER, tasks: "number", cacheShare: NULLABLE_NUMBER } },
    tasks: {
      array: {
        fields: { wave: "string", key: "string", title: "string", durationMs: NULLABLE_NUMBER, cost: NULLABLE_NUMBER, rounds: "number" },
      },
    },
    roles: { fields: keyedFields(AGENT_TYPES, { optional: ROLE_INSIGHT }) },
    taskBox: { fields: { durationMs: { nullable: FIVE_NUMBERS }, cost: { nullable: FIVE_NUMBERS } } },
    lanes: {
      nullable: {
        array: { fields: { agent: "string", role: "string", name: "string", startMs: "number", endMs: NULLABLE_NUMBER } },
      },
    },
    trend: {
      nullable: {
        array: {
          fields: {
            plan: "string", landedAt: "string", tasks: "number", costPerTask: NULLABLE_NUMBER, durationPerTask: NULLABLE_NUMBER,
            cacheShare: NULLABLE_NUMBER, roundsPerTask: NULLABLE_NUMBER,
          },
        },
      },
    },
    facts: { fields: { covered: STRINGS, uncovered: STRINGS } },
    context: { fields: keyedFields(AGENT_TYPES, { optional: ROLE_CONTEXT }) },
    runtime: {
      fields: {
        waves: { array: { fields: { ...WAVE_FIELDS, breakdown: { nullable: RUNTIME_BREAKDOWN } } } },
        total: { nullable: RUNTIME_BREAKDOWN },
      },
    },
    toolInput: {
      fields: keyedFields(AGENT_TYPES, { optional: { array: { fields: { tool: "string", inTokens: "number", share: "number" } } } } as const),
    },
    overhead: {
      fields: {
        cost: NULLABLE_NUMBER, costShare: NULLABLE_NUMBER, output: "number", outputShare: NULLABLE_NUMBER,
        firstTask: { fields: { median: NULLABLE_NUMBER, waves: { array: { fields: { ...WAVE_FIELDS, ms: NULLABLE_NUMBER } } } } },
      },
    },
    parallelism: {
      fields: {
        waves: {
          array: {
            fields: {
              ...WAVE_FIELDS, agentMs: NULLABLE_NUMBER, wallMs: "number", effective: NULLABLE_NUMBER, codersAverage: NULLABLE_NUMBER,
              codersPeak: NULLABLE_NUMBER,
            },
          },
        },
        box: { nullable: FIVE_NUMBERS },
      },
    },
    failures: {
      nullable: {
        array: {
          fields: { tool: "string", failures: "number", byRole: { fields: keyedFields(AGENT_TYPES, { optional: "number" } as const) } },
        },
      },
    },
    probes: {
      nullable: {
        array: {
          fields: { tool: "string", probes: "number", byRole: { fields: keyedFields(AGENT_TYPES, { optional: "number" } as const) } },
        },
      },
    },
    waiting: {
      fields: keyedFields(AGENT_TYPES, {
        optional: {
          fields: {
            waitingMs: "number", wallMs: "number", share: NULLABLE_NUMBER,
            top: { array: { fields: { agent: "string", name: "string", ...WAVE_FIELDS, waitingMs: "number", share: "number" } } },
          },
        },
      } as const),
    },
    errors: {
      nullable: {
        fields: {
          rows: {
            array: {
              fields: {
                at: "string", agent: "string", role: "string", wave: { nullable: "string" }, model: { nullable: "string" },
                provider: { nullable: "string" }, kind: "string", message: "string", latencyMs: NULLABLE_NUMBER,
              },
            },
          },
          byKind: { fields: keyedFields(PROVIDER_EVENT_KINDS, { optional: "number" } as const) },
          incidents: "number",
          byProvider: { values: "number" },
        },
      },
    },
    folderWaits: {
      fields: keyedFields(AGENT_TYPES, {
        optional: {
          fields: {
            waits: "number", totalMs: "number", medianMs: "number", longestMs: "number", peakInUse: NULLABLE_NUMBER, cap: NULLABLE_NUMBER,
          },
        },
      } as const),
    },
    machine: { fields: { from: "string", to: "string", machines: { array: MACHINE_INSIGHT } } },
    taskTimes: { array: TASK_TIME },
    summary: { optional: { nullable: INSIGHT_SUMMARY } },
    measures: { optional: { array: WAVE_MEASURES } },
    comparison: { optional: { nullable: WAVE_COMPARISON } },
    standstills: {
      optional: {
        fields: {
          coveredWaves: "number", uncoveredWaves: "number",
          figures: { array: { fields: { plan: "string", week: "string", cause: "string", count: "number", ms: "number" } } },
        },
      },
    },
    specifications: { nullable: { array: SPECIFICATION_OUTCOME } },
  },
}

const PROMOTION: Spec<FactoryPromotion> = {
  fields: {
    repo: "string", from: { nullable: "string" }, to: "string", state: "string", startedAt: "string",
    endedAt: { nullable: "string" }, log: "string", error: { nullable: "string" },
  },
}

const RELEASE_STATUS: Spec<FactoryReleaseStatus> = {
  fields: {
    current: { nullable: "string" }, promotedAt: { nullable: "string" }, master: "string", behind: "boolean", ahead: "number",
    commits: STRINGS, running: { fields: { tasks: "number", waves: "number" } }, promoting: "boolean", canPromote: "boolean",
    lastPromotion: { nullable: PROMOTION },
  },
}

const LISTED_TASK: Spec<FactoryTaskList["tasks"][number]> = {
  fields: {
    id: "string", repo: "string", origin: { nullable: "string" }, title: "string", wave: { nullable: "string" }, question: { nullable: "string" },
    createdAt: "string", state: { nullable: "string" }, round: { nullable: "number" }, reason: { nullable: "string" }, at: { nullable: "string" },
    running: "boolean", interrupted: "boolean", usage: { nullable: USAGE }, merged: { nullable: "string" }, role: "string", actions: STRINGS,
    agents: { nullable: { fields: { coder: { fields: { tier: "string", model: "string" } } } } },
  },
}

const TASK_LIST: Spec<FactoryTaskList> = { fields: { tasks: { array: LISTED_TASK } } }

const SCOUT_ANSWER: Spec<ScoutAnswer> = {
  fields: {
    scout: {
      fields: {
        id: "string", role: "string", caller: { fields: { kind: "string", id: { nullable: "string" } } }, repo: "string",
        concern: "string", questions: STRINGS, writes: STRINGS, length: "string", mapStore: "string", plan: { nullable: "string" },
        commit: "string", agent: AGENT_LAUNCH, createdAt: "string", state: "string", error: { nullable: "string" },
        running: "boolean", interrupted: "boolean", usage: { nullable: USAGE }, runningSince: { nullable: "string" },
        endedAt: { nullable: "string" }, report: { nullable: "string" }, reportPath: { nullable: "string" }, written: STRINGS,
        contextHandle: "string",
      },
    },
  },
}

const MAP_VIEW_PART: Spec<MapAgentView["parts"][number]> = {
  fields: { name: "string", path: "string", kind: "string", chars: "number", tokens: "number", text: "string" },
}

const MAP_AGENT_VIEW: Spec<MapAgentView> = {
  fields: {
    repo: "string", role: "string", parts: { array: MAP_VIEW_PART }, alwaysTokens: "number", onDemandTokens: "number",
    totalTokens: "number", note: { optional: "string" },
  },
}

/** The parts of the full `waves.list` answer this frontend reads. */
const READ_FULL_PARTS = WAVES_LIST_FULL_PARTS.filter((part) => part !== "workspaces")

const ANSWER_SPECS: Record<FactoryAnswerAction, AnySpec> = {
  "waves.list": waveListSpec(READ_FULL_PARTS), "brainstorm.get": BRAINSTORM, "brainstorm.details": BRAINSTORM_DETAILS, "plans.get": PLAN,
  insights: INSIGHTS, "release.status": RELEASE_STATUS, "tasks.list": TASK_LIST,
  "scouts.get": SCOUT_ANSWER, "map.agentView": MAP_AGENT_VIEW,
}

// The checker: the first problem found, as `<path> is ...`, or null.

type JsonObject = Record<string, unknown>

function kindOf(value: unknown): string {
  if (value === null) return "null"
  if (Array.isArray(value)) return "array"
  return typeof value
}

function expectedKinds(spec: AnySpec): ValueKind[] {
  if (spec === "unknown") return []
  if (typeof spec === "string") return [spec]
  if ("nullable" in spec) return [...expectedKinds(spec.nullable), "null"]
  if ("array" in spec) return ["array"]
  if ("mixed" in spec) return Object.keys(spec.mixed) as ValueKind[]
  return ["object"]
}

const displayPath = (path: string): string => path || "(answer)"
const keyPath = (path: string, key: string): string => (path ? `${path}.${key}` : key)
const hasOwn = (object: Record<string, unknown>, key: string): boolean => Object.prototype.hasOwnProperty.call(object, key)

function kindProblem(spec: AnySpec, value: unknown, path: string): string | null {
  const expected = expectedKinds(spec)
  const found = kindOf(value)
  const isExpectedKind = expected.length === 0 || (expected as string[]).includes(found)
  return isExpectedKind ? null : `${displayPath(path)} is ${found}, expected ${expected.join(" or ")}`
}

function problemAt(spec: AnySpec, value: unknown, path: string): string | null {
  const problem = kindProblem(spec, value, path)
  if (problem || typeof spec === "string") return problem
  if ("nullable" in spec) return value === null ? null : problemAt(spec.nullable, value, path)
  if ("array" in spec) return elementsProblem(spec.array, value as unknown[], path)
  if ("values" in spec) return valuesProblem(spec.values, value as JsonObject, path)
  if ("mixed" in spec) return problemAt(spec.mixed[kindOf(value) as ValueKind] as AnySpec, value, path)
  if ("fields" in spec) return fieldsProblem(spec.fields, value as JsonObject, path)
  return variantProblem(spec.byKind, value as JsonObject, path)
}

function elementsProblem(spec: AnySpec, elements: unknown[], path: string): string | null {
  for (const [index, element] of elements.entries()) {
    const problem = problemAt(spec, element, `${path}[${index}]`)
    if (problem) return problem
  }
  return null
}

function valuesProblem(spec: AnySpec, dictionary: JsonObject, path: string): string | null {
  for (const [key, value] of Object.entries(dictionary)) {
    const problem = problemAt(spec, value, keyPath(path, key))
    if (problem) return problem
  }
  return null
}

/** Every key's presence and kind first, then each value's inside: a missing key outranks a problem deeper down. */
function fieldsProblem(fields: AnyFields, object: JsonObject, path: string): string | null {
  const entries = Object.entries(fields)
  for (const [key, field] of entries) {
    const value = object[key]
    const isOptional = typeof field === "object" && "optional" in field
    if (value === undefined && isOptional) continue
    if (value === undefined) return `${keyPath(path, key)} is missing`
    const problem = kindProblem(isOptional ? field.optional : field, value, keyPath(path, key))
    if (problem) return problem
  }
  for (const [key, field] of entries) {
    const value = object[key]
    if (value === undefined) continue
    const isOptional = typeof field === "object" && "optional" in field
    const problem = problemAt(isOptional ? field.optional : field, value, keyPath(path, key))
    if (problem) return problem
  }
  return null
}

/** A `kind`-discriminated object: a kind this frontend does not know is only checked to be a string. */
function variantProblem(variants: Record<string, AnyFields>, object: JsonObject, path: string): string | null {
  const kindField = { kind: "string" } as const
  const problem = fieldsProblem(kindField, object, path)
  if (problem) return problem
  const kind = object.kind as string
  return hasOwn(variants, kind) ? fieldsProblem(variants[kind], object, path) : null
}

// The version, read from the raw answer before its shape: a newer one names a frontend older than the factory.

function versionProblem(answer: unknown, knownVersion: number, label: string): string | null {
  const isObject = typeof answer === "object" && answer !== null && !Array.isArray(answer)
  const version = isObject ? (answer as JsonObject).version : undefined
  if (version === undefined) return null
  const isPositiveInteger = typeof version === "number" && Number.isInteger(version) && version >= 1
  if (!isPositiveInteger) return `${label}version ${JSON.stringify(version) ?? String(version)} is not a positive integer`
  if (version <= knownVersion) return null
  return `${label}answer version ${version}, this frontend knows ${knownVersion}: the frontend is older than the factory`
}

function answerVersionProblem(action: FactoryAnswerAction, value: unknown): string | null {
  const ownProblem = versionProblem(value, KNOWN_ANSWER_VERSIONS[action], "")
  if (ownProblem || action !== "waves.list") return ownProblem
  const brainstorm = typeof value === "object" && value !== null ? (value as JsonObject).brainstorm : undefined
  return versionProblem(brainstorm, KNOWN_ANSWER_VERSIONS["brainstorm.get"], "brainstorm ")
}

/** Checks a factory answer against the types this frontend knows; never throws. `waveListParts`: the `parts` a `waves.list` call named. */
export function parseFactoryAnswer<A extends FactoryAnswerAction>(action: A, value: unknown, waveListParts?: readonly WavesListPart[]): ParsedAnswer<FactoryAnswers[A]> {
  const spec = waveListParts === undefined ? ANSWER_SPECS[action] : waveListSpec(waveListParts)
  const problem = answerVersionProblem(action, value) ?? problemAt(spec, value, "")
  if (problem) return { ok: false, problem: `${action}: ${problem}` }
  return { ok: true, answer: value as FactoryAnswers[A] }
}
