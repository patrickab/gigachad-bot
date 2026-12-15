// The one parser of the factory answers `waves.list`, `brainstorm.get`, `plans.get` and `insights` (contract factory-answer-parser):
// an answer this frontend does not understand becomes one problem line instead of a render crash.
// - Checks the version first, then the shape: every key the published types (`agent-factory/answers`) reach, by kind only
//   (a literal union is its primitive kind, never membership); unknown keys are ignored, `unknown` values unchecked
// - The check tables are typed `Spec<T>` of the answer types: a key they miss, or one the committed snapshot adds, fails `types`
// - Brainstorm items are checked against `BrainstormFields` (lib/domain/brainstorm.ts): meta required, record fields optional
//   (an item written before a field existed lacks it), a present one checked by kind; never throws, whatever the value
// - `insights` is checked against the stand-in types of lib/domain/factoryInsights.ts until a factory release syncs them;
//   its `metrics` block (contract factory-insights-metrics) is checked when present, an older factory's answer lacks it
// - For the hooks that read these answers and their stored copies (useSessionWaves, useFactoryTasks, useBrainstorm,
//   AgentWindow) and the Factory sidebar's Analytics tab

import type {
  AgentLaunch, AgentRow, ArchitectView, BrainstormItem as FactoryBrainstormItem, OrchestratorView, PlanView, TreeRow, TypeTotal,
  Unknown, Usage, WaveView,
} from "agent-factory/answers"
import type { Brainstorm, BrainstormGraphNode } from "./brainstorm"
import type { FactoryPlan, FactoryWaveList } from "./factory"
import type { CostByKind, Distribution, InsightsAnswer, InsightsMetrics } from "./factoryInsights"

export type FactoryAnswerAction = "waves.list" | "brainstorm.get" | "plans.get" | "insights"
/** What each action's parser returns. */
export interface FactoryAnswers {
  "waves.list": FactoryWaveList; "brainstorm.get": Brainstorm; "plans.get": FactoryPlan; insights: InsightsAnswer
}
/** The answer version this frontend understands, per action. */
export const KNOWN_ANSWER_VERSIONS: Record<FactoryAnswerAction, number> = {
  "waves.list": 1, "brainstorm.get": 1, "plans.get": 1, insights: 1,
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
  },
}

const WAVE: Spec<WaveView> = {
  fields: {
    id: "string", repo: "string", tag: "string", plan: { nullable: "string" }, title: "string",
    request: { optional: "string" }, goal: { optional: "string" }, thinking: { optional: "string" },
    specifications: { optional: STRINGS }, branch: "string", target: "string", proof: { optional: "string" },
    origin: { nullable: "string" }, createdAt: "string", after: STRINGS, stackedOn: STRINGS, stage: "string", stages: STRINGS,
    reason: { nullable: "string" }, detail: { nullable: "string" }, running: "boolean", interrupted: "boolean", stuck: "boolean",
    attention: "boolean", waitingForSlot: { optional: "string" },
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
          round: "number", at: "string", sessionId: { nullable: "string" }, agent: AGENT_LAUNCH, verdict: "string", status: "string",
          findings: { array: { fields: { ...FINDING_FIELDS, severity: "string", unchanged: { optional: "boolean" } } } },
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
    feedback: {
      optional: {
        array: {
          fields: {
            kind: "string", what: "string", cost: { nullable: "string" }, suggestion: { nullable: "string" },
            task: { nullable: "string" }, wave: { nullable: "string" }, role: "string",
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
function itemFields<F extends Record<string, AnySpec>>(recordFields: F): typeof ITEM_META & OptionalFields<F> {
  const optionalEntries = Object.entries(recordFields).map(([key, spec]) => [key, { optional: spec }])
  return { ...ITEM_META, ...(Object.fromEntries(optionalEntries) as OptionalFields<F>) }
}
/** An older factory's node lacks `time` and `commit`, and its tokens the cache kinds (`BrainstormGraphNode`). */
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
          cacheShare: { nullable: "number" }, handle: "string",
        },
      },
    },
    time: { optional: { fields: { started: "string", ended: { nullable: "string" } } } },
    commit: { optional: { fields: { hash: "string", title: "string" } } },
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
        point: {
          fields: {
            seq: "number",
            items: {
              array: {
                fields: itemFields({
                  key: "string", kind: "string", state: "string", text: "string", file: "string", line: "number",
                  waveId: "string", wave: "string", task: "string", why: "string", ...FROM,
                }),
              },
            },
          },
        },
        feedback: {
          fields: {
            seq: "number",
            items: {
              array: {
                fields: itemFields({
                  kind: "string", what: "string", cost: "string", suggestion: "string", task: "string", wave: "string", ...FROM,
                }),
              },
            },
          },
        },
      },
    },
    graph: { fields: { nodes: { array: GRAPH_NODE }, roots: STRINGS } },
  },
}

/** `waves.list` as checked: its brainstorm's items narrowed like `brainstorm.get`'s. */
type CheckedWaveList = Omit<FactoryWaveList, "brainstorm"> & { brainstorm: Brainstorm | null }
const WAVE_LIST: Spec<CheckedWaveList> = {
  fields: {
    version: VERSION,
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
    brainstorm: { nullable: BRAINSTORM },
  },
}

const PLAN: Spec<FactoryPlan> = {
  fields: {
    version: VERSION,
    plan: "string",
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
    landed: { nullable: { fields: { target: "string", commit: "string", at: "string" } } },
    landingFailure: { nullable: { fields: { reason: "string", at: "string" } } },
    minorsWaves: STRINGS,
  },
}

const DISTRIBUTION: Spec<Distribution> = {
  fields: {
    n: "number", min: "number", q1: "number", median: "number", q3: "number", max: "number", low: "number", high: "number",
  },
}
const COST_BY_KIND: Spec<CostByKind> = {
  fields: { uncached: "number", cacheRead: "number", cacheWrite: "number", output: "number" },
}

const SHARE_OF_CHARS = { fields: { chars: "number", share: "number" } } as const
const INSIGHTS_METRICS: Spec<InsightsMetrics> = {
  fields: {
    coverage: { fields: { waves: "number", recorded: "number" } },
    context: {
      array: {
        fields: {
          role: "string",
          medians: { nullable: { fields: { uncached: "number", cacheRead: "number", output: "number" } } },
          cacheShare: { nullable: "number" },
          launch: {
            nullable: {
              fields: {
                agents: "number",
                parts: {
                  fields: {
                    systemPrompt: SHARE_OF_CHARS, brief: SHARE_OF_CHARS, map: SHARE_OF_CHARS, contracts: SHARE_OF_CHARS,
                    other: SHARE_OF_CHARS,
                  },
                },
              },
            },
          },
        },
      },
    },
    runtime: {
      nullable: {
        fields: {
          wallMs: "number",
          segments: { array: { fields: { segment: "string", ms: "number", share: "number" } } },
          gates: {
            array: {
              fields: {
                kind: "string", runs: "number", queueMs: "number", runMs: "number",
                steps: { array: { fields: { step: "string", ms: "number" } } },
              },
            },
          },
        },
      },
    },
    gateLanes: {
      array: {
        fields: {
          kind: "string", task: { nullable: "string" }, queued: { nullable: "string" }, started: "string",
          ended: { nullable: "string" }, passed: { nullable: "boolean" },
          steps: { array: { fields: { step: "string", ms: "number", passed: "boolean" } } },
        },
      },
    },
    toolInput: {
      array: {
        fields: {
          role: "string", inTokens: "number",
          tools: { array: { fields: { tool: "string", inTokens: "number", share: "number" } } },
        },
      },
    },
    overhead: {
      fields: {
        cost: { nullable: "number" }, costShare: { nullable: "number" }, output: { nullable: "number" },
        outputShare: { nullable: "number" }, firstTaskMs: { nullable: "number" }, firstTaskDistribution: { nullable: DISTRIBUTION },
      },
    },
    parallelism: {
      fields: {
        value: { nullable: "number" }, distribution: { nullable: DISTRIBUTION }, codersAverage: { nullable: "number" },
        codersPeak: { nullable: "number" },
      },
    },
    failedCalls: {
      fields: {
        source: "string",
        tools: {
          array: {
            fields: { tool: "string", total: "number", byRole: { array: { fields: { role: "string", count: "number" } } } },
          },
        },
      },
    },
    waiting: {
      array: {
        fields: {
          role: "string", waitingMs: { nullable: "number" }, wallMs: { nullable: "number" }, share: { nullable: "number" },
          top: { array: { fields: { id: "string", name: "string", waitingMs: "number", share: "number" } } },
        },
      },
    },
    errors: {
      fields: {
        total: "number",
        byKind: { array: { fields: { kind: "string", count: "number" } } },
        byProvider: { array: { fields: { provider: "string", count: "number" } } },
        rows: {
          array: {
            fields: {
              at: "string", agent: { nullable: "string" }, name: { nullable: "string" }, role: { nullable: "string" },
              model: "string", provider: "string", kind: "string", message: "string",
            },
          },
        },
      },
    },
    specifications: {
      array: {
        fields: {
          plan: "string", specification: "string", title: "string", wave: { nullable: "string" },
          requirements: { nullable: "number" }, textChars: { nullable: "number" }, estimate: { nullable: "string" },
          repoLines: { nullable: "number" },
          map: {
            nullable: {
              fields: { unexplored: "number", stale: "number", check: "number", current: "number", coverage: "number" },
            },
          },
          cost: { nullable: "number" }, durationMs: { nullable: "number" }, rounds: { nullable: "number" },
          tasks: { nullable: "number" },
        },
      },
    },
  },
}

// `version` is required here: the insights type declares it, unlike the older answers' optional one.
const INSIGHTS: Spec<InsightsAnswer> = {
  fields: {
    version: "number",
    scope: {
      byKind: {
        all: { kind: "string", waves: "number" },
        wave: { kind: "string", wave: "string", tag: "string", plan: "string" },
      },
    },
    at: "string",
    totals: {
      fields: {
        cost: { nullable: "number" }, costByKind: { nullable: COST_BY_KIND }, runtimeMs: "number", cacheShare: { nullable: "number" },
      },
    },
    perTask: {
      fields: {
        tasks: "number", durationMs: { nullable: "number" }, cost: { nullable: "number" },
        distributions: { fields: { durationMs: { nullable: DISTRIBUTION }, cost: { nullable: DISTRIBUTION } } },
      },
    },
    roles: {
      array: {
        fields: {
          role: "string", agents: "number",
          tokens: {
            nullable: {
              fields: {
                uncached: "number", cacheRead: "number", cacheWrite: "number",
                output: { fields: { total: "number", reasoning: "number", toolArguments: "number", text: "number" } },
              },
            },
          },
          cost: { nullable: "number" }, costByKind: { nullable: COST_BY_KIND }, wallMs: { nullable: "number" },
          medianWallMs: { nullable: "number" }, turns: "number", failedCalls: "number",
          distributions: {
            fields: { cost: { nullable: DISTRIBUTION }, wallMs: { nullable: DISTRIBUTION }, output: { nullable: DISTRIBUTION } },
          },
        },
      },
    },
    lanes: {
      array: {
        fields: {
          id: "string", role: "string", name: "string", started: "string", ended: { nullable: "string" },
          wallMs: { nullable: "number" },
        },
      },
    },
    outliers: {
      array: {
        fields: {
          metric: "string", role: "string", id: "string", name: "string", wave: "string", tag: "string", value: "number",
          median: "number",
        },
      },
    },
    trend: {
      array: {
        fields: {
          plan: "string", landedAt: "string", costPerTask: { nullable: "number" }, durationPerTaskMs: { nullable: "number" },
          cacheShare: { nullable: "number" }, roundsPerTask: { nullable: "number" },
        },
      },
    },
    unknownAgents: "number",
    metrics: { optional: INSIGHTS_METRICS },
  },
}

const ANSWER_SPECS: Record<FactoryAnswerAction, AnySpec> = {
  "waves.list": WAVE_LIST, "brainstorm.get": BRAINSTORM, "plans.get": PLAN, insights: INSIGHTS,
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

/** Checks a factory answer against the types this frontend knows; never throws. */
export function parseFactoryAnswer<A extends FactoryAnswerAction>(action: A, value: unknown): ParsedAnswer<FactoryAnswers[A]> {
  const problem = answerVersionProblem(action, value) ?? problemAt(ANSWER_SPECS[action], value, "")
  if (problem) return { ok: false, problem: `${action}: ${problem}` }
  return { ok: true, answer: value as FactoryAnswers[A] }
}
