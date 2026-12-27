// The real `insights` answer for all waves, as captured from the running factory (agent-factory 052051f) on 2026-12-15:
//   factory insights '{}' --json
// - Trimmed to a manageable size, values unchanged: the last 30 entries of tasks, trend, facts.uncovered, runtime.waves,
//   overhead.firstTask.waves, parallelism.waves and specifications; the first 5 outliers per role
// - `facts.covered` is empty in this capture, so runtime and errors are null: the views show "not recorded"
// - `probes` was added by hand to both answers (0 per role, null per tool): the factory did not count them yet
// - `folderWaits`, `machine`, `taskTimes` and `standstills` are the sample's in both answers: the factory added them after the capture
//
// Also: the real `insights` answer of wave structure/specification-60, as captured from the running factory (agent-factory 052051f)
// on 2026-12-15, untrimmed:
//   factory insights '{"wave":"388bddf9-0911-41f4-8015-9d23edcb7424"}' --json

import { ANSWER_SAMPLES } from "agent-factory/answer-samples"

const { folderWaits, machine, taskTimes, standstills } = ANSWER_SAMPLES.insights
const LATER_FIELDS = { folderWaits, machine, taskTimes, standstills }

export const CAPTURED_INSIGHTS_ALL: unknown = {
 ...LATER_FIELDS,
 "version": 1,
 "scope": {
  "kind": "all"
 },
 "at": "2026-12-15T14:29:36.477Z",
 "waves": 320,
 "estimated": "Estimated: tool argument and result tokens (tool_*_out_tokens, tool_*_in_tokens, output toolArguments and text) are characters divided by 4.",
 "totals": {
  "cost": 1960.1867284999998,
  "wallMs": 369443383,
  "tasks": 1187,
  "cacheShare": 0.9075190291581631
 },
 "tasks": [
  {
   "wave": "2a903438-fc15-495e-aa86-16f7a39d8227",
   "key": "docs",
   "title": "docs: name the recorded run facts",
   "durationMs": 198875,
   "cost": 0.4474198,
   "rounds": 4
  },
  {
   "wave": "2a903438-fc15-495e-aa86-16f7a39d8227",
   "key": "allplans",
   "title": "fix(stats): an \"all\" read of run facts includes every plan's spec inputs",
   "durationMs": 176015,
   "cost": 0.15864999999999999,
   "rounds": 1
  },
  {
   "wave": "2a903438-fc15-495e-aa86-16f7a39d8227",
   "key": "scouts",
   "title": "fix(stats): a wave task's scouts record their wave",
   "durationMs": 197362,
   "cost": 0.8849217999999999,
   "rounds": 1
  },
  {
   "wave": "10faee78-8a3f-49ad-8728-edc471d3c7cd",
   "key": "types",
   "title": "feat(stats): answer types of the new insights sections",
   "durationMs": 162650,
   "cost": 0.37624830000000004,
   "rounds": 2
  },
  {
   "wave": "10faee78-8a3f-49ad-8728-edc471d3c7cd",
   "key": "runtime",
   "title": "feat(stats): runtime breakdown of the insights per wave and over the scope",
   "durationMs": 175519,
   "cost": 0.58758,
   "rounds": 1
  },
  {
   "wave": "10faee78-8a3f-49ad-8728-edc471d3c7cd",
   "key": "roles",
   "title": "feat(stats): context cost, tool input share, overhead, parallelism and waiting share in the insights",
   "durationMs": 177391,
   "cost": 0.7263772,
   "rounds": 1
  },
  {
   "wave": "10faee78-8a3f-49ad-8728-edc471d3c7cd",
   "key": "errors",
   "title": "feat(stats): failed calls per tool and the provider error log in the insights",
   "durationMs": 64917,
   "cost": 0.3392546,
   "rounds": 1
  },
  {
   "wave": "10faee78-8a3f-49ad-8728-edc471d3c7cd",
   "key": "specs",
   "title": "feat(stats): specification inputs against their outcome in the insights",
   "durationMs": 113024,
   "cost": 0.6274182,
   "rounds": 1
  },
  {
   "wave": "10faee78-8a3f-49ad-8728-edc471d3c7cd",
   "key": "text",
   "title": "feat(views): text lines of the new insights sections",
   "durationMs": 173891,
   "cost": 0.6080328,
   "rounds": 2
  },
  {
   "wave": "10faee78-8a3f-49ad-8728-edc471d3c7cd",
   "key": "wire",
   "title": "feat(stats): the insights answer carries the new sections in JSON and text",
   "durationMs": 313199,
   "cost": 1.5421565999999998,
   "rounds": 2
  },
  {
   "wave": "576e114c-35c8-43f5-ada9-9f8ef386e767",
   "key": "fix",
   "title": "fix: resolve the conflict of master merged into plan-tree",
   "durationMs": 69646,
   "cost": 0.26704619999999996,
   "rounds": 2
  },
  {
   "wave": "7b852216-5559-4744-af38-0aafb6736646",
   "key": "minors",
   "title": "fix: the minor findings of plan plan-tree",
   "durationMs": 76429,
   "cost": 0.13633080000000003,
   "rounds": 1
  },
  {
   "wave": "064af963-f024-407f-9a2e-fb0e5f7a1cfe",
   "key": "minors",
   "title": "fix: the minor findings of plan insights-metrics",
   "durationMs": 141710,
   "cost": 0.2149017,
   "rounds": 2
  },
  {
   "wave": "cbc6356c-0d40-4edb-ad42-73136853f204",
   "key": "types",
   "title": "feat(pi): the insights parser checks the metrics block",
   "durationMs": 165474,
   "cost": 0.795876,
   "rounds": 1
  },
  {
   "wave": "cbc6356c-0d40-4edb-ad42-73136853f204",
   "key": "charts",
   "title": "feat(pi): a stacked bar chart for the Analytics tab",
   "durationMs": 100955,
   "cost": 0.4178108000000001,
   "rounds": 1
  },
  {
   "wave": "cbc6356c-0d40-4edb-ad42-73136853f204",
   "key": "blockers",
   "title": "feat(pi): the Analytics tab shows failed calls, waiting share and the error log",
   "durationMs": 157733,
   "cost": 0.5738806000000001,
   "rounds": 1
  },
  {
   "wave": "cbc6356c-0d40-4edb-ad42-73136853f204",
   "key": "runtime",
   "title": "feat(pi): the Analytics tab shows the runtime breakdown, gate lanes and effective parallelism",
   "durationMs": 230580,
   "cost": 0.8574386,
   "rounds": 1
  },
  {
   "wave": "cbc6356c-0d40-4edb-ad42-73136853f204",
   "key": "context",
   "title": "feat(pi): the Analytics tab shows context cost, tool input share and orchestration overhead",
   "durationMs": 194674,
   "cost": 0.5836354,
   "rounds": 1
  },
  {
   "wave": "cbc6356c-0d40-4edb-ad42-73136853f204",
   "key": "specs",
   "title": "feat(pi): the Analytics tab compares specifications against their outcome",
   "durationMs": 109427,
   "cost": 0.4302706,
   "rounds": 1
  },
  {
   "wave": "cbc6356c-0d40-4edb-ad42-73136853f204",
   "key": "wiring",
   "title": "feat(pi): the Analytics tab places the new metrics views",
   "durationMs": 180360,
   "cost": 0.6967208,
   "rounds": 1
  },
  {
   "wave": "18f2fe8c-5b35-4ffd-b24b-f3236ff1632f",
   "key": "minors",
   "title": "fix: the minor findings of plan insights-metrics",
   "durationMs": 119355,
   "cost": 0.1984976,
   "rounds": 1
  },
  {
   "wave": "2fd9a46b-168d-42bc-b052-303bccde939c",
   "key": "editor",
   "title": "feat(composer): replace the composer textarea with a CodeMirror markdown editor",
   "durationMs": 985994,
   "cost": 4.8770802,
   "rounds": 3
  },
  {
   "wave": "2fd9a46b-168d-42bc-b052-303bccde939c",
   "key": "math",
   "title": "feat(composer): live KaTeX preview of $ and $$ math",
   "durationMs": 150511,
   "cost": 0.42535520000000004,
   "rounds": 1
  },
  {
   "wave": "2fd9a46b-168d-42bc-b052-303bccde939c",
   "key": "editing",
   "title": "feat(composer): list continuation, bracket pairing, code fences and selection wrapping",
   "durationMs": 188577,
   "cost": 0.546153,
   "rounds": 1
  },
  {
   "wave": "2fd9a46b-168d-42bc-b052-303bccde939c",
   "key": "highlight",
   "title": "feat(composer): markdown highlighting and skill, command and mention tokens",
   "durationMs": 234602,
   "cost": 0.8408118000000001,
   "rounds": 1
  },
  {
   "wave": "2fd9a46b-168d-42bc-b052-303bccde939c",
   "key": "files",
   "title": "feat(genai-host): leave map pages and repomix output out of @ completion",
   "durationMs": 58654,
   "cost": 0.12681560000000003,
   "rounds": 1
  },
  {
   "wave": "2fd9a46b-168d-42bc-b052-303bccde939c",
   "key": "regressions",
   "title": "test(composer): cover paste, drafts, autocomplete, steering and focus of the CodeMirror composer",
   "durationMs": 465972,
   "cost": 4.090336999999999,
   "rounds": 2
  },
  {
   "wave": "2fd9a46b-168d-42bc-b052-303bccde939c",
   "key": "wiring",
   "title": "feat(composer): wire markdown editing, highlighting and live math into every composer",
   "durationMs": 395785,
   "cost": 2.1387500000000004,
   "rounds": 3
  },
  {
   "wave": "2fd9a46b-168d-42bc-b052-303bccde939c",
   "key": "regressions2",
   "title": "test(composer): cover paste, drafts, autocomplete, steering and focus of the CodeMirror composer",
   "durationMs": 166314,
   "cost": 0.557739,
   "rounds": 1
  },
  {
   "wave": "d67ca6b1-9f15-4eed-ab8a-81922b5b9a0b",
   "key": "minors",
   "title": "fix: the minor findings of plan composer-editor",
   "durationMs": 114441,
   "cost": 0.1743869,
   "rounds": 1
  }
 ],
 "roles": {
  "coder": {
   "agents": 1070,
   "input": {
    "total": 1191401578,
    "cacheRead": 1093456821,
    "cacheWrite": 97905049,
    "uncached": 39708
   },
   "output": {
    "total": 11883523,
    "reasoning": 4181462,
    "toolArguments": 3471895,
    "text": 4230166
   },
   "tokensByKind": {
    "uncached": 39708,
    "cacheRead": 1093456821,
    "cacheWrite": 97905049,
    "output": 11883523,
    "reasoning": 4181462
   },
   "cost": 888.6772711999996,
   "wallMs": {
    "sum": 152789981,
    "median": 70102.5
   },
   "turns": 16088,
   "failedCalls": 326, "probes": 0,
   "box": {
    "cost": {
     "min": 0.0192656,
     "q1": 0.12822825000000002,
     "median": 0.3771957,
     "q3": 0.8273529000000001,
     "max": 28.021811399999994,
     "n": 1070
    },
    "wallMs": {
     "min": 2271,
     "q1": 26200.5,
     "median": 70102.5,
     "q3": 152867.25,
     "max": 7436760,
     "n": 1070
    },
    "output": {
     "min": 65,
     "q1": 1981.25,
     "median": 5519.5,
     "q3": 12021.25,
     "max": 729612,
     "n": 1070
    }
   },
   "outliers": [
    {
     "metric": "wallMs",
     "agent": "coder:6e600c6f-ba9a-4f64-bede-b5bfce503214",
     "wave": "b47a2622-7454-48aa-bcdf-b3f9e37c5ec9",
     "tag": "stages/1",
     "value": 423407,
     "roleMedian": 70102.5,
     "threshold": 342867.375
    },
    {
     "metric": "wallMs",
     "agent": "coder:6ea3b07f-6246-4768-b36f-9d36d1accc3c",
     "wave": "c09e2178-c34f-4455-aef6-7feec1f4c8e9",
     "tag": "advisor/2",
     "value": 410888,
     "roleMedian": 70102.5,
     "threshold": 342867.375
    },
    {
     "metric": "wallMs",
     "agent": "coder:bc3382f6-6ec5-4226-be55-fd0a21c019a9",
     "wave": "c09e2178-c34f-4455-aef6-7feec1f4c8e9",
     "tag": "advisor/2",
     "value": 399384,
     "roleMedian": 70102.5,
     "threshold": 342867.375
    },
    {
     "metric": "wallMs",
     "agent": "coder:3c46bb04-9637-46a4-a988-aba29c249749",
     "wave": "dae531cd-979b-46f6-ba90-1d4fa16f89b0",
     "tag": "session/1",
     "value": 521999,
     "roleMedian": 70102.5,
     "threshold": 342867.375
    },
    {
     "metric": "wallMs",
     "agent": "coder:983f9515-02ce-49a2-b94e-ab027f0ef535",
     "wave": "d9d3653d-22b9-4291-9a5e-48c7273b028d",
     "tag": "tool/1",
     "value": 501863,
     "roleMedian": 70102.5,
     "threshold": 342867.375
    }
   ]
  },
  "reviewer": {
   "agents": 306,
   "input": {
    "total": 244480856,
    "cacheRead": 202535240,
    "cacheWrite": 41933252,
    "uncached": 12364
   },
   "output": {
    "total": 1189823,
    "reasoning": 461543,
    "toolArguments": 233062,
    "text": 495218
   },
   "tokensByKind": {
    "uncached": 12364,
    "cacheRead": 202535240,
    "cacheWrite": 41933252,
    "output": 1189823,
    "reasoning": 461543
   },
   "cost": 298.57067799999993,
   "wallMs": {
    "sum": 20200936,
    "median": 35880
   },
   "turns": 4654,
   "failedCalls": 26, "probes": 0,
   "box": {
    "cost": {
     "min": 0.09520379999999999,
     "q1": 0.30751865,
     "median": 0.6104346,
     "q3": 1.0812357,
     "max": 14.1118184,
     "n": 306
    },
    "wallMs": {
     "min": 0,
     "q1": 19928.75,
     "median": 35880,
     "q3": 76410.75,
     "max": 568578,
     "n": 306
    },
    "output": {
     "min": 107,
     "q1": 866.75,
     "median": 1837,
     "q3": 4402.25,
     "max": 38981,
     "n": 306
    }
   },
   "outliers": [
    {
     "metric": "wallMs",
     "agent": "reviewer:c09e2178-c34f-4455-aef6-7feec1f4c8e9",
     "wave": "c09e2178-c34f-4455-aef6-7feec1f4c8e9",
     "tag": "advisor/2",
     "value": 257242,
     "roleMedian": 35880,
     "threshold": 161133.75
    },
    {
     "metric": "wallMs",
     "agent": "reviewer:8e48b57e-c580-4ca3-86e3-da80e0c8a414",
     "wave": "8e48b57e-c580-4ca3-86e3-da80e0c8a414",
     "tag": "calm/hub-split",
     "value": 213018,
     "roleMedian": 35880,
     "threshold": 161133.75
    },
    {
     "metric": "wallMs",
     "agent": "reviewer:1d9e7d20-0309-40c8-8a50-01ca8a4f53ef",
     "wave": "1d9e7d20-0309-40c8-8a50-01ca8a4f53ef",
     "tag": "plan-card/specification-14",
     "value": 167616,
     "roleMedian": 35880,
     "threshold": 161133.75
    },
    {
     "metric": "wallMs",
     "agent": "reviewer:bb09e529-cb18-4e10-b112-ef0ca78717bf",
     "wave": "bb09e529-cb18-4e10-b112-ef0ca78717bf",
     "tag": "tidy/specification-16",
     "value": 172986,
     "roleMedian": 35880,
     "threshold": 161133.75
    },
    {
     "metric": "wallMs",
     "agent": "reviewer:ebfd182d-d631-4bcb-8d20-e937aa53644d",
     "wave": "ebfd182d-d631-4bcb-8d20-e937aa53644d",
     "tag": "lean-2/specification-21",
     "value": 264333,
     "roleMedian": 35880,
     "threshold": 161133.75
    }
   ]
  },
  "scout": {
   "agents": 41,
   "input": {
    "total": 56822122,
    "cacheRead": 54201064,
    "cacheWrite": 2619554,
    "uncached": 1504
   },
   "output": {
    "total": 499431,
    "reasoning": 44361,
    "toolArguments": 114397,
    "text": 340673
   },
   "tokensByKind": {
    "uncached": 1504,
    "cacheRead": 54201064,
    "cacheWrite": 2619554,
    "output": 499431,
    "reasoning": 44361
   },
   "cost": 18.2672129,
   "wallMs": {
    "sum": 3609712,
    "median": 48057
   },
   "turns": 710,
   "failedCalls": 102, "probes": 0,
   "box": {
    "cost": {
     "min": 0.1219947,
     "q1": 0.1912695,
     "median": 0.23687970000000003,
     "q3": 0.358811,
     "max": 3.6047770999999997,
     "n": 41
    },
    "wallMs": {
     "min": 29122,
     "q1": 39456,
     "median": 48057,
     "q3": 79226,
     "max": 525769,
     "n": 41
    },
    "output": {
     "min": 3880,
     "q1": 5315,
     "median": 6697,
     "q3": 10125,
     "max": 79854,
     "n": 41
    }
   },
   "outliers": [
    {
     "metric": "wallMs",
     "agent": "scout:673cb798-e6de-483e-848e-3e35245ae9cf",
     "wave": "6850fa08-607b-47c3-b425-0e86594fc745",
     "tag": "lean-2/specification-23",
     "value": 312469,
     "roleMedian": 48057,
     "threshold": 138881
    },
    {
     "metric": "wallMs",
     "agent": "scout:3d1ef5cc-5fa6-44a8-ad4c-c866d32785f7",
     "wave": "6850fa08-607b-47c3-b425-0e86594fc745",
     "tag": "lean-2/specification-23",
     "value": 525769,
     "roleMedian": 48057,
     "threshold": 138881
    },
    {
     "metric": "wallMs",
     "agent": "scout:bbda2e59-fada-4e73-9518-98108a0e461d",
     "wave": "2bd11e0f-2121-4b6e-a44d-9091d875e05b",
     "tag": "lean-3/specification-27",
     "value": 295872,
     "roleMedian": 48057,
     "threshold": 138881
    },
    {
     "metric": "wallMs",
     "agent": "scout:35d35cf9-c9d8-4e3d-8069-e5e2f072533a",
     "wave": "b13b691e-e445-49b5-807c-6072791765ec",
     "tag": "lean-3/specification-29",
     "value": 213666,
     "roleMedian": 48057,
     "threshold": 138881
    },
    {
     "metric": "wallMs",
     "agent": "scout:895f7dc9-8e75-4477-9502-20ba54623199",
     "wave": "b13b691e-e445-49b5-807c-6072791765ec",
     "tag": "lean-3/specification-29",
     "value": 259860,
     "roleMedian": 48057,
     "threshold": 138881
    }
   ]
  },
  "orchestrator": {
   "agents": 213,
   "input": {
    "total": 701388536,
    "cacheRead": 642122897,
    "cacheWrite": 59251543,
    "uncached": 14096
   },
   "output": {
    "total": 8279433,
    "reasoning": 4666587,
    "toolArguments": 1875080,
    "text": 1737766
   },
   "tokensByKind": {
    "uncached": 14096,
    "cacheRead": 642122897,
    "cacheWrite": 59251543,
    "output": 8279433,
    "reasoning": 4666587
   },
   "cost": 716.5219104000004,
   "wallMs": {
    "sum": 86226603,
    "median": 327184
   },
   "turns": 6467,
   "failedCalls": 211, "probes": 0,
   "box": {
    "cost": {
     "min": 0.1408366,
     "q1": 1.2965939999999998,
     "median": 2.1795756,
     "q3": 4.2031296,
     "max": 42.21222860000001,
     "n": 213
    },
    "wallMs": {
     "min": 4808,
     "q1": 183300,
     "median": 327184,
     "q3": 542092,
     "max": 2852128,
     "n": 213
    },
    "output": {
     "min": 151,
     "q1": 17532,
     "median": 32142,
     "q3": 50653,
     "max": 290784,
     "n": 213
    }
   },
   "outliers": [
    {
     "metric": "wallMs",
     "agent": "orchestrator:f7ec0214-d2b5-438e-b347-107ee1afcf35",
     "wave": "f7ec0214-d2b5-438e-b347-107ee1afcf35",
     "tag": "repo-map/repository-map",
     "value": 1212432,
     "roleMedian": 327184,
     "threshold": 1080280
    },
    {
     "metric": "wallMs",
     "agent": "orchestrator:f369bba6-a809-495f-97f3-79cc37e930e5",
     "wave": "f369bba6-a809-495f-97f3-79cc37e930e5",
     "tag": "open-points/fixes",
     "value": 1105774,
     "roleMedian": 327184,
     "threshold": 1080280
    },
    {
     "metric": "wallMs",
     "agent": "orchestrator:c36b1dd9-d75d-4d82-af7e-81f41b1ae90e",
     "wave": "c36b1dd9-d75d-4d82-af7e-81f41b1ae90e",
     "tag": "views/data",
     "value": 1594756,
     "roleMedian": 327184,
     "threshold": 1080280
    },
    {
     "metric": "wallMs",
     "agent": "orchestrator:9ec0caca-5704-4c74-9249-070a87b779cc",
     "wave": "9ec0caca-5704-4c74-9249-070a87b779cc",
     "tag": "stack/tasks",
     "value": 1217991,
     "roleMedian": 327184,
     "threshold": 1080280
    },
    {
     "metric": "wallMs",
     "agent": "orchestrator:e5393904-2710-423c-8798-19723ad57e59",
     "wave": "e5393904-2710-423c-8798-19723ad57e59",
     "tag": "stack/waves",
     "value": 1083820,
     "roleMedian": 327184,
     "threshold": 1080280
    }
   ]
  },
  "documenter": {
   "agents": 92,
   "input": {
    "total": 48426500,
    "cacheRead": 42813181,
    "cacheWrite": 5611217,
    "uncached": 2102
   },
   "output": {
    "total": 459264,
    "reasoning": 79358,
    "toolArguments": 170313,
    "text": 209593
   },
   "tokensByKind": {
    "uncached": 2102,
    "cacheRead": 42813181,
    "cacheWrite": 5611217,
    "output": 459264,
    "reasoning": 79358
   },
   "cost": 38.14965599999999,
   "wallMs": {
    "sum": 5115079,
    "median": 43162
   },
   "turns": 908,
   "failedCalls": 23, "probes": 0,
   "box": {
    "cost": {
     "min": 0.0521658,
     "q1": 0.1231516,
     "median": 0.21842015,
     "q3": 0.45592949999999993,
     "max": 3.3208163999999996,
     "n": 92
    },
    "wallMs": {
     "min": 9604,
     "q1": 20709.25,
     "median": 43162,
     "q3": 73134,
     "max": 230428,
     "n": 92
    },
    "output": {
     "min": 743,
     "q1": 2005.75,
     "median": 3377.5,
     "q3": 6831,
     "max": 25662,
     "n": 92
    }
   },
   "outliers": [
    {
     "metric": "wallMs",
     "agent": "documenter:a412aa76-6eff-45bd-ad02-b8a48b42bdbb",
     "wave": "b13b691e-e445-49b5-807c-6072791765ec",
     "tag": "lean-3/specification-29",
     "value": 208845,
     "roleMedian": 43162,
     "threshold": 151771.125
    },
    {
     "metric": "wallMs",
     "agent": "documenter:80affeb3-6a09-47a8-962d-80b84c4501fc",
     "wave": "b575d98e-cce4-4ed9-a5b2-ee89ee70a633",
     "tag": "lean-5/specification-52",
     "value": 198995,
     "roleMedian": 43162,
     "threshold": 151771.125
    },
    {
     "metric": "wallMs",
     "agent": "documenter:2cd812d4-b44b-4e8f-9ca0-34c4b71cb685",
     "wave": "e4794185-0270-4740-8340-60d1435c4bc7",
     "tag": "tree-sitter/specification-13",
     "value": 188209,
     "roleMedian": 43162,
     "threshold": 151771.125
    },
    {
     "metric": "wallMs",
     "agent": "documenter:d5fd2d90-21f9-45b9-be06-aa08b7703f89",
     "wave": "b19ae40f-dcd4-48ad-a9da-d0c6822d0164",
     "tag": "tree-sitter/specification-16",
     "value": 230428,
     "roleMedian": 43162,
     "threshold": 151771.125
    },
    {
     "metric": "output",
     "agent": "documenter:a412aa76-6eff-45bd-ad02-b8a48b42bdbb",
     "wave": "b13b691e-e445-49b5-807c-6072791765ec",
     "tag": "lean-3/specification-29",
     "value": 18249,
     "roleMedian": 3377.5,
     "threshold": 14068.875
    }
   ]
  }
 },
 "taskBox": {
  "durationMs": {
   "min": 0,
   "q1": 60241.5,
   "median": 123470,
   "q3": 247458,
   "max": 7493536,
   "n": 1187
  },
  "cost": {
   "min": 0.0192656,
   "q1": 0.127061325,
   "median": 0.36914345,
   "q3": 0.7958734000000001,
   "max": 28.021811399999994,
   "n": 1162
  }
 },
 "lanes": null,
 "trend": [
  {
   "plan": "agent-factory/structure",
   "landedAt": "2026-12-11T09:46:24.598Z",
   "tasks": 35,
   "costPerTask": 1.5703928971428567,
   "durationPerTask": 207437.94285714286,
   "cacheShare": 0.9293129529778068,
   "roundsPerTask": 1.0285714285714285
  },
  {
   "plan": "agent-factory/drop",
   "landedAt": "2026-12-11T15:46:45.261Z",
   "tasks": 9,
   "costPerTask": 2.514186955555556,
   "durationPerTask": 283600,
   "cacheShare": 0.9535782750266683,
   "roundsPerTask": 1.2222222222222223
  },
  {
   "plan": "agent-factory/tolerant",
   "landedAt": "2026-12-11T19:58:48.807Z",
   "tasks": 3,
   "costPerTask": 0.6943512666666667,
   "durationPerTask": 81390,
   "cacheShare": 0.848468739514174,
   "roundsPerTask": 1
  },
  {
   "plan": "gigachad-bot/tolerant",
   "landedAt": "2026-12-11T20:16:13.622Z",
   "tasks": 4,
   "costPerTask": 1.3224852249999999,
   "durationPerTask": 174600,
   "cacheShare": 0.9275877142367559,
   "roundsPerTask": 1.25
  },
  {
   "plan": "gigachad-bot/pi-schema",
   "landedAt": "2026-12-11T23:37:37.311Z",
   "tasks": 4,
   "costPerTask": 1.1668059,
   "durationPerTask": 183648,
   "cacheShare": 0.9101844219270856,
   "roundsPerTask": 1.5
  },
  {
   "plan": "agent-factory/pi-schema",
   "landedAt": "2026-12-11T23:44:10.105Z",
   "tasks": 4,
   "costPerTask": 2.9714782500000005,
   "durationPerTask": 357672.5,
   "cacheShare": 0.9456551607129319,
   "roundsPerTask": 1.25
  },
  {
   "plan": "agent-factory-dev/friction",
   "landedAt": "2026-12-12T10:43:44.350Z",
   "tasks": 48,
   "costPerTask": 0.5096783166666664,
   "durationPerTask": 238345.83333333334,
   "cacheShare": 0.8940556224629449,
   "roundsPerTask": 1.1875
  },
  {
   "plan": "agent-factory-dev/shape",
   "landedAt": "2026-12-12T10:43:44.352Z",
   "tasks": 42,
   "costPerTask": 1.7407797142857149,
   "durationPerTask": 262420.0714285714,
   "cacheShare": 0.9316611588015606,
   "roundsPerTask": 1.119047619047619
  },
  {
   "plan": "repo-map/file-notes",
   "landedAt": "2026-12-12T16:17:51.007Z",
   "tasks": 32,
   "costPerTask": 1.7353569249999998,
   "durationPerTask": 171116.78125,
   "cacheShare": 0.9104068429185549,
   "roundsPerTask": 1.0625
  },
  {
   "plan": "agent-factory/file-notes",
   "landedAt": "2026-12-12T16:45:44.339Z",
   "tasks": 10,
   "costPerTask": 1.5694324,
   "durationPerTask": 255264.1,
   "cacheShare": 0.8994792886449321,
   "roundsPerTask": 1.4
  },
  {
   "plan": "repo-map/viewer-all",
   "landedAt": "2026-12-12T18:28:29.734Z",
   "tasks": 6,
   "costPerTask": 2.1563847999999997,
   "durationPerTask": 198284.33333333334,
   "cacheShare": 0.8963787562381109,
   "roundsPerTask": 1.1666666666666667
  },
  {
   "plan": "map-populate/map-populate",
   "landedAt": "2026-12-12T22:34:39.918Z",
   "tasks": 9,
   "costPerTask": 1.2755445000000003,
   "durationPerTask": 110799.22222222222,
   "cacheShare": 0.8216202417450896,
   "roundsPerTask": 1
  },
  {
   "plan": "repo-map/map-views",
   "landedAt": "2026-12-13T00:48:06.063Z",
   "tasks": 19,
   "costPerTask": 2.153056073684211,
   "durationPerTask": 183525.1052631579,
   "cacheShare": 0.6786138640966489,
   "roundsPerTask": 1.1578947368421053
  },
  {
   "plan": "map-populate/map-views",
   "landedAt": "2026-12-13T01:17:58.334Z",
   "tasks": 10,
   "costPerTask": 2.29598144,
   "durationPerTask": 172793.2,
   "cacheShare": 0.6673773302817281,
   "roundsPerTask": 1
  },
  {
   "plan": "agent-factory/map-views",
   "landedAt": "2026-12-13T01:20:16.429Z",
   "tasks": 6,
   "costPerTask": 4.931458400000001,
   "durationPerTask": 446307,
   "cacheShare": 0.7262106071029585,
   "roundsPerTask": 1.6666666666666667
  },
  {
   "plan": "gigachad-bot/brainstorm-docs",
   "landedAt": "2026-12-13T02:05:42.995Z",
   "tasks": 4,
   "costPerTask": 5.071703599999999,
   "durationPerTask": 456123,
   "cacheShare": 0.6072503262506768,
   "roundsPerTask": 1.75
  },
  {
   "plan": "repo-map/tree-sitter",
   "landedAt": "2026-12-13T17:06:23.240Z",
   "tasks": 14,
   "costPerTask": 13.992309542857143,
   "durationPerTask": 1297704.642857143,
   "cacheShare": 0.6469485107472498,
   "roundsPerTask": 1.2857142857142858
  },
  {
   "plan": "agent-factory/tree-sitter",
   "landedAt": "2026-12-13T17:51:17.119Z",
   "tasks": 5,
   "costPerTask": 3.1345591,
   "durationPerTask": 354586.8,
   "cacheShare": 0.8229406058045322,
   "roundsPerTask": 2.2
  },
  {
   "plan": "agent-factory/orchestration",
   "landedAt": "2026-12-13T18:03:31.667Z",
   "tasks": 11,
   "costPerTask": 4.3886775363636366,
   "durationPerTask": 458712.8181818182,
   "cacheShare": 0.7656171436425376,
   "roundsPerTask": 2.8181818181818183
  },
  {
   "plan": "repo-map/map-pages",
   "landedAt": "2026-12-13T20:02:29.751Z",
   "tasks": 10,
   "costPerTask": 3.0271155900000006,
   "durationPerTask": 630886.8,
   "cacheShare": 0.8334177012087128,
   "roundsPerTask": 1.3
  },
  {
   "plan": "agent-factory/fan-out",
   "landedAt": "2026-12-13T22:59:32.158Z",
   "tasks": 7,
   "costPerTask": 1.7133004428571421,
   "durationPerTask": 345860,
   "cacheShare": 0.9085294579227278,
   "roundsPerTask": 1.2857142857142858
  },
  {
   "plan": "agent-factory/analytics",
   "landedAt": "2026-12-14T00:07:36.976Z",
   "tasks": 11,
   "costPerTask": 2.2094188454545454,
   "durationPerTask": 242643,
   "cacheShare": 0.8716234643232533,
   "roundsPerTask": 2.1818181818181817
  },
  {
   "plan": "gigachad-bot/analytics",
   "landedAt": "2026-12-14T00:45:17.788Z",
   "tasks": 8,
   "costPerTask": 2.5037454875000003,
   "durationPerTask": 339023.75,
   "cacheShare": 0.9424248735005634,
   "roundsPerTask": 1.75
  },
  {
   "plan": "agent-factory/plan-tree",
   "landedAt": "2026-12-14T23:07:12.831Z",
   "tasks": 3,
   "costPerTask": 1.9250197999999996,
   "durationPerTask": 264438,
   "cacheShare": 0.9282888574258541,
   "roundsPerTask": 2
  },
  {
   "plan": "gigachad-bot/insights",
   "landedAt": "2026-12-14T23:18:40.361Z",
   "tasks": 7,
   "costPerTask": 1.3707357571428567,
   "durationPerTask": 147010.57142857142,
   "cacheShare": 0.8729300612918031,
   "roundsPerTask": 1
  },
  {
   "plan": "agent-factory/insights",
   "landedAt": "2026-12-14T23:20:50.971Z",
   "tasks": 4,
   "costPerTask": 2.0363621500000004,
   "durationPerTask": 193918,
   "cacheShare": 0.9221310408327988,
   "roundsPerTask": 1.75
  },
  {
   "plan": "gigachad-bot/plan-tree",
   "landedAt": "2026-12-14T23:32:20.703Z",
   "tasks": 5,
   "costPerTask": 2.6060370399999995,
   "durationPerTask": 268319.2,
   "cacheShare": 0.8796819706820131,
   "roundsPerTask": 1.4
  },
  {
   "plan": "agent-factory/insights-metrics",
   "landedAt": "2026-12-15T00:06:22.746Z",
   "tasks": 17,
   "costPerTask": 1.8548418117647059,
   "durationPerTask": 235280.76470588235,
   "cacheShare": 0.911284685815937,
   "roundsPerTask": 1.8235294117647058
  },
  {
   "plan": "gigachad-bot/insights-metrics",
   "landedAt": "2026-12-15T00:23:25.356Z",
   "tasks": 8,
   "costPerTask": 1.229594825,
   "durationPerTask": 157319.75,
   "cacheShare": 0.8803931004766458,
   "roundsPerTask": 1
  },
  {
   "plan": "gigachad-bot/composer-editor",
   "landedAt": "2026-12-15T01:06:07.031Z",
   "tasks": 8,
   "costPerTask": 3.0981658375000007,
   "durationPerTask": 286859.75,
   "cacheShare": 0.9158560678828822,
   "roundsPerTask": 1.5
  }
 ],
 "facts": {
  "covered": [],
  "uncovered": [
   "b19ae40f-dcd4-48ad-a9da-d0c6822d0164",
   "aadb1824-90af-4ca1-bcf4-aee0c0f7625b",
   "242bb961-1bb3-4471-baaf-459cbeb1fe10",
   "8e46ce11-084b-4743-a857-c7182100e930",
   "4480178c-450b-4a53-9bf5-bbf96a73e09e",
   "888490c9-9c0b-4c43-a99f-2cb77178e9f4",
   "1350b779-050c-4ee1-b459-b8bc3e48fd61",
   "a95cdbb6-e9c3-4f9b-832e-09ee22471549",
   "d52cb007-858d-4fc1-8bb0-4cf4ccb4d47f",
   "77d449a3-b142-4ef4-901e-ece50a4834fb",
   "87b54e8a-a127-4478-b4f9-11eb972569fc",
   "a4657d2b-4e6e-4527-b6f4-7e218b177ef5",
   "06896cbf-a5be-4ea5-91a7-88597b21ea5c",
   "852c1359-fd1d-4950-93e7-5f3470c65f13",
   "281afb30-d6bc-4061-8ad8-e5b26315b73a",
   "682edbc7-8860-4e2e-8638-94152afba3c2",
   "ff35b763-cda3-4dd9-96e1-90bae187e4ea",
   "54a7c6bb-851c-4a17-81c0-3845ef1c2f25",
   "70d02eb3-7e41-4ce1-b3ca-0721a3c255b2",
   "9cfe12e3-cba6-4fc7-b647-2385ce3c3236",
   "73ad8eed-d1da-4377-8440-4e876857e578",
   "2a903438-fc15-495e-aa86-16f7a39d8227",
   "10faee78-8a3f-49ad-8728-edc471d3c7cd",
   "576e114c-35c8-43f5-ada9-9f8ef386e767",
   "7b852216-5559-4744-af38-0aafb6736646",
   "064af963-f024-407f-9a2e-fb0e5f7a1cfe",
   "cbc6356c-0d40-4edb-ad42-73136853f204",
   "18f2fe8c-5b35-4ffd-b24b-f3236ff1632f",
   "2fd9a46b-168d-42bc-b052-303bccde939c",
   "d67ca6b1-9f15-4eed-ab8a-81922b5b9a0b"
  ]
 },
 "context": {
  "coder": {
   "tokens": {
    "uncached": 39708,
    "cacheRead": 1093456821,
    "output": 11883523
   },
   "medianPerAgent": {
    "uncached": 24,
    "cacheRead": 380934.5,
    "output": 5519.5
   },
   "cacheShare": 0.9177903078117293,
   "launch": null
  },
  "reviewer": {
   "tokens": {
    "uncached": 12364,
    "cacheRead": 202535240,
    "output": 1189823
   },
   "medianPerAgent": {
    "uncached": 30,
    "cacheRead": 307348.5,
    "output": 1837
   },
   "cacheShare": 0.8284298546467785,
   "launch": null
  },
  "scout": {
   "tokens": {
    "uncached": 1504,
    "cacheRead": 54201064,
    "output": 499431
   },
   "medianPerAgent": {
    "uncached": 22,
    "cacheRead": 226969,
    "output": 6697
   },
   "cacheShare": 0.9538725780075584,
   "launch": null
  },
  "orchestrator": {
   "tokens": {
    "uncached": 14096,
    "cacheRead": 642122897,
    "output": 8279433
   },
   "medianPerAgent": {
    "uncached": 62,
    "cacheRead": 2397402,
    "output": 32142
   },
   "cacheShare": 0.9155024127739664,
   "launch": null
  },
  "documenter": {
   "tokens": {
    "uncached": 2102,
    "cacheRead": 42813181,
    "output": 459264
   },
   "medianPerAgent": {
    "uncached": 16,
    "cacheRead": 244945,
    "output": 3377.5
   },
   "cacheShare": 0.8840858001300941,
   "launch": null
  }
 },
 "runtime": {
  "waves": [
   {
    "wave": "b19ae40f-dcd4-48ad-a9da-d0c6822d0164",
    "tag": "tree-sitter/specification-16",
    "breakdown": null
   },
   {
    "wave": "aadb1824-90af-4ca1-bcf4-aee0c0f7625b",
    "tag": "tree-sitter/minors",
    "breakdown": null
   },
   {
    "wave": "242bb961-1bb3-4471-baaf-459cbeb1fe10",
    "tag": "orchestration/fix-1",
    "breakdown": null
   },
   {
    "wave": "8e46ce11-084b-4743-a857-c7182100e930",
    "tag": "orchestration/minors",
    "breakdown": null
   },
   {
    "wave": "4480178c-450b-4a53-9bf5-bbf96a73e09e",
    "tag": "map-pages/specification-19",
    "breakdown": null
   },
   {
    "wave": "888490c9-9c0b-4c43-a99f-2cb77178e9f4",
    "tag": "map-pages/minors",
    "breakdown": null
   },
   {
    "wave": "1350b779-050c-4ee1-b459-b8bc3e48fd61",
    "tag": "fan-out/specification-20",
    "breakdown": null
   },
   {
    "wave": "a95cdbb6-e9c3-4f9b-832e-09ee22471549",
    "tag": "fan-out/specification-21",
    "breakdown": null
   },
   {
    "wave": "d52cb007-858d-4fc1-8bb0-4cf4ccb4d47f",
    "tag": "fan-out/minors",
    "breakdown": null
   },
   {
    "wave": "77d449a3-b142-4ef4-901e-ece50a4834fb",
    "tag": "analytics/specification-22",
    "breakdown": null
   },
   {
    "wave": "87b54e8a-a127-4478-b4f9-11eb972569fc",
    "tag": "analytics/minors",
    "breakdown": null
   },
   {
    "wave": "a4657d2b-4e6e-4527-b6f4-7e218b177ef5",
    "tag": "analytics/specification-23",
    "breakdown": null
   },
   {
    "wave": "06896cbf-a5be-4ea5-91a7-88597b21ea5c",
    "tag": "analytics/minors",
    "breakdown": null
   },
   {
    "wave": "852c1359-fd1d-4950-93e7-5f3470c65f13",
    "tag": "plan-tree/specification-24",
    "breakdown": null
   },
   {
    "wave": "281afb30-d6bc-4061-8ad8-e5b26315b73a",
    "tag": "plan-tree/minors",
    "breakdown": null
   },
   {
    "wave": "682edbc7-8860-4e2e-8638-94152afba3c2",
    "tag": "insights/specification-26",
    "breakdown": null
   },
   {
    "wave": "ff35b763-cda3-4dd9-96e1-90bae187e4ea",
    "tag": "plan-tree/fix-1",
    "breakdown": null
   },
   {
    "wave": "54a7c6bb-851c-4a17-81c0-3845ef1c2f25",
    "tag": "insights/specification-27",
    "breakdown": null
   },
   {
    "wave": "70d02eb3-7e41-4ce1-b3ca-0721a3c255b2",
    "tag": "plan-tree/specification-25",
    "breakdown": null
   },
   {
    "wave": "9cfe12e3-cba6-4fc7-b647-2385ce3c3236",
    "tag": "insights/minors",
    "breakdown": null
   },
   {
    "wave": "73ad8eed-d1da-4377-8440-4e876857e578",
    "tag": "insights/minors",
    "breakdown": null
   },
   {
    "wave": "2a903438-fc15-495e-aa86-16f7a39d8227",
    "tag": "insights-metrics/specification-30",
    "breakdown": null
   },
   {
    "wave": "10faee78-8a3f-49ad-8728-edc471d3c7cd",
    "tag": "insights-metrics/specification-28",
    "breakdown": null
   },
   {
    "wave": "576e114c-35c8-43f5-ada9-9f8ef386e767",
    "tag": "plan-tree/fix-1",
    "breakdown": null
   },
   {
    "wave": "7b852216-5559-4744-af38-0aafb6736646",
    "tag": "plan-tree/minors",
    "breakdown": null
   },
   {
    "wave": "064af963-f024-407f-9a2e-fb0e5f7a1cfe",
    "tag": "insights-metrics/minors",
    "breakdown": null
   },
   {
    "wave": "cbc6356c-0d40-4edb-ad42-73136853f204",
    "tag": "insights-metrics/specification-29",
    "breakdown": null
   },
   {
    "wave": "18f2fe8c-5b35-4ffd-b24b-f3236ff1632f",
    "tag": "insights-metrics/minors",
    "breakdown": null
   },
   {
    "wave": "2fd9a46b-168d-42bc-b052-303bccde939c",
    "tag": "composer-editor/specification-31",
    "breakdown": null
   },
   {
    "wave": "d67ca6b1-9f15-4eed-ab8a-81922b5b9a0b",
    "tag": "composer-editor/minors",
    "breakdown": null
   }
  ],
  "total": null
 },
 "toolInput": {
  "coder": [
   {
    "tool": "bash",
    "inTokens": 8278032,
    "share": 0.6812534554262969
   },
   {
    "tool": "read",
    "inTokens": 3128016,
    "share": 0.25742491797914574
   },
   {
    "tool": "hashline_edit",
    "inTokens": 390722,
    "share": 0.03215507171403464
   },
   {
    "tool": "map_read",
    "inTokens": 154259,
    "share": 0.012694983153073719
   },
   {
    "tool": "codemode",
    "inTokens": 117404,
    "share": 0.009661943887251096
   },
   {
    "tool": "edit",
    "inTokens": 21521,
    "share": 0.0017711040032497261
   },
   {
    "tool": "write",
    "inTokens": 20188,
    "share": 0.0016614027051533604
   },
   {
    "tool": "grep",
    "inTokens": 16530,
    "share": 0.0013603619336331012
   },
   {
    "tool": "lens_diagnostics",
    "inTokens": 8165,
    "share": 0.0006719513120456305
   },
   {
    "tool": "map_write",
    "inTokens": 3284,
    "share": 0.0002702618626770178
   },
   {
    "tool": "agent_browser",
    "inTokens": 2794,
    "share": 0.00022993655429950907
   },
   {
    "tool": "scout",
    "inTokens": 2587,
    "share": 0.00021290116892370436
   },
   {
    "tool": "factory",
    "inTokens": 2488,
    "share": 0.0002047538107004934
   },
   {
    "tool": "factory_note",
    "inTokens": 1986,
    "share": 0.00016344094375047425
   },
   {
    "tool": "factory_ask_supervisor",
    "inTokens": 1679,
    "share": 0.00013817590360374937
   },
   {
    "tool": "ast_grep_replace",
    "inTokens": 1027,
    "share": 8.451855449734997e-05
   },
   {
    "tool": "context_prune",
    "inTokens": 252,
    "share": 2.0738730022718786e-05
   },
   {
    "tool": "lens_diagnostic_mark",
    "inTokens": 164,
    "share": 1.3496633824309051e-05
   },
   {
    "tool": "feedback",
    "inTokens": 80,
    "share": 6.583723816736123e-06
   }
  ],
  "reviewer": [
   {
    "tool": "read_diff",
    "inTokens": 4971319,
    "share": 0.8634604251857206
   },
   {
    "tool": "bash",
    "inTokens": 695850,
    "share": 0.12086107064653942
   },
   {
    "tool": "read",
    "inTokens": 68549,
    "share": 0.011906165885966272
   },
   {
    "tool": "grep",
    "inTokens": 13814,
    "share": 0.0023993315080998714
   },
   {
    "tool": "submit_verdict",
    "inTokens": 7470,
    "share": 0.0012974523212325206
   },
   {
    "tool": "read_symbol",
    "inTokens": 230,
    "share": 3.994833117583397e-05
   },
   {
    "tool": "notify_supervisor",
    "inTokens": 140,
    "share": 2.431637549833372e-05
   },
   {
    "tool": "feedback",
    "inTokens": 65,
    "share": 1.1289745767083513e-05
   }
  ],
  "scout": [
   {
    "tool": "read",
    "inTokens": 651404,
    "share": 0.6071907950664419
   },
   {
    "tool": "grep",
    "inTokens": 263768,
    "share": 0.24586508776901164
   },
   {
    "tool": "map_read",
    "inTokens": 88941,
    "share": 0.08290424453028292
   },
   {
    "tool": "bash",
    "inTokens": 49985,
    "share": 0.046592332701973126
   },
   {
    "tool": "map_write",
    "inTokens": 8388,
    "share": 0.007818675336684016
   },
   {
    "tool": "git",
    "inTokens": 3367,
    "share": 0.0031384692249183457
   },
   {
    "tool": "find",
    "inTokens": 3085,
    "share": 0.0028756096105949204
   },
   {
    "tool": "ls",
    "inTokens": 2293,
    "share": 0.002137365587388704
   },
   {
    "tool": "read_symbol",
    "inTokens": 1119,
    "share": 0.0010430493206663584
   },
   {
    "tool": "map_retire",
    "inTokens": 466,
    "share": 0.0004343708520380009
   }
  ],
  "orchestrator": [
   {
    "tool": "read",
    "inTokens": 4806305,
    "share": 0.5650901776605552
   },
   {
    "tool": "bash",
    "inTokens": 3327427,
    "share": 0.3912145222957195
   },
   {
    "tool": "map_read",
    "inTokens": 200150,
    "share": 0.0235321726479614
   },
   {
    "tool": "factory",
    "inTokens": 63995,
    "share": 0.007524063895110117
   },
   {
    "tool": "scout",
    "inTokens": 53304,
    "share": 0.006267094333384634
   },
   {
    "tool": "add_task",
    "inTokens": 14838,
    "share": 0.0017445434811414003
   },
   {
    "tool": "contract_write",
    "inTokens": 12716,
    "share": 0.0014950542462726813
   },
   {
    "tool": "grep",
    "inTokens": 10531,
    "share": 0.0012381579323291606
   },
   {
    "tool": "module_report",
    "inTokens": 8196,
    "share": 0.0009636257158265883
   },
   {
    "tool": "orchestration_done",
    "inTokens": 2283,
    "share": 0.00026841843694876783
   },
   {
    "tool": "map_write",
    "inTokens": 1939,
    "share": 0.00022797343374667578
   },
   {
    "tool": "change_task",
    "inTokens": 1294,
    "share": 0.0001521390527427532
   },
   {
    "tool": "ask_supervisor",
    "inTokens": 1116,
    "share": 0.0001312111150393451
   },
   {
    "tool": "feedback",
    "inTokens": 285,
    "share": 3.350821486219835e-05
   },
   {
    "tool": "order_wave",
    "inTokens": 211,
    "share": 2.480783626639948e-05
   },
   {
    "tool": "module_map_write",
    "inTokens": 196,
    "share": 2.3044246010494302e-05
   },
   {
    "tool": "message_task",
    "inTokens": 180,
    "share": 2.1163083070862113e-05
   },
   {
    "tool": "map_retire",
    "inTokens": 172,
    "share": 2.0222501601046022e-05
   },
   {
    "tool": "context_prune",
    "inTokens": 108,
    "share": 1.2697849842517269e-05
   },
   {
    "tool": "retry_task",
    "inTokens": 53,
    "share": 6.231352237531623e-06
   },
   {
    "tool": "advice_done",
    "inTokens": 52,
    "share": 6.113779553804611e-06
   },
   {
    "tool": "context_tree_query",
    "inTokens": 18,
    "share": 2.1163083070862116e-06
   },
   {
    "tool": "find",
    "inTokens": 8,
    "share": 9.40581469816094e-07
   }
  ],
  "documenter": [
   {
    "tool": "bash",
    "inTokens": 547842,
    "share": 0.6326872595701336
   },
   {
    "tool": "read",
    "inTokens": 288738,
    "share": 0.33345536478357124
   },
   {
    "tool": "hashline_edit",
    "inTokens": 20544,
    "share": 0.02372568561849735
   },
   {
    "tool": "map_read",
    "inTokens": 7175,
    "share": 0.00828620494123435
   },
   {
    "tool": "edit",
    "inTokens": 720,
    "share": 0.0008315076735454679
   },
   {
    "tool": "grep",
    "inTokens": 573,
    "share": 0.0006617415235299349
   },
   {
    "tool": "map_write",
    "inTokens": 152,
    "share": 0.00017554050885959876
   },
   {
    "tool": "write",
    "inTokens": 78,
    "share": 9.007999796742569e-05
   },
   {
    "tool": "map_retire",
    "inTokens": 21,
    "share": 2.4252307145076148e-05
   },
   {
    "tool": "context_prune",
    "inTokens": 18,
    "share": 2.0787691838636695e-05
   },
   {
    "tool": "factory_ask_supervisor",
    "inTokens": 17,
    "share": 1.9632820069823546e-05
   },
   {
    "tool": "factory_note",
    "inTokens": 14,
    "share": 1.6168204763384096e-05
   },
   {
    "tool": "feedback",
    "inTokens": 5,
    "share": 5.774358844065749e-06
   }
  ]
 },
 "overhead": {
  "cost": 734.7891233000004,
  "costShare": 0.37485669738325667,
  "output": 8778864,
  "outputShare": 0.39346858033673615,
  "firstTask": {
   "median": 302703,
   "waves": [
    {
     "wave": "b19ae40f-dcd4-48ad-a9da-d0c6822d0164",
     "tag": "tree-sitter/specification-16",
     "ms": 1168599
    },
    {
     "wave": "aadb1824-90af-4ca1-bcf4-aee0c0f7625b",
     "tag": "tree-sitter/minors",
     "ms": null
    },
    {
     "wave": "242bb961-1bb3-4471-baaf-459cbeb1fe10",
     "tag": "orchestration/fix-1",
     "ms": null
    },
    {
     "wave": "8e46ce11-084b-4743-a857-c7182100e930",
     "tag": "orchestration/minors",
     "ms": null
    },
    {
     "wave": "4480178c-450b-4a53-9bf5-bbf96a73e09e",
     "tag": "map-pages/specification-19",
     "ms": 765909
    },
    {
     "wave": "888490c9-9c0b-4c43-a99f-2cb77178e9f4",
     "tag": "map-pages/minors",
     "ms": null
    },
    {
     "wave": "1350b779-050c-4ee1-b459-b8bc3e48fd61",
     "tag": "fan-out/specification-20",
     "ms": 296476
    },
    {
     "wave": "a95cdbb6-e9c3-4f9b-832e-09ee22471549",
     "tag": "fan-out/specification-21",
     "ms": 101837
    },
    {
     "wave": "d52cb007-858d-4fc1-8bb0-4cf4ccb4d47f",
     "tag": "fan-out/minors",
     "ms": null
    },
    {
     "wave": "77d449a3-b142-4ef4-901e-ece50a4834fb",
     "tag": "analytics/specification-22",
     "ms": 484774
    },
    {
     "wave": "87b54e8a-a127-4478-b4f9-11eb972569fc",
     "tag": "analytics/minors",
     "ms": null
    },
    {
     "wave": "a4657d2b-4e6e-4527-b6f4-7e218b177ef5",
     "tag": "analytics/specification-23",
     "ms": 548242
    },
    {
     "wave": "06896cbf-a5be-4ea5-91a7-88597b21ea5c",
     "tag": "analytics/minors",
     "ms": null
    },
    {
     "wave": "852c1359-fd1d-4950-93e7-5f3470c65f13",
     "tag": "plan-tree/specification-24",
     "ms": 1019784
    },
    {
     "wave": "281afb30-d6bc-4061-8ad8-e5b26315b73a",
     "tag": "plan-tree/minors",
     "ms": null
    },
    {
     "wave": "682edbc7-8860-4e2e-8638-94152afba3c2",
     "tag": "insights/specification-26",
     "ms": 136485
    },
    {
     "wave": "ff35b763-cda3-4dd9-96e1-90bae187e4ea",
     "tag": "plan-tree/fix-1",
     "ms": null
    },
    {
     "wave": "54a7c6bb-851c-4a17-81c0-3845ef1c2f25",
     "tag": "insights/specification-27",
     "ms": 183236
    },
    {
     "wave": "70d02eb3-7e41-4ce1-b3ca-0721a3c255b2",
     "tag": "plan-tree/specification-25",
     "ms": 192700
    },
    {
     "wave": "9cfe12e3-cba6-4fc7-b647-2385ce3c3236",
     "tag": "insights/minors",
     "ms": null
    },
    {
     "wave": "73ad8eed-d1da-4377-8440-4e876857e578",
     "tag": "insights/minors",
     "ms": null
    },
    {
     "wave": "2a903438-fc15-495e-aa86-16f7a39d8227",
     "tag": "insights-metrics/specification-30",
     "ms": 499702
    },
    {
     "wave": "10faee78-8a3f-49ad-8728-edc471d3c7cd",
     "tag": "insights-metrics/specification-28",
     "ms": 291606
    },
    {
     "wave": "576e114c-35c8-43f5-ada9-9f8ef386e767",
     "tag": "plan-tree/fix-1",
     "ms": null
    },
    {
     "wave": "7b852216-5559-4744-af38-0aafb6736646",
     "tag": "plan-tree/minors",
     "ms": null
    },
    {
     "wave": "064af963-f024-407f-9a2e-fb0e5f7a1cfe",
     "tag": "insights-metrics/minors",
     "ms": null
    },
    {
     "wave": "cbc6356c-0d40-4edb-ad42-73136853f204",
     "tag": "insights-metrics/specification-29",
     "ms": 113962
    },
    {
     "wave": "18f2fe8c-5b35-4ffd-b24b-f3236ff1632f",
     "tag": "insights-metrics/minors",
     "ms": null
    },
    {
     "wave": "2fd9a46b-168d-42bc-b052-303bccde939c",
     "tag": "composer-editor/specification-31",
     "ms": 273064
    },
    {
     "wave": "d67ca6b1-9f15-4eed-ab8a-81922b5b9a0b",
     "tag": "composer-editor/minors",
     "ms": null
    }
   ]
  }
 },
 "parallelism": {
  "waves": [
   {
    "wave": "b19ae40f-dcd4-48ad-a9da-d0c6822d0164",
    "tag": "tree-sitter/specification-16",
    "agentMs": 2104607,
    "wallMs": 2230344,
    "effective": 0.9436243915736765,
    "codersAverage": 0.9282498506284629,
    "codersPeak": 2
   },
   {
    "wave": "aadb1824-90af-4ca1-bcf4-aee0c0f7625b",
    "tag": "tree-sitter/minors",
    "agentMs": 28393,
    "wallMs": 422672,
    "effective": 0.06717501987356626,
    "codersAverage": 0.0778826412480893,
    "codersPeak": 1
   },
   {
    "wave": "242bb961-1bb3-4471-baaf-459cbeb1fe10",
    "tag": "orchestration/fix-1",
    "agentMs": 43811,
    "wallMs": 213353,
    "effective": 0.20534513224562112,
    "codersAverage": 0.24292229823683187,
    "codersPeak": 1
   },
   {
    "wave": "8e46ce11-084b-4743-a857-c7182100e930",
    "tag": "orchestration/minors",
    "agentMs": 128294,
    "wallMs": 295967,
    "effective": 0.43347400216916077,
    "codersAverage": 0.41424781214113177,
    "codersPeak": 1
   },
   {
    "wave": "4480178c-450b-4a53-9bf5-bbf96a73e09e",
    "tag": "map-pages/specification-19",
    "agentMs": 2811796,
    "wallMs": 3379116,
    "effective": 0.8321099364449164,
    "codersAverage": 0.6723913121282715,
    "codersPeak": 4
   },
   {
    "wave": "888490c9-9c0b-4c43-a99f-2cb77178e9f4",
    "tag": "map-pages/minors",
    "agentMs": 94411,
    "wallMs": 391064,
    "effective": 0.2414208416013747,
    "codersAverage": 0.20340348649836418,
    "codersPeak": 1
   },
   {
    "wave": "1350b779-050c-4ee1-b459-b8bc3e48fd61",
    "tag": "fan-out/specification-20",
    "agentMs": 1722313,
    "wallMs": 1445903,
    "effective": 1.1911677339351256,
    "codersAverage": 1.1490662355973857,
    "codersPeak": 4
   },
   {
    "wave": "a95cdbb6-e9c3-4f9b-832e-09ee22471549",
    "tag": "fan-out/specification-21",
    "agentMs": 286388,
    "wallMs": 563212,
    "effective": 0.5084905861380794,
    "codersAverage": 0.46895504986955006,
    "codersPeak": 1
   },
   {
    "wave": "d52cb007-858d-4fc1-8bb0-4cf4ccb4d47f",
    "tag": "fan-out/minors",
    "agentMs": 45530,
    "wallMs": 201403,
    "effective": 0.226064159918174,
    "codersAverage": 0.25762911685131723,
    "codersPeak": 1
   },
   {
    "wave": "77d449a3-b142-4ef4-901e-ece50a4834fb",
    "tag": "analytics/specification-22",
    "agentMs": 2517492,
    "wallMs": 2083897,
    "effective": 1.2080693047689017,
    "codersAverage": 1.0429890924747975,
    "codersPeak": 4
   },
   {
    "wave": "87b54e8a-a127-4478-b4f9-11eb972569fc",
    "tag": "analytics/minors",
    "agentMs": 40735,
    "wallMs": 124768,
    "effective": 0.3264859579379328,
    "codersAverage": 0.5456189073829006,
    "codersPeak": 1
   },
   {
    "wave": "a4657d2b-4e6e-4527-b6f4-7e218b177ef5",
    "tag": "analytics/specification-23",
    "agentMs": 2606957,
    "wallMs": 1929701,
    "effective": 1.350964216736168,
    "codersAverage": 1.4033336506337821,
    "codersPeak": 5
   },
   {
    "wave": "06896cbf-a5be-4ea5-91a7-88597b21ea5c",
    "tag": "analytics/minors",
    "agentMs": 136815,
    "wallMs": 328352,
    "effective": 0.4166717425202222,
    "codersAverage": 0.3440880557878367,
    "codersPeak": 1
   },
   {
    "wave": "852c1359-fd1d-4950-93e7-5f3470c65f13",
    "tag": "plan-tree/specification-24",
    "agentMs": 602394,
    "wallMs": 1569849,
    "effective": 0.3837273521211276,
    "codersAverage": 0.8329596946346806,
    "codersPeak": 1
   },
   {
    "wave": "281afb30-d6bc-4061-8ad8-e5b26315b73a",
    "tag": "plan-tree/minors",
    "agentMs": 75320,
    "wallMs": 175536,
    "effective": 0.42908577157961897,
    "codersAverage": 0.3988159772867316,
    "codersPeak": 1
   },
   {
    "wave": "682edbc7-8860-4e2e-8638-94152afba3c2",
    "tag": "insights/specification-26",
    "agentMs": 866821,
    "wallMs": 841684,
    "effective": 1.029865127530047,
    "codersAverage": 0.8034813472636909,
    "codersPeak": 1
   },
   {
    "wave": "ff35b763-cda3-4dd9-96e1-90bae187e4ea",
    "tag": "plan-tree/fix-1",
    "agentMs": 95434,
    "wallMs": 212700,
    "effective": 0.44867889045604137,
    "codersAverage": 0.4807782814396473,
    "codersPeak": 1
   },
   {
    "wave": "54a7c6bb-851c-4a17-81c0-3845ef1c2f25",
    "tag": "insights/specification-27",
    "agentMs": 1035011,
    "wallMs": 680612,
    "effective": 1.520706364272155,
    "codersAverage": 1.417392790811565,
    "codersPeak": 3
   },
   {
    "wave": "70d02eb3-7e41-4ce1-b3ca-0721a3c255b2",
    "tag": "plan-tree/specification-25",
    "agentMs": 1492012,
    "wallMs": 1250017,
    "effective": 1.193593367130207,
    "codersAverage": 0.9615727186672471,
    "codersPeak": 2
   },
   {
    "wave": "9cfe12e3-cba6-4fc7-b647-2385ce3c3236",
    "tag": "insights/minors",
    "agentMs": 90654,
    "wallMs": 173410,
    "effective": 0.5227726198027796,
    "codersAverage": 0.6137551034530482,
    "codersPeak": 1
   },
   {
    "wave": "73ad8eed-d1da-4377-8440-4e876857e578",
    "tag": "insights/minors",
    "agentMs": 17668,
    "wallMs": 204019,
    "effective": 0.08659977747170607,
    "codersAverage": 0.1632619027766197,
    "codersPeak": 1
   },
   {
    "wave": "2a903438-fc15-495e-aa86-16f7a39d8227",
    "tag": "insights-metrics/specification-30",
    "agentMs": 2667670,
    "wallMs": 1543632,
    "effective": 1.7281774412554287,
    "codersAverage": 1.8482141759893822,
    "codersPeak": 5
   },
   {
    "wave": "10faee78-8a3f-49ad-8728-edc471d3c7cd",
    "tag": "insights-metrics/specification-28",
    "agentMs": 1291068,
    "wallMs": 958120,
    "effective": 1.34750135682378,
    "codersAverage": 1.3269369961341797,
    "codersPeak": 5
   },
   {
    "wave": "576e114c-35c8-43f5-ada9-9f8ef386e767",
    "tag": "plan-tree/fix-1",
    "agentMs": 50630,
    "wallMs": 70257,
    "effective": 0.7206399362341119,
    "codersAverage": 0.7291534422067055,
    "codersPeak": 1
   },
   {
    "wave": "7b852216-5559-4744-af38-0aafb6736646",
    "tag": "plan-tree/minors",
    "agentMs": 54931,
    "wallMs": 123347,
    "effective": 0.4453371383171054,
    "codersAverage": 0.39138435036801167,
    "codersPeak": 1
   },
   {
    "wave": "064af963-f024-407f-9a2e-fb0e5f7a1cfe",
    "tag": "insights-metrics/minors",
    "agentMs": 72223,
    "wallMs": 244343,
    "effective": 0.29558039313587864,
    "codersAverage": 0.4309014146056091,
    "codersPeak": 1
   },
   {
    "wave": "cbc6356c-0d40-4edb-ad42-73136853f204",
    "tag": "insights-metrics/specification-29",
    "agentMs": 1092484,
    "wallMs": 706498,
    "effective": 1.5463370030771495,
    "codersAverage": 1.4101888017060535,
    "codersPeak": 4
   },
   {
    "wave": "18f2fe8c-5b35-4ffd-b24b-f3236ff1632f",
    "tag": "insights-metrics/minors",
    "agentMs": 76965,
    "wallMs": 258061,
    "effective": 0.2982434385668505,
    "codersAverage": 0.5575892186169236,
    "codersPeak": 1
   },
   {
    "wave": "2fd9a46b-168d-42bc-b052-303bccde939c",
    "tag": "composer-editor/specification-31",
    "agentMs": 2607619,
    "wallMs": 1722807,
    "effective": 1.5135874186719696,
    "codersAverage": 1.3387713779461363,
    "codersPeak": 5
   },
   {
    "wave": "d67ca6b1-9f15-4eed-ab8a-81922b5b9a0b",
    "tag": "composer-editor/minors",
    "agentMs": 66772,
    "wallMs": 261949,
    "effective": 0.2549045806626481,
    "codersAverage": 0.36828878825161643,
    "codersPeak": 1
   }
  ],
  "box": {
   "min": 0.05768339191886384,
   "q1": 0.42693754140773443,
   "median": 0.7669574440234009,
   "q3": 0.9734336052308972,
   "max": 1.7281774412554287,
   "n": 315
  }
 },
 "probes": null, "failures": [
  {
   "tool": "bash",
   "failures": 166,
   "byRole": {
    "orchestrator": 63,
    "coder": 58,
    "reviewer": 40,
    "documenter": 3,
    "architect": 2
   }
  },
  {
   "tool": "hashline_edit",
   "failures": 147,
   "byRole": {
    "coder": 132,
    "documenter": 15
   }
  },
  {
   "tool": "edit",
   "failures": 56,
   "byRole": {
    "coder": 54,
    "documenter": 2
   }
  },
  {
   "tool": "factory",
   "failures": 33,
   "byRole": {
    "orchestrator": 32,
    "coder": 1
   }
  },
  {
   "tool": "map_write",
   "failures": 27,
   "byRole": {
    "coder": 23,
    "orchestrator": 4
   }
  },
  {
   "tool": "contract_write",
   "failures": 23,
   "byRole": {
    "orchestrator": 19,
    "architect": 4
   }
  },
  {
   "tool": "factory_ask_supervisor",
   "failures": 12,
   "byRole": {
    "coder": 12
   }
  },
  {
   "tool": "codemode",
   "failures": 7,
   "byRole": {
    "coder": 7
   }
  },
  {
   "tool": "read",
   "failures": 5,
   "byRole": {
    "coder": 2,
    "documenter": 3
   }
  },
  {
   "tool": "write",
   "failures": 3,
   "byRole": {
    "coder": 3
   }
  },
  {
   "tool": "change_task",
   "failures": 2,
   "byRole": {
    "orchestrator": 2
   }
  },
  {
   "tool": "add_task",
   "failures": 2,
   "byRole": {
    "orchestrator": 2
   }
  },
  {
   "tool": "agent_browser",
   "failures": 2,
   "byRole": {
    "coder": 2
   }
  },
  {
   "tool": "module_map_write",
   "failures": 1,
   "byRole": {
    "orchestrator": 1
   }
  },
  {
   "tool": "factory_note",
   "failures": 1,
   "byRole": {
    "coder": 1
   }
  },
  {
   "tool": "map_read",
   "failures": 1,
   "byRole": {
    "coder": 1
   }
  },
  {
   "tool": "orchestration_done",
   "failures": 1,
   "byRole": {
    "orchestrator": 1
   }
  },
  {
   "tool": "ast_grep_replace",
   "failures": 1,
   "byRole": {
    "coder": 1
   }
  }
 ],
 "waiting": {
  "coder": {
   "waitingMs": 6037560,
   "wallMs": 152789981,
   "share": 0.03951541822627755,
   "top": [
    {
     "agent": "coder:cb4d113f-2b99-4680-b455-567526e9c73f",
     "name": "refactor(pi): the brainstorm's answer types come from the factory package",
     "wave": "5fd3c19e-ddf2-4c96-8291-c4c10dd7ea24",
     "tag": "lean-4/specification-48",
     "waitingMs": 3709818,
     "share": 7.625493831474485
    },
    {
     "agent": "coder:172095f8-78a9-4820-84dd-751edc9e0cff",
     "name": "fix: pending plan-file versions are read back reliably",
     "wave": "06ddb0a3-5ba2-4502-bae2-865e56cc8a18",
     "tag": "chain/session",
     "waitingMs": 621228,
     "share": 7.19138739364473
    },
    {
     "agent": "coder:108ee265-49c0-4f8d-8cdd-e58a4d59e104",
     "name": "feat(notify): send each notice once, no timed reminders or resends after a restart",
     "wave": "3f9c132d-0224-4892-b1b0-b4e0c0a56cc4",
     "tag": "quiet/specification-12",
     "waitingMs": 161029,
     "share": 2.0260571974987105
    }
   ]
  },
  "reviewer": {
   "waitingMs": 0,
   "wallMs": 20200936,
   "share": 0,
   "top": [
    {
     "agent": "reviewer:b47a2622-7454-48aa-bcdf-b3f9e37c5ec9",
     "name": "reviewer",
     "wave": "b47a2622-7454-48aa-bcdf-b3f9e37c5ec9",
     "tag": "stages/1",
     "waitingMs": 0,
     "share": 0
    },
    {
     "agent": "reviewer:c5c40c2a-b0de-4727-b739-71c6cd2b8358",
     "name": "reviewer",
     "wave": "c5c40c2a-b0de-4727-b739-71c6cd2b8358",
     "tag": "alert/1",
     "waitingMs": 0,
     "share": 0
    },
    {
     "agent": "reviewer:3c2162d8-996a-49be-bec1-02c35b4a553d",
     "name": "reviewer",
     "wave": "3c2162d8-996a-49be-bec1-02c35b4a553d",
     "tag": "scale/1",
     "waitingMs": 0,
     "share": 0
    }
   ]
  },
  "scout": {
   "waitingMs": 0,
   "wallMs": 3609712,
   "share": 0,
   "top": [
    {
     "agent": "scout:bf054f39-db1a-4be6-8eec-591ad5c1a4cd",
     "name": "Where task rounds are counted against maxRounds, how a conflict with the target triggers a round, how task_gates (merge gate) failures are handled per task, the wave conflict-task bound of 3 and its block wording, wave infrastructure block stage/reason and how waves.retry resumes, and which scenario test kit file tests the task pipeline (with an example of a merge gate failure test).",
     "wave": "b47a2622-7454-48aa-bcdf-b3f9e37c5ec9",
     "tag": "stages/1",
     "waitingMs": 0,
     "share": 0
    },
    {
     "agent": "scout:9efc2313-d32c-45d0-9265-d1727b6d0a9a",
     "name": "Design a desktop-notification fallback for notices needing an answer. Need: where the notifier's \"needs attention\" predicate and the \"open-until-answered\" rule live (functions, file:line), what record the notifier writes (path, shape) and how it is read/written; which factory process (runner/daemon) still runs when (a) a wave is blocked, (b) a wave task waits for an answer, (c) a standalone task is blocked; how factory-home settings are declared in src/settings.ts (shape of an entry, how read); how a feature registers a CLI action (example small feature module); how tests kit fakes `pi` binary (PATH replacement?) so a recorder can replace notify-send.",
     "wave": "c5c40c2a-b0de-4727-b739-71c6cd2b8358",
     "tag": "alert/1",
     "waitingMs": 0,
     "share": 0
    },
    {
     "agent": "scout:2badc738-6ed1-4df9-9560-1eaea5e4676f",
     "name": "The factory widget shown above the composer in the Pi tab of gigachad-bot (frontend under src/frontend, likely src/frontend/features/factory/ and the Pi tab feature). Find the component(s) that render this widget, the container/wrapper it is mounted in above the composer, and every CSS/Tailwind class or style that positions and sizes it (position, width, max-width, height, overflow, pointer-events, z-index). Explain why the mouse wheel does not scroll the session message list when the cursor is beside the widget at the widget's height (which element covers that area and captures wheel/pointer events), and which element is the session's scroll container.",
     "wave": "833dc3f7-91e6-41db-8a71-d0901be8010a",
     "tag": "smoke/widget",
     "waitingMs": 0,
     "share": 0
    }
   ]
  },
  "orchestrator": {
   "waitingMs": 16906053,
   "wallMs": 86226603,
   "share": 0.1960653952701813,
   "top": [
    {
     "agent": "orchestrator:5fd3c19e-ddf2-4c96-8291-c4c10dd7ea24",
     "name": "orchestrator",
     "wave": "5fd3c19e-ddf2-4c96-8291-c4c10dd7ea24",
     "tag": "lean-4/specification-48",
     "waitingMs": 8246107,
     "share": 10.914926623683469
    },
    {
     "agent": "orchestrator:2bd11e0f-2121-4b6e-a44d-9091d875e05b",
     "name": "orchestrator",
     "wave": "2bd11e0f-2121-4b6e-a44d-9091d875e05b",
     "tag": "lean-3/specification-27",
     "waitingMs": 977884,
     "share": 1.3137757261218463
    },
    {
     "agent": "orchestrator:6850fa08-607b-47c3-b425-0e86594fc745",
     "name": "orchestrator",
     "wave": "6850fa08-607b-47c3-b425-0e86594fc745",
     "tag": "lean-2/specification-23",
     "waitingMs": 1053468,
     "share": 1.3045284051578423
    }
   ]
  },
  "documenter": {
   "waitingMs": 12634,
   "wallMs": 5115079,
   "share": 0.002469952076986494,
   "top": [
    {
     "agent": "documenter:d9738340-6ca7-4fee-adc2-2d634c83ac71",
     "name": "docs(tools): README action reference, per-role tools, tool failures and tool sizes after",
     "wave": "1ae1cc5e-02b5-46e9-8e36-27da4856f8de",
     "tag": "tools/finish",
     "waitingMs": 12634,
     "share": 0.1356598303446795
    },
    {
     "agent": "documenter:01f8754c-6978-4b9f-abf0-db64bd2cbdcc",
     "name": "docs(deploy): document the landed deploy, its areas, report and deferred genai-host restart",
     "wave": "63e0af6c-0621-4dc0-a30b-619eeeb936a0",
     "tag": "m1/selective-deploy",
     "waitingMs": 0,
     "share": 0
    },
    {
     "agent": "documenter:c8026c5c-acbb-448b-9c38-ae230842c684",
     "name": "docs: README, AGENTS.md and the map describe the declared contexts of src/context-launcher.ts",
     "wave": "982cb21d-9611-46c3-8571-bfbb601c4481",
     "tag": "tiers/compose",
     "waitingMs": 0,
     "share": 0
    }
   ]
  }
 },
 "errors": null,
 "specifications": [
  {
   "plan": "repo-map/file-notes",
   "id": "specification-3",
   "inputs": null,
   "waves": 1,
   "tasks": 6,
   "rounds": 7,
   "cost": 9.919269999999997,
   "durationMs": 1265734
  },
  {
   "plan": "repo-map/file-notes",
   "id": "specification-2",
   "inputs": null,
   "waves": 1,
   "tasks": 7,
   "rounds": 7,
   "cost": 12.585351900000001,
   "durationMs": 1623993
  },
  {
   "plan": "repo-map/file-notes",
   "id": "specification-5",
   "inputs": null,
   "waves": 1,
   "tasks": 5,
   "rounds": 6,
   "cost": 14.411772000000001,
   "durationMs": 1427051
  },
  {
   "plan": "agent-factory/file-notes",
   "id": "specification-4",
   "inputs": null,
   "waves": 1,
   "tasks": 9,
   "rounds": 12,
   "cost": 15.3879816,
   "durationMs": 1443290
  },
  {
   "plan": "repo-map/viewer-all",
   "id": "specification-6",
   "inputs": null,
   "waves": 1,
   "tasks": 5,
   "rounds": 6,
   "cost": 12.647274199999998,
   "durationMs": 1435767
  },
  {
   "plan": "map-populate/map-populate",
   "id": "specification-7",
   "inputs": null,
   "waves": 1,
   "tasks": 8,
   "rounds": 8,
   "cost": 11.203962800000003,
   "durationMs": 1060096
  },
  {
   "plan": "repo-map/map-views",
   "id": "specification-8",
   "inputs": null,
   "waves": 1,
   "tasks": 11,
   "rounds": 12,
   "cost": 25.5346556,
   "durationMs": 1845458
  },
  {
   "plan": "repo-map/map-views",
   "id": "specification-11",
   "inputs": null,
   "waves": 1,
   "tasks": 7,
   "rounds": 8,
   "cost": 14.6438689,
   "durationMs": 1521503
  },
  {
   "plan": "agent-factory/map-views",
   "id": "specification-9",
   "inputs": null,
   "waves": 1,
   "tasks": 5,
   "rounds": 9,
   "cost": 28.653148200000004,
   "durationMs": 1649616
  },
  {
   "plan": "map-populate/map-views",
   "id": "specification-10",
   "inputs": null,
   "waves": 1,
   "tasks": 9,
   "rounds": 9,
   "cost": 22.4782121,
   "durationMs": 1666059
  },
  {
   "plan": "gigachad-bot/brainstorm-docs",
   "id": "specification-12",
   "inputs": null,
   "waves": 1,
   "tasks": 3,
   "rounds": 5,
   "cost": 19.8693495,
   "durationMs": 2060895
  },
  {
   "plan": "repo-map/tree-sitter",
   "id": "specification-13",
   "inputs": null,
   "waves": 1,
   "tasks": 36,
   "rounds": 20,
   "cost": 186.6814374,
   "durationMs": 22264984
  },
  {
   "plan": "repo-map/tree-sitter",
   "id": "specification-14",
   "inputs": null,
   "waves": 1,
   "tasks": 0,
   "rounds": 0,
   "cost": null,
   "durationMs": 19349818
  },
  {
   "plan": "repo-map/tree-sitter",
   "id": "specification-15",
   "inputs": null,
   "waves": 1,
   "tasks": 1,
   "rounds": 1,
   "cost": 8.758107,
   "durationMs": 1039228
  },
  {
   "plan": "agent-factory/orchestration",
   "id": "specification-17",
   "inputs": null,
   "waves": 1,
   "tasks": 2,
   "rounds": 6,
   "cost": 13.726520999999998,
   "durationMs": 1176707
  },
  {
   "plan": "agent-factory/orchestration",
   "id": "specification-18",
   "inputs": null,
   "waves": 1,
   "tasks": 7,
   "rounds": 19,
   "cost": 33.4663661,
   "durationMs": 3921251
  },
  {
   "plan": "agent-factory/tree-sitter",
   "id": "specification-16",
   "inputs": null,
   "waves": 1,
   "tasks": 4,
   "rounds": 9,
   "cost": 15.461556400000001,
   "durationMs": 2230344
  },
  {
   "plan": "repo-map/map-pages",
   "id": "specification-19",
   "inputs": null,
   "waves": 1,
   "tasks": 9,
   "rounds": 12,
   "cost": 30.059366500000007,
   "durationMs": 3379116
  },
  {
   "plan": "agent-factory/fan-out",
   "id": "specification-20",
   "inputs": null,
   "waves": 1,
   "tasks": 4,
   "rounds": 5,
   "cost": 9.347663899999997,
   "durationMs": 1445903
  },
  {
   "plan": "agent-factory/fan-out",
   "id": "specification-21",
   "inputs": null,
   "waves": 1,
   "tasks": 2,
   "rounds": 2,
   "cost": 2.3700715,
   "durationMs": 563212
  },
  {
   "plan": "agent-factory/analytics",
   "id": "specification-22",
   "inputs": null,
   "waves": 1,
   "tasks": 10,
   "rounds": 23,
   "cost": 24.0203222,
   "durationMs": 2083897
  },
  {
   "plan": "gigachad-bot/analytics",
   "id": "specification-23",
   "inputs": null,
   "waves": 1,
   "tasks": 7,
   "rounds": 11,
   "cost": 19.231662200000002,
   "durationMs": 1929701
  },
  {
   "plan": "agent-factory/plan-tree",
   "id": "specification-24",
   "inputs": null,
   "waves": 1,
   "tasks": 1,
   "rounds": 2,
   "cost": 4.663905399999999,
   "durationMs": 1569849
  },
  {
   "plan": "agent-factory/insights",
   "id": "specification-26",
   "inputs": null,
   "waves": 1,
   "tasks": 3,
   "rounds": 6,
   "cost": 7.9559864000000005,
   "durationMs": 841684
  },
  {
   "plan": "gigachad-bot/insights",
   "id": "specification-27",
   "inputs": null,
   "waves": 1,
   "tasks": 6,
   "rounds": 6,
   "cost": 9.069905199999997,
   "durationMs": 680612
  },
  {
   "plan": "gigachad-bot/plan-tree",
   "id": "specification-25",
   "inputs": null,
   "waves": 1,
   "tasks": 6,
   "rounds": 7,
   "cost": 12.338093599999999,
   "durationMs": 1250017
  },
  {
   "plan": "agent-factory/insights-metrics",
   "id": "specification-30",
   "inputs": null,
   "waves": 1,
   "tasks": 9,
   "rounds": 19,
   "cost": 21.569517,
   "durationMs": 1543632
  },
  {
   "plan": "agent-factory/insights-metrics",
   "id": "specification-28",
   "inputs": null,
   "waves": 1,
   "tasks": 7,
   "rounds": 10,
   "cost": 9.584135700000001,
   "durationMs": 958120
  },
  {
   "plan": "gigachad-bot/insights-metrics",
   "id": "specification-29",
   "inputs": null,
   "waves": 1,
   "tasks": 7,
   "rounds": 7,
   "cost": 9.488119,
   "durationMs": 706498
  },
  {
   "plan": "gigachad-bot/composer-editor",
   "id": "specification-31",
   "inputs": null,
   "waves": 1,
   "tasks": 8,
   "rounds": 13,
   "cost": 24.436389600000005,
   "durationMs": 1722807
  }
 ]
}

export const CAPTURED_INSIGHTS_WAVE: unknown = {
 ...LATER_FIELDS,
 "version": 1,
 "scope": {
  "kind": "wave",
  "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
  "tag": "structure/specification-60",
  "plan": "agent-factory/structure"
 },
 "at": "2026-12-15T14:29:49.987Z",
 "waves": 1,
 "estimated": "Estimated: tool argument and result tokens (tool_*_out_tokens, tool_*_in_tokens, output toolArguments and text) are characters divided by 4.",
 "totals": {
  "cost": 38.577805,
  "wallMs": 4179156,
  "tasks": 17,
  "cacheShare": 0.9338780624291816
 },
 "tasks": [
  {
   "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
   "key": "base",
   "title": "refactor(base): shared helpers and the card model live in base, which imports nothing above it",
   "durationMs": 193202,
   "cost": 0.6405455999999999,
   "rounds": 1
  },
  {
   "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
   "key": "upper",
   "title": "refactor(actions): the action table lives in actions, and notify, views and agents import nothing of actions or core",
   "durationMs": 517060,
   "cost": 3.189625200000001,
   "rounds": 2
  },
  {
   "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
   "key": "pool",
   "title": "refactor(pool): the pi-slot pool imports nothing above pool; agents and task hand it what it needs",
   "durationMs": 353798,
   "cost": 2.0369108,
   "rounds": 1
  },
  {
   "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
   "key": "metrics",
   "title": "refactor(metrics): metrics move to agents and import nothing above it",
   "durationMs": 142037,
   "cost": 0.4261914,
   "rounds": 1
  },
  {
   "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
   "key": "context-map",
   "title": "refactor(agents): split the context launcher into composing, context records and map parts; map use moves to agents",
   "durationMs": 190950,
   "cost": 0.8883114,
   "rounds": 1
  },
  {
   "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
   "key": "review-split",
   "title": "refactor(agents): the role-child run and the reviewer are modules of their own",
   "durationMs": 166275,
   "cost": 0.612059,
   "rounds": 1
  },
  {
   "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
   "key": "scouts",
   "title": "refactor(scouts): scouts import nothing above agents",
   "durationMs": 178683,
   "cost": 0.7519014,
   "rounds": 1
  },
  {
   "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
   "key": "runner-entry",
   "title": "refactor(task): the task runner is an entry no module imports",
   "durationMs": 165837,
   "cost": 0.5035514000000001,
   "rounds": 1
  },
  {
   "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
   "key": "task-imports",
   "title": "refactor(task): task modules import nothing of wave or plan",
   "durationMs": 424811,
   "cost": 1.9428282,
   "rounds": 1
  },
  {
   "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
   "key": "gates-prove",
   "title": "refactor(gates): gate proofs move to the wave area",
   "durationMs": 131337,
   "cost": 0.463622,
   "rounds": 1
  },
  {
   "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
   "key": "wave-start-split",
   "title": "refactor(wave): split wave-start into one module per job",
   "durationMs": 193334,
   "cost": 0.7584084,
   "rounds": 1
  },
  {
   "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
   "key": "wave-views-split",
   "title": "refactor(views): split wave-views; the listings move to views",
   "durationMs": 289385,
   "cost": 1.4368425999999999,
   "rounds": 1
  },
  {
   "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
   "key": "wave-imports",
   "title": "refactor(wave): wave modules import nothing of plan, actions or views; the plan stage and landing fixes move to plan",
   "durationMs": 510351,
   "cost": 2.7093496,
   "rounds": 1
  },
  {
   "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
   "key": "plan",
   "title": "refactor(plan): split plan-store into store, landing and approval; plan imports nothing above it",
   "durationMs": 363306,
   "cost": 2.1187290000000005,
   "rounds": 1
  },
  {
   "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
   "key": "namespaces",
   "title": "refactor(actions): namespace modules declare actions; their steps live in their areas",
   "durationMs": 630861,
   "cost": 4.176333599999999,
   "rounds": 1
  },
  {
   "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
   "key": "order-test",
   "title": "test: an import against the area order fails, naming the import",
   "durationMs": 96292,
   "cost": 0.3808192,
   "rounds": 1
  },
  {
   "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
   "key": "docs",
   "title": "docs: the area order and where the split modules live",
   "durationMs": 102745,
   "cost": 0.4676194,
   "rounds": 1
  }
 ],
 "roles": {
  "orchestrator": {
   "agents": 1,
   "input": {
    "total": 4468008,
    "cacheRead": 4026002,
    "cacheWrite": 441900,
    "uncached": 106
   },
   "output": {
    "total": 65384,
    "reasoning": 39711,
    "toolArguments": 12832,
    "text": 12841
   },
   "tokensByKind": {
    "uncached": 106,
    "cacheRead": 4026002,
    "cacheWrite": 441900,
    "output": 65384,
    "reasoning": 39711
   },
   "cost": 4.322804400000001,
   "wallMs": {
    "sum": 617851,
    "median": 617851
   },
   "turns": 49,
   "failedCalls": 2, "probes": 0,
   "box": {
    "cost": {
     "min": 4.322804400000001,
     "q1": 4.322804400000001,
     "median": 4.322804400000001,
     "q3": 4.322804400000001,
     "max": 4.322804400000001,
     "n": 1
    },
    "wallMs": {
     "min": 617851,
     "q1": 617851,
     "median": 617851,
     "q3": 617851,
     "max": 617851,
     "n": 1
    },
    "output": {
     "min": 65384,
     "q1": 65384,
     "median": 65384,
     "q3": 65384,
     "max": 65384,
     "n": 1
    }
   },
   "outliers": []
  },
  "coder": {
   "agents": 16,
   "input": {
    "total": 44294264,
    "cacheRead": 42604809,
    "cacheWrite": 1688227,
    "uncached": 1228
   },
   "output": {
    "total": 303451,
    "reasoning": 98084,
    "toolArguments": 93983,
    "text": 111384
   },
   "tokensByKind": {
    "uncached": 1228,
    "cacheRead": 42604809,
    "cacheWrite": 1688227,
    "output": 303451,
    "reasoning": 98084
   },
   "cost": 23.036028800000004,
   "wallMs": {
    "sum": 3311359,
    "median": 122331.5
   },
   "turns": 459,
   "failedCalls": 13, "probes": 0,
   "box": {
    "cost": {
     "min": 0.3808192,
     "q1": 0.5849321000000001,
     "median": 0.8233599,
     "q3": 2.05736535,
     "max": 4.176333599999999,
     "n": 16
    },
    "wallMs": {
     "min": 64427,
     "q1": 88184.5,
     "median": 122331.5,
     "q3": 299206,
     "max": 544964,
     "n": 16
    },
    "output": {
     "min": 4273,
     "q1": 7464.5,
     "median": 11636.5,
     "q3": 27729,
     "max": 50246,
     "n": 16
    }
   },
   "outliers": []
  },
  "reviewer": {
   "agents": 1,
   "input": {
    "total": 9515988,
    "cacheRead": 7792547,
    "cacheWrite": 1723219,
    "uncached": 222
   },
   "output": {
    "total": 28793,
    "reasoning": 9988,
    "toolArguments": 6829,
    "text": 11976
   },
   "tokensByKind": {
    "uncached": 222,
    "cacheRead": 7792547,
    "cacheWrite": 1723219,
    "output": 28793,
    "reasoning": 9988
   },
   "cost": 10.7513524,
   "wallMs": {
    "sum": 433325,
    "median": 433325
   },
   "turns": 91,
   "failedCalls": 1, "probes": 0,
   "box": {
    "cost": {
     "min": 10.7513524,
     "q1": 10.7513524,
     "median": 10.7513524,
     "q3": 10.7513524,
     "max": 10.7513524,
     "n": 1
    },
    "wallMs": {
     "min": 433325,
     "q1": 433325,
     "median": 433325,
     "q3": 433325,
     "max": 433325,
     "n": 1
    },
    "output": {
     "min": 28793,
     "q1": 28793,
     "median": 28793,
     "q3": 28793,
     "max": 28793,
     "n": 1
    }
   },
   "outliers": []
  },
  "documenter": {
   "agents": 1,
   "input": {
    "total": 633837,
    "cacheRead": 593357,
    "cacheWrite": 40448,
    "uncached": 32
   },
   "output": {
    "total": 7329,
    "reasoning": 1726,
    "toolArguments": 2139,
    "text": 3464
   },
   "tokensByKind": {
    "uncached": 32,
    "cacheRead": 593357,
    "cacheWrite": 40448,
    "output": 7329,
    "reasoning": 1726
   },
   "cost": 0.4676194,
   "wallMs": {
    "sum": 69414,
    "median": 69414
   },
   "turns": 15,
   "failedCalls": 1, "probes": 0,
   "box": {
    "cost": {
     "min": 0.4676194,
     "q1": 0.4676194,
     "median": 0.4676194,
     "q3": 0.4676194,
     "max": 0.4676194,
     "n": 1
    },
    "wallMs": {
     "min": 69414,
     "q1": 69414,
     "median": 69414,
     "q3": 69414,
     "max": 69414,
     "n": 1
    },
    "output": {
     "min": 7329,
     "q1": 7329,
     "median": 7329,
     "q3": 7329,
     "max": 7329,
     "n": 1
    }
   },
   "outliers": []
  }
 },
 "taskBox": {
  "durationMs": {
   "min": 96292,
   "q1": 165837,
   "median": 193202,
   "q3": 363306,
   "max": 630861,
   "n": 17
  },
  "cost": {
   "min": 0.3808192,
   "q1": 0.5035514000000001,
   "median": 0.7584084,
   "q3": 2.0369108,
   "max": 4.176333599999999,
   "n": 17
  }
 },
 "lanes": [
  {
   "agent": "orchestrator:388bddf9-0911-41f4-8015-9d23edcb7424",
   "role": "orchestrator",
   "name": "orchestrator",
   "startMs": 5646,
   "endMs": 623497
  },
  {
   "agent": "coder:7539687a-6853-461e-b106-5966f3a32a77",
   "role": "coder",
   "name": "refactor(base): shared helpers and the card model live in base, which imports nothing above it",
   "startMs": 479003,
   "endMs": 569541
  },
  {
   "agent": "reviewer:388bddf9-0911-41f4-8015-9d23edcb7424",
   "role": "reviewer",
   "name": "reviewer",
   "startMs": 599783,
   "endMs": 1033108
  },
  {
   "agent": "coder:b1b3129d-db4e-459f-98cb-c784636dd219",
   "role": "coder",
   "name": "refactor(actions): the action table lives in actions, and notify, views and agents import nothing of actions or core",
   "startMs": 628202,
   "endMs": 1026768
  },
  {
   "agent": "coder:824a1b64-511b-44df-84cc-a7e58cf6cda0",
   "role": "coder",
   "name": "refactor(pool): the pi-slot pool imports nothing above pool; agents and task hand it what it needs",
   "startMs": 628202,
   "endMs": 893166
  },
  {
   "agent": "coder:2063539b-1de2-4abf-8c4e-602c6a72cb97",
   "role": "coder",
   "name": "refactor(metrics): metrics move to agents and import nothing above it",
   "startMs": 628202,
   "endMs": 705813
  },
  {
   "agent": "coder:3897c4db-c114-4e79-87e9-cbee062e93ef",
   "role": "coder",
   "name": "refactor(agents): split the context launcher into composing, context records and map parts; map use moves to agents",
   "startMs": 1107406,
   "endMs": 1224887
  },
  {
   "agent": "coder:b0b4480d-407b-40c5-8f8f-dea193851440",
   "role": "coder",
   "name": "refactor(agents): the role-child run and the reviewer are modules of their own",
   "startMs": 1254560,
   "endMs": 1357650
  },
  {
   "agent": "coder:b20aec5b-73ea-41d0-9f32-b65a5e25256f",
   "role": "coder",
   "name": "refactor(scouts): scouts import nothing above agents",
   "startMs": 1383583,
   "endMs": 1494974
  },
  {
   "agent": "coder:a095739c-afd0-4f13-be89-2132c7e745a4",
   "role": "coder",
   "name": "refactor(task): the task runner is an entry no module imports",
   "startMs": 1518988,
   "endMs": 1600112
  },
  {
   "agent": "coder:499dbb6d-3a40-4c68-afa8-05b22bd6c22f",
   "role": "coder",
   "name": "refactor(task): task modules import nothing of wave or plan",
   "startMs": 1627556,
   "endMs": 1960128
  },
  {
   "agent": "coder:8492d295-f1c6-4bbe-86ed-66e658cb36f0",
   "role": "coder",
   "name": "refactor(gates): gate proofs move to the wave area",
   "startMs": 2011863,
   "endMs": 2076290
  },
  {
   "agent": "coder:e9af583f-761a-4519-8f63-cd80b768ee16",
   "role": "coder",
   "name": "refactor(wave): split wave-start into one module per job",
   "startMs": 2106138,
   "endMs": 2233320
  },
  {
   "agent": "coder:922c08d9-c9e9-4d77-8622-30166dea55d6",
   "role": "coder",
   "name": "refactor(views): split wave-views; the listings move to views",
   "startMs": 2258560,
   "endMs": 2476161
  },
  {
   "agent": "coder:d245042e-889e-42c1-8003-9484c6d66e79",
   "role": "coder",
   "name": "refactor(wave): wave modules import nothing of plan, actions or views; the plan stage and landing fixes move to plan",
   "startMs": 2511561,
   "endMs": 2937162
  },
  {
   "agent": "coder:8a38ba6b-f343-42b3-8fdd-8a28128f3da8",
   "role": "coder",
   "name": "refactor(plan): split plan-store into store, landing and approval; plan imports nothing above it",
   "startMs": 2981489,
   "endMs": 3269573
  },
  {
   "agent": "coder:d58c3623-ab5b-48b1-bbd1-b05e50f1c5da",
   "role": "coder",
   "name": "refactor(actions): namespace modules declare actions; their steps live in their areas",
   "startMs": 3308353,
   "endMs": 3853317
  },
  {
   "agent": "coder:a3b4ffc9-55d6-4aaf-b081-904a6ed56fe1",
   "role": "coder",
   "name": "test: an import against the area order fails, naming the import",
   "startMs": 3896928,
   "endMs": 3963091
  },
  {
   "agent": "documenter:16b66364-e129-447b-a6a7-13d2333d7420",
   "role": "documenter",
   "name": "docs: the area order and where the split modules live",
   "startMs": 3992659,
   "endMs": 4062073
  }
 ],
 "trend": null,
 "facts": {
  "covered": [],
  "uncovered": [
   "388bddf9-0911-41f4-8015-9d23edcb7424"
  ]
 },
 "context": {
  "orchestrator": {
   "tokens": {
    "uncached": 106,
    "cacheRead": 4026002,
    "output": 65384
   },
   "medianPerAgent": {
    "uncached": 106,
    "cacheRead": 4026002,
    "output": 65384
   },
   "cacheShare": 0.9010731404240995,
   "launch": null
  },
  "coder": {
   "tokens": {
    "uncached": 1228,
    "cacheRead": 42604809,
    "output": 303451
   },
   "medianPerAgent": {
    "uncached": 58,
    "cacheRead": 1415982,
    "output": 11636.5
   },
   "cacheShare": 0.9618583796764294,
   "launch": null
  },
  "reviewer": {
   "tokens": {
    "uncached": 222,
    "cacheRead": 7792547,
    "output": 28793
   },
   "medianPerAgent": {
    "uncached": 222,
    "cacheRead": 7792547,
    "output": 28793
   },
   "cacheShare": 0.8188899565657292,
   "launch": null
  },
  "documenter": {
   "tokens": {
    "uncached": 32,
    "cacheRead": 593357,
    "output": 7329
   },
   "medianPerAgent": {
    "uncached": 32,
    "cacheRead": 593357,
    "output": 7329
   },
   "cacheShare": 0.9361350000078885,
   "launch": null
  }
 },
 "runtime": {
  "waves": [
   {
    "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
    "tag": "structure/specification-60",
    "breakdown": null
   }
  ],
  "total": null
 },
 "toolInput": {
  "orchestrator": [
   {
    "tool": "bash",
    "inTokens": 21142,
    "share": 0.6688601347717422
   },
   {
    "tool": "read",
    "inTokens": 7209,
    "share": 0.2280679553291784
   },
   {
    "tool": "factory",
    "inTokens": 3238,
    "share": 0.10243917871492296
   },
   {
    "tool": "contract_write",
    "inTokens": 14,
    "share": 0.0004429118289094878
   },
   {
    "tool": "orchestration_done",
    "inTokens": 6,
    "share": 0.00018981935524692336
   }
  ],
  "coder": [
   {
    "tool": "bash",
    "inTokens": 187334,
    "share": 0.4704579414608421
   },
   {
    "tool": "read",
    "inTokens": 171110,
    "share": 0.42971408480769474
   },
   {
    "tool": "codemode",
    "inTokens": 20735,
    "share": 0.05207247705270031
   },
   {
    "tool": "hashline_edit",
    "inTokens": 18002,
    "share": 0.04520900563794121
   },
   {
    "tool": "write",
    "inTokens": 756,
    "share": 0.0018985672848729894
   },
   {
    "tool": "factory",
    "inTokens": 79,
    "share": 0.0001983952586044526
   },
   {
    "tool": "grep",
    "inTokens": 72,
    "share": 0.00018081593189266565
   },
   {
    "tool": "factory_note",
    "inTokens": 56,
    "share": 0.00014063461369429552
   },
   {
    "tool": "factory_ask_supervisor",
    "inTokens": 51,
    "share": 0.00012807795175730484
   }
  ],
  "reviewer": [
   {
    "tool": "read_diff",
    "inTokens": 196807,
    "share": 0.9134694824785333
   },
   {
    "tool": "bash",
    "inTokens": 17905,
    "share": 0.08310512880018565
   },
   {
    "tool": "read",
    "inTokens": 454,
    "share": 0.0021072174518449757
   },
   {
    "tool": "grep",
    "inTokens": 189,
    "share": 0.000877233696913437
   },
   {
    "tool": "submit_verdict",
    "inTokens": 95,
    "share": 0.00044093757252262704
   }
  ],
  "documenter": [
   {
    "tool": "bash",
    "inTokens": 10231,
    "share": 0.7599910860199078
   },
   {
    "tool": "hashline_edit",
    "inTokens": 1771,
    "share": 0.1315554895260734
   },
   {
    "tool": "read",
    "inTokens": 1460,
    "share": 0.10845342445401872
   }
  ]
 },
 "overhead": {
  "cost": 4.322804400000001,
  "costShare": 0.1120541824502457,
  "output": 65384,
  "outputShare": 0.16145911788165163,
  "firstTask": {
   "median": 484277,
   "waves": [
    {
     "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
     "tag": "structure/specification-60",
     "ms": 484277
    }
   ]
  }
 },
 "parallelism": {
  "waves": [
   {
    "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
    "tag": "structure/specification-60",
    "agentMs": 4431949,
    "wallMs": 4179156,
    "effective": 1.0604890078283749,
    "codersAverage": 0.9348485418293554,
    "codersPeak": 3
   }
  ],
  "box": {
   "min": 1.0604890078283749,
   "q1": 1.0604890078283749,
   "median": 1.0604890078283749,
   "q3": 1.0604890078283749,
   "max": 1.0604890078283749,
   "n": 1
  }
 },
 "probes": null, "failures": null,
 "waiting": {
  "orchestrator": {
   "waitingMs": 0,
   "wallMs": 617851,
   "share": 0,
   "top": [
    {
     "agent": "orchestrator:388bddf9-0911-41f4-8015-9d23edcb7424",
     "name": "orchestrator",
     "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
     "tag": "structure/specification-60",
     "waitingMs": 0,
     "share": 0
    }
   ]
  },
  "coder": {
   "waitingMs": 49641,
   "wallMs": 3311359,
   "share": 0.014991125999929335,
   "top": [
    {
     "agent": "coder:824a1b64-511b-44df-84cc-a7e58cf6cda0",
     "name": "refactor(pool): the pi-slot pool imports nothing above pool; agents and task hand it what it needs",
     "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
     "tag": "structure/specification-60",
     "waitingMs": 13895,
     "share": 0.052441086336257
    },
    {
     "agent": "coder:499dbb6d-3a40-4c68-afa8-05b22bd6c22f",
     "name": "refactor(task): task modules import nothing of wave or plan",
     "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
     "tag": "structure/specification-60",
     "waitingMs": 16323,
     "share": 0.04908110123522125
    },
    {
     "agent": "coder:b1b3129d-db4e-459f-98cb-c784636dd219",
     "name": "refactor(actions): the action table lives in actions, and notify, views and agents import nothing of actions or core",
     "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
     "tag": "structure/specification-60",
     "waitingMs": 19423,
     "share": 0.048732204954762826
    }
   ]
  },
  "reviewer": {
   "waitingMs": 0,
   "wallMs": 433325,
   "share": 0,
   "top": [
    {
     "agent": "reviewer:388bddf9-0911-41f4-8015-9d23edcb7424",
     "name": "reviewer",
     "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
     "tag": "structure/specification-60",
     "waitingMs": 0,
     "share": 0
    }
   ]
  },
  "documenter": {
   "waitingMs": 0,
   "wallMs": 69414,
   "share": 0,
   "top": [
    {
     "agent": "documenter:16b66364-e129-447b-a6a7-13d2333d7420",
     "name": "docs: the area order and where the split modules live",
     "wave": "388bddf9-0911-41f4-8015-9d23edcb7424",
     "tag": "structure/specification-60",
     "waitingMs": 0,
     "share": 0
    }
   ]
  }
 },
 "errors": null,
 "specifications": null
}
