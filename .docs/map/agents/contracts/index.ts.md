# `agents/contracts/index.ts`

Gathers all agent hand-over contracts, for the factory's tools and for the models Python code reads.
Entry: The hand-over contracts of the factory's agents

A contract is the shape of what an agent hands over at the end of its work or a step. Each is defined once, so that its TypeScript type, JSON Schema, tool and Python model cannot drift apart.

Consumes:
- `harness-bridge/schema` as the only outside dependency

Provides:
- All contracts by name, of which the factory makes a tool each
- The shapes Python code reads, keyed by class name
- The one import point for the contracts and shared shapes

Invariants:
- A new contract an agent calls as a tool must be listed in the map of all contracts
- A retired contract stays listed while a thread may still hold it
- The finding translation stays out of that map, because only genai-host's cheap model answers it

## Directory

- [`agents/contracts/`](../contracts.md)

## Imports

- [`agents/contracts/architect-done.ts`](architect-done.ts.md)
- [`agents/contracts/code-findings.ts`](code-findings.ts.md)
- [`agents/contracts/coder-done.ts`](coder-done.ts.md)
- [`agents/contracts/commit-message.ts`](commit-message.ts.md)
- [`agents/contracts/contract.ts`](contract.ts.md)
- [`agents/contracts/finding-outcomes.ts`](finding-outcomes.ts.md)
- [`agents/contracts/finding-translation.ts`](finding-translation.ts.md)
- [`agents/contracts/orchestration-done.ts`](orchestration-done.ts.md)
- [`agents/contracts/page-verdicts.ts`](page-verdicts.ts.md)
- [`agents/contracts/planner-done.ts`](planner-done.ts.md)
- [`agents/contracts/rule-on-findings.ts`](rule-on-findings.ts.md)
- [`agents/contracts/shapes.ts`](shapes.ts.md)
- [`agents/contracts/submit-report.ts`](submit-report.ts.md)
- [`agents/contracts/submit-verdict.ts`](submit-verdict.ts.md)
- [`agents/contracts/wave-changelog.ts`](wave-changelog.ts.md)
- [`agents/contracts/workflow-list.ts`](workflow-list.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AGENT_CONTRACTS`](#interface-AGENT_CONTRACTS) | constant | ×0 | ×0 | All contracts by name; a retired one stays while a thread may still hold it. The factory makes a tool of each, so… | `agents/contracts/index.ts:63-77` |
| [`ARCHITECT_DONE`](architect-done.ts.md#interface-ARCHITECT_DONE) | re-export | ×0 | ×0 | from agents/contracts/architect-done.ts | `agents/contracts/index.ts:23` |
| [`AgentContract`](contract.ts.md#interface-AgentContract) | re-export | ×0 | ×0 | from agents/contracts/contract.ts | `agents/contracts/index.ts:27` |
| [`ArchitectDone`](architect-done.ts.md#interface-ArchitectDone) | re-export | ×0 | ×0 | from agents/contracts/architect-done.ts | `agents/contracts/index.ts:23` |
| [`CHANGELOG_FORMAT`](commit-message.ts.md#interface-CHANGELOG_FORMAT) | re-export | ×0 | ×0 | from agents/contracts/commit-message.ts | `agents/contracts/index.ts:26` |
| [`CLOSING_OUTCOMES`](finding-outcomes.ts.md#interface-CLOSING_OUTCOMES) | re-export | ×0 | ×0 | from agents/contracts/finding-outcomes.ts | `agents/contracts/index.ts:28` |
| [`CODER_DONE`](coder-done.ts.md#interface-CODER_DONE) | re-export | ×0 | ×0 | from agents/contracts/coder-done.ts | `agents/contracts/index.ts:25` |
| [`CODE_FINDINGS`](code-findings.ts.md#interface-CODE_FINDINGS) | re-export | ×0 | ×0 | from agents/contracts/code-findings.ts | `agents/contracts/index.ts:24` |
| [`COMMIT_BODY_MAX_CHARS`](commit-message.ts.md#interface-COMMIT_BODY_MAX_CHARS) | re-export | ×0 | ×0 | from agents/contracts/commit-message.ts | `agents/contracts/index.ts:26` |
| [`COMMIT_BODY_MAX_LINES`](commit-message.ts.md#interface-COMMIT_BODY_MAX_LINES) | re-export | ×0 | ×0 | from agents/contracts/commit-message.ts | `agents/contracts/index.ts:26` |
| [`COMMIT_MESSAGE`](commit-message.ts.md#interface-COMMIT_MESSAGE) | re-export | ×0 | ×0 | from agents/contracts/commit-message.ts | `agents/contracts/index.ts:26` |
| [`COMMIT_TITLE_MAX_CHARS`](commit-message.ts.md#interface-COMMIT_TITLE_MAX_CHARS) | re-export | ×0 | ×0 | from agents/contracts/commit-message.ts | `agents/contracts/index.ts:26` |
| [`CodeFindings`](code-findings.ts.md#interface-CodeFindings) | re-export | ×0 | ×0 | from agents/contracts/code-findings.ts | `agents/contracts/index.ts:24` |
| [`CoderDone`](coder-done.ts.md#interface-CoderDone) | re-export | ×0 | ×0 | from agents/contracts/coder-done.ts | `agents/contracts/index.ts:25` |
| [`CommitMessage`](commit-message.ts.md#interface-CommitMessage) | re-export | ×0 | ×0 | from agents/contracts/commit-message.ts | `agents/contracts/index.ts:26` |
| [`ERROR_KINDS`](page-verdicts.ts.md#interface-ERROR_KINDS) | re-export | ×0 | ×0 | from agents/contracts/page-verdicts.ts | `agents/contracts/index.ts:31` |
| [`EXPLORATION_CATEGORIES`](shapes.ts.md#interface-EXPLORATION_CATEGORIES) | re-export | ×0 | ×0 | from agents/contracts/shapes.ts | `agents/contracts/index.ts:35` |
| [`EarlierFinding`](shapes.ts.md#interface-EarlierFinding) | re-export | ×0 | ×0 | from agents/contracts/shapes.ts | `agents/contracts/index.ts:47` |
| [`FINDING_OUTCOMES`](finding-outcomes.ts.md#interface-FINDING_OUTCOMES) | re-export | ×0 | ×0 | from agents/contracts/finding-outcomes.ts | `agents/contracts/index.ts:28` |
| [`FINDING_TRANSLATION`](finding-translation.ts.md#interface-FINDING_TRANSLATION) | re-export | ×0 | ×0 | from agents/contracts/finding-translation.ts | `agents/contracts/index.ts:29` |
| [`Finding`](shapes.ts.md#interface-Finding) | re-export | ×0 | ×0 | from agents/contracts/shapes.ts | `agents/contracts/index.ts:48` |
| [`FindingAnswer`](shapes.ts.md#interface-FindingAnswer) | re-export | ×0 | ×0 | from agents/contracts/shapes.ts | `agents/contracts/index.ts:49` |
| [`FindingOutcomes`](finding-outcomes.ts.md#interface-FindingOutcomes) | re-export | ×0 | ×0 | from agents/contracts/finding-outcomes.ts | `agents/contracts/index.ts:28` |
| [`FindingRuling`](shapes.ts.md#interface-FindingRuling) | re-export | ×0 | ×0 | from agents/contracts/shapes.ts | `agents/contracts/index.ts:50` |
| [`FindingToSettle`](shapes.ts.md#interface-FindingToSettle) | re-export | ×0 | ×0 | from agents/contracts/shapes.ts | `agents/contracts/index.ts:51` |
| [`FindingTranslation`](finding-translation.ts.md#interface-FindingTranslation) | re-export | ×0 | ×0 | from agents/contracts/finding-translation.ts | `agents/contracts/index.ts:29` |
| [`IMPACTS`](shapes.ts.md#interface-IMPACTS) | re-export | ×0 | ×0 | from agents/contracts/shapes.ts | `agents/contracts/index.ts:36` |
| [`LEVELS`](finding-outcomes.ts.md#interface-LEVELS) | re-export | ×0 | ×0 | from agents/contracts/finding-outcomes.ts | `agents/contracts/index.ts:28` |
| [`MAX_SOLUTIONS`](finding-outcomes.ts.md#interface-MAX_SOLUTIONS) | re-export | ×0 | ×0 | from agents/contracts/finding-outcomes.ts | `agents/contracts/index.ts:28` |
| [`MAX_WORKFLOWS`](workflow-list.ts.md#interface-MAX_WORKFLOWS) | re-export | ×0 | ×0 | from agents/contracts/workflow-list.ts | `agents/contracts/index.ts:57` |
| [`ORCHESTRATION_DONE`](orchestration-done.ts.md#interface-ORCHESTRATION_DONE) | re-export | ×0 | ×0 | from agents/contracts/orchestration-done.ts | `agents/contracts/index.ts:30` |
| [`OUTCOMES`](finding-outcomes.ts.md#interface-OUTCOMES) | re-export | ×0 | ×0 | from agents/contracts/finding-outcomes.ts | `agents/contracts/index.ts:28` |
| [`OrchestrationDone`](orchestration-done.ts.md#interface-OrchestrationDone) | re-export | ×0 | ×0 | from agents/contracts/orchestration-done.ts | `agents/contracts/index.ts:30` |
| [`PAGE_VERDICTS`](page-verdicts.ts.md#interface-PAGE_VERDICTS) | re-export | ×0 | ×0 | from agents/contracts/page-verdicts.ts | `agents/contracts/index.ts:31` |
| [`PAGE_VERDICT_CHOICES`](page-verdicts.ts.md#interface-PAGE_VERDICT_CHOICES) | re-export | ×0 | ×0 | from agents/contracts/page-verdicts.ts | `agents/contracts/index.ts:31` |
| [`PLANNER_DONE`](planner-done.ts.md#interface-PLANNER_DONE) | re-export | ×0 | ×0 | from agents/contracts/planner-done.ts | `agents/contracts/index.ts:32` |
| [`PYTHON_MODELS`](#interface-PYTHON_MODELS) | constant | ×0 | ×0 | What Python code reads, by class name. | `agents/contracts/index.ts:80-90` |
| [`PageVerdicts`](page-verdicts.ts.md#interface-PageVerdicts) | re-export | ×0 | ×0 | from agents/contracts/page-verdicts.ts | `agents/contracts/index.ts:31` |
| [`PlannerDone`](planner-done.ts.md#interface-PlannerDone) | re-export | ×0 | ×0 | from agents/contracts/planner-done.ts | `agents/contracts/index.ts:32` |
| [`RULE_ON_FINDINGS`](rule-on-findings.ts.md#interface-RULE_ON_FINDINGS) | re-export | ×0 | ×0 | from agents/contracts/rule-on-findings.ts | `agents/contracts/index.ts:33` |
| [`RuleOnFindings`](rule-on-findings.ts.md#interface-RuleOnFindings) | re-export | ×0 | ×0 | from agents/contracts/rule-on-findings.ts | `agents/contracts/index.ts:33` |
| [`SEVERITIES`](shapes.ts.md#interface-SEVERITIES) | re-export | ×0 | ×0 | from agents/contracts/shapes.ts | `agents/contracts/index.ts:37` |
| [`SUBMIT_REPORT`](submit-report.ts.md#interface-SUBMIT_REPORT) | re-export | ×0 | ×0 | from agents/contracts/submit-report.ts | `agents/contracts/index.ts:54` |
| [`SUBMIT_VERDICT`](submit-verdict.ts.md#interface-SUBMIT_VERDICT) | re-export | ×0 | ×0 | from agents/contracts/submit-verdict.ts | `agents/contracts/index.ts:55` |
| [`Severity`](shapes.ts.md#interface-Severity) | re-export | ×0 | ×0 | from agents/contracts/shapes.ts | `agents/contracts/index.ts:52` |
| [`SubmitReport`](submit-report.ts.md#interface-SubmitReport) | re-export | ×0 | ×0 | from agents/contracts/submit-report.ts | `agents/contracts/index.ts:54` |
| [`SubmitVerdict`](submit-verdict.ts.md#interface-SubmitVerdict) | re-export | ×0 | ×0 | from agents/contracts/submit-verdict.ts | `agents/contracts/index.ts:55` |
| [`WAVE_CHANGELOG`](wave-changelog.ts.md#interface-WAVE_CHANGELOG) | re-export | ×0 | ×0 | from agents/contracts/wave-changelog.ts | `agents/contracts/index.ts:56` |
| [`WORKFLOW_LIST`](workflow-list.ts.md#interface-WORKFLOW_LIST) | re-export | ×0 | ×0 | from agents/contracts/workflow-list.ts | `agents/contracts/index.ts:57` |
| [`WaveChangelog`](wave-changelog.ts.md#interface-WaveChangelog) | re-export | ×0 | ×0 | from agents/contracts/wave-changelog.ts | `agents/contracts/index.ts:56` |
| [`WorkflowList`](workflow-list.ts.md#interface-WorkflowList) | re-export | ×0 | ×0 | from agents/contracts/workflow-list.ts | `agents/contracts/index.ts:57` |
| [`checkWritten`](contract.ts.md#interface-checkWritten) | re-export | ×0 | ×0 | from agents/contracts/contract.ts | `agents/contracts/index.ts:27` |
| [`earlierFinding`](shapes.ts.md#interface-earlierFinding) | re-export | ×0 | ×0 | from agents/contracts/shapes.ts | `agents/contracts/index.ts:38` |
| [`findSeverity`](shapes.ts.md#interface-findSeverity) | re-export | ×0 | ×0 | from agents/contracts/shapes.ts | `agents/contracts/index.ts:39` |
| [`finding`](shapes.ts.md#interface-finding) | re-export | ×0 | ×0 | from agents/contracts/shapes.ts | `agents/contracts/index.ts:40` |
| [`findingAnswer`](shapes.ts.md#interface-findingAnswer) | re-export | ×0 | ×0 | from agents/contracts/shapes.ts | `agents/contracts/index.ts:41` |
| [`findingRuling`](shapes.ts.md#interface-findingRuling) | re-export | ×0 | ×0 | from agents/contracts/shapes.ts | `agents/contracts/index.ts:42` |
| [`findingToSettle`](shapes.ts.md#interface-findingToSettle) | re-export | ×0 | ×0 | from agents/contracts/shapes.ts | `agents/contracts/index.ts:43` |
| [`isRejecting`](shapes.ts.md#interface-isRejecting) | re-export | ×0 | ×0 | from agents/contracts/shapes.ts | `agents/contracts/index.ts:44` |
| [`readSeverity`](shapes.ts.md#interface-readSeverity) | re-export | ×0 | ×0 | from agents/contracts/shapes.ts | `agents/contracts/index.ts:45` |
| [`readStored`](contract.ts.md#interface-readStored) | re-export | ×0 | ×0 | from agents/contracts/contract.ts | `agents/contracts/index.ts:27` |
| [`severity`](shapes.ts.md#interface-severity) | re-export | ×0 | ×0 | from agents/contracts/shapes.ts | `agents/contracts/index.ts:46` |

<a id="interface-AGENT_CONTRACTS"></a>

**`AGENT_CONTRACTS`** · `agents/contracts/index.ts:63-77` · constant · ×0 files · ×0 uses

```ts
export const AGENT_CONTRACTS: { readonly [name: string]: AgentContract<unknown> }
```

All contracts by name; a retired one stays while a thread may still hold it. The factory makes a tool of each, so
`FINDING_TRANSLATION`, which only genai-host's cheap model answers, is not among them.

<a id="interface-ARCHITECT_DONE"></a>

**`ARCHITECT_DONE`** · `agents/contracts/index.ts:23` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/architect-done.ts`](architect-done.ts.md#interface-ARCHITECT_DONE)

<a id="interface-AgentContract"></a>

**`AgentContract`** · `agents/contracts/index.ts:27` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/contract.ts`](contract.ts.md#interface-AgentContract)

<a id="interface-ArchitectDone"></a>

**`ArchitectDone`** · `agents/contracts/index.ts:23` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/architect-done.ts`](architect-done.ts.md#interface-ArchitectDone)

<a id="interface-CHANGELOG_FORMAT"></a>

**`CHANGELOG_FORMAT`** · `agents/contracts/index.ts:26` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/commit-message.ts`](commit-message.ts.md#interface-CHANGELOG_FORMAT)

<a id="interface-CLOSING_OUTCOMES"></a>

**`CLOSING_OUTCOMES`** · `agents/contracts/index.ts:28` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/finding-outcomes.ts`](finding-outcomes.ts.md#interface-CLOSING_OUTCOMES)

<a id="interface-CODER_DONE"></a>

**`CODER_DONE`** · `agents/contracts/index.ts:25` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/coder-done.ts`](coder-done.ts.md#interface-CODER_DONE)

<a id="interface-CODE_FINDINGS"></a>

**`CODE_FINDINGS`** · `agents/contracts/index.ts:24` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/code-findings.ts`](code-findings.ts.md#interface-CODE_FINDINGS)

<a id="interface-COMMIT_BODY_MAX_CHARS"></a>

**`COMMIT_BODY_MAX_CHARS`** · `agents/contracts/index.ts:26` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/commit-message.ts`](commit-message.ts.md#interface-COMMIT_BODY_MAX_CHARS)

<a id="interface-COMMIT_BODY_MAX_LINES"></a>

**`COMMIT_BODY_MAX_LINES`** · `agents/contracts/index.ts:26` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/commit-message.ts`](commit-message.ts.md#interface-COMMIT_BODY_MAX_LINES)

<a id="interface-COMMIT_MESSAGE"></a>

**`COMMIT_MESSAGE`** · `agents/contracts/index.ts:26` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/commit-message.ts`](commit-message.ts.md#interface-COMMIT_MESSAGE)

<a id="interface-COMMIT_TITLE_MAX_CHARS"></a>

**`COMMIT_TITLE_MAX_CHARS`** · `agents/contracts/index.ts:26` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/commit-message.ts`](commit-message.ts.md#interface-COMMIT_TITLE_MAX_CHARS)

<a id="interface-CodeFindings"></a>

**`CodeFindings`** · `agents/contracts/index.ts:24` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/code-findings.ts`](code-findings.ts.md#interface-CodeFindings)

<a id="interface-CoderDone"></a>

**`CoderDone`** · `agents/contracts/index.ts:25` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/coder-done.ts`](coder-done.ts.md#interface-CoderDone)

<a id="interface-CommitMessage"></a>

**`CommitMessage`** · `agents/contracts/index.ts:26` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/commit-message.ts`](commit-message.ts.md#interface-CommitMessage)

<a id="interface-ERROR_KINDS"></a>

**`ERROR_KINDS`** · `agents/contracts/index.ts:31` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/page-verdicts.ts`](page-verdicts.ts.md#interface-ERROR_KINDS)

<a id="interface-EXPLORATION_CATEGORIES"></a>

**`EXPLORATION_CATEGORIES`** · `agents/contracts/index.ts:35` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/shapes.ts`](shapes.ts.md#interface-EXPLORATION_CATEGORIES)

<a id="interface-EarlierFinding"></a>

**`EarlierFinding`** · `agents/contracts/index.ts:47` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/shapes.ts`](shapes.ts.md#interface-EarlierFinding)

<a id="interface-FINDING_OUTCOMES"></a>

**`FINDING_OUTCOMES`** · `agents/contracts/index.ts:28` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/finding-outcomes.ts`](finding-outcomes.ts.md#interface-FINDING_OUTCOMES)

<a id="interface-FINDING_TRANSLATION"></a>

**`FINDING_TRANSLATION`** · `agents/contracts/index.ts:29` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/finding-translation.ts`](finding-translation.ts.md#interface-FINDING_TRANSLATION)

<a id="interface-Finding"></a>

**`Finding`** · `agents/contracts/index.ts:48` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/shapes.ts`](shapes.ts.md#interface-Finding)

<a id="interface-FindingAnswer"></a>

**`FindingAnswer`** · `agents/contracts/index.ts:49` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/shapes.ts`](shapes.ts.md#interface-FindingAnswer)

<a id="interface-FindingOutcomes"></a>

**`FindingOutcomes`** · `agents/contracts/index.ts:28` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/finding-outcomes.ts`](finding-outcomes.ts.md#interface-FindingOutcomes)

<a id="interface-FindingRuling"></a>

**`FindingRuling`** · `agents/contracts/index.ts:50` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/shapes.ts`](shapes.ts.md#interface-FindingRuling)

<a id="interface-FindingToSettle"></a>

**`FindingToSettle`** · `agents/contracts/index.ts:51` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/shapes.ts`](shapes.ts.md#interface-FindingToSettle)

<a id="interface-FindingTranslation"></a>

**`FindingTranslation`** · `agents/contracts/index.ts:29` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/finding-translation.ts`](finding-translation.ts.md#interface-FindingTranslation)

<a id="interface-IMPACTS"></a>

**`IMPACTS`** · `agents/contracts/index.ts:36` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/shapes.ts`](shapes.ts.md#interface-IMPACTS)

<a id="interface-LEVELS"></a>

**`LEVELS`** · `agents/contracts/index.ts:28` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/finding-outcomes.ts`](finding-outcomes.ts.md#interface-LEVELS)

<a id="interface-MAX_SOLUTIONS"></a>

**`MAX_SOLUTIONS`** · `agents/contracts/index.ts:28` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/finding-outcomes.ts`](finding-outcomes.ts.md#interface-MAX_SOLUTIONS)

<a id="interface-MAX_WORKFLOWS"></a>

**`MAX_WORKFLOWS`** · `agents/contracts/index.ts:57` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/workflow-list.ts`](workflow-list.ts.md#interface-MAX_WORKFLOWS)

<a id="interface-ORCHESTRATION_DONE"></a>

**`ORCHESTRATION_DONE`** · `agents/contracts/index.ts:30` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/orchestration-done.ts`](orchestration-done.ts.md#interface-ORCHESTRATION_DONE)

<a id="interface-OUTCOMES"></a>

**`OUTCOMES`** · `agents/contracts/index.ts:28` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/finding-outcomes.ts`](finding-outcomes.ts.md#interface-OUTCOMES)

<a id="interface-OrchestrationDone"></a>

**`OrchestrationDone`** · `agents/contracts/index.ts:30` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/orchestration-done.ts`](orchestration-done.ts.md#interface-OrchestrationDone)

<a id="interface-PAGE_VERDICTS"></a>

**`PAGE_VERDICTS`** · `agents/contracts/index.ts:31` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/page-verdicts.ts`](page-verdicts.ts.md#interface-PAGE_VERDICTS)

<a id="interface-PAGE_VERDICT_CHOICES"></a>

**`PAGE_VERDICT_CHOICES`** · `agents/contracts/index.ts:31` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/page-verdicts.ts`](page-verdicts.ts.md#interface-PAGE_VERDICT_CHOICES)

<a id="interface-PLANNER_DONE"></a>

**`PLANNER_DONE`** · `agents/contracts/index.ts:32` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/planner-done.ts`](planner-done.ts.md#interface-PLANNER_DONE)

<a id="interface-PYTHON_MODELS"></a>

**`PYTHON_MODELS`** · `agents/contracts/index.ts:80-90` · constant · ×0 files · ×0 uses

```ts
export const PYTHON_MODELS: { readonly [className: string]: Schema }
```

What Python code reads, by class name.

<a id="interface-PageVerdicts"></a>

**`PageVerdicts`** · `agents/contracts/index.ts:31` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/page-verdicts.ts`](page-verdicts.ts.md#interface-PageVerdicts)

<a id="interface-PlannerDone"></a>

**`PlannerDone`** · `agents/contracts/index.ts:32` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/planner-done.ts`](planner-done.ts.md#interface-PlannerDone)

<a id="interface-RULE_ON_FINDINGS"></a>

**`RULE_ON_FINDINGS`** · `agents/contracts/index.ts:33` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/rule-on-findings.ts`](rule-on-findings.ts.md#interface-RULE_ON_FINDINGS)

<a id="interface-RuleOnFindings"></a>

**`RuleOnFindings`** · `agents/contracts/index.ts:33` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/rule-on-findings.ts`](rule-on-findings.ts.md#interface-RuleOnFindings)

<a id="interface-SEVERITIES"></a>

**`SEVERITIES`** · `agents/contracts/index.ts:37` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/shapes.ts`](shapes.ts.md#interface-SEVERITIES)

<a id="interface-SUBMIT_REPORT"></a>

**`SUBMIT_REPORT`** · `agents/contracts/index.ts:54` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/submit-report.ts`](submit-report.ts.md#interface-SUBMIT_REPORT)

<a id="interface-SUBMIT_VERDICT"></a>

**`SUBMIT_VERDICT`** · `agents/contracts/index.ts:55` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/submit-verdict.ts`](submit-verdict.ts.md#interface-SUBMIT_VERDICT)

<a id="interface-Severity"></a>

**`Severity`** · `agents/contracts/index.ts:52` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/shapes.ts`](shapes.ts.md#interface-Severity)

<a id="interface-SubmitReport"></a>

**`SubmitReport`** · `agents/contracts/index.ts:54` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/submit-report.ts`](submit-report.ts.md#interface-SubmitReport)

<a id="interface-SubmitVerdict"></a>

**`SubmitVerdict`** · `agents/contracts/index.ts:55` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/submit-verdict.ts`](submit-verdict.ts.md#interface-SubmitVerdict)

<a id="interface-WAVE_CHANGELOG"></a>

**`WAVE_CHANGELOG`** · `agents/contracts/index.ts:56` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/wave-changelog.ts`](wave-changelog.ts.md#interface-WAVE_CHANGELOG)

<a id="interface-WORKFLOW_LIST"></a>

**`WORKFLOW_LIST`** · `agents/contracts/index.ts:57` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/workflow-list.ts`](workflow-list.ts.md#interface-WORKFLOW_LIST)

<a id="interface-WaveChangelog"></a>

**`WaveChangelog`** · `agents/contracts/index.ts:56` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/wave-changelog.ts`](wave-changelog.ts.md#interface-WaveChangelog)

<a id="interface-WorkflowList"></a>

**`WorkflowList`** · `agents/contracts/index.ts:57` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/workflow-list.ts`](workflow-list.ts.md#interface-WorkflowList)

<a id="interface-checkWritten"></a>

**`checkWritten`** · `agents/contracts/index.ts:27` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/contract.ts`](contract.ts.md#interface-checkWritten)

<a id="interface-earlierFinding"></a>

**`earlierFinding`** · `agents/contracts/index.ts:38` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/shapes.ts`](shapes.ts.md#interface-earlierFinding)

<a id="interface-findSeverity"></a>

**`findSeverity`** · `agents/contracts/index.ts:39` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/shapes.ts`](shapes.ts.md#interface-findSeverity)

<a id="interface-finding"></a>

**`finding`** · `agents/contracts/index.ts:40` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/shapes.ts`](shapes.ts.md#interface-finding)

<a id="interface-findingAnswer"></a>

**`findingAnswer`** · `agents/contracts/index.ts:41` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/shapes.ts`](shapes.ts.md#interface-findingAnswer)

<a id="interface-findingRuling"></a>

**`findingRuling`** · `agents/contracts/index.ts:42` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/shapes.ts`](shapes.ts.md#interface-findingRuling)

<a id="interface-findingToSettle"></a>

**`findingToSettle`** · `agents/contracts/index.ts:43` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/shapes.ts`](shapes.ts.md#interface-findingToSettle)

<a id="interface-isRejecting"></a>

**`isRejecting`** · `agents/contracts/index.ts:44` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/shapes.ts`](shapes.ts.md#interface-isRejecting)

<a id="interface-readSeverity"></a>

**`readSeverity`** · `agents/contracts/index.ts:45` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/shapes.ts`](shapes.ts.md#interface-readSeverity)

<a id="interface-readStored"></a>

**`readStored`** · `agents/contracts/index.ts:27` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/contract.ts`](contract.ts.md#interface-readStored)

<a id="interface-severity"></a>

**`severity`** · `agents/contracts/index.ts:46` · re-export · ×0 files · ×0 uses

Defined in [`agents/contracts/shapes.ts`](shapes.ts.md#interface-severity)
