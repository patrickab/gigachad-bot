# `packages/agent-factory/src/base/util.ts`

Small helpers shared by the whole factory: its error type, undo reporting, id lookup, text formats and usage sums.

Consumes:
- memory-store's file helpers, re-exported here

Provides:
- The factory's error with one of five codes, which clients see
- Waiting for steps that run at once: a failure is thrown only when all have ended, of several the one listed first, so no step still writes while the caller cleans up
- Undo or clean-up steps whose failure is collected as a named leftover instead of thrown, and added to the message of the original error, which keeps its class and code
- A read that answers null when what it names was removed (the `not_found` error), any other failure passing through
- Lookup by an id's beginning, refusing an empty or ambiguous one
- One wording for schema check failures, naming each field by its dotted path
- The paths of the keys a schema's closed objects do not name, so that a reader can set them aside
- Token usage in one form, read from Pi's messages, added up and rated for cache hits
- The text of a message's or tool result's content
- The line of a failed command's output that states its error, for messages about runners and command line calls that crashed
- A `read` without a range turned into one from the file start, because a range is the only thing that keeps output compaction off the file

Invariants:
- Only Node built-ins, memory-store, harness-bridge/schema and types of the published answers.ts and answer-schemas.ts are imported, so every module can import this one
- An unknown cost stays unknown when it is turned into cents or text; a cost missing in Pi's usage is read as zero

Facts:
- Pi's usage fields that are missing or not finite count as 0
- Replacing absolute paths by `<path>` needs at least two path segments: `/tmp` alone stays
- Bun ends a crash with a stack and its version line, so the last line of such output is not the cause; a cause follows the error it belongs to

## Directory

- [`packages/agent-factory/src/base/`](../base.md)

## Imports

- [`packages/agent-factory/src/answer-schemas.ts`](../answer-schemas.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)

## Imported by

- [`packages/agent-factory/scripts/quality-baseline.ts`](../../scripts/quality-baseline.ts.md)
- [`packages/agent-factory/src/actions/action-loading.ts`](../actions/action-loading.ts.md)
- [`packages/agent-factory/src/actions/action.ts`](../actions/action.ts.md)
- [`packages/agent-factory/src/actions/actions-brainstorm.ts`](../actions/actions-brainstorm.ts.md)
- [`packages/agent-factory/src/actions/actions-contexts.ts`](../actions/actions-contexts.ts.md)
- [`packages/agent-factory/src/actions/actions-contracts.ts`](../actions/actions-contracts.ts.md)
- [`packages/agent-factory/src/actions/actions-decisions.ts`](../actions/actions-decisions.ts.md)
- [`packages/agent-factory/src/actions/actions-gates.ts`](../actions/actions-gates.ts.md)
- [`packages/agent-factory/src/actions/actions-grants.ts`](../actions/actions-grants.ts.md)
- [`packages/agent-factory/src/actions/actions-graph.ts`](../actions/actions-graph.ts.md)
- [`packages/agent-factory/src/actions/actions-help.ts`](../actions/actions-help.ts.md)
- [`packages/agent-factory/src/actions/actions-map.ts`](../actions/actions-map.ts.md)
- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/actions/actions-scouts.ts`](../actions/actions-scouts.ts.md)
- [`packages/agent-factory/src/actions/actions-settings.ts`](../actions/actions-settings.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)
- [`packages/agent-factory/src/actions/actions-workspaces.ts`](../actions/actions-workspaces.ts.md)
- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/actions/brainstorm-session.ts`](../actions/brainstorm-session.ts.md)
- [`packages/agent-factory/src/actions/calling-agent.ts`](../actions/calling-agent.ts.md)
- [`packages/agent-factory/src/actions/factory-call.ts`](../actions/factory-call.ts.md)
- [`packages/agent-factory/src/actions/factory-tool.ts`](../actions/factory-tool.ts.md)
- [`packages/agent-factory/src/actions/hand-over-tool.ts`](../actions/hand-over-tool.ts.md)
- [`packages/agent-factory/src/actions/notifier.ts`](../actions/notifier.ts.md)
- [`packages/agent-factory/src/actions/spawn-subagent-tool.ts`](../actions/spawn-subagent-tool.ts.md)
- [`packages/agent-factory/src/actions/thread-supervisors.ts`](../actions/thread-supervisors.ts.md)
- [`packages/agent-factory/src/agent-call.ts`](../agent-call.ts.md)
- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/changed-exports.ts`](../agents/changed-exports.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](../agents/context-map.ts.md)
- [`packages/agent-factory/src/agents/explainer-queue.ts`](../agents/explainer-queue.ts.md)
- [`packages/agent-factory/src/agents/explainers.ts`](../agents/explainers.ts.md)
- [`packages/agent-factory/src/agents/hand-over.ts`](../agents/hand-over.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/agents/message-client.ts`](../agents/message-client.ts.md)
- [`packages/agent-factory/src/agents/message-host.ts`](../agents/message-host.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/agents/rate-limit-wait.ts`](../agents/rate-limit-wait.ts.md)
- [`packages/agent-factory/src/agents/reads.ts`](../agents/reads.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](../agents/scout-runner.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/session-figures.ts`](../agents/session-figures.ts.md)
- [`packages/agent-factory/src/agents/thread-agent.ts`](../agents/thread-agent.ts.md)
- [`packages/agent-factory/src/agents/thread-launch.ts`](../agents/thread-launch.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/agents/tool-failures.ts`](../agents/tool-failures.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](agent-values.ts.md)
- [`packages/agent-factory/src/base/base-test-kit.ts`](base-test-kit.ts.md)
- [`packages/agent-factory/src/base/config.ts`](config.ts.md)
- [`packages/agent-factory/src/base/dependency-checkouts.ts`](dependency-checkouts.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](engine.ts.md)
- [`packages/agent-factory/src/base/git.ts`](git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](home.ts.md)
- [`packages/agent-factory/src/base/job.ts`](job.ts.md)
- [`packages/agent-factory/src/base/landed-commits.ts`](landed-commits.ts.md)
- [`packages/agent-factory/src/base/machine-sampler.ts`](machine-sampler.ts.md)
- [`packages/agent-factory/src/base/models.ts`](models.ts.md)
- [`packages/agent-factory/src/base/release-call.ts`](release-call.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](release-roots.ts.md)
- [`packages/agent-factory/src/base/release-users.ts`](release-users.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](run-facts.ts.md)
- [`packages/agent-factory/src/base/session-move.ts`](session-move.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](settings.ts.md)
- [`packages/agent-factory/src/base/store.ts`](store.ts.md)
- [`packages/agent-factory/src/central-worktree/fork.ts`](../central-worktree/fork.ts.md)
- [`packages/agent-factory/src/central-worktree/land.ts`](../central-worktree/land.ts.md)
- [`packages/agent-factory/src/central-worktree/proof.ts`](../central-worktree/proof.ts.md)
- [`packages/agent-factory/src/central-worktree/sync.ts`](../central-worktree/sync.ts.md)
- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/core.ts`](../core.ts.md)
- [`packages/agent-factory/src/notify/architect-report.ts`](../notify/architect-report.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/notify/supervisor-inbox.ts`](../notify/supervisor-inbox.ts.md)
- [`packages/agent-factory/src/pi/cards-tui.ts`](../pi/cards-tui.ts.md)
- [`packages/agent-factory/src/pi/defaults-command.ts`](../pi/defaults-command.ts.md)
- [`packages/agent-factory/src/pi/index.ts`](../pi/index.ts.md)
- [`packages/agent-factory/src/pi/map-tools.ts`](../pi/map-tools.ts.md)
- [`packages/agent-factory/src/pi/pool-tool.ts`](../pi/pool-tool.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](../pi/supervisor-session.ts.md)
- [`packages/agent-factory/src/pi/task-detail-tui.ts`](../pi/task-detail-tui.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)
- [`packages/agent-factory/src/pi/workspace-session.ts`](../pi/workspace-session.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/plan/architecture-result.ts`](../plan/architecture-result.ts.md)
- [`packages/agent-factory/src/plan/brainstorm-graph.ts`](../plan/brainstorm-graph.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/coder-kind.ts`](../plan/coder-kind.ts.md)
- [`packages/agent-factory/src/plan/graph-apply.ts`](../plan/graph-apply.ts.md)
- [`packages/agent-factory/src/plan/graph.ts`](../plan/graph.ts.md)
- [`packages/agent-factory/src/plan/message-kinds.ts`](../plan/message-kinds.ts.md)
- [`packages/agent-factory/src/plan/owner-notes.ts`](../plan/owner-notes.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-notes.ts`](../plan/plan-notes.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](../plan/plan-stage.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](../plan/plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](../plan/plan-startable.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](../plan/plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](../plan/plan-supervisors.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](../plan/plan-views.ts.md)
- [`packages/agent-factory/src/plan/report-finding.ts`](../plan/report-finding.ts.md)
- [`packages/agent-factory/src/plan/run-kinds.ts`](../plan/run-kinds.ts.md)
- [`packages/agent-factory/src/pool/agent-usage.ts`](../pool/agent-usage.ts.md)
- [`packages/agent-factory/src/pool/app-claims.ts`](../pool/app-claims.ts.md)
- [`packages/agent-factory/src/pool/borrowed-folder.ts`](../pool/borrowed-folder.ts.md)
- [`packages/agent-factory/src/pool/core-budget.ts`](../pool/core-budget.ts.md)
- [`packages/agent-factory/src/pool/core-sizes.ts`](../pool/core-sizes.ts.md)
- [`packages/agent-factory/src/pool/pi-slots-folder.ts`](../pool/pi-slots-folder.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/release.ts`](../release.ts.md)
- [`packages/agent-factory/src/stats/cold-resumes.ts`](../stats/cold-resumes.ts.md)
- [`packages/agent-factory/src/stats/insights-card.ts`](../stats/insights-card.ts.md)
- [`packages/agent-factory/src/stats/insights-comparison.ts`](../stats/insights-comparison.ts.md)
- [`packages/agent-factory/src/stats/insights-machine.ts`](../stats/insights-machine.ts.md)
- [`packages/agent-factory/src/stats/insights-summary.ts`](../stats/insights-summary.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](../stats/insights.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/stats/reviews-export.ts`](../stats/reviews-export.ts.md)
- [`packages/agent-factory/src/task/after-merge.ts`](../task/after-merge.ts.md)
- [`packages/agent-factory/src/task/coder-hand-over.ts`](../task/coder-hand-over.ts.md)
- [`packages/agent-factory/src/task/coder-inbox.ts`](../task/coder-inbox.ts.md)
- [`packages/agent-factory/src/task/commitmsg.ts`](../task/commitmsg.ts.md)
- [`packages/agent-factory/src/task/diff-pages.ts`](../task/diff-pages.ts.md)
- [`packages/agent-factory/src/task/gate-progress.ts`](../task/gate-progress.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/hand-over-text.ts`](../task/hand-over-text.ts.md)
- [`packages/agent-factory/src/task/land-hook.ts`](../task/land-hook.ts.md)
- [`packages/agent-factory/src/task/landing-commit.ts`](../task/landing-commit.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/merge.ts`](../task/merge.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/task/output-limits.ts`](../task/output-limits.ts.md)
- [`packages/agent-factory/src/task/pipeline.ts`](../task/pipeline.ts.md)
- [`packages/agent-factory/src/task/prepare-branch.ts`](../task/prepare-branch.ts.md)
- [`packages/agent-factory/src/task/review-browser.ts`](../task/review-browser.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](../task/session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-shape.ts`](../task/task-shape.ts.md)
- [`packages/agent-factory/src/task/task-steps.ts`](../task/task-steps.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/task/upstream-runner.ts`](../task/upstream-runner.ts.md)
- [`packages/agent-factory/src/task/upstream.ts`](../task/upstream.ts.md)
- [`packages/agent-factory/src/task/worktree-sync.ts`](../task/worktree-sync.ts.md)
- [`packages/agent-factory/src/views/agent-view.ts`](../views/agent-view.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)
- [`packages/agent-factory/src/views/session-widget.ts`](../views/session-widget.ts.md)
- [`packages/agent-factory/src/views/task-detail.ts`](../views/task-detail.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](../views/view-rows.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](../views/wave-answers.ts.md)
- [`packages/agent-factory/src/wave-graph/goal-links.ts`](../wave-graph/goal-links.ts.md)
- [`packages/agent-factory/src/wave-graph/upstreams.ts`](../wave-graph/upstreams.ts.md)
- [`packages/agent-factory/src/wave-graph/waiting.ts`](../wave-graph/waiting.ts.md)
- [`packages/agent-factory/src/wave/coder-delivery.ts`](../wave/coder-delivery.ts.md)
- [`packages/agent-factory/src/wave/coder-seat.ts`](../wave/coder-seat.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/finding-rulings.ts`](../wave/finding-rulings.ts.md)
- [`packages/agent-factory/src/wave/gates-prove-runner.ts`](../wave/gates-prove-runner.ts.md)
- [`packages/agent-factory/src/wave/orchestration-closing.ts`](../wave/orchestration-closing.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](../wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/release-promotion.ts`](../wave/release-promotion.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/wave/review-preview.ts`](../wave/review-preview.ts.md)
- [`packages/agent-factory/src/wave/scout-caller.ts`](../wave/scout-caller.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](../wave/wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](../wave/wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](../wave/wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-kept.ts`](../wave/wave-kept.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](../wave/wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-map-update.ts`](../wave/wave-map-update.ts.md)
- [`packages/agent-factory/src/wave/wave-message.ts`](../wave/wave-message.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](../wave/wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-proof-gate.ts`](../wave/wave-proof-gate.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](../wave/wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](../wave/wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](../wave/wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](../wave/wave-sync.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](../wave/wave-task-start.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](../wave/wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](../wave/wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-test-kit.ts`](../wave/wave-test-kit.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)
- [`packages/agent-factory/src/wave/wave-wait.ts`](../wave/wave-wait.ts.md)
- [`packages/agent-factory/src/workspace/config-form.ts`](../workspace/config-form.ts.md)
- [`packages/agent-factory/src/workspace/runner-test-kit.ts`](../workspace/runner-test-kit.ts.md)
- [`packages/agent-factory/src/workspace/target-moved-runner.ts`](../workspace/target-moved-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-full-run.ts`](../workspace/workspace-full-run.ts.md)
- [`packages/agent-factory/src/workspace/workspace-land.ts`](../workspace/workspace-land.ts.md)
- [`packages/agent-factory/src/workspace/workspace-records.ts`](../workspace/workspace-records.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-log.ts`](../workspace/workspace-review-log.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review.ts`](../workspace/workspace-review.ts.md)
- [`packages/agent-factory/src/workspace/workspace-sync.ts`](../workspace/workspace-sync.ts.md)
- [`packages/agent-factory/src/workspace/workspace-turns.ts`](../workspace/workspace-turns.ts.md)
- [`packages/agent-factory/src/workspace/workspaces.ts`](../workspace/workspaces.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FactoryError`](#interface-FactoryError) | class | ×121 | ×407 | One sentence with a code, one of `FACTORY_ERROR_CODES`. | `packages/agent-factory/src/base/util.ts:42-51` |
| [`errorText`](#interface-errorText) | function | ×101 | ×243 |  | `packages/agent-factory/src/base/util.ts:79-81` |
| [`short`](#interface-short) | function | ×48 | ×206 | An id as the views show it: its first 8 characters. | `packages/agent-factory/src/base/util.ts:185-187` |
| [`ifMissing`](#interface-ifMissing) | re-export | ×45 | ×84 |  | `packages/agent-factory/src/base/util.ts:16` |
| [`writeAtomic`](#interface-writeAtomic) | re-export | ×38 | ×48 |  | `packages/agent-factory/src/base/util.ts:16` |
| [`oneLine`](#interface-oneLine) | function | ×24 | ×47 | One line: each newline with the whitespace around it becomes one space (git output in an error). | `packages/agent-factory/src/base/util.ts:167-169` |
| [`isRecord`](#interface-isRecord) | function | ×20 | ×58 |  | `packages/agent-factory/src/base/util.ts:109-111` |
| [`unlessRemoved`](#interface-unlessRemoved) | function | ×16 | ×19 | What `read` answers, null when what it names was removed. | `packages/agent-factory/src/base/util.ts:54-61` |
| [`plural`](#interface-plural) | function | ×15 | ×61 |  | `packages/agent-factory/src/base/util.ts:171-173` |
| [`isBusy`](#interface-isBusy) | re-export | ×14 | ×17 |  | `packages/agent-factory/src/base/util.ts:16` |
| [`nonEmpty`](#interface-nonEmpty) | function | ×14 | ×22 |  | `packages/agent-factory/src/base/util.ts:241-243` |
| [`outputTail`](#interface-outputTail) | function | ×13 | ×26 | The trimmed end of a command's output, `"killed"` when it printed nothing. | `packages/agent-factory/src/base/util.ts:131-133` |
| [`readJsonl`](#interface-readJsonl) | function | ×10 | ×19 | `jsonLines` of the file `path`; none when it does not exist. | `packages/agent-factory/src/base/util.ts:200-202` |
| [`dollars`](#interface-dollars) | function | ×9 | ×47 | `$2.10`; `?` for an unknown cost. | `packages/agent-factory/src/base/util.ts:195-197` |
| [`NO_USAGE`](#interface-NO_USAGE) | constant | ×8 | ×11 |  | `packages/agent-factory/src/base/util.ts:204` |
| [`addUsage`](#interface-addUsage) | function | ×8 | ×10 | `a` plus `b`, null when both are. | `packages/agent-factory/src/base/util.ts:207` |
| [`attemptUndo`](#interface-attemptUndo) | function | ×8 | ×19 | Runs one step of an undo or clean-up: a failure adds `what` with its error to `leftovers` instead of throwing. | `packages/agent-factory/src/base/util.ts:93-99` |
| [`fileStamp`](#interface-fileStamp) | function | ×7 | ×12 | What changes when a file is written: size and mtime; null when it is gone. | `packages/agent-factory/src/base/util.ts:19-22` |
| [`byId`](#interface-byId) | function | ×6 | ×6 | The item whose id is `id` or starts with it; an empty id is `invalid`, none `not_found`, several `invalid`. | `packages/agent-factory/src/base/util.ts:230-239` |
| [`duration`](#interface-duration) | function | ×6 | ×37 | Milliseconds as whole minutes, rounded: `41m`, `1h06m`. | `packages/agent-factory/src/base/util.ts:161-164` |
| [`FactoryErrorCode`](#interface-FactoryErrorCode) | type | ×5 | ×4 |  | `packages/agent-factory/src/base/util.ts:28` |
| [`jsonLines`](#interface-jsonLines) | re-export | ×5 | ×7 |  | `packages/agent-factory/src/base/util.ts:16` |
| [`kiloTokens`](#interface-kiloTokens) | function | ×5 | ×11 | `115k`. | `packages/agent-factory/src/base/util.ts:190-192` |
| [`cacheHitRate`](#interface-cacheHitRate) | function | ×4 | ×4 | Cache reads over all input tokens (input + cacheRead + cacheWrite), 0..1; null without input tokens. | `packages/agent-factory/src/base/util.ts:216-220` |
| [`checked`](#interface-checked) | function | ×4 | ×4 | `value` when `validator` accepts it, else `invalid`: `&lt;name>: &lt;field> &lt;why>; ...`, the field a dotted JSON Pointer… | `packages/agent-factory/src/base/util.ts:67-71` |
| [`contentText`](#interface-contentText) | function | ×4 | ×5 | The text of a message's or tool result's content. | `packages/agent-factory/src/base/util.ts:114-121` |
| [`withLeftovers`](#interface-withLeftovers) | function | ×4 | ×6 | `error` itself, its message now also naming what an undo after it left over; its class and code stay. | `packages/agent-factory/src/base/util.ts:102-107` |
| [`FactoryErrorDetail`](#interface-FactoryErrorDetail) | type | ×3 | ×3 | - `force`: a refused `tasks.remove` that `force: true` would carry out | `packages/agent-factory/src/base/util.ts:39` |
| [`piUsage`](#interface-piUsage) | function | ×3 | ×3 | Pi's `usage` of one assistant message, a field it left out counted 0; null without one. | `packages/agent-factory/src/base/util.ts:223-227` |
| [`quantile`](#interface-quantile) | function | ×3 | ×6 | The value at `share` (0 to 1) of ascending `sorted`, interpolated linearly at position (n − 1) × share; null for none. | `packages/agent-factory/src/base/util.ts:152-158` |
| [`ERROR_TAIL_CHARS`](#interface-ERROR_TAIL_CHARS) | constant | ×2 | ×3 | How much of a failed command's output an error message keeps. | `packages/agent-factory/src/base/util.ts:25` |
| [`allEnded`](#interface-allEnded) | function | ×2 | ×7 | The results of steps that run at once. A failure is thrown only when all have ended, so no step still writes while the… | `packages/agent-factory/src/base/util.ts:87-90` |
| [`errorLine`](#interface-errorLine) | function | ×2 | ×2 | The line of a failed command's output that states its error (of several the first: a cause follows its error), else its… | `packages/agent-factory/src/base/util.ts:140-144` |
| [`shellWord`](#interface-shellWord) | function | ×2 | ×2 | `word` as one word of a shell command, quoted where the shell would read it otherwise. | `packages/agent-factory/src/base/util.ts:248-250` |
| [`splitTitle`](#interface-splitTitle) | function | ×2 | ×4 | A title split at its conventional prefix; no prefix leaves `prefix` empty. | `packages/agent-factory/src/base/util.ts:179-182` |
| [`toCents`](#interface-toCents) | function | ×2 | ×5 | A cost in dollars as whole cents, the unit of `FactoryCard.cost`; undefined while unknown. | `packages/agent-factory/src/base/util.ts:147-149` |
| [`unknownKeyPaths`](#interface-unknownKeyPaths) | function | ×2 | ×2 | The path of every key in `value` that `validator`'s closed objects do not name, whatever else is wrong with it. | `packages/agent-factory/src/base/util.ts:74-77` |
| [`withoutPaths`](#interface-withoutPaths) | function | ×2 | ×2 | Every absolute path in free text as `&lt;path>` (one rule for the agent view and a wave's stage details). | `packages/agent-factory/src/base/util.ts:253-255` |
| [`FACTORY_ERROR_CODES`](#interface-FACTORY_ERROR_CODES) | constant | ×1 | ×1 |  | `packages/agent-factory/src/base/util.ts:27` |
| [`rangedReadInput`](#interface-rangedReadInput) | function | ×1 | ×1 | The input of a `read` without a range, ranged from the file start; null for any other call. A range is the only read… | `packages/agent-factory/src/base/util.ts:125-128` |
| [`NoWorktree`](#interface-NoWorktree) | type | ×0 | ×0 | Why a repository's sessions get no worktree: its target branch holds no `factory.yaml`, or that says `worktree: false`. | `packages/agent-factory/src/base/util.ts:31` |

<a id="interface-FactoryError"></a>

**`FactoryError`** · `packages/agent-factory/src/base/util.ts:42-51` · class · ×121 files · ×407 uses

```ts
export class FactoryError extends Error
```

One sentence with a code, one of `FACTORY_ERROR_CODES`.

<a id="interface-errorText"></a>

**`errorText`** · `packages/agent-factory/src/base/util.ts:79-81` · function · ×101 files · ×243 uses

```ts
export function errorText(error: unknown): string
```

<a id="interface-short"></a>

**`short`** · `packages/agent-factory/src/base/util.ts:185-187` · function · ×48 files · ×206 uses

```ts
export function short(id: string | null | undefined): string
```

An id as the views show it: its first 8 characters.

<a id="interface-ifMissing"></a>

**`ifMissing`** · `packages/agent-factory/src/base/util.ts:16` · re-export · ×45 files · ×84 uses

<a id="interface-writeAtomic"></a>

**`writeAtomic`** · `packages/agent-factory/src/base/util.ts:16` · re-export · ×38 files · ×48 uses

<a id="interface-oneLine"></a>

**`oneLine`** · `packages/agent-factory/src/base/util.ts:167-169` · function · ×24 files · ×47 uses

```ts
export function oneLine(text: string): string
```

One line: each newline with the whitespace around it becomes one space (git output in an error).

<a id="interface-isRecord"></a>

**`isRecord`** · `packages/agent-factory/src/base/util.ts:109-111` · function · ×20 files · ×58 uses

```ts
export function isRecord(value: unknown): value is Record<string, unknown>
```

<a id="interface-unlessRemoved"></a>

**`unlessRemoved`** · `packages/agent-factory/src/base/util.ts:54-61` · function · ×16 files · ×19 uses

```ts
export async function unlessRemoved<T>(read: Promise<T>): Promise<T | null>
```

What `read` answers, null when what it names was removed.

<a id="interface-plural"></a>

**`plural`** · `packages/agent-factory/src/base/util.ts:171-173` · function · ×15 files · ×61 uses

```ts
export function plural(count: number, word: string): string
```

<a id="interface-isBusy"></a>

**`isBusy`** · `packages/agent-factory/src/base/util.ts:16` · re-export · ×14 files · ×17 uses

<a id="interface-nonEmpty"></a>

**`nonEmpty`** · `packages/agent-factory/src/base/util.ts:241-243` · function · ×14 files · ×22 uses

```ts
export function nonEmpty(value: unknown): string | undefined
```

<a id="interface-outputTail"></a>

**`outputTail`** · `packages/agent-factory/src/base/util.ts:131-133` · function · ×13 files · ×26 uses

```ts
export function outputTail(output: string, chars: number = ERROR_TAIL_CHARS): string
```

The trimmed end of a command's output, `"killed"` when it printed nothing.

<a id="interface-readJsonl"></a>

**`readJsonl`** · `packages/agent-factory/src/base/util.ts:200-202` · function · ×10 files · ×19 uses

```ts
export async function readJsonl<T = Record<string, unknown>>(path: string): Promise<T[]>
```

`jsonLines` of the file `path`; none when it does not exist.

<a id="interface-dollars"></a>

**`dollars`** · `packages/agent-factory/src/base/util.ts:195-197` · function · ×9 files · ×47 uses

```ts
export function dollars(cost: number | null): string
```

`$2.10`; `?` for an unknown cost.

<a id="interface-NO_USAGE"></a>

**`NO_USAGE`** · `packages/agent-factory/src/base/util.ts:204` · constant · ×8 files · ×11 uses

```ts
export const NO_USAGE: Usage
```

<a id="interface-addUsage"></a>

**`addUsage`** · `packages/agent-factory/src/base/util.ts:207` · function · ×8 files · ×10 uses

```ts
export function addUsage(a: Usage, b: Usage | null): Usage
```

`a` plus `b`, null when both are.

<a id="interface-attemptUndo"></a>

**`attemptUndo`** · `packages/agent-factory/src/base/util.ts:93-99` · function · ×8 files · ×19 uses

```ts
export async function attemptUndo(leftovers: string[], what: string, step: () => Promise<unknown>): Promise<void>
```

Runs one step of an undo or clean-up: a failure adds `what` with its error to `leftovers` instead of throwing.

<a id="interface-fileStamp"></a>

**`fileStamp`** · `packages/agent-factory/src/base/util.ts:19-22` · function · ×7 files · ×12 uses

```ts
export function fileStamp(path: string): string | null
```

What changes when a file is written: size and mtime; null when it is gone.

<a id="interface-byId"></a>

**`byId`** · `packages/agent-factory/src/base/util.ts:230-239` · function · ×6 files · ×6 uses

```ts
export function byId<T>(items: readonly T[], idOf: (item: T) => string, id: unknown, noun: string): T
```

The item whose id is `id` or starts with it; an empty id is `invalid`, none `not_found`, several `invalid`.

<a id="interface-duration"></a>

**`duration`** · `packages/agent-factory/src/base/util.ts:161-164` · function · ×6 files · ×37 uses

```ts
export function duration(ms: number): string
```

Milliseconds as whole minutes, rounded: `41m`, `1h06m`.

<a id="interface-FactoryErrorCode"></a>

**`FactoryErrorCode`** · `packages/agent-factory/src/base/util.ts:28` · type · ×5 files · ×4 uses

```ts
export type FactoryErrorCode
```

<a id="interface-jsonLines"></a>

**`jsonLines`** · `packages/agent-factory/src/base/util.ts:16` · re-export · ×5 files · ×7 uses

<a id="interface-kiloTokens"></a>

**`kiloTokens`** · `packages/agent-factory/src/base/util.ts:190-192` · function · ×5 files · ×11 uses

```ts
export function kiloTokens(tokens: number): string
```

`115k`.

<a id="interface-cacheHitRate"></a>

**`cacheHitRate`** · `packages/agent-factory/src/base/util.ts:216-220` · function · ×4 files · ×4 uses

```ts
export function cacheHitRate(usage: Usage | null): number | null
```

Cache reads over all input tokens (input + cacheRead + cacheWrite), 0..1; null without input tokens.

<a id="interface-checked"></a>

**`checked`** · `packages/agent-factory/src/base/util.ts:67-71` · function · ×4 files · ×4 uses

```ts
export function checked<T>(validator: Validator<T>, value: unknown, name: string): T
```

`value` when `validator` accepts it, else `invalid`: `<name>: <field> <why>; ...`, the field a dotted JSON Pointer
(`/tasks/0/key` reads `tasks.0.key`), the root `params`.

<a id="interface-contentText"></a>

**`contentText`** · `packages/agent-factory/src/base/util.ts:114-121` · function · ×4 files · ×5 uses

```ts
export function contentText(content: unknown): string
```

The text of a message's or tool result's content.

<a id="interface-withLeftovers"></a>

**`withLeftovers`** · `packages/agent-factory/src/base/util.ts:102-107` · function · ×4 files · ×6 uses

```ts
export function withLeftovers(error: unknown, leftovers: readonly string[]): unknown
```

`error` itself, its message now also naming what an undo after it left over; its class and code stay.

<a id="interface-FactoryErrorDetail"></a>

**`FactoryErrorDetail`** · `packages/agent-factory/src/base/util.ts:39` · type · ×3 files · ×3 uses

```ts
export type FactoryErrorDetail
```

- `force`: a refused `tasks.remove` that `force: true` would carry out
- `field`: the field of the setup form an invalid value stands in, its path joined by dots
- `noWorktree`: a refused `workspaces.open` whose session belongs in the main checkout
- `unrelatedHistory`: a workspace whose branch shares no commit with its target; its agent can still work and move the branch

<a id="interface-piUsage"></a>

**`piUsage`** · `packages/agent-factory/src/base/util.ts:223-227` · function · ×3 files · ×3 uses

```ts
export function piUsage(raw: unknown): Usage | null
```

Pi's `usage` of one assistant message, a field it left out counted 0; null without one.

<a id="interface-quantile"></a>

**`quantile`** · `packages/agent-factory/src/base/util.ts:152-158` · function · ×3 files · ×6 uses

```ts
export function quantile(sorted: readonly number[], share: number): number | null
```

The value at `share` (0 to 1) of ascending `sorted`, interpolated linearly at position (n − 1) × share; null for none.

<a id="interface-ERROR_TAIL_CHARS"></a>

**`ERROR_TAIL_CHARS`** · `packages/agent-factory/src/base/util.ts:25` · constant · ×2 files · ×3 uses

```ts
export const ERROR_TAIL_CHARS
```

How much of a failed command's output an error message keeps.

<a id="interface-allEnded"></a>

**`allEnded`** · `packages/agent-factory/src/base/util.ts:87-90` · function · ×2 files · ×7 uses

```ts
export async function allEnded<Steps extends readonly unknown[] | []>(steps: Steps): Promise<{ -readonly [Index in keyof Steps]: Awaited<Steps[Index]> }>
```

The results of steps that run at once. A failure is thrown only when all have ended, so no step still writes while the
caller cleans up; of several the one listed first is thrown.

<a id="interface-errorLine"></a>

**`errorLine`** · `packages/agent-factory/src/base/util.ts:140-144` · function · ×2 files · ×2 uses

```ts
export function errorLine(output: string): string
```

The line of a failed command's output that states its error (of several the first: a cause follows its error), else its last line; "" without output.

<a id="interface-shellWord"></a>

**`shellWord`** · `packages/agent-factory/src/base/util.ts:248-250` · function · ×2 files · ×2 uses

```ts
export function shellWord(word: string): string
```

`word` as one word of a shell command, quoted where the shell would read it otherwise.

<a id="interface-splitTitle"></a>

**`splitTitle`** · `packages/agent-factory/src/base/util.ts:179-182` · function · ×2 files · ×4 uses

```ts
export function splitTitle(title: string): { prefix: string; text: string }
```

A title split at its conventional prefix; no prefix leaves `prefix` empty.

<a id="interface-toCents"></a>

**`toCents`** · `packages/agent-factory/src/base/util.ts:147-149` · function · ×2 files · ×5 uses

```ts
export function toCents(dollars: number | null | undefined): number | undefined
```

A cost in dollars as whole cents, the unit of `FactoryCard.cost`; undefined while unknown.

<a id="interface-unknownKeyPaths"></a>

**`unknownKeyPaths`** · `packages/agent-factory/src/base/util.ts:74-77` · function · ×2 files · ×2 uses

```ts
export function unknownKeyPaths(validator: Validator<unknown>, value: unknown): string[][]
```

The path of every key in `value` that `validator`'s closed objects do not name, whatever else is wrong with it.

<a id="interface-withoutPaths"></a>

**`withoutPaths`** · `packages/agent-factory/src/base/util.ts:253-255` · function · ×2 files · ×2 uses

```ts
export function withoutPaths(text: string): string
```

Every absolute path in free text as `<path>` (one rule for the agent view and a wave's stage details).

<a id="interface-FACTORY_ERROR_CODES"></a>

**`FACTORY_ERROR_CODES`** · `packages/agent-factory/src/base/util.ts:27` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_ERROR_CODES
```

<a id="interface-rangedReadInput"></a>

**`rangedReadInput`** · `packages/agent-factory/src/base/util.ts:125-128` · function · ×1 files · ×1 uses

```ts
export function rangedReadInput(tool: string, input: unknown): Record<string, unknown> | null
```

The input of a `read` without a range, ranged from the file start; null for any other call. A range is the only read
pi-rtk-optimizer's compaction leaves whole.

<a id="interface-NoWorktree"></a>

**`NoWorktree`** · `packages/agent-factory/src/base/util.ts:31` · type · ×0 files · ×0 uses

```ts
export type NoWorktree
```

Why a repository's sessions get no worktree: its target branch holds no `factory.yaml`, or that says `worktree: false`.
