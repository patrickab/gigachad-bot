# `packages/agent-factory/src/figures-export-sample.json`

Made-up example answer of the factory's figures export, for readers that are not TypeScript

It shows one row or more of every kind the export holds: waves, tasks, agents, reviews, workspace reviews, gate runs and messages. Known values stand beside unknown ones, so a reader can be tried against both.

Consumes:
- The `figures.export` sample of `answer-samples.ts`, written out by the answer sample script

Provides:
- An example of version 1 of `figures.export`, with a merged, covered wave and a cancelled, uncovered one whose figures are mostly null

Invariants:
- Never edited by hand: change the fixtures and run `bun scripts/answer-samples.ts` again

Facts:
- Its review ids (`review-1`, `review-2` and the workspace reviews') are the ones the review findings and review texts samples refer to
- `release` is null, as in an answer computed from a checkout

## Directory

- [`packages/agent-factory/src/`](../src.md)
