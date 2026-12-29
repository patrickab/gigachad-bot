# `packages/agent-factory/src/review-findings-sample.json`

Made-up example answer of the factory's review findings export, for readers that are not TypeScript

Its findings cover the outcomes a reader has to handle: fixed and settled, rejected and then ruled on, left open, and one of a workspace review with nothing recorded after it.

Consumes:
- The `reviews.findings` sample of `answer-samples.ts`, written out by the answer sample script

Provides:
- An example of version 1 of `reviews.findings`, with high and medium findings, null line, scenario and fix, and dropped and open points

Invariants:
- Never edited by hand: change the fixtures and run `bun scripts/answer-samples.ts` again

Facts:
- Its `review` ids are those of reviews and workspace reviews in the figures export sample

## Directory

- [`packages/agent-factory/src/`](../src.md)
