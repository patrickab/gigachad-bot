# `packages/agent-factory/src/review-texts-sample.json`

Made-up example answer of the factory's review texts export, for readers that are not TypeScript

A review's texts are the prompt parts sent, the paths and patch shown to the reviewer and its report. The sample holds two reviews with all of them and one with none recorded.

Consumes:
- The `reviews.texts` sample of `answer-samples.ts`, written out by the answer sample script

Provides:
- An example of version 1 of `reviews.texts`, including a row whose fields besides the id are all null

Invariants:
- Never edited by hand: change the fixtures and run `bun scripts/answer-samples.ts` again

Facts:
- Its ids are those of reviews and workspace reviews in the figures export sample

## Directory

- [`packages/agent-factory/src/`](../src.md)
