# `packages/agent-factory/scripts/answer-samples.ts`

Regenerates the published sample answers and notices of the factory and the record of the answers' shapes.
Entry: Command that regenerates the published sample answers

Other programs read the factory's JSON answers and notice texts, and an answer's reader is often older than the factory itself. The samples show them one real answer per published action and notices as the factory words them, and the recorded shapes let the tests notice when an answer changes. A developer runs this script after changing an answer, a notice or the fixture they are built from.

Consumes:
- The sample answers, sample notices and shape rules in `src/views/view-fixtures.ts`
- The actions tier's notice builder (`namespaceNotices`), which it hands to the sample notices
- The committed shape file, when there is one

Provides:
- `src/answer-samples.ts`, typed so that the type check verifies each sample
- `src/answer-shapes.json`, the key paths of each answer
- The samples of `figures.export`, `reviews.findings` and `reviews.texts` as plain JSON files in `src/` for readers outside TypeScript

Invariants:
- The generated module imports only the published answer types, a closed set the answers test holds it to

State:
- Overwrites the generated files in `src/`

Facts:
- The answers test fails after a change of a sample answer or notice until this script has run; after a removed or retyped path it goes on failing until that answer's version is raised too
- A newly published action has to be added to the type list written inside this script, not only to the fixtures; one also needed as a JSON file goes into the script's list of those files
- Notices have no recorded shape or version: the shape file covers the answers alone
- Without a committed shape file every entry counts as new

## Directory

- [`packages/agent-factory/scripts/`](../scripts.md)

## Imports

- [`packages/agent-factory/src/actions/namespaces.ts`](../src/actions/namespaces.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../src/views/view-fixtures.ts.md)
