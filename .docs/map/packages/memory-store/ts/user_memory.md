# `packages/memory-store/ts/user_memory`

?

## Parent

- [`packages/memory-store/ts/`](../ts.md)

## Contents

| Name                                    | Description |
| --------------------------------------- | --- |
| [`edit.ts`](user_memory/edit.ts.md)     | Applies every change to the user's memory topics: adding, changing, moving, removing and purging facts and topics. |
| [`index.ts`](user_memory/index.ts.md)   | Library entry of the user memory: the reads, edits, agent tools, prompt block and pages other packages may import. |
| [`lines.ts`](user_memory/lines.ts.md)   | Formats what agents see of the user memory: the topic tree, a topic's facts and the result line of each edit. |
| [`pages.ts`](user_memory/pages.ts.md)   | Renders the user memory as markdown pages for a person to read, one page per topic, and syncs them to a folder. |
| [`prompt.ts`](user_memory/prompt.ts.md) | Holds the rules telling agents when and how to remember, and builds the memory part of a thread's prompt. |
| [`tools.ts`](user_memory/tools.ts.md)   | Defines the four tools through which agents list, read, save and edit the user memory, and runs their calls. |
| [`topics.ts`](user_memory/topics.ts.md) | Defines what a user memory topic is, where it lies on disk and how it is read from its log. |

## Entry points

- [`packages/memory-store/ts/user_memory/index.ts`](user_memory/index.ts.md) — Library entry `memory-store/user-memory`

## Imports from

- [`packages/memory-store/ts/`](../ts.md)
