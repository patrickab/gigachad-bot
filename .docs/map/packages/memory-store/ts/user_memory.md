# `packages/memory-store/ts/user_memory`

Long-term memory about the user: a tree of topics with lasting facts that agents read and edit through tools.

Other packages import it through its own library entry, `memory-store/user-memory`; the package's main entry does not include it.

Each topic is a log of facts, and replaying the log gives the topic's current state (`topics.ts`); edits append to it, and only a purge rewrites it. A thread's prompt receives the rules for remembering, every pinned topic in full and an index of all topics (`prompt.ts`), so the agent knows what it can look up. Its tool calls go through `tools.ts`: reads are answered from `topics.ts`, and changes go to the editor (`edit.ts`), which under one lock checks all edits of a call in memory and then writes them. When an edit fails, none of the call's edits that name the same topic are applied, while its edits that name other topics still are unless they fail themselves. For people, `pages.ts` renders the topics as a folder of markdown pages, only when called: an edit does not refresh them.

## Boundaries

- Other packages use only `index.ts`; the files behind it are internal
- No file here may import a non-TypeScript file or read one at import: gigachad-bot loads this code as TypeScript source
- Memory logic stays out of `tools.ts`, which defines the tools, checks arguments, passes calls on (a fact without a topic to the inbox) and turns answers into text

## Where to change

- Change what agents are told about when and how to remember: `packages/memory-store/ts/user_memory/prompt.ts`
- Add or change an edit that agents can make: `packages/memory-store/ts/user_memory/edit.ts`, `packages/memory-store/ts/user_memory/prompt.ts`, `packages/memory-store/ts/user_memory/tools.ts`
- Change how topics, facts and results read in tool answers and the prompt: `packages/memory-store/ts/user_memory/lines.ts`
- Change how topics are stored or nested on disk: `packages/memory-store/ts/user_memory/edit.ts`, `packages/memory-store/ts/user_memory/topics.ts`

## Parent

- [`packages/memory-store/ts/`](../ts.md)

## Contents

| Name                                    | Description |
| --------------------------------------- | --- |
| [`edit.ts`](user_memory/edit.ts.md)     | Applies every change to the user's memory topics: adding, changing, moving, removing and purging facts and topics. |
| [`index.ts`](user_memory/index.ts.md)   | Library entry of the user memory: the reads, edits, agent tools, prompt block and pages other packages may import. |
| [`lines.ts`](user_memory/lines.ts.md)   | Formats what agents see of the user memory: the topic tree, a topic's facts and the result line of each edit. |
| [`prompt.ts`](user_memory/prompt.ts.md) | Holds the rules telling agents when and how to remember, and builds the memory part of a thread's prompt. |
| [`tools.ts`](user_memory/tools.ts.md)   | Defines the four tools through which agents list, read, save and edit the user memory, and runs their calls. |
| [`topics.ts`](user_memory/topics.ts.md) | Defines what a user memory topic is, where it lies on disk and how it is read from its log. |

## Entry points

- [`packages/memory-store/ts/user_memory/index.ts`](user_memory/index.ts.md) — Library entry `memory-store/user-memory`

## Imports from

- [`packages/memory-store/ts/`](../ts.md)
