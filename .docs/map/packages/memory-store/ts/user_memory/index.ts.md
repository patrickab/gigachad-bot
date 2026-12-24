# `packages/memory-store/ts/user_memory/index.ts`

Library entry of the user memory: the reads, edits, agent tools, prompt block and pages other packages may import.
Entry: Library entry `memory-store/user-memory`

Published as `memory-store/user-memory`. User memory is the topic tree of lasting facts about the user that agents read and write.

Consumes:
- The modules beside it, whose public part it selects

Provides:
- The complete public API of the user memory plugin

Invariants:
- gigachad-bot imports this file as TypeScript source: no module behind it may import a non-TypeScript file or read one at import

Facts:
- The package's root entry does not reach user memory; it is available only through this entry

## Directory

- [`packages/memory-store/ts/user_memory/`](../user_memory.md)

## Imports

- [`packages/memory-store/ts/user_memory/edit.ts`](edit.ts.md)
- [`packages/memory-store/ts/user_memory/prompt.ts`](prompt.ts.md)
- [`packages/memory-store/ts/user_memory/tools.ts`](tools.ts.md)
- [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EditResult`](topics.ts.md#interface-EditResult) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/topics.ts | `packages/memory-store/ts/user_memory/index.ts:17` |
| [`Topic`](topics.ts.md#interface-Topic) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/topics.ts | `packages/memory-store/ts/user_memory/index.ts:18` |
| [`TopicEdit`](topics.ts.md#interface-TopicEdit) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/topics.ts | `packages/memory-store/ts/user_memory/index.ts:19` |
| [`TopicFact`](topics.ts.md#interface-TopicFact) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/topics.ts | `packages/memory-store/ts/user_memory/index.ts:20` |
| [`TopicNode`](topics.ts.md#interface-TopicNode) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/topics.ts | `packages/memory-store/ts/user_memory/index.ts:21` |
| [`USER_MEMORY_RULES`](prompt.ts.md#interface-USER_MEMORY_RULES) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/prompt.ts | `packages/memory-store/ts/user_memory/index.ts:11` |
| [`USER_MEMORY_TOOLS`](tools.ts.md#interface-USER_MEMORY_TOOLS) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/tools.ts | `packages/memory-store/ts/user_memory/index.ts:12` |
| [`UserMemoryError`](topics.ts.md#interface-UserMemoryError) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/topics.ts | `packages/memory-store/ts/user_memory/index.ts:16` |
| [`UserMemoryErrorCode`](topics.ts.md#interface-UserMemoryErrorCode) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/topics.ts | `packages/memory-store/ts/user_memory/index.ts:22` |
| [`UserMemoryOptions`](topics.ts.md#interface-UserMemoryOptions) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/topics.ts | `packages/memory-store/ts/user_memory/index.ts:23` |
| [`UserMemoryToolContext`](tools.ts.md#interface-UserMemoryToolContext) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/tools.ts | `packages/memory-store/ts/user_memory/index.ts:12` |
| [`UserMemoryToolName`](tools.ts.md#interface-UserMemoryToolName) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/tools.ts | `packages/memory-store/ts/user_memory/index.ts:12` |
| [`callUserMemoryTool`](tools.ts.md#interface-callUserMemoryTool) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/tools.ts | `packages/memory-store/ts/user_memory/index.ts:12` |
| [`editTopics`](edit.ts.md#interface-editTopics) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/edit.ts | `packages/memory-store/ts/user_memory/index.ts:10` |
| [`readTopic`](topics.ts.md#interface-readTopic) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/topics.ts | `packages/memory-store/ts/user_memory/index.ts:14` |
| [`topicTree`](topics.ts.md#interface-topicTree) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/topics.ts | `packages/memory-store/ts/user_memory/index.ts:15` |
| [`userMemoryPromptBlock`](prompt.ts.md#interface-userMemoryPromptBlock) | re-export | ×0 | ×0 | from packages/memory-store/ts/user_memory/prompt.ts | `packages/memory-store/ts/user_memory/index.ts:11` |

<a id="interface-EditResult"></a>

**`EditResult`** · `packages/memory-store/ts/user_memory/index.ts:17` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md#interface-EditResult)

<a id="interface-Topic"></a>

**`Topic`** · `packages/memory-store/ts/user_memory/index.ts:18` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md#interface-Topic)

<a id="interface-TopicEdit"></a>

**`TopicEdit`** · `packages/memory-store/ts/user_memory/index.ts:19` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md#interface-TopicEdit)

<a id="interface-TopicFact"></a>

**`TopicFact`** · `packages/memory-store/ts/user_memory/index.ts:20` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md#interface-TopicFact)

<a id="interface-TopicNode"></a>

**`TopicNode`** · `packages/memory-store/ts/user_memory/index.ts:21` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md#interface-TopicNode)

<a id="interface-USER_MEMORY_RULES"></a>

**`USER_MEMORY_RULES`** · `packages/memory-store/ts/user_memory/index.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/prompt.ts`](prompt.ts.md#interface-USER_MEMORY_RULES)

<a id="interface-USER_MEMORY_TOOLS"></a>

**`USER_MEMORY_TOOLS`** · `packages/memory-store/ts/user_memory/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/tools.ts`](tools.ts.md#interface-USER_MEMORY_TOOLS)

<a id="interface-UserMemoryError"></a>

**`UserMemoryError`** · `packages/memory-store/ts/user_memory/index.ts:16` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md#interface-UserMemoryError)

<a id="interface-UserMemoryErrorCode"></a>

**`UserMemoryErrorCode`** · `packages/memory-store/ts/user_memory/index.ts:22` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md#interface-UserMemoryErrorCode)

<a id="interface-UserMemoryOptions"></a>

**`UserMemoryOptions`** · `packages/memory-store/ts/user_memory/index.ts:23` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md#interface-UserMemoryOptions)

<a id="interface-UserMemoryToolContext"></a>

**`UserMemoryToolContext`** · `packages/memory-store/ts/user_memory/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/tools.ts`](tools.ts.md#interface-UserMemoryToolContext)

<a id="interface-UserMemoryToolName"></a>

**`UserMemoryToolName`** · `packages/memory-store/ts/user_memory/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/tools.ts`](tools.ts.md#interface-UserMemoryToolName)

<a id="interface-callUserMemoryTool"></a>

**`callUserMemoryTool`** · `packages/memory-store/ts/user_memory/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/tools.ts`](tools.ts.md#interface-callUserMemoryTool)

<a id="interface-editTopics"></a>

**`editTopics`** · `packages/memory-store/ts/user_memory/index.ts:10` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/edit.ts`](edit.ts.md#interface-editTopics)

<a id="interface-readTopic"></a>

**`readTopic`** · `packages/memory-store/ts/user_memory/index.ts:14` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md#interface-readTopic)

<a id="interface-topicTree"></a>

**`topicTree`** · `packages/memory-store/ts/user_memory/index.ts:15` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/topics.ts`](topics.ts.md#interface-topicTree)

<a id="interface-userMemoryPromptBlock"></a>

**`userMemoryPromptBlock`** · `packages/memory-store/ts/user_memory/index.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/user_memory/prompt.ts`](prompt.ts.md#interface-userMemoryPromptBlock)
