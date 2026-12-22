# `ts/user_memory/index.ts`

Library entry of the user_memory plugin, published as `memory-store/user-memory` (package.json `exports`).

## Directory

- [`ts/user_memory/`](../user_memory.md)

## Imports

- [`ts/render/sync.ts`](../render/sync.ts.md)
- [`ts/user_memory/edit.ts`](edit.ts.md)
- [`ts/user_memory/pages.ts`](pages.ts.md)
- [`ts/user_memory/prompt.ts`](prompt.ts.md)
- [`ts/user_memory/tools.ts`](tools.ts.md)
- [`ts/user_memory/topics.ts`](topics.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EditResult`](topics.ts.md#interface-EditResult) | re-export | ×0 | ×0 | from ts/user_memory/topics.ts | `ts/user_memory/index.ts:19` |
| [`SyncResult`](../render/sync.ts.md#interface-SyncResult) | re-export | ×0 | ×0 | from ts/render/sync.ts | `ts/user_memory/index.ts:27` |
| [`Topic`](topics.ts.md#interface-Topic) | re-export | ×0 | ×0 | from ts/user_memory/topics.ts | `ts/user_memory/index.ts:20` |
| [`TopicEdit`](topics.ts.md#interface-TopicEdit) | re-export | ×0 | ×0 | from ts/user_memory/topics.ts | `ts/user_memory/index.ts:21` |
| [`TopicFact`](topics.ts.md#interface-TopicFact) | re-export | ×0 | ×0 | from ts/user_memory/topics.ts | `ts/user_memory/index.ts:22` |
| [`TopicNode`](topics.ts.md#interface-TopicNode) | re-export | ×0 | ×0 | from ts/user_memory/topics.ts | `ts/user_memory/index.ts:23` |
| [`USER_MEMORY_RULES`](prompt.ts.md#interface-USER_MEMORY_RULES) | re-export | ×0 | ×0 | from ts/user_memory/prompt.ts | `ts/user_memory/index.ts:13` |
| [`USER_MEMORY_TOOLS`](tools.ts.md#interface-USER_MEMORY_TOOLS) | re-export | ×0 | ×0 | from ts/user_memory/tools.ts | `ts/user_memory/index.ts:14` |
| [`UserMemoryError`](topics.ts.md#interface-UserMemoryError) | re-export | ×0 | ×0 | from ts/user_memory/topics.ts | `ts/user_memory/index.ts:18` |
| [`UserMemoryErrorCode`](topics.ts.md#interface-UserMemoryErrorCode) | re-export | ×0 | ×0 | from ts/user_memory/topics.ts | `ts/user_memory/index.ts:24` |
| [`UserMemoryOptions`](topics.ts.md#interface-UserMemoryOptions) | re-export | ×0 | ×0 | from ts/user_memory/topics.ts | `ts/user_memory/index.ts:25` |
| [`UserMemoryToolContext`](tools.ts.md#interface-UserMemoryToolContext) | re-export | ×0 | ×0 | from ts/user_memory/tools.ts | `ts/user_memory/index.ts:14` |
| [`UserMemoryToolName`](tools.ts.md#interface-UserMemoryToolName) | re-export | ×0 | ×0 | from ts/user_memory/tools.ts | `ts/user_memory/index.ts:14` |
| [`callUserMemoryTool`](tools.ts.md#interface-callUserMemoryTool) | re-export | ×0 | ×0 | from ts/user_memory/tools.ts | `ts/user_memory/index.ts:14` |
| [`editTopics`](edit.ts.md#interface-editTopics) | re-export | ×0 | ×0 | from ts/user_memory/edit.ts | `ts/user_memory/index.ts:11` |
| [`readTopic`](topics.ts.md#interface-readTopic) | re-export | ×0 | ×0 | from ts/user_memory/topics.ts | `ts/user_memory/index.ts:16` |
| [`renderTopicPages`](pages.ts.md#interface-renderTopicPages) | re-export | ×0 | ×0 | from ts/user_memory/pages.ts | `ts/user_memory/index.ts:12` |
| [`syncTopicPages`](pages.ts.md#interface-syncTopicPages) | re-export | ×0 | ×0 | from ts/user_memory/pages.ts | `ts/user_memory/index.ts:12` |
| [`topicTree`](topics.ts.md#interface-topicTree) | re-export | ×0 | ×0 | from ts/user_memory/topics.ts | `ts/user_memory/index.ts:17` |
| [`userMemoryPromptBlock`](prompt.ts.md#interface-userMemoryPromptBlock) | re-export | ×0 | ×0 | from ts/user_memory/prompt.ts | `ts/user_memory/index.ts:13` |

<a id="interface-EditResult"></a>

**`EditResult`** · `ts/user_memory/index.ts:19` · re-export · ×0 files · ×0 uses

Defined in [`ts/user_memory/topics.ts`](topics.ts.md#interface-EditResult)

<a id="interface-SyncResult"></a>

**`SyncResult`** · `ts/user_memory/index.ts:27` · re-export · ×0 files · ×0 uses

Defined in [`ts/render/sync.ts`](../render/sync.ts.md#interface-SyncResult)

<a id="interface-Topic"></a>

**`Topic`** · `ts/user_memory/index.ts:20` · re-export · ×0 files · ×0 uses

Defined in [`ts/user_memory/topics.ts`](topics.ts.md#interface-Topic)

<a id="interface-TopicEdit"></a>

**`TopicEdit`** · `ts/user_memory/index.ts:21` · re-export · ×0 files · ×0 uses

Defined in [`ts/user_memory/topics.ts`](topics.ts.md#interface-TopicEdit)

<a id="interface-TopicFact"></a>

**`TopicFact`** · `ts/user_memory/index.ts:22` · re-export · ×0 files · ×0 uses

Defined in [`ts/user_memory/topics.ts`](topics.ts.md#interface-TopicFact)

<a id="interface-TopicNode"></a>

**`TopicNode`** · `ts/user_memory/index.ts:23` · re-export · ×0 files · ×0 uses

Defined in [`ts/user_memory/topics.ts`](topics.ts.md#interface-TopicNode)

<a id="interface-USER_MEMORY_RULES"></a>

**`USER_MEMORY_RULES`** · `ts/user_memory/index.ts:13` · re-export · ×0 files · ×0 uses

Defined in [`ts/user_memory/prompt.ts`](prompt.ts.md#interface-USER_MEMORY_RULES)

<a id="interface-USER_MEMORY_TOOLS"></a>

**`USER_MEMORY_TOOLS`** · `ts/user_memory/index.ts:14` · re-export · ×0 files · ×0 uses

Defined in [`ts/user_memory/tools.ts`](tools.ts.md#interface-USER_MEMORY_TOOLS)

<a id="interface-UserMemoryError"></a>

**`UserMemoryError`** · `ts/user_memory/index.ts:18` · re-export · ×0 files · ×0 uses

Defined in [`ts/user_memory/topics.ts`](topics.ts.md#interface-UserMemoryError)

<a id="interface-UserMemoryErrorCode"></a>

**`UserMemoryErrorCode`** · `ts/user_memory/index.ts:24` · re-export · ×0 files · ×0 uses

Defined in [`ts/user_memory/topics.ts`](topics.ts.md#interface-UserMemoryErrorCode)

<a id="interface-UserMemoryOptions"></a>

**`UserMemoryOptions`** · `ts/user_memory/index.ts:25` · re-export · ×0 files · ×0 uses

Defined in [`ts/user_memory/topics.ts`](topics.ts.md#interface-UserMemoryOptions)

<a id="interface-UserMemoryToolContext"></a>

**`UserMemoryToolContext`** · `ts/user_memory/index.ts:14` · re-export · ×0 files · ×0 uses

Defined in [`ts/user_memory/tools.ts`](tools.ts.md#interface-UserMemoryToolContext)

<a id="interface-UserMemoryToolName"></a>

**`UserMemoryToolName`** · `ts/user_memory/index.ts:14` · re-export · ×0 files · ×0 uses

Defined in [`ts/user_memory/tools.ts`](tools.ts.md#interface-UserMemoryToolName)

<a id="interface-callUserMemoryTool"></a>

**`callUserMemoryTool`** · `ts/user_memory/index.ts:14` · re-export · ×0 files · ×0 uses

Defined in [`ts/user_memory/tools.ts`](tools.ts.md#interface-callUserMemoryTool)

<a id="interface-editTopics"></a>

**`editTopics`** · `ts/user_memory/index.ts:11` · re-export · ×0 files · ×0 uses

Defined in [`ts/user_memory/edit.ts`](edit.ts.md#interface-editTopics)

<a id="interface-readTopic"></a>

**`readTopic`** · `ts/user_memory/index.ts:16` · re-export · ×0 files · ×0 uses

Defined in [`ts/user_memory/topics.ts`](topics.ts.md#interface-readTopic)

<a id="interface-renderTopicPages"></a>

**`renderTopicPages`** · `ts/user_memory/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`ts/user_memory/pages.ts`](pages.ts.md#interface-renderTopicPages)

<a id="interface-syncTopicPages"></a>

**`syncTopicPages`** · `ts/user_memory/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`ts/user_memory/pages.ts`](pages.ts.md#interface-syncTopicPages)

<a id="interface-topicTree"></a>

**`topicTree`** · `ts/user_memory/index.ts:17` · re-export · ×0 files · ×0 uses

Defined in [`ts/user_memory/topics.ts`](topics.ts.md#interface-topicTree)

<a id="interface-userMemoryPromptBlock"></a>

**`userMemoryPromptBlock`** · `ts/user_memory/index.ts:13` · re-export · ×0 files · ×0 uses

Defined in [`ts/user_memory/prompt.ts`](prompt.ts.md#interface-userMemoryPromptBlock)
