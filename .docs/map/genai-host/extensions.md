# `genai-host/extensions`

Add-ons loaded into the app's agent threads for language models, what is remembered about the user, and notes.

Agent threads run as processes of Pi, the coding agent program, outside genai-host, the local service for models and agents. These Pi extensions bring abilities of the app into such a process: the models of genai-host's gateway without the providers' keys, the rules and topics of the user's long-term memory in the system prompt, and file tools that open note paths starting with `$ZK_ROOT` and mark changed notes as unread. When the model list or the memory cannot be loaded, the thread starts without it, so a thread set to a gateway model then lacks its model.

## Parent

- [`genai-host/`](../genai-host.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`gateway-provider.ts`](extensions/gateway-provider.ts.md) | Pi extension that lets agent threads use models through genai-host's gateway without holding provider keys. |
| [`user-memory.ts`](extensions/user-memory.ts.md)           | Pi extension that puts the user's long-term memory rules and topics into an agent thread's system prompt. |
| [`zettelkasten.ts`](extensions/zettelkasten.ts.md)         | Pi extension that lets an agent's file tools open note paths and marks notes the agent changed as unread. |

## Imports from

- [`genai-host/src/`](src.md)
- [`genai-host/src/zettelkasten/`](src/zettelkasten.md)
