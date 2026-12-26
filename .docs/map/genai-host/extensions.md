# `genai-host/extensions`

Add-ons loaded into the app's agent threads that give them language models and what is remembered about the user.

Agent threads run as processes of Pi, the coding agent program, outside genai-host, the local service for models and agents. These Pi extensions bring two of its abilities into such a process: every role gets the models of genai-host's gateway without needing their providers' keys, and roles with the memory tools get the memory rules, the pinned topics and an index of all topics of the user's long-term memory in their system prompt. Both do their loading each time a thread's Pi process starts, and neither raises an error when it fails: the process goes without the gateway's models or the memory, so a thread set to one of those models then lacks its model.

## Parent

- [`genai-host/`](../genai-host.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`gateway-provider.ts`](extensions/gateway-provider.ts.md) | Pi extension that lets agent threads use models through genai-host's gateway without holding provider keys. |
| [`user-memory.ts`](extensions/user-memory.ts.md)           | Pi extension that puts the user's long-term memory rules and topics into an agent thread's system prompt. |
| [`zettelkasten.ts`](extensions/zettelkasten.ts.md)         | Pi extension of the threads with the zettelkasten tools (`src/tools/zettelkasten.ts`), whose search answers paths as… |
