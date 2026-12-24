# `genai-host/extensions`

Add-ons loaded into the app's agent threads that give them language models and what is remembered about the user.

Agent threads run as processes of Pi, the coding agent program, outside genai-host, the local service for models and agents. These Pi extensions bring two of its abilities into such a process: every role gets the models of genai-host's gateway without seeing provider keys, and roles with the memory tools get the user's long-term memory in their system prompt. Both do their loading when a thread starts, and a failure never stops the thread: it runs without the models or the memory.

## Parent

- [`genai-host/`](../genai-host.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`gateway-provider.ts`](extensions/gateway-provider.ts.md) | Pi extension that lets agent threads use models through genai-host's gateway without holding provider keys. |
| [`user-memory.ts`](extensions/user-memory.ts.md)           | Pi extension that puts the user's long-term memory rules and topics into an agent thread's system prompt. |
