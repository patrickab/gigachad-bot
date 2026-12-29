# `genai-host`

The local service that gives the Python backend language models, agent threads, agent tools and user memory.

The Python backend leaves chat completions and agents to this TypeScript service, so it calls it over HTTP on the same machine. The service holds the provider keys; the agents' Pi processes and the backend's web research are handed only the weaker of its two access tokens, which opens the models and nothing else.

A request is checked for its token and then answered by the model gateway, the agent engine, the tool server, or the routes for the user's memory, for the findings agents reported, for the store of installable agents, skills and connectors, and for signing in to a service or renewing a login of Pi, all in `src/`. Agent threads run outside this service, as processes of Pi, the coding agent program. The add-ons in `extensions/` are loaded into those processes and connect them back to the service's models and the user's memory. When an add-on fails, the thread still starts, without the models or without the memory rules and topics in its prompt; a thread set to one of the service's models then lacks its model.

## Boundaries

- Model calls, agent control, the logins of model providers, memory storage and the store's sources come from the workspace packages completion-bridge, harness-bridge, memory-store and agent-catalogues in packages/
- The repository's pi-extensions/ compile against the packages installed at the repository root and this directory's TypeScript settings

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                           | Description |
| ---------------------------------------------- | --- |
| [`extensions/`](genai-host/extensions.md)      | Add-ons loaded into the app's agent threads for language models, what is remembered about the user, and notes. |
| [`src/`](genai-host/src.md)                    | Source of genai-host, the local service that gives the Python backend models, agent threads, agent tools and memory. |
| [`bunfig.toml`](genai-host/bunfig.toml.md)     | Bun settings for genai-host that give each test run a temporary folder of its own. |
| [`package.json`](genai-host/package.json.md)   | Package manifest of genai-host: its dependencies and its start, test and type-check commands. |
| [`tsconfig.json`](genai-host/tsconfig.json.md) | TypeScript settings for type-checking genai-host's source, tests and Pi extensions; nothing is compiled. |

## Imports from

- [`deploy/`](deploy.md)
