# `packages/completion-bridge`

Package that runs the app's chat completions, model list and provider quota through Pi's model library and logins.

genai-host, the local service that offers models to the app over HTTP, calls this package for the actual model work and keeps only the web side. A contract describes what a bridge to a model library offers, and the Pi adapter implements it.

genai-host holds one bridge. When a call is refused because an allowance is used up, the bridge asks how to go on, such as with another Claude account or an API key that genai-host names, and repeats the call. A Pi extension in the package does the same inside agents' own Pi processes, which ask genai-host.

## Boundaries

- completion-bridge and harness-bridge never import each other
- The HTTP routes, the event streams sent to clients, the access check and the preview's model pin stay in genai-host
- The Pi packages stay unpinned: a second nested copy could read the shared login file with another Pi version

## Where to change

- Change what every bridge offers; genai-host is its caller: `packages/completion-bridge/README.md`, `packages/completion-bridge/src/contract.ts`
- Change what happens when a model's allowance is used up: `packages/completion-bridge/src/pi`

## Parent

- [`packages/`](../packages.md)

## Contents

| Name                                                  | Description |
| ----------------------------------------------------- | --- |
| [`src/`](completion-bridge/src.md)                    | Runs chat completions for genai-host behind one interface, through Pi's model library and logins. |
| [`README.md`](completion-bridge/README.md.md)         | Guide to the completion-bridge package: its entries and how to call a bridge. |
| [`bunfig.toml`](completion-bridge/bunfig.toml.md)     | Gives this package's test runs a temporary folder of their own, removed when the run ends. |
| [`package.json`](completion-bridge/package.json.md)   | Package manifest of completion-bridge: its three public entries, dependencies and check scripts. |
| [`tsconfig.json`](completion-bridge/tsconfig.json.md) | TypeScript settings for type-checking the completion-bridge package and its tests. |
