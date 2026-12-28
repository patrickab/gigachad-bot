# `packages/completion-bridge`

Package that runs the app's chat completions, model list and provider quota through Pi's model library and logins.

genai-host, the local service that offers models to the app over HTTP, calls this package for the actual model work and keeps only the web side. A contract describes what an adapter to a model library must offer, the Pi adapter implements it, and a shared test suite checks what every adapter must do.

genai-host holds one bridge. When a call is refused because an allowance is used up, the bridge asks how to go on, such as with another Claude account or an API key that genai-host names, and repeats the call. A Pi extension in the package does the same inside agents' own Pi processes, which ask genai-host.

## Boundaries

- completion-bridge and harness-bridge never import each other
- The HTTP routes, the event streams sent to clients, the access check and the preview's model pin stay in genai-host
- The Pi packages stay unpinned: a second nested copy could read the shared login file with another Pi version

## Where to change

- Add another way of reaching models (a new adapter); genai-host must also create it before it takes effect: `packages/completion-bridge/README.md`, `packages/completion-bridge/src/conformance`, `packages/completion-bridge/src/contract.ts`
- Change what happens when a model's allowance is used up: `packages/completion-bridge/src/pi`

## Parent

- [`packages/`](../packages.md)

## Contents

| Name                                                  | Description |
| ----------------------------------------------------- | --- |
| [`src/`](completion-bridge/src.md)                    | Runs chat completions for genai-host behind one interface, through Pi's model library and logins. |
| [`README.md`](completion-bridge/README.md.md)         | Guide to the completion-bridge package: its entries, how to call a bridge and how to add an adapter. |
| [`bunfig.toml`](completion-bridge/bunfig.toml.md)     | A temp folder of the run's own, removed with it. |
| [`package.json`](completion-bridge/package.json.md)   | Package manifest of completion-bridge: its three public entries, dependencies and check scripts. |
| [`tsconfig.json`](completion-bridge/tsconfig.json.md) | TypeScript settings for type-checking the completion-bridge package and its tests. |
