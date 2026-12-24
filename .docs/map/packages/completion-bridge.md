# `packages/completion-bridge`

Package that runs the app's chat completions, model list and provider quota, through either Pi or OMP.

genai-host, the local service that offers models to the app over HTTP, calls this package for the actual model work and keeps only the web side. Two adapters stand behind one interface: Pi's model library, and the OMP command-line tool, which takes Anthropic models when it is installed. A shared test suite holds both to the same behaviour.

## Boundaries

- completion-bridge and harness-bridge never import each other
- HTTP, event streams, access tokens and the preview's model pin stay in genai-host
- The Pi packages stay unpinned: a second nested copy could read the shared login file with another Pi version

## Where to change

- Add another way of reaching models (a new adapter): `packages/completion-bridge/README.md`, `packages/completion-bridge/src/conformance`, `packages/completion-bridge/src/route.ts`
- Change which models go to Pi and which to OMP: `packages/completion-bridge/src/route.ts`

## Parent

- [`packages/`](../packages.md)

## Contents

| Name                                                  | Description |
| ----------------------------------------------------- | --- |
| [`src/`](completion-bridge/src.md)                    | Runs chat completions for genai-host behind one interface, whichever engine (Pi or OMP) answers the model call. |
| [`README.md`](completion-bridge/README.md.md)         | Guide to the completion-bridge package: its entries, routing, how the two adapters differ and how to add one. |
| [`package.json`](completion-bridge/package.json.md)   | Package manifest of completion-bridge: its four public entries, dependencies and check scripts. |
| [`tsconfig.json`](completion-bridge/tsconfig.json.md) | TypeScript settings for type-checking the completion-bridge package and its tests. |
