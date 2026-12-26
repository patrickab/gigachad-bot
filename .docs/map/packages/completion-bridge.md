# `packages/completion-bridge`

Package that runs the app's chat completions through Pi or OMP, and its model list and provider quota through Pi.

genai-host, the local service that offers models to the app over HTTP, calls this package for the actual model work and keeps only the web side. Two adapters stand behind one interface: Pi's model library, and the OMP command-line tool, which sends Anthropic subscription requests as its own client. A shared test suite checks what both must do alike; beyond it they differ, for example in how they treat a required tool choice.

genai-host holds one bridge, which picks the adapter per request: Anthropic models go to OMP when genai-host found it at its start, installed with its credential store and not switched off; everything else goes to Pi. A failed OMP call is not retried on Pi; its error reaches the caller.

## Boundaries

- completion-bridge and harness-bridge never import each other
- The HTTP routes, the event streams sent to clients, the access check and the preview's model pin stay in genai-host; the OMP adapter itself calls OMP's gateway over HTTP, with that gateway's token
- The Pi packages stay unpinned: a second nested copy could read the shared login file with another Pi version

## Where to change

- Add another way of reaching models (a new adapter); genai-host must also create it before it takes effect: `packages/completion-bridge/README.md`, `packages/completion-bridge/src/conformance`, `packages/completion-bridge/src/route.ts`
- Change which models go to Pi and which to OMP: `packages/completion-bridge/src/route.ts`

## Parent

- [`packages/`](../packages.md)

## Contents

| Name                                                  | Description |
| ----------------------------------------------------- | --- |
| [`src/`](completion-bridge/src.md)                    | Runs chat completions for genai-host behind one interface, whichever engine (Pi or OMP) answers the model call. |
| [`README.md`](completion-bridge/README.md.md)         | Guide to the completion-bridge package: its entries, routing, how the two adapters differ and how to add one. |
| [`bunfig.toml`](completion-bridge/bunfig.toml.md)     | A temp folder of the run's own, removed with it. |
| [`package.json`](completion-bridge/package.json.md)   | Package manifest of completion-bridge: its four public entries, dependencies and check scripts. |
| [`tsconfig.json`](completion-bridge/tsconfig.json.md) | TypeScript settings for type-checking the completion-bridge package and its tests. |
