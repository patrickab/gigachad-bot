# `pi-extensions/tsconfig.json`

TypeScript settings for checking the Pi extensions, based on those of genai-host.

Consumes:
- The compiler options of `genai-host/tsconfig.json`, among them the incremental check
- The root `node_modules`: the folder has no packages of its own

Provides:
- Type checking of every `.ts` file in the folder

Invariants:
- It sets its own build info path: the inherited one would make this check and genai-host's overwrite the same file

State:
- The last check's result in the root's `node_modules/.cache/pi-extensions.tsbuildinfo`, from which the next check starts

## Directory

- [`pi-extensions/`](../pi-extensions.md)
