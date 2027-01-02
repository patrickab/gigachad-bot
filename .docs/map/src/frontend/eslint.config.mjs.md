# `src/frontend/eslint.config.mjs`

Lint rules of the web frontend, including which folders may import from which.

Beyond Next's recommended rules, this file enforces the frontend's architecture: features may use each other only where listed, shared folders never reach into features, and the data layer, the Jupyter libraries and the desktop shell each sit behind one entrance. A forbidden import fails lint.

Consumes:
- Next's ESLint presets and the boundaries plugin

Provides:
- The list of allowed feature-to-feature imports, each limited to files at a feature's or sub-feature's root
- The factory panel (`features/factory/panel`) as a part of its own: `app`, `features/factory`, `features/pi` and `features/threads` may import it, and it imports shared code, packages and of the features only `features/editor`
- A data layer (`lib/client`) that app code reaches only through its entry and that stays free of React and browser globals, its tests excepted
- Tauri reachable only from `lib/platform`; Jupyter libraries only from `features/notebook`
- Panels loaded on demand cannot be imported statically; type imports, tests, the panels themselves and `features/factory/TaskView.tsx` may
- An accessibility check that refuses a control without a name outside tests, because screen readers and the agents' browser tool find a button by its name only; it misses some icon buttons

Invariants:
- Imports between the frontend's folders are forbidden unless a policy allows them
- `packages/` never imports the app's modules, its tests excepted
- The `factory-panel` element is listed before `feature`, so the panel's files are not matched as part of `features/factory`

Facts:
- `features/mobile` may not import `features/pi`: what the phone shares with it lives in `features/threads`
- A later block that sets the same rule for a file replaces its options instead of adding to them: a new block with import restrictions builds them with `restrictImports`, which adds the Tauri ban
- The Jupyter and Tauri import bans use two different rules (the core one and the TypeScript one) so that neither overrides the other
- `lib/domain` may import only the generated API schema from the data layer, and only as types
- The tab contexts may not be read directly outside `contexts/TabContext.tsx`, since a raw read gives null in the app's chrome
- Generated API types and the copied factory answer files are not linted
- A new on-demand panel is protected only once it is added to `ON_DEMAND_PANELS`; the ban matches the file name alone, so another module of the same name is refused too

## Directory

- [`src/frontend/`](../frontend.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`default`](#interface-default) | unknown | ×0 | ×0 |  | `src/frontend/eslint.config.mjs:86-237` |

<a id="interface-default"></a>

**`default`** · `src/frontend/eslint.config.mjs:86-237` · unknown · ×0 files · ×0 uses
