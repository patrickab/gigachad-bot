# `src/frontend`

The app's web frontend: the desktop workspace, the phone UI and shared-link pages, built with Next.js as static files.

It is the part of the system the user sees and works in: chats, coding agents, editors and the screens of the agent factory (background coding tasks). A build produces plain files without a Node server, and both the browser deployment and the native app for Linux, Windows and Android show those same files; the user's data and live updates come from the Python backend.

A page in `app/` gives an address its screen; before the first request the page itself or, for the phone pages, their shared layout (through `features/mobile/MobileClient.tsx`) sets up access to the backend. The page then mounts views from `features/` (on the main page through the app shell in `app/_components/`), which hold the screens' behaviour and are put together from the shared `components/`, `hooks/` and `contexts/`. Screens read, change and follow backend data through the data layer in `lib/client`, which keeps one shared copy of values that several views show; the notebook editor, Neovim and the terminal open their own connections at addresses from it, and the root layout's inline scripts, which show the stored theme before the first paint, reach the backend ahead of it. Most TypeScript types of that data are generated from the backend's API schema, so a schema change there has to be regenerated here; the types of agent events in `lib/domain/threads.ts` are derived from harness-bridge's contract (harness-bridge is the package that runs coding agents), and those of most factory answers are copied by a script into `lib/factory-answers`.

## Boundaries

- Features import each other only where the lint rules list the pair; any other import between folders fails lint unless a policy allows it (`eslint.config.mjs`)
- Shared folders never import from `features/`, and `packages/` imports the app's modules only in its tests (`eslint.config.mjs`)
- App code reaches the data layer `lib/client` only through its entry, except that `lib/domain` imports the generated schema types, as types; outside its tests the layer stays free of React and of page globals such as `window` and `localStorage` (`eslint.config.mjs`)
- Only `lib/platform` may use Tauri, the native app's interface (the inline theme script of `app/layout.tsx` reads its global as text lint does not see), and only `features/notebook` the Jupyter libraries (`eslint.config.mjs`)
- No Next.js server features such as rewrites, route handlers or cookies: the static export refuses them, in development too (`next.config.mjs`)
- Panels loaded on demand are not imported statically, apart from type imports, tests, the panels themselves and `features/factory/TaskView.tsx` (`eslint.config.mjs`)

## Where to change

- Let one feature use another, or change which folders may import which: `src/frontend/eslint.config.mjs`
- Work around a library that breaks in the bundle (the fix goes into the `turbopack` block): `src/frontend/next.config.mjs`
- Add an import alias (type check and, for runtime code, tests each need it): `src/frontend/tsconfig.json`, `src/frontend/vitest.config.ts`
- Follow a changed backend API: regenerate the types, then adapt the calls: `src/frontend/lib/client`, `src/frontend/package.json`
- Supply a browser function tests lack, or reset more state between tests: `src/frontend/vitest.setup.ts`
- Change theme colours or what happens before the first paint: `src/frontend/app`, `src/frontend/lib/clientSetup.ts`, `src/frontend/lib/theme/customTheme.ts`, `src/frontend/lib/theme/startupTheme.ts`

## Parent

- [`src/`](../src.md)

## Contents

| Name                                                   | Description |
| ------------------------------------------------------ | --- |
| [`app/`](frontend/app.md)                              | The web frontend's pages by address: the main app, the phone UI, the presentation window and share links. |
| [`components/`](frontend/components.md)                | Building blocks shared by all screens of the web app: general interface parts, content viewers and diagram parts. |
| [`contexts/`](frontend/contexts.md)                    | State the parts of the desktop workspace share: projects, settings, the current tab and undoable deletions. |
| [`features/`](frontend/features.md)                    | The web app's screens and tools, one directory per feature: chat, coding agents, editors, phone UI and more. |
| [`hooks/`](frontend/hooks.md)                          | Reusable React hooks of the web frontend: loading, saving, following files, input handling and measuring for any screen |
| [`lib/`](frontend/lib.md)                              | The web frontend's shared code below its screens: backend access, data types, settings, file and drawing helpers. |
| [`packages/`](frontend/packages.md)                    | Holds the web frontend's libraries: the shared display of conversations with a model and the app's animated background. |
| [`public/`](frontend/public.md)                        | Static files served as they are: the app's icons and the manifest that installs the phone UI. |
| [`.npmrc`](frontend/.npmrc.md)                         | npm install policy of the web frontend: no dependency install scripts, only releases at least 7 days old. |
| [`AGENTS.md`](frontend/AGENTS.md.md)                   | Tells coding agents to read the installed Next.js version's own docs before writing frontend code. |
| [`CLAUDE.md`](frontend/CLAUDE.md.md)                   | Points Claude at the frontend's shared agent instructions in AGENTS.md. |
| [`css-escape.d.ts`](frontend/css-escape.d.ts.md)       | Type declaration for the `css.escape` package, which ships none. |
| [`eslint.config.mjs`](frontend/eslint.config.mjs.md)   | Lint rules of the web frontend, including which folders may import from which. |
| [`mathjax.d.ts`](frontend/mathjax.d.ts.md)             | Lets TypeScript accept the import of MathJax's prebuilt SVG bundle, which is declared here without types. |
| [`next.config.mjs`](frontend/next.config.mjs.md)       | Build and dev-server configuration of the web frontend, exported as static files without a Node server. |
| [`package.json`](frontend/package.json.md)             | Package manifest of the web frontend: its dependencies and the dev, build, lint, test and API type commands. |
| [`postcss.config.mjs`](frontend/postcss.config.mjs.md) | Turns on Tailwind CSS for the frontend's stylesheets, as the only PostCSS plugin. |
| [`tsconfig.json`](frontend/tsconfig.json.md)           | TypeScript settings of the web frontend, including the import aliases for in-repo packages. |
| [`vitest.config.ts`](frontend/vitest.config.ts.md)     | Configures the frontend's unit tests: simulated browser, workers shared between test files, compile cache, aliases. |
| [`vitest.runner.ts`](frontend/vitest.runner.ts.md)     | Test runner that lets frontend test files share a worker by undoing what each file changed before the next. |
| [`vitest.setup.ts`](frontend/vitest.setup.ts.md)       | Prepares every frontend test: sets up the data layer, refuses connections, settles animations, resets shared state |

## Entry points

- [`src/frontend/package.json`](frontend/package.json.md) — The web frontend's commands: dev server, static build, lint, tests, API type generation

## Imports from

- [`deploy/`](../deploy.md)
- [`packages/harness-bridge/src/`](../packages/harness-bridge/src.md)
- [`src/c4/`](c4.md)
