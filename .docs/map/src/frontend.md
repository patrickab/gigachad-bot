# `src/frontend`

?

## Parent

- [`src/`](../src.md)

## Contents

| Name                                                   | Description |
| ------------------------------------------------------ | --- |
| [`app/`](frontend/app.md)                              | ? |
| [`components/`](frontend/components.md)                | ? |
| [`contexts/`](frontend/contexts.md)                    | ? |
| [`features/`](frontend/features.md)                    | ? |
| [`hooks/`](frontend/hooks.md)                          | ? |
| [`lib/`](frontend/lib.md)                              | ? |
| [`packages/`](frontend/packages.md)                    | ? |
| [`public/`](frontend/public.md)                        | ? |
| [`.npmrc`](frontend/.npmrc.md)                         | npm install policy of the web frontend: no dependency install scripts, only releases at least 7 days old. |
| [`AGENTS.md`](frontend/AGENTS.md.md)                   | Tells coding agents to read the installed Next.js version's own docs before writing frontend code. |
| [`CLAUDE.md`](frontend/CLAUDE.md.md)                   | Points Claude at the frontend's shared agent instructions in AGENTS.md. |
| [`eslint.config.mjs`](frontend/eslint.config.mjs.md)   | Lint rules of the web frontend, including which folders may import from which. |
| [`mathjax.d.ts`](frontend/mathjax.d.ts.md)             | Lets TypeScript accept the import of MathJax's prebuilt SVG bundle, which is declared here without types. |
| [`next-env.d.ts`](frontend/next-env.d.ts.md)           | Next.js's type references for the frontend, marked as not to be edited by hand. |
| [`next.config.mjs`](frontend/next.config.mjs.md)       | Build and dev-server configuration of the web frontend, exported as static files without a Node server. |
| [`package.json`](frontend/package.json.md)             | Package manifest of the web frontend: its dependencies and the dev, build, lint, test and API type commands. |
| [`postcss.config.mjs`](frontend/postcss.config.mjs.md) | Turns on Tailwind CSS for the frontend's stylesheets, as the only PostCSS plugin. |
| [`tsconfig.json`](frontend/tsconfig.json.md)           | TypeScript settings of the web frontend, including the import aliases for in-repo packages. |
| [`vitest.config.ts`](frontend/vitest.config.ts.md)     | Configures the frontend's unit tests: simulated browser, shared setup file and import aliases. |
| [`vitest.setup.ts`](frontend/vitest.setup.ts.md)       | Prepares every frontend test: sets up the data layer, disables animations, resets shared state, fills jsdom gaps. |

## Entry points

- [`src/frontend/package.json`](frontend/package.json.md) — The web frontend's commands: dev server, static build, lint, tests, API type generation
