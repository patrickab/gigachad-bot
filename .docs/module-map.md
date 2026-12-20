# Module map

Package root of repo-map: manifest, README manual, factory gates and ignore lists around ts/ and the desktop app.

Holds the package configuration (library entry, repo-map command, type-check and test scripts), the README reference manual, and the factory hooks that install, check, test and push. The library and CLI source lives under ts/; app/ is a Tauri desktop app that shows the explorer page of a chosen repo-map server in a native window, and its page code is type-checked and tested by the same gates. The ignore lists keep dependencies out of git and vendored viewer libraries, language fixtures and app assets out of the map itself.

## Boundaries

- Source code belongs under ts/ (or app/ for the desktop app), not at the root
- DECISIONS.md is generated from the factory brainstorm; edit decisions there

## Tree

```text
.
├── .gitignore                                Git ignore list of the repository; keeps installed dependencies out of version control.
├── .repomapignore                            Lists tracked paths repo-map leaves out of its own module map: vendored libraries, test fixtures and app assets.
├── DECISIONS.md                              Log of the factory's planning decisions that shaped repo-map and its neighbours, generated from a brainstorm.
├── README.md                                 The reference manual of repo-map: store layout, module map, notes, analysis, views, rendering, viewer, pages and CLI.
├── app/                                      ?
│   ├── .gitignore                            ?
│   ├── Cargo.toml                            Linux desktop shell of the repo-map explorer: one Tauri window over the explorer page of a chosen server.
│   ├── build.rs                              Tauri build step: embeds tauri.conf.json, the capabilities and the icons into the binary, and declares the app's…
│   ├── capabilities/                         ?
│   │   └── default.json                      ?
│   ├── mise.toml                             Build toolchain and the build-and-install command of the repo-map explorer app. Once per checkout: `mise trust && mise…
│   ├── page/                                 ?
│   │   ├── address.ts                        Normalises an explorer server address as a user pastes it into the absolute page URL the app's window loads.
│   │   ├── index.html                        ?
│   │   ├── main.ts                           The app's own page: asks for the explorer server's address, stores it and replaces itself with the explorer page.
│   │   ├── shell.ts                          The script the app runs at the start of every page its window shows: the explorer and the app's own page.
│   │   └── zoom.ts                           The page zoom the app's keys and Ctrl+wheel ask for (contract explorer-app, "Keys the app owns").
│   ├── src/                                  ?
│   │   └── main.rs                           ! Opens the app's one window over the explorer page and keeps its settings (contract explorer-app). ! ! - The window…
│   └── tauri.conf.json                       ?
├── bun.lock                                  ?
├── deploy/                                   ?
│   └── repo-map-explorer.service             systemd user unit: serves the repo-map explorer of the checkout ~/git/repo-map on 127.0.0.1:4350 for Tailscale Serve.…
├── factory.yaml                              Configures the agent factory's hooks and gates for this repository: install, type check, test run and push on land.
├── package.json                              Package manifest: declares the library entry, the repo-map command, scripts and dependencies.
├── ts/                                       TypeScript source of repo-map: a library and CLI that stores, reads, renders and visualizes a repository's map.
│   ├── affected-tests.ts                     Decides which test files a set of changed paths can affect, or answers `all` with one reason.
│   ├── analysis/                             Parses source files into definitions, resolved imports, re-exports and name uses, with a disk cache of parse results.
│   │   ├── cache.ts                          Disk cache of per-file parse extractions, keyed by content, so unchanged files are not parsed again.
│   │   ├── extract.ts                        Turns a file's text and its language unit into an extraction of definitions, imports and name uses.
│   │   ├── grammars.ts                       Loads the tree-sitter runtime and grammars lazily and shares compiled queries; the only code importing web-tree-sitter.
│   │   ├── index.ts                          Entry of source analysis: answers per file its definitions, resolved imports, re-exports and name uses.
│   │   ├── languages/                        Per-language units (queries, export rules, doc comments, import resolution) for Python, Rust, TypeScript/JavaScript.
│   │   │   ├── comments.ts                   Builds the documentation reader for languages whose doc comments are `/** */` blocks or runs of line comments.
│   │   │   ├── index.ts                      Registry of the supported language units, found by file extension.
│   │   │   ├── python.ts                     Language unit for Python: queries, export rule, docstrings and import resolution.
│   │   │   ├── rust.ts                       Language unit for Rust: item definitions, `use`/`mod` imports, doc comments and crate-local module resolution.
│   │   │   ├── typescript.ts                 Language units for TypeScript, TSX, JavaScript and JSX sharing one set of queries per grammar dialect.
│   │   │   └── unit.ts                       Defines the shape of a language unit and the query capture conventions every unit follows.
│   │   ├── pool.ts                           Extraction of a read's files on worker threads (contract parallel-parse): the files the parse cache lacks are extracted…
│   │   ├── resolve.ts                        Resolves an extraction's imports against the repository's files, producing the final per-file analysis.
│   │   ├── types.ts                          Plain-data shapes of source analysis: language support, definitions, import records, re-exports and name uses.
│   │   └── worker.ts                         Entry of a parse worker started by ./pool.ts: extracts each file sent to it with ./extract.ts, the language unit found…
│   ├── cli.ts                                The `repo-map` command: dispatches guidance, render and affected-tests, else starts the viewer.
│   ├── cli/                                  Implements the repo-map command-line subcommands: viewer, render, affected-tests and guidance.
│   │   ├── affected-tests.ts                 The `repo-map affected-tests` command: prints which test files changed paths can affect.
│   │   ├── guidance.ts                       The `repo-map guidance` command: prints the instructions a note writer of the repository receives.
│   │   ├── render.ts                         The `repo-map render` command: writes a repository's map as markdown files and lists what changed.
│   │   ├── repository.ts                     Resolves a command's repository argument (a known name or a directory) to its store and checkout.
│   │   └── visualize.ts                      The default `repo-map` command: serves the map viewer or exports a static copy of it.
│   ├── git.ts                                The only code that starts git processes: tracked files, commit contents, changes since a commit and checkout names.
│   ├── index.ts                              The package entry of repo-map: re-exports its public read, write, render and query functions and types.
│   ├── module-map/                           Computes the repository's module tree and renders it as the module map text, one summary line per directory and file.
│   │   ├── index.ts                          Composes the repository tree, per-file entries and rendering into the module map text.
│   │   ├── module-lines.ts                   Reads the header comment at the top of a file and cuts it to the one summary line the module map shows.
│   │   ├── render.ts                         Pure rendering of the module map text and selection of the paths of a narrow map.
│   │   ├── test-support.ts                   Test helpers that create temporary git repositories and directories and clean them up.
│   │   └── tree.ts                           Computes the module tree: tracked files and their folders minus tests, `.docs/` files and ignored paths.
│   ├── notes/                                Reads, writes and versions per-file notes, decides their state, and reads a repository's whole map as one snapshot.
│   │   ├── guidance.ts                       The instruction texts for writers of notes and overviews and readers of notes, plus the owner's instructions file.
│   │   ├── interfaces.ts                     Computes the interface rows: every name a file offers together with the files that import it and how often.
│   │   ├── read.ts                           Reads module-tree files with notes, states, import edges and interface rows, from the working tree or a commit.
│   │   ├── render.ts                         Renders file notes and state markers as compact markdown for agents and the CLI.
│   │   ├── snapshot.ts                       Reads a repository's whole map in one call: every file with note, state and edges, every directory with its overview.
│   │   ├── status.ts                         The single rule deciding a file's note state from content hashes and imports.
│   │   ├── types.ts                          Public data shapes of file notes, file views, interface rows and the repository snapshot.
│   │   ├── versions.ts                       Stores and reads the versions of file notes in one add-only memory-store log per file.
│   │   └── write.ts                          Writes and confirms file notes after checking author, text, path and content hash against the working tree.
│   ├── pages/                                Reads and writes directory pages: overviews stored as versioned logs, with stale reasons and markdown rendering.
│   │   ├── overviews.ts                      Stores and reads the versions of directory overviews in one add-only log per directory.
│   │   ├── page.ts                           Reads a directory page at a commit and writes directory overviews with staleness tracking.
│   │   ├── render.ts                         Renders a directory page as compact markdown for agents and the CLI.
│   │   └── staleness.ts                      The single rule deciding why a directory overview is stale, by comparing digests of headers and child overviews.
│   ├── render/                               Renders a repository's map as markdown pages (module-map.md and map/...) into an output directory, default .docs
│   │   ├── pages.ts                          Builds every rendered markdown page of a repository's map from one snapshot.
│   │   ├── render.ts                         Writes a repository's map as markdown files into an output directory, default `.docs`.
│   │   └── sync.ts                           Makes an output directory hold exactly the given rendered pages, writing only what changed.
│   ├── store.ts                              Locates a repository's repo-map store, lists known repositories and gives the checked read of store logs.
│   ├── types.ts                              Shared data shapes of directory pages and overviews, store options, and the RepoMapError class.
│   ├── views/                                Builds and renders the repository index and the directory and file views at summary, description or full detail.
│   │   ├── render.ts                         Renders the repository index and map views as compact markdown for agents and people.
│   │   ├── types.ts                          Shapes of the repository index and of directory and file views by detail level.
│   │   └── views.ts                          Builds the repository index and the views of directories and files by detail level.
│   └── visualize/                            The map viewer: a local web server and browser client showing a repository's map as a graph, plus a static export.
│       ├── assets.ts                         Loads the viewer's assets: bundles the client in memory, builds both pages, reads stylesheets and vendor files.
│       ├── client-lib.ts                     Pure helpers shared by the viewer's browser modules: node id rule, escaping, state colours, URL fragment, start page.
│       ├── client.ts                         Entry of the viewer's browser bundle: creates the app store, mounts shell and panels, owns start view and status.
│       ├── client/                           The viewer's browser modules: the app store with URL-driven state and history, and one module per page panel.
│       │   ├── app.ts                        The explorer's app store (contract explorer-client): state, events, URL fragment navigation, history, title, theme,…
│       │   ├── canvas-lib.ts                 The canvas's pure logic: the deterministic layout of the directory tree, folding (which node stands for which at a…
│       │   ├── canvas.css                    The canvas's content (client/canvas.ts), inside #canvas: the drawing surface, the fit, imports and focus controls, and…
│       │   ├── canvas.ts                     The centre canvas (region `#canvas`): the repository as nested circles on an infinite canvas with semantic zoom, its…
│       │   ├── data.ts                       The one home of "static copy or served": the static copy's document, or GET requests to the server's API.
│       │   ├── dom.ts                        DOM helpers every browser module of the viewer shares: element lookup and the one place HTML reaches the DOM.
│       │   ├── palette-lib.ts                The search palette's pure logic: ranking the search index's entries for a query and marking what matched.
│       │   ├── palette.css                   The search palette (client/palette.ts) inside #palette: a blurred backdrop over the page and a floating card with the…
│       │   ├── palette.ts                    The search palette (region `#palette`): an overlay that ranks the shown repository's nodes as the user types and…
│       │   ├── shell.ts                      The page's frame around the regions: the top bar's buttons, the left sidebar's collapse and the right page panel's…
│       │   ├── sidebar-lib.ts                The sidebar's pure logic: the file tree model of a graph document and the rows a set of open directories shows.
│       │   ├── sidebar.css                   The sidebar (client/sidebar.ts) inside #sidebar: the sticky header with the repository switcher and the search trigger,…
│       │   ├── sidebar.ts                    The left sidebar (region `#sidebar`): the repository switcher, the search trigger and the repository's file tree.
│       │   ├── test-fixtures.ts              Graph nodes, a small graph and a note shared by the tests of the viewer's pure browser logic; never bundled.
│       │   ├── wiki-lib.ts                   The wiki panel's pure logic: the HTML of a node's page (contract explorer-api `NodePage`) and of the stand-in the panel…
│       │   ├── wiki.css                      The wiki panel's page (client/wiki.ts and wiki-lib.ts), inside #wiki: head, sections, path lists, interfaces and…
│       │   └── wiki.ts                       The right panel (region `#wiki`): the store's page of the selected node (contract explorer-api `NodePage`).
│       ├── export.ts                         Writes the viewer's static copy (page, assets, graphs, pages, search indexes) to a directory that opens from file://.
│       ├── fonts/                            ?
│       │   ├── JetBrainsMono-Variable.woff2  ?
│       │   ├── LICENSE.OFL-1.1.txt           ?
│       │   └── Outfit-Variable.woff2         ?
│       ├── graph.ts                          Builds the viewer's documents of a repository: the file and directory graph, each node's page, the search index.
│       ├── page.ts                           The viewer's HTML template for the served page and the static copy, with the content security policy.
│       ├── server.ts                         The viewer's local HTTP server: the page, its assets, and live listing, graphs, node pages and search index.
│       ├── styles.css                        The viewer page's base stylesheet: theme tokens, top bar, the three-column layout, start view, toast and load error.
│       └── types.ts                          Shapes of the viewer's documents: graph, node page, search index, static copy document and asset bundle.
└── tsconfig.json                             TypeScript compiler settings used only for type checking the Bun sources and the desktop app's page code.
```

## Entry points

- [`ts/cli.ts`](map/ts/cli.ts.md) — The repo-map command line
- [`ts/visualize/client.ts`](map/ts/visualize/client.ts.md) — Browser bundle entry of the viewer page

## Pages

- [`.gitignore`](map/.gitignore.md)
- [`.repomapignore`](map/.repomapignore.md)
- [`DECISIONS.md`](map/DECISIONS.md.md)
- [`README.md`](map/README.md.md)
- [`app/`](map/app.md)
- [`bun.lock`](map/bun.lock.md)
- [`deploy/`](map/deploy.md)
- [`factory.yaml`](map/factory.yaml.md)
- [`package.json`](map/package.json.md)
- [`ts/`](map/ts.md)
- [`tsconfig.json`](map/tsconfig.json.md)
