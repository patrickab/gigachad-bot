# Module map

Package root of repo-map: manifest, README manual, factory gates and ignore lists around the ts/ sources.

Holds the package configuration (library entry, repo-map command, type-check and test scripts), the README reference manual, and the factory hooks that install, check, test and push. All source lives under ts/. The ignore lists keep dependencies out of git and vendored viewer libraries and language fixtures out of the map itself.

## Boundaries

- Source code belongs under ts/, not at the root
- DECISIONS.md is generated from the factory brainstorm; edit decisions there

## Tree

```text
.
├── .gitignore                 Git ignore list of the repository; keeps installed dependencies out of version control.
├── .repomapignore             Lists tracked paths repo-map leaves out of its own module map: vendored viewer libraries and test fixtures.
├── DECISIONS.md               Log of the factory's planning decisions that shaped repo-map and its neighbours, generated from a brainstorm.
├── README.md                  The reference manual of repo-map: store layout, module map, notes, analysis, views, rendering, viewer, pages and CLI.
├── bun.lock                   ?
├── factory.yaml               Configures the agent factory's hooks and gates for this repository: install, type check, test run and push on land.
├── package.json               Package manifest: declares the library entry, the repo-map command, scripts and dependencies.
├── ts/                        TypeScript source of repo-map: a library and CLI that stores, reads, renders and visualizes a repository's map.
│   ├── affected-tests.ts      Decides which test files a set of changed paths can affect, or answers `all` with one reason.
│   ├── analysis/              Parses source files into definitions, resolved imports, re-exports and name uses, with a disk cache of parse results.
│   │   ├── cache.ts           Disk cache of per-file parse extractions, keyed by content, so unchanged files are not parsed again.
│   │   ├── extract.ts         Turns a file's text and its language unit into an extraction of definitions, imports and name uses.
│   │   ├── grammars.ts        Loads the tree-sitter runtime and grammars lazily and shares compiled queries; the only code importing web-tree-sitter.
│   │   ├── index.ts           Entry of source analysis: answers per file its definitions, resolved imports, re-exports and name uses.
│   │   ├── languages/         Per-language units (queries, export rules, doc comments, import resolution) for Python, Rust, TypeScript/JavaScript.
│   │   │   ├── comments.ts    Builds the documentation reader for languages whose doc comments are `/** */` blocks or runs of line comments.
│   │   │   ├── index.ts       Registry of the supported language units, found by file extension.
│   │   │   ├── python.ts      Language unit for Python: queries, export rule, docstrings and import resolution.
│   │   │   ├── rust.ts        Language unit for Rust: item definitions, `use`/`mod` imports, doc comments and crate-local module resolution.
│   │   │   ├── typescript.ts  Language units for TypeScript, TSX, JavaScript and JSX sharing one set of queries per grammar dialect.
│   │   │   └── unit.ts        Defines the shape of a language unit and the query capture conventions every unit follows.
│   │   ├── pool.ts            Extraction of a read's files on worker threads (contract parallel-parse): the files the parse cache lacks are extracted…
│   │   ├── resolve.ts         Resolves an extraction's imports against the repository's files, producing the final per-file analysis.
│   │   ├── types.ts           Plain-data shapes of source analysis: language support, definitions, import records, re-exports and name uses.
│   │   └── worker.ts          Entry of a parse worker started by ./pool.ts: extracts each file sent to it with ./extract.ts, the language unit found…
│   ├── cli.ts                 The `repo-map` command: dispatches guidance, render and affected-tests, else starts the viewer.
│   ├── cli/                   Implements the repo-map command-line subcommands: viewer, render, affected-tests and guidance.
│   │   ├── affected-tests.ts  The `repo-map affected-tests` command: prints which test files changed paths can affect.
│   │   ├── guidance.ts        The `repo-map guidance` command: prints the instructions a note writer of the repository receives.
│   │   ├── render.ts          The `repo-map render` command: writes a repository's map as markdown files and lists what changed.
│   │   ├── repository.ts      Resolves a command's repository argument (a known name or a directory) to its store and checkout.
│   │   └── visualize.ts       The default `repo-map` command: serves the map viewer or exports a static copy of it.
│   ├── git.ts                 The only code that starts git processes: tracked files, commit contents, changes since a commit and checkout names.
│   ├── index.ts               The package entry of repo-map: re-exports its public read, write, render and query functions and types.
│   ├── module-map/            Computes the repository's module tree and renders it as the module map text, one summary line per directory and file.
│   │   ├── index.ts           Composes the repository tree, per-file entries and rendering into the module map text.
│   │   ├── module-lines.ts    Reads the header comment at the top of a file and cuts it to the one summary line the module map shows.
│   │   ├── render.ts          Pure rendering of the module map text and selection of the paths of a narrow map.
│   │   ├── test-support.ts    Test helpers that create temporary git repositories and directories and clean them up.
│   │   └── tree.ts            Computes the module tree: tracked files and their folders minus tests, `.docs/` files and ignored paths.
│   ├── notes/                 Reads, writes and versions per-file notes, decides their state, and reads a repository's whole map as one snapshot.
│   │   ├── guidance.ts        The instruction texts for writers of notes and overviews and readers of notes, plus the owner's instructions file.
│   │   ├── interfaces.ts      Computes the interface rows: every name a file offers together with the files that import it and how often.
│   │   ├── read.ts            Reads module-tree files with notes, states, import edges and interface rows, from the working tree or a commit.
│   │   ├── render.ts          Renders file notes and state markers as compact markdown for agents and the CLI.
│   │   ├── snapshot.ts        Reads a repository's whole map in one call: every file with note, state and edges, every directory with its overview.
│   │   ├── status.ts          The single rule deciding a file's note state from content hashes and imports.
│   │   ├── types.ts           Public data shapes of file notes, file views, interface rows and the repository snapshot.
│   │   ├── versions.ts        Stores and reads the versions of file notes in one add-only memory-store log per file.
│   │   └── write.ts           Writes and confirms file notes after checking author, text, path and content hash against the working tree.
│   ├── pages/                 Reads and writes directory pages: overviews stored as versioned logs, with stale reasons and markdown rendering.
│   │   ├── overviews.ts       Stores and reads the versions of directory overviews in one add-only log per directory.
│   │   ├── page.ts            Reads a directory page at a commit and writes directory overviews with staleness tracking.
│   │   ├── render.ts          Renders a directory page as compact markdown for agents and the CLI.
│   │   └── staleness.ts       The single rule deciding why a directory overview is stale, by comparing digests of headers and child overviews.
│   ├── render/                Renders a repository's map as markdown pages (module-map.md and map/...) into an output directory, default .docs
│   │   ├── pages.ts           Builds every rendered markdown page of a repository's map from one snapshot.
│   │   ├── render.ts          Writes a repository's map as markdown files into an output directory, default `.docs`.
│   │   └── sync.ts            Makes an output directory hold exactly the given rendered pages, writing only what changed.
│   ├── store.ts               Locates a repository's repo-map store, lists known repositories and gives the checked read of store logs.
│   ├── types.ts               Shared data shapes of directory pages and overviews, store options, and the RepoMapError class.
│   ├── views/                 Builds and renders the repository index and the directory and file views at summary, description or full detail.
│   │   ├── render.ts          Renders the repository index and map views as compact markdown for agents and people.
│   │   ├── types.ts           Shapes of the repository index and of directory and file views by detail level.
│   │   └── views.ts           Builds the repository index and the views of directories and files by detail level.
│   └── visualize/             The map viewer: a local web server and browser client showing a repository's map as a graph, plus a static export.
│       ├── assets.ts          Loads the viewer's assets: bundles the client script in memory and reads the stylesheet and vendored libraries.
│       ├── client-lib.ts      The viewer page's pure logic: state colours, filter, reader HTML, URL fragments and start-page entries.
│       ├── client.ts          Browser code of the viewer: start page, force-directed graph, filters, reader and live reload.
│       ├── export.ts          Writes the viewer's static copy (page, assets and graph data) to a directory that opens from file://.
│       ├── graph.ts           Builds the viewer's graph document of files and directories from a repository snapshot.
│       ├── page.ts            The viewer's HTML template for the served page and the static copy, with the content security policy.
│       ├── server.ts          The viewer's local HTTP server: serves the page, its assets and the live repository listing and graphs.
│       ├── styles.css         The viewer page's stylesheet with dark and light themes.
│       └── types.ts           Shapes of the viewer's graph document, static copy document and asset bundle.
└── tsconfig.json              TypeScript compiler settings used only for type checking the Bun sources.
```

## Entry points

- [`ts/cli.ts`](map/ts/cli.ts.md) — The repo-map command line
- [`ts/visualize/client.ts`](map/ts/visualize/client.ts.md) — Browser bundle entry of the viewer page

## Pages

- [`.gitignore`](map/.gitignore.md)
- [`.repomapignore`](map/.repomapignore.md)
- [`DECISIONS.md`](map/DECISIONS.md.md)
- [`README.md`](map/README.md.md)
- [`bun.lock`](map/bun.lock.md)
- [`factory.yaml`](map/factory.yaml.md)
- [`package.json`](map/package.json.md)
- [`ts/`](map/ts.md)
- [`tsconfig.json`](map/tsconfig.json.md)
