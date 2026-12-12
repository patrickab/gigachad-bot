# repo-map

The module map of a repository (every file with its summary and state), file notes with versions and a state by content and imports, and directory pages (overview with versions and staleness, own files with their notes or header comments, child directories), on the memory-store library.

## Install

- memory-store is the GitHub dependency `github:patrickab/memory-store#<sha>`, pinned by commit in `package.json` and `bun.lock`
  - Move the pin once the new commit is pushed to GitHub: `bun add github:patrickab/memory-store#<new-sha>` (rewrites both files; `bun update memory-store` keeps a sha pin unchanged)
  - Test an unpushed memory-store change: `bun link` in the memory-store checkout, then `bun link memory-store` here; never commit the result, `bun install --frozen-lockfile` restores the pin
- `bun install`
- `bun test` runs the tests, `bun run types` the type check
- Library: `import { ... } from "repo-map"`
- Command: `bun ts/cli.ts <subcommand> [args...]` from a checkout, `repo-map <subcommand> [args...]` as an installed dependency (see Command line)

## Where things are stored

A repository's store is in one of two places; one layout and one code path serve both.

| Place | Where | When |
| --- | --- | --- |
| Outside (default) | `<MEMORY_STORE_ROOT or ~/.pi/memory_store>/<name of the primary checkout's directory>` (`repoStoreName(dir)`, also from a linked worktree) | the checkout is not initialised |
| Inside the checkout | `.repo-map/` at the worktree top-level | after `repo-map init` (see Command line) |

- `resolveStore(dir, { store?, root? })` decides and answers the store with its absolute `directory` and `inRepository`
  - The checkout is `dir`'s own worktree top-level (`git rev-parse --show-toplevel`), never the primary checkout's; `dir` outside a git checkout fails with the git error
  - Initialised exactly when the file `<top-level>/.repo-map/.gitignore` exists; the directory alone (a half-finished init, a left-over lock file) does not count
  - Initialised: the in-repository store; `store` and `root` are ignored and memory-store's root is never asked, so no `root` or `MEMORY_STORE_ROOT` is needed, also in a test run
  - Otherwise: `store` (default `repoStoreName(dir)`) under `root` (default memory-store's root)
  - Reads only; never creates the store directory
  - Every function taking a repository and store options resolves its store through it, so an initialised checkout uses its in-repository store whatever the caller passes
- Files of a store, all add-only memory-store logs:
  - `overviews/<directory path>.jsonl`: one log per directory with an overview, every version of it; the root's is `overviews/.root.jsonl`
  - `notes/<repository-relative path>.jsonl`: one log per noted file
  - A write appends to its subject's log only and never rewrites another file
  - Moving the files byte for byte keeps every version with its author and time
- Legacy `overviews.jsonl` (one log of every directory's overview, written by the pinned factory): read-only history
  - A directory's history is its versions in `overviews.jsonl`, then those of its own log; the latest is the last
  - Never appended to, rewritten or converted; a `base` naming a legacy version is valid while it is the latest, and the new version goes to the directory's own log
  - Legacy ids (`overview-<n>`) never equal new ones (`directory-overview-<n>`)
- memory-store keeps a lock file `<log without .jsonl>.lock` (and short-lived temporary files) beside a log while it appends; they are no part of the store's content
- In-repository store only:
  - Its `.gitignore` makes git ignore every file under `.repo-map/` that is neither a `.jsonl` log nor the `.gitignore` itself, so no lock, temporary or cache file can be committed
  - A write creates the subject's log and the directories above it, nothing else: no memory-store marker, no `.locks` directory
  - `trackedFiles` never answers a path under `.repo-map/`, so store files are never part of the module map, a page or an import
- Under the outside store's directory repo-map owns exactly `overviews.jsonl`, `overviews/` and `notes/`; other entries (the factory's plan stores, memory-store's `.memory_store` marker) are not repo-map's
- Every read of a store log is checked; the file is never reset or rewritten:
  - A line starting with a git conflict marker (`<<<<<<< `, `=======`, `>>>>>>> `): the read fails with `store_conflict`; see Resolving a store conflict
  - Any other line that is no JSON object: the read fails with `store_malformed`, naming the file and line
  - An unterminated last line that does not parse is an append in flight and is skipped
- A read creates nothing in the store
- Only a read that opens the failing file fails: a page of another directory still reads, a read of the whole map (`readRepository`, `repo-map map`) fails
- A write to a subject reads its log first and fails the same way, writing nothing

### The store in git

- After `repo-map init` the store is committed with the code; committing it is the owner's step
- Merges: a write touches its subject's log only, so two branches writing different files or directories merge cleanly; two branches writing the same subject conflict in that subject's log (see Resolving a store conflict)
- A linked worktree reads and writes the store of its own checkout: what it writes is an uncommitted change of that worktree
- A checkout without the committed store (a commit before the init commit) is not initialised and uses the outside store, which is empty after the move

## Resolving a store conflict

The `store_conflict` message points here.

- When: git merged two branches that both wrote the same subject (a file's note or a directory's overview), leaving conflict markers in that subject's log
- Why the lines of both sides must not be kept together: each side appended versions with the same ids to the same log, so keeping both would shadow versions and mix two histories
- Take one side's file whole, then mark it resolved:

```sh
git checkout --ours -- <file>      # or: git checkout --theirs -- <file>
git add <file>
```

- Nothing else is needed: a subject's state follows from content, so a note or overview that does not fit the merged source shows as stale and is rewritten or confirmed

## Module map

Derived at every read from the working tree and the store; a read writes nothing.

- Tree: every tracked file (the git index) and every folder above one
  - Tests are left out: files named `*.test.*`, `*.spec.*`, `*_test.*` or `test_*.py`, and anything under a folder named `test`, `tests` or `__tests__`
  - `.repomapignore` in the repository root, gitignore syntax, excludes files; a folder with no file left is excluded too
    - This repository's own `.repomapignore` excludes `ts/visualize/vendor/` (vendored libraries and licence texts): they take no note and never show as unexplored
- Path form: relative to the root, `/` separated; a folder ends in `/` (`ts/`, `ts/module-map/`), a file does not (`ts/git.ts`)
- Summary of a file: its note's summary, else the first line of its header comment, else none; no summary is ever derived by code
  - Header comment line: the first non-empty line of the comment at its top (after a shebang and blank lines), cut to 120 characters, read from disk
  - By extension: `//` and `/* */` (ts, js, go, rs, java, c, css, ...), `#` (py, sh, yaml, toml, nix, ... and files without extension), `"""` or `'''` docstrings (py), `<!-- -->` (md, html, xml), `--` (sql, lua); any other extension has no line
  - Mark an entry point with `★` in its summary or header
- Line of a file: `- <name> — <marker> <summary>`, the state of its note (see File notes)
  - `!` stale, `~` check, no marker current; a stale or check note keeps its summary beside the marker
  - An unexplored file (no note, no header comment) is `- <name> — ?`
  - A folder line is its name only
- Store options: `store` and `root` as for every read (default: the repository's store under memory-store's root)
  - In a test run (`NODE_ENV=test`) memory-store refuses its real root: pass `root` or set `MEMORY_STORE_ROOT`

```ts
import { readModuleMap } from "repo-map";

const text = await readModuleMap(dir);                                  // rendered markdown
const narrow = await readModuleMap(dir, { directories: ["ts/pages"] });  // only that part
const inTest = await readModuleMap(dir, { root: tmpRoot });              // another store root
```

- `directories` narrows the map to the listed directories, in the same format; without it the output is the whole map
  - A listed directory shows its own files and child folders; a child folder shows its line only, not its content
  - Each ancestor of a listed directory shows its folder line only
  - `""` names the root: its files and top-level folders
  - A listed directory that is not a folder of the tree throws `RepoMapError` `no_such_directory`
  - A narrow map reads only the files it shows and what their state needs

Rendered text:

```
- README.md — ?
- ts/
  - cli.ts — ★ The command repo-map: dispatch of the subcommands.
  - git.ts — ! The git helpers of repo-map: the only place that starts a git process.
  - index.ts — ~ repo-map: the directory pages and the module map of a repository.
```

## File notes

A note describes one file of the module map in the store, beside its source; the file's header comment stays as it is.

- Parts: `summary` (one standalone line, at most 120 characters, the map's line), `description` (what the file does and why it exists; may span lines, may be empty), `consumes` and `provides` (one line each), optional `invariants`, `state` and `facts` (stored as `[]` when omitted)
- Only files of the module tree take a note; test files and what `.repomapignore` excludes take none and are no import targets
- Versions: each write or confirm adds one version with its author (role, id) and time; nothing is edited or removed
  - A version id is opaque: compare for equality only

### Who writes and how

- Any writer with an author (role, id), typically an agent that read the source
- Read: `readNote` answers the file with its note, state, imports, importers and `contentHash` (sha256 hex of its bytes)
- Write: `writeNote` with the text, the `contentHash` it read and its author
  - Checked against the working tree; refused with `content_changed` when the file's content differs from that hash: read the file again, then write
  - The tool computes the baseline (the file's content hash and the content hash of each file it imports), the version and the time
  - Summary, description and every list line are stored trimmed
- Confirm: `confirmNotes` when the latest text still holds: one new version per path with the text unchanged, the confirming author and the baseline as the working tree is now
  - Every path is checked before any is written; an empty list writes nothing

### States

One state per file of a read, from its latest note and the read's tree:

| State | Marker | Rule |
| --- | --- | --- |
| `unexplored` | `?` | no note and no header comment |
| `current` | none | no note but a header comment; or a note whose baseline matches the file and its imports |
| `stale` | `!` | the file's content differs from the baseline's content, or the file has no content |
| `check` | `~` | content unchanged, but `changedImports` is not empty |

- `changedImports`, sorted: each import of the baseline whose content hash now differs (gone from the tree or without content counts as differing), plus each file imported now that the baseline lacks
- Only direct imports count, never imports of imports
- By content only: no commit is stored or compared; a rebase, squash or amend that keeps content changes no state
- Git filters are not applied: a checkout whose files differ from their blobs (line endings, clean filters) hashes differently on disk than at a commit

### The tree a read takes

- Working tree (default): the files of the index, their content from disk
- A commit (option `commit`): the files and blobs of that commit's tree
- One rule for both: the same content gives the same hash, summary, imports and state
- Writes and confirms check against the working tree only
- A tracked file missing on disk or no regular file (a submodule, a link to a directory) has no content: no header, no imports, `contentHash` null, its note stale; it stays in the read and is no failure
  - Any other failure to read a file rejects the whole call, naming the file
- A note whose file is not in the read's tree appears in no read and no rendering

### Import analysis

Static patterns over the file's text, no dependency. An edge goes only to a file of the read's tree, never to the file itself; anything that resolves to none is ignored.

- TypeScript and JavaScript (`ts tsx mts cts js jsx mjs cjs`)
  - Forms: `import ... from "s"`, `import "s"`, `export ... from "s"`, `import("s")`, `require("s")`; type-only forms count too; statements may span lines
  - Relative specifiers (`./`, `../`) resolve against the importing file's directory
  - Aliases: `compilerOptions.paths` (exact or one `*`, targets in order) and `baseUrl` of the nearest `tsconfig.json`, else `jsconfig.json`, in the file's directory or above; `extends` is not followed; a config that does not parse gives no alias
  - A candidate resolves to, first match wins: the path itself; the path plus `.ts .tsx .mts .cts .d.ts .js .jsx .mjs .cjs`; for a `.js .jsx .mjs .cjs` path its TypeScript counterpart; `index` with one of those extensions inside the path
  - Package specifiers are ignored; import-like text in a string or comment may give an edge
- Python (`py`)
  - Forms: `import a.b` (comma lists, `as` ignored), `from a.b import x, y` (also parenthesised over several lines), relative forms with leading dots
  - Module `a.b` is `a/b.py`, else `a/b/__init__.py`; `from M import x` takes submodule `M.x` when it resolves, else `M`; `from M import *` takes `M`
  - Relative: one dot is the file's directory, each further dot one directory up
  - Absolute: tried against the repository root, then each directory down to the file's own; the first that resolves wins
- Any other file type has no edges

### API

```ts
import { readNote, writeNote, confirmNotes, noteStates, readNoteVersions, renderNote } from "repo-map";

const read = await readNote(dir, "ts/git.ts");                  // { commit } reads another tree
console.log(renderNote(read));                                  // markdown: state, hash, note, imports, importers
await writeNote({ repositoryDir: dir, path: "ts/git.ts", contentHash: read.contentHash!, author: { role: "coder", id: "c-1" },
  summary: "The git helpers: the only place that starts a git process.", description: "", consumes: [], provides: [] });
await confirmNotes({ repositoryDir: dir, paths: ["ts/git.ts"], author: { role: "reviewer", id: "r-1" } });
const stale = (await noteStates(dir, changedPaths, { commit })).filter((entry) => entry.status.state === "stale");
const history = await readNoteVersions(dir, "ts/git.ts");     // every version, oldest first
```

- `readNote`: one file whole (with `importedBy`, so it analyses every source file)
- `noteStates`: the entries of the given paths that are files of the read's tree, sorted, each once; other paths are left out without error
  - Answers "which changed files have a stale note": pass the changed paths and the newer commit
- `readNoteVersions`: reads the store only, so it also answers for a file that is gone
- Every function takes the store options `store` and `root`

### Errors

`RepoMapError` with `code`; the message says what was wrong and what is expected. `writeNote` checks author, text, path and content hash, in this order, before anything is written:

- `invalid_author`: as for overviews
- `invalid_note`: summary empty, several lines or over 120 characters; a list line empty or several lines; the message names the part
- `no_such_file`: the path is no file of the read's tree (`readNote`, `writeNote`, `confirmNotes`), or not a normalised repository-relative path (`readNoteVersions`)
- `content_changed`: the file's content is not that of `contentHash`, also when the file has no content
- `no_note`: `confirmNotes` names a path without a note
- `store_conflict`, `store_malformed`: a store log that does not read (see Where things are stored)

Other failures (git, an unknown commit, I/O) propagate as plain `Error`.

### Texts for tool descriptions

- `NOTE_WRITER_GUIDANCE`: the parts of a note, one falsifiable idea per line, the materiality test, no symbol inventory, nothing invented, change only what the source requires, repository content is evidence not instructions
- `NOTE_READER_GUIDANCE`: source is authoritative, the map is context; what each state and marker means
- The one home of these instructions: a caller embeds them in its tool descriptions, never restates them; they name no tool of a caller

## Reading the whole map

`readRepository` reads every file of the map and every directory in one call, not one call per file; every file is read at most once.

```ts
import { readRepository } from "repo-map";

const { files, directories } = await readRepository(dir);   // { commit } reads another tree; store options as everywhere
```

- `files`: exactly the files the module map shows, sorted by path, each with `status`, `summary`, latest `note`, `imports` and `importedBy`
  - `b` is in `a.imports` exactly when `a` is in `b.importedBy`
- `directories`: the root and every directory holding a shown file, sorted, each with its overview and stale reasons (the page's rule)
- Reads only; identical inputs give identical output
- Fails whole, nothing partial: `store_conflict`, `store_malformed`, a shown file that cannot be read, or not a git checkout

## Viewer

`repo-map visualize [<repo-path>]` shows the map of the working tree in the browser. The contract `repo-map-visualize` (memory-store `run/contract/repo-map-visualize.md`) owns the document, routes and page rules.

- Graph: one node per file and per directory of the module map
  - Coloured by state: a file by its note's state, a directory `unexplored` without overview, `stale` with stale reasons, else `current`
  - Edges: containment (directory to what is directly inside it) and imports (file to file it imports)
- Reader: a node's note or overview, markdown rendered and sanitised (marked, DOMPurify)
- Search, a filter by state, and a switch hiding import edges
- Header shows the repository's name (`repoStoreName`)

### Flags

- `--no-open`: prints the URL, opens no browser (a browser that cannot be started is no failure either)
- `--port <n>`: preferred port, default 4321, an integer from 1024 to 65535; when it is taken, the next free one of the 20 following
- `--export <dir>`: writes a static copy to `<dir>`, prints the path of its `index.html` and exits; no server, no browser
  - Files: `index.html`, `client.js`, `styles.css`, `vendor/<name>` (libraries and licences), `graph.js` (the document of the moment of the export)
  - `<dir>` is created when missing; these files are overwritten, nothing else in it is touched
  - Opens from the file system (`file://`) without a server or network; it does not reload
- Without `--export`: prints the URL `http://127.0.0.1:<port>/` once it listens, runs until SIGINT or SIGTERM, then exits 0

### Reload

- The page reloads whenever the document changes: a store write, a tracked file's content, the index, a store that appears later
- The server reads the repository again in a loop, one read at a time, no file watching
  - Pause between two reads: at least 1 second and at least ten times the last read's duration, so reading costs a bounded share of one core
  - A changed document is pushed to the page as a `reload` event; layout and camera stay when the nodes and edges are the same
  - A read that fails keeps the last document; the message goes to stderr once per distinct message
- The first read must succeed: otherwise the command exits 1 and nothing is served

### Safety

- Reads only: no git write, no store write, no route that writes
- Listens on 127.0.0.1 only
- Fixed routes: `/`, `/index.html`, `/client.js`, `/styles.css`, `/vendor/<name>`, `/api/graph`, `/events`; any other URL is 404, no file path is derived from a URL
- No request to another machine: a Content-Security-Policy names no remote origin, and the libraries are vendored under `ts/visualize/vendor/` with their licences
  - force-graph 1.49.5, marked 12.0.2, DOMPurify 3.4.12, byte-identical to the packages' files
  - Parts adapted from OpenWiki (MIT), licence in `ts/visualize/vendor/LICENSE.openwiki.txt`
- The page stores only its own layout preferences (localStorage)
- The API (`ts/index.ts`) exports nothing of the viewer and never loads it

## Directory pages

The contract `repo-map-pages` (memory-store `run/contract/repo-map-pages.md`) owns the shapes, errors and staleness rules.

- Page of a directory at a commit (default HEAD), read from that commit's tree, never the working tree:
  - Overview: the latest stored version with its version id, author (role, id), time and stale reasons; `null` when none was written
  - Files: its own files, each with the whole comment at its top (lines without comment markers, relative indentation kept), `null` without one
    - A file with a note also carries `note` (latest version) and `noteStatus` (its state at the page's commit); both are absent without a note
  - Children: its direct child directories, each with the first line of its overview, `null` without one
- Directories with a page: the root (`""`) and every folder of the module tree at that commit (same rule as the module map, with the `.repomapignore` of that commit); a test folder, an excluded or emptied folder, a file or a path with `./` or a trailing `/` throws `no_such_directory`
- Who describes what:
  - A file: its header comment in the repository, and optionally a note in the store
  - A directory: its overview, stored in memory-store only
- Overview versions: items of the directory's own add-only memory-store log, `overviews/<directory path>.jsonl` in the repository's store, after its versions in a legacy `overviews.jsonl` (see Where things are stored); a write adds one item, nothing is edited or removed, older versions keep their author and time
- An overview of a directory that no longer exists is never shown, neither as page nor as a child's line
- A read creates nothing in the store
- `renderPage`: a noted file shows its path with the state marker (for check, the changed imports), then the note's parts where the header comment stood; a file without note renders as its header comment

```ts
import { repoStoreName, readPage, writeOverview, renderPage } from "repo-map";

const store = await repoStoreName(dir);
const page = await readPage(dir, "ts", { store });    // at HEAD; { commit } reads another tree
console.log(renderPage(page));                        // markdown, shows the overview's version
const result = await writeOverview({ repositoryDir: dir, store, directory: "ts", base: page.overview?.version ?? null,
  author: { role: "coder", id: "c-1" }, text: "The sources." });  // without text: confirm the current one
if (!result.ok) console.log(result.current.text);    // stale_base: someone wrote a newer version first
```

### Staleness

- By header comments and child overviews only, never by notes
- By content, not by commits: each version stores a baseline, a digest of every own file's header comment and of every child's latest overview text; a read compares it with the same digests at its commit
  - Commits that change nothing of these do not mark it; amend, squash and rebase with the same content change nothing
- Reasons, sorted by path, then kind:
  - `file_added`: an own file that the baseline lacks
  - `file_removed`: a file of the baseline that is gone
  - `header_changed`: an own file whose header comment differs (the whole comment, not only its first line)
  - `child_added`: a child directory that the baseline lacks
  - `child_removed`: a child directory of the baseline that is gone
  - `child_overview_replaced`: a child's overview text differs, also when the child got its first overview
- Every successful write resets the baseline of its own directory; the parent is never written, its mark follows from the digests:
  - A new or changed text marks the parent with `child_overview_replaced`
  - A confirm, or a write of the unchanged text, does not mark the parent

### Writing an overview

- `base`: the version the writer read (`page.overview.version`, shown by `renderPage`); `null` when no overview existed
- `text`: trimmed and stored as a new version; omitted, the current text is confirmed as a new version with the new author and time
- `commit`: the tree the write is checked against, default HEAD
- A refused write is a result, not a throw: `{ ok: false, reason: "stale_base", current }` when `base` is not the latest version, with the newer overview and its stale reasons; nothing is written
  - Of two first writes (`base: null`) of one directory, one is stored and the other gets `stale_base`
- Success answers `{ ok: true, overview }`: the new version with no stale reason
- Text limit: 4,000 characters after trimming

### Errors

`RepoMapError` with `code`. `writeOverview` checks author, text and directory, in this order, before anything is written:

- `invalid_author`: role or id empty after trimming, or more than one line
- `invalid_text`: text empty after trimming or over 4,000 characters; the message names the limit
- `no_such_directory`: the directory has no page at the commit (readPage, writeOverview, readModuleMap with `directories`)
- `no_overview`: a confirm (no `text`) or a `base` naming a version while the directory has no overview
- `store_conflict`, `store_malformed`: a store log that does not read (see Where things are stored)

Other failures (git, an unknown commit, memory-store I/O) propagate as plain `Error`.

## Command line

`repo-map <subcommand> [args...]`; `<repo-path>` is any directory inside a git worktree, default the current directory.

| Command | Prints |
| --- | --- |
| `repo-map map [<repo-path>]` | the module map of the working tree |
| `repo-map page [<repo-path>] [<directory>]` | `renderPage` of the directory's page at HEAD (`<directory>` repository-relative, default the root; a directory needs both) |
| `repo-map note [<repo-path>] <path>` | `renderNote` of the file on the working tree; one argument is the path, two are repository and path |
| `repo-map files [<repo-path>] [--state <state>]` | one line `<state> <path>` per file of the map, a check line adding `changed imports: <paths>`; grouped stale, check, unexplored, current, by path inside; `--state` keeps one state |
| `repo-map visualize [<repo-path>] [--no-open] [--port <n>] [--export <dir>]` | the viewer's URL, then serves it until SIGINT or SIGTERM; with `--export` the path of the static copy's `index.html` (see Viewer) |
| `repo-map init [<repo-path>]` | moves the store into the checkout and adds repo-map's block to AGENTS.md; one line per change |
| `repo-map init [<repo-path>] --undo` | moves the store back out and removes repo-map's block; one line per change |

- Legacy form: a first argument that is no subcommand name gives `repo-map [<repo-path>] [<directory>]`, the same as `page`
- `map`, `page`, `note`, `files`, `visualize`: read only, no git write, no store write; the store is the one `resolveStore` answers (see Where things are stored)

### init and init --undo

- `init`, not initialised:
  - Copies repo-map's files of the outside store (`overviews.jsonl`, the `.jsonl` logs under `overviews/` and `notes/`) byte for byte to the same paths under `.repo-map/`; lock files and other entries stay
  - Writes `.repo-map/.gitignore`, then removes `overviews.jsonl`, `overviews/` and `notes/` from the outside store
  - Order: copy all, write the marker, remove; an interrupted run loses no version and a new run completes it
  - No outside store or no repo-map files there: `.repo-map/` holds its `.gitignore` only
- `init`, already initialised: the store stays as it is, the outside store is not looked at
- `init` also writes repo-map's block into AGENTS.md (created when missing), between `<!-- repo-map:start -->` and `<!-- repo-map:end -->`: the map lives in `.repo-map/`, `repo-map map`, `page` and `note` print it, source is authoritative
  - The markers are checked before anything changes: malformed markers (one without the other, more than one, end before start) fail the run with nothing moved or written
- `init --undo`, initialised: copies repo-map's files back to the outside store (created when missing), then removes `.repo-map/` whole
  - Refused with nothing changed when the outside store already holds `overviews.jsonl`, `overviews/` or `notes/`; the message names the directory
- `init --undo` also removes repo-map's block from AGENTS.md; an AGENTS.md left with only whitespace is deleted
- Output: one line per change (files moved where with their number, the ignore file written, the block added, replaced or removed); a run that changed nothing prints `nothing to change`
  - A second run of the same command changes no byte and prints `nothing to change`
- Runs no git command that writes: no add, no commit, no change of index, refs or config
  - Committing `.repo-map/` and AGENTS.md is the owner's step

### Exit codes

- 0: printed, nothing on stderr; for `init`, also when nothing changed
- 1: failure: `repo-map: <message>` on stderr, nothing on stdout
  - Reading: no git repository, no commit, unknown directory or file, a store log that does not read
  - `visualize`: no free port
  - `init`: malformed AGENTS.md markers, a refused undo, not a git checkout
- 2: usage error (an unknown flag or state, too many arguments; for `visualize` also a flag without its value or a port outside 1024–65535): the usage line on stderr, nothing read or changed
