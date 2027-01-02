# repo-map

The module map of a repository (every file with its summary and state), file notes with versions and a state by content and imports, and directory overviews (with versions and staleness), views of the map by detail level, folder IDs and the addresses that resolve them, and the map rendered as linked markdown files, on the memory-store library.

## Install

- Part of the package `packages/memory-store` of gigachad-bot; the commands below run in that directory
- `bun install`
- `bun test` runs the tests, `bun run types` the type check
- Library: `import { ... } from "memory-store/repo-map"`
- Command: `bun ts/repo_map/cli.ts [args...]` from a checkout, `repo-map [args...]` as an installed dependency (see Command line)

## Where things are stored

A repository's store lives under the memory-store root and nowhere else: `<MEMORY_STORE_ROOT or ~/.pi/memory_store>/<repository>`, where `<repository>` is the name of the primary checkout's directory (`repoStoreName(dir)`, also from a linked worktree, so every worktree of a repository shares one store).

- `resolveStore(dir, { store?, root? })` answers the store with its absolute `directory`: `store` (default `repoStoreName(dir)`) under `root` (default memory-store's root)
  - No file of the checkout is looked at; git is asked only for the repository's name, and only without `store`; then `dir` outside a git checkout fails with the git error
  - Leaves the checkout record in the store directory (see Checkout record); creates nothing else
  - Every function taking a repository and store options, and the command, resolves its store through it, so every read and every write records its repository
  - In a test run (`NODE_ENV=test`) memory-store refuses its real root: pass `root` or set `MEMORY_STORE_ROOT`
- Files of a store, all add-only memory-store logs:
  - `overviews/<directory path>.jsonl`: one log per directory with an overview, every version of it; the root's is `overviews/.root.jsonl`
  - `notes/<repository-relative path>.jsonl`: one log per noted file
  - `checks.jsonl`: one item per scout that checked pages: the pages it was given, those it checked with the text and source they had, and its corrections
  - `exploration-scouts.jsonl`: one item per exploring scout: its exploration, its job, and once it ended why its report was unusable and the workflows it listed
  - A write appends to its subject's log only and never rewrites another file
  - A write creates the memory-store store when it is missing; a read creates nothing but the checkout record, the store directory holding it and the parse cache (see Source analysis)
  - Moving the files byte for byte keeps every version with its author and time
- `INSTRUCTIONS.md`: the owner's writer instructions (see File notes, Writer instructions); repo-map only reads it
- memory-store keeps a lock file `<log without .jsonl>.lock` (and short-lived temporary files) beside a log while it appends; they are no part of the store's content
- Under the store's directory repo-map owns exactly `.repo-map-checkout.json`, `.repo-map-cache/`, `overviews/`, `notes/`, `checks.jsonl` and `exploration-scouts.jsonl` and reads `INSTRUCTIONS.md`; other entries (the factory's plan stores, the explorations under `explorations/`, which the exploration plugin owns, memory-store's `.memory_store` marker) are not repo-map's
- Every read of a store log is checked; the file is never reset, truncated or rewritten:
  - A terminated line that is no JSON object (git conflict markers included): the read fails with `store_malformed`, naming the file and line
  - An unterminated last line that does not parse is an append in flight or torn by a crash and is skipped; memory-store repairs it on its next append
- Only a read that opens the damaged log fails; which read opens what is the table under Reading the whole map:
  - A damaged note log fails every read of the whole map and a read of some files that asks for its file; a read of the directories alone never fails for one
  - A damaged note log stored under a path outside the read's tree fails a read only when a file it asks for has no note of its own (it may carry a moved file's note, see Moved files)
  - A damaged overview log of any directory of the tree fails the reads of the whole map and of the directories alone, and the pages of its directory and of every directory above it; so does the log under an earlier path when a read carries that overview (see Moved files)
- A write to a subject reads its log first and fails the same way, writing nothing to it; in a batch (`writeNotes`) only that note is refused

### Checkout record

The contract `repo-map-repositories` (memory-store `run/contract/repo-map-repositories.md`) owns the record and the listing.

- File: `<store directory>/.repo-map-checkout.json`, one JSON object `{"checkoutDir": "<absolute path>"}` and a newline
  - `checkoutDir` is the primary checkout, also when `resolveStore` was given a subdirectory or a linked worktree; never the worktree's own path
  - The leading dot keeps it out of memory-store's listings; it is no memory-store store marker, so a directory holding only the record is no store until a write creates one
- Written by `resolveStore` only, whatever the store's name, when the file is missing or names another checkout; an unchanged record is not touched
  - Replaced atomically (temporary file and rename); a directory it creates gets mode 0700, the file 0600
  - Every failure of recording (no git checkout, a directory or file that cannot be created, read or written) leaves no record and does not fail `resolveStore`: its answer then names the reason in `recordFailure`
- To make a repository disappear from the viewer's start page, remove its `.repo-map-checkout.json`; it is listed again the next time repo-map reads or writes it

```ts
import { listRepositories, type KnownRepository } from "memory-store/repo-map";

const known: KnownRepository[] = await listRepositories();     // { root } lists another root
// [{ name: "repo-map", checkoutDir: "/home/me/git/repo-map", isAvailable: true }, ...]
```

- `listRepositories` and `KnownRepository` are exported from the package (`ts/index.ts`); every other function of the API is as described in its section
- `listRepositories`: every directory directly under the root whose record parses to an object with a string `checkoutDir`, sorted by name; nested directories are not searched
  - Not listed: a store without a record (such as `user`) or with one that does not parse
  - `name`: the store's directory name; `checkoutDir`: the recorded path
  - `isAvailable`: true exactly when `checkoutDir` still is the primary checkout of a git repository; false when it is gone, no git checkout anymore or lies inside another repository. Such a repository stays listed with its last path
  - Reads only, creates nothing; a root that does not exist lists nothing; one repository's state never fails the listing
- A repository is looked up by name by string equality on the listing, never by joining the name into a path; it is read as `(entry.checkoutDir, { store: entry.name, root })`

## Module map

Derived at every read from the working tree and the store; a read writes nothing but the checkout record and the parse cache (see Where things are stored, Source analysis).

- Tree: every tracked file (the git index) and every folder above one
  - Tests are left out: files named `*.test.*`, `*.spec.*`, `*_test.*` or `test_*.py`, and anything under a folder named `test`, `tests` or `__tests__`
  - Submodules are left out: git tracks them as a commit of another repository
  - `ts/repo_map/module-map/default.repomapignore` excludes, in every repository, what needs no explanation: lockfiles, generated and vendored code, test data, licenses, images, fonts, media, archives
  - An optional `.repomapignore` in the repository root, gitignore syntax, is read after the defaults: it excludes more, and `!pattern` brings files back (a file below an excluded folder only with that folder: `!vendor/`)
  - A folder with no file left is excluded too
  - The root's `.docs/` folder (hand-written docs and the rendered map at its default location, see Rendered map) is no part of the map: left out like an ignored file, in every read; notes stored for its files are ignored, not deleted
- Path form: relative to the root, `/` separated; a folder ends in `/` (`ts/`, `ts/module-map/`), a file does not (`ts/git.ts`)
- Summary of a file: its note's summary, else the one line of its header comment, else none; no summary is ever derived by code
  - Header comment line: the first paragraph of the comment at its top (after a shebang and blank lines), read from disk, its lines trimmed and joined by one space
    - The paragraph ends before the first blank line or the first line starting a list item (`- `, `* `, `1. `); a comment starting with a list item gives that item's first line, its list marker kept (`- an item`)
    - Over 120 characters (`MAX_LINE_CHARS`) it is cut at a word boundary, the cut marked by a trailing `…`
    - Only this line is derived so; overview staleness compares the whole comment
  - By extension: `//` and `/* */` (ts, js, go, rs, java, c, css, ...), `#` (py, sh, yaml, toml, nix, ... and files without extension), `"""` or `'''` docstrings (py), `<!-- -->` (md, html, xml), `--` (sql, lua); any other extension has no line
  - Mark an entry point with `★` in its summary or header
- Line of a file in the index with files (see Views of the map): `- <name> — <marker> <summary>`, the state of its note (see File notes)
  - `!` stale, `~` check, no marker current; a stale or check note keeps its summary beside the marker
  - An unexplored file (no note, no header comment) is `- <name> — ?`
- Store options: `store` and `root` as for every read (default: the repository's store under memory-store's root)
  - In a test run (`NODE_ENV=test`) memory-store refuses its real root: pass `root` or set `MEMORY_STORE_ROOT`

## File notes

A note describes one file of the module map in the store, beside its source; the file's header comment stays as it is.

- Reader of summary and description: someone who never opened the repository and sees only paths with their summaries; from these two alone they tell what the file is for and whether their task concerns it
  - Plain words, the role not the symbols; no identifier unless it is the name people use for the thing
  - Good: `Defines which tools and prompts each agent role gets`
  - Bad: `The ROLES table from which every role list derives`
  - Precise technical detail goes in the lists, never in summary or description
- Parts:
  - `summary`: one standalone sentence, at most 120 characters, the map's line
  - `description`: what the file is responsible for, why it exists and where it sits, two to four sentences of prose; may be empty
  - `consumes` and `provides`: one line each
  - Optional `invariants`, `state` and `facts`: stored as `[]` when omitted
  - Optional `entry`: one line, at most 120 characters, what a reader enters the system through at this file (e.g. `Backend app`); most files have none
- `entry` belongs to the text: a write without it stores a text without entry, a confirm keeps it, a carried note carries it; `FileNote.entry` is absent (no key) when the text in force has none
- `renderNote` shows the entry line (`Entry: ...`), so a writer reading a note back sees the whole text it replaces
- Only files of the module tree take a note; test files and what `.repomapignore` excludes take none and are no import targets
- Versions: each write or confirm adds one version with its author (role, id) and time; nothing is edited or removed
  - A version id is opaque: compare for equality only
- The version a reader gets: the newest one whose baseline has exactly the content the file has in the read's tree, else the newest of all
  - Reason: all worktrees share one store, so the newest version may describe code that has not landed; it leaves the file's note in every other checkout as it is
  - Reads and confirms choose by this one rule, so a confirm refers to the version its author saw; a confirmation counts for the content it confirmed

### Who writes and how

- Any writer with an author (role, id), typically an agent that read the source
- Read: `readNote` answers the file with its note, state, imports, importers and `contentHash` (sha256 hex of its bytes)
- Write: `writeNote` with the text, the `contentHash` it read and its author
  - Checked against the working tree; refused with `content_changed` when the file's content differs from that hash: read the file again, then write
  - The tool computes the baseline (the file's content hash and the content hash of each file it imports), the version and the time
  - Summary, description and every list line are stored trimmed
- Write several: `writeNotes` with one author and a list of notes, each with its path, text and `contentHash`; prefer it to a loop over `writeNote`, which reads the tree again for every note
  - All notes are checked against one read of the working tree, taken at the start; a file edited during the batch is stored with the baseline of that read, so the next read shows its note stale
  - Answers one result per note, in the given order: `{ path, entry }`, or `{ path, error }` with the error `writeNote` throws for that note
  - A refused note stores nothing and blocks no other; each accepted one adds one version, so a path named twice gets two, in the given order
  - An invalid author or a failure of the shared read rejects the whole call before anything is written
- Confirm: `confirmNotes` when the text this checkout reads still holds: one new version per path with the confirming author, the time and the baseline as the working tree is now
  - A confirmation stores baseline, author and time and no copy of the text; the text in force at a version is that of the latest version with text up to it in the log
  - A confirm of a text that is not the last in the log (another worktree wrote a newer one) stores its text again
  - A `writeNote` whose trimmed text equals the last text in the log (all parts, entry included, lists in their order) is stored as a confirmation
  - Every path is checked before any is written; an empty list writes nothing
  - Logs written before confirmations lost their text hold confirmations with text; they read by the same rule and are not converted

### States

One state per file of a read, from the note version chosen for its content (see Versions above) and the read's tree:

| State | Marker | Rule |
| --- | --- | --- |
| `unexplored` | `?` | no note and no header comment |
| `current` | none | no note but a header comment; or a note whose baseline matches the file and its imports |
| `stale` | `!` | the file's content differs from the baseline's content of every version, or the file has no content |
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
- A tracked file missing on disk or no regular file (a submodule, a symlink) has no content: no header, no imports, `contentHash` null, its note stale; it stays in the read and is no failure
  - Any other failure to read a file rejects the whole call, naming the file
- A note whose file is not in the read's tree appears in no read and no rendering under its own path; it can only be carried to a moved file (see Moved files)

### Moved files

A note follows a file that was moved (or copied) with byte-identical content; a directory overview follows a directory that git sees as renamed (below).

- Carried: a file without a note of its own, with content, whose content hash equals the latest baseline content of one or more notes stored under paths that are no files of the read's tree, all with the same text
  - Several with the same text are one note, confirmed at each path its file moved through: the newest is carried
- What a reader sees, in every read (`readNote`, `noteStates`, `readRepository`, `readRepositoryIndex`):
  - `note`: that note (its text in force, id, author and time); `summary`: its summary
  - State `current`, imports not compared; the index shows the summary without marker
  - `carriedFrom`: the earlier path the note is stored under; `renderNote` shows it
- Not carried, the file reads as a file without note:
  - Its content differs from the note's baseline: a move that also edits the file (changed relative imports included), or an edit after the move before a confirm
  - Notes with different texts under earlier paths match its content; so a file renamed, given a new note text and renamed again without a content change carries no note
- By content only: no similarity, no git rename detection, no model call; files with identical content each carry the same note
- The first `confirmNotes` (it stores the carried text) or `writeNote` for the new path stores the note in the new path's own log; from then on it is the file's own note
- The log under the earlier path is never written, moved or removed: it keeps the note's history
- A file with a note of its own is never carried, whatever its state

#### Moved directories

An overview follows a renamed directory (`ts/folder-moves.ts`, `ts/pages/overviews.ts`). Unlike notes this uses git's rename detection, not content equality.

- Carried: a directory without any overview version of its own shows the versions of the directory it was renamed from
  - A gone directory's successor is the one directory that the commit in which it vanished renamed its files to; files that left it earlier do not count
  - A chain of renames is followed; the newest earlier path that has an overview log and is no directory of the tree counts
  - Read from the first-parent history of the read's commit, else of HEAD: a rename that is not committed yet carries nothing
  - A parent emptied because its only subfolder was renamed has no successor: `a/b` to `c/d` carries `a/b` to `c/d`
- Not carried: several directories were renamed into one
- What a reader sees: the overview marked with `carriedFrom` (the earlier path), its where-to-change paths under the new one, and stale reasons against the new directory
- Stored under the new path only by `confirmOverview`, or by `writeOverview` with the carried version as `base` (`base: null` is refused as `stale_base`); the log under the earlier path stays as it is
- Cost: a read that has a directory without overview, in a store with a log of a directory outside the tree, goes through git's history (about 0.4 s in gigachad-bot), once per process and commit

### Source analysis

Imports, exported definitions, re-exports and uses are read from tree-sitter syntax trees (`ts/analysis/`). A use is a reference to the binding an import creates, not a text match: a local that hides an imported name is not counted.

| Language | Extensions | Exported | Imports resolve |
| --- | --- | --- | --- |
| TypeScript, TSX, JavaScript, JSX | `.ts .mts .cts`, `.tsx`, `.js .mjs .cjs`, `.jsx` | a declaration of an export statement, or a top-level declaration named by a local export list | relative, else `compilerOptions.paths` of the nearest `tsconfig.json`, else `jsconfig.json` |
| Python | `.py` | a top-level name not starting with `_`, or listed in `__all__`; a name only bound by an import statement only when `__all__` lists it | `a.b` to `a/b.py`, else `a/b/__init__.py`; relative and absolute as below |
| Rust | `.rs` | an item with any `pub`, a `#[macro_export]` macro, the names of a `pub use` | within the crate of the nearest `Cargo.toml` (`crate::`, `self::`, `super::`); module `x` is `x.rs`, else `x/mod.rs` |

- A file of any other language has no analysis: no imports, no definitions, no interfaces
- A file that does not parse or parses with errors never fails a read: what its tree still gives is used, and it is listed in the snapshot's `diagnostics.parseErrorFiles` (see Reading the whole map)
- Two valid TypeScript forms the grammar cannot read, `typeof import("x")` as a call's first type argument and `export type * from "x"`, are parsed as stand-ins of the same length; the rewrite and the upstream fixes that make it superfluous are described at `parseableText` in `ts/analysis/languages/typescript.ts`
- Parallel parsing: the files a read's parse cache lacks are parsed on Bun worker threads (`ts/analysis/pool.ts`, worker entry `ts/analysis/worker.ts`); import resolution and cache writes stay on the calling thread, and the result is the same as on one thread, in the same order
  - `REPO_MAP_PARSE_WORKERS`: the most workers one analysis starts; unset or empty = available cores minus one; `0` = no worker, every file parsed on the calling thread in input order; anything but a non-negative integer fails the read with `invalid_setting`. Read at every analysis
  - Worker count: the square root of (files to parse / 62.5), rounded down, at most the setting, and none when that gives fewer than two, so a call of fewer than 250 files stays on the calling thread (1,000 files: 4 workers, 5,000 files: 8). It balances about 4 ms per file against about 0.25 s each worker adds to a cold read (WebAssembly runtime, grammars and queries compiled again per worker); the rule and its measurements are in the header of `ts/analysis/pool.ts`. A read answered wholly from the cache starts no worker
  - Each worker holds at most 4 files and gets the next as each result comes back; every worker is terminated when the analysis ends
  - A file whose parsing throws in a worker, or that a worker is parsing when it dies, is a failed parse (listed in `diagnostics.parseErrorFiles`) and is not cached; the worker's other files are parsed by a new one. A `grammar_unavailable` in a worker fails the read as on one thread
  - Workers that cannot start (no `Worker` in the host, the entry does not load): the read parses on the calling thread and says so once per process on stderr
  - Each worker loads its own WebAssembly runtime and grammars, about 100 MB and 0.4 to 1.7 s CPU per worker: on a large TypeScript monorepo the default starts 8 workers and a cold read takes 1.9 GB peak memory and 36 s CPU, against 1.1 GB and 23 s on one thread (see Read time on a large repository)
- Parse cache: `<store directory>/.repo-map-cache/extractions-2/<first two hex digits of the key>/<key>.json`, one file per parsed file
  - Key: sha256 over the file's content, the language unit's id and grammar, the source files of `ts/analysis/` (tests and fixtures aside) and the installed versions of the runtime and grammar packages; code that decides what is extracted therefore lives in that folder
  - Written as each file's result is back: a read killed part-way keeps all it parsed but the files in progress (one on the calling thread, else at most 4 per worker), and the next read parses only the rest
  - Bound: 64 entries per shard directory, 16,384 in all; a write that takes its shard above the bound trims it, the least recently used entries (read or written) first, never one the running read used
  - No source of truth: delete it at any time, no result changes; a damaged entry is a miss and a failing read or write is ignored
- Adding a language: one unit file under `ts/analysis/languages/` (its shape and rules in the docstrings of `LanguageUnit` and `UnitQueries` in `unit.ts`), its line in the registry `ts/analysis/languages/index.ts`, its test and fixtures under `fixtures/<unit file>/`
- Runtime dependencies: `web-tree-sitter` (MIT) and `@vscode/tree-sitter-wasm` (MIT); grammars are loaded from the installed packages, never downloaded

#### Read time on a large repository

Measured on a large TypeScript monorepo (the monorepo below) at commit `d1ff458` (5,684 files in the module tree, 4,794 of them analysed: a grammar exists) and gigachad-bot at commit `48ba6e0`; bun 1.4.5, 20 cores.

- Method: a fresh `bun` process calls `readRepositoryIndex(repository, { files: true, root })` with `root` a temporary directory, so the real store and its cache are untouched; cold is an empty root, warm the same root again, resumed a cold read killed with SIGKILL after 12 s and then started again on its root
- Unchanged map: the sha256 of `JSON.stringify(readRepository(repository, { commit, root }))` with an empty store is the same before and after the changes below, and the same for a read on one thread (`REPO_MAP_PARSE_WORKERS=0`) and with the default workers: gigachad-bot `9faf99a4e661…caa4f`, the monorepo `fd4ffdc81a63…25127`

First change, on one thread: queries compiled once per process (the monorepo).

| Read | repo-map version | wall | user CPU | peak memory |
| --- | --- | --- | --- | --- |
| Cold, before | queries compiled for every file | about 5 min (304 s profiled) | 292 s | 1.4 GB |
| Cold | queries compiled once per process, cache written as each file is parsed | 25–28 s | 25–27 s | 1.5 GB |
| Resumed (about 2,000 files saved by the killed read) | same changes | 18 s | 17 s | 1.4 GB |
| Warm | same changes | 2.3–2.7 s | 2.0–2.4 s | 0.8–0.9 GB |

- Before: about 90% of a 302 s profile was query compilation, since every query of a language was compiled again for each file; running the queries took 12 s, parsing 7 s, everything else about 3 s
- Now each query is compiled once per process; per-file extraction is still about 90% of a cold read (running the queries about 43%, parsing about 26%). Outside it the largest share is the scan for each directory's contents in `ts/pages/page.ts`, about 1.5 s; these times were measured before that scan was removed
- A warm read spends about 0.1 s in the cache, however full it is; layout, checkpoint and loss bound are in the Parse cache bullets above
- The resumed read parsed only the files the killed read had not saved: none of the saved entries was written again, and the cache ended with all 4,794

Second change: files parsed on worker threads (see Parallel parsing above), measured on the final code. Each wall time is the spread of fresh-process runs (gigachad-bot 3, the monorepo 2) taken with a load average below 6; wall includes the start of `bun`.

| Repository | Read | workers started | wall | user CPU | peak memory |
| --- | --- | --- | --- | --- | --- |
| gigachad-bot | Cold, one thread (`REPO_MAP_PARSE_WORKERS=0`) | 0 | 2.03–2.06 s | 2.6 s | 0.31 GB |
| gigachad-bot | Cold, default (setting 4 gives the same) | 3 | 0.99–1.02 s | 3.8–4.0 s | 0.61 GB |
| gigachad-bot | Warm | 0 | 0.17–0.18 s | 0.2–0.3 s | 0.15 GB |
| Monorepo | Cold, one thread (`REPO_MAP_PARSE_WORKERS=0`) | 0 | 21.7 s | 22.6–22.7 s | 1.05 GB |
| Monorepo | Cold, default | 8 | 4.39–4.46 s | 36.2 s | 1.9–2.0 GB |
| Monorepo | Warm | 0 | 0.98–1.01 s | 1.0–1.1 s | 0.75 GB |

- When workers first came in, the cold read of gigachad-bot was 2.09 s on one thread, 1.33 s with 19 workers and 0.94 s with 4, and the monorepo's 22.49 s on one thread and 5.86 s with the default; the calling thread then limited the read with its cache writes. Cheaper cache writes and the worker count rule gave the table above (those earlier figures were not measured again)
- Where a parallel cold read's time goes now: not to the calling thread, whose own CPU time (read from `/proc/self/task/<tid>/stat`) is 0.19 s of gigachad-bot's 1.0 s and 1.2 s of the monorepo's 4.4 s; it waits for the workers. The parallel read spends more CPU than the read on one thread: 1.3 s more on gigachad-bot (0.4 s per worker) and 13.6 s more on the monorepo (1.7 s per worker). That surplus is each worker's own start (WebAssembly runtime, grammars, every query compiled again) and contention between workers
- Native parsers (bindings instead of WebAssembly) were not added; every language stays on WebAssembly
  - Parsing no longer dominates the cold read: what remains of gigachad-bot's second is worker start, and a native parser could save well under a second, once per repository until the cache is warm
  - Native bindings add an install step: prebuilt binaries of a transitive dependency, whose install script `bun install` does not run
  - Their grammar versions differ from those of the WebAssembly grammars, so the map would no longer be the same
- Not done, possible later speed-ups: compiling the grammars once and sharing them with the workers; child processes instead of worker threads, which were faster in a single comparison outside the protocol above (9 processes against 9 workers)

#### Import resolution

Each module path an import names resolves to one file at most: the first in the order below that is in the read's tree. When that is the importing file itself, or none exists, it gives no edge.

- TypeScript and JavaScript (`ts tsx mts cts js jsx mjs cjs`)
  - Forms: `import ... from "s"`, `import "s"`, `export ... from "s"`, `import("s")`, `require("s")`; type-only forms count too; statements may span lines
  - Relative specifiers (`.`, `..`, `./`, `../`) resolve against the importing file's directory; one ending in `.`, `..` or `/` names only that directory's index file
  - Aliases: `compilerOptions.paths` (exact or one `*`, targets in order) and `baseUrl` of the nearest `tsconfig.json`, else `jsconfig.json`, in the file's directory or above; `extends` is not followed; a config that does not parse gives no alias
  - A path resolves to the first of these that is a file of the tree: the path itself; the path plus `.ts .tsx .mts .cts .d.ts .js .jsx .mjs .cjs`; for a `.js .jsx .mjs .cjs` path its TypeScript counterpart; `index` with one of those extensions inside the path
  - Package specifiers are ignored; a string or comment gives no edge
- Python (`py`)
  - Forms: `import a.b` (comma lists, `as` ignored), `from a.b import x, y` (also parenthesised over several lines), relative forms with leading dots
  - Module `a.b` is `a/b.py`, else `a/b/__init__.py`; `from M import x` takes submodule `M.x` when it resolves, else `M`; `from M import *` takes `M`
  - Relative: one dot is the file's directory, each further dot one directory up
  - Absolute: tried against the repository root, then each directory down to the file's own, then the `src` directory beside each of these, the nearest first (a src layout); the first that resolves wins
- Rust (`rs`)
  - Forms: `use` with `as` and groups, `pub use` (a re-export), `mod x;`; one record per module path
  - `self::` is the file's module directory, each `super::` one up, `crate::` the crate's `src/`; a path of another crate gives no edge
  - Members reached through a module binding (`x::Name` after `mod x;` or `use a::{self}`) count like named imports
- Any other file type has no edges

#### Interfaces

An interface row is a name a file offers, with the files importing it. The same analysis that gives the edges gives the names; the shapes are those of the contracts `repo-map-interfaces` (memory-store `run/contract/repo-map-interfaces.md`) and `map-pages-shapes` (memory-store `repo-map/map-pages`, `run/contract/map-pages-shapes.md`).

- Rows of a file: every exported name of the file (see the table of Source analysis), plus every name another file imports from it, also one the analysis lacks (kind `unknown`); only a file whose language has import resolution has rows
  - Python exception: a name the file only binds by an import statement is a row only when its `__all__` lists it or another file imports it from there
- Count: the distinct importing files, never call sites or statements
  - A file's row counts importers from every directory, its own included (a file beside it that re-exports the name, such as an index file, counts); a file is never its own importer
  - `importedBy` may be empty: an exported name nobody imports has `useCount` 0 and `useCountByImporter` `{}`
  - A directory's row covers its subtree, cut to importers outside it; a row left without one is dropped, so the root has none. A file shows every name it offers, a directory what the outside uses of it
  - Test files, ignored files and rendered files count for nothing
- Names: the name the imported file exports (`a` of `import { a as b }`), `default` for a default import
  - An import that names nothing (namespace import, `export * from`, side-effect import, `import()`, `require`, Python `import m`, `from m import *`, a submodule taken by `from m import sub`) gives no row: it still makes the importer an importer of the file, no name is guessed
  - Re-exports are followed to the file that defines the name: `export { a, b as c } from`, `export * from`, `export * as ns from` (gives no row, like a namespace import), a name imported and exported again, Python `from .x import a` in the imported module; any number of hops, cycles stop
  - The defining file's row counts the distinct files reaching it, directly or through re-exports
  - The re-exporting file keeps a row `re-export` per name it hands on, naming the defining file (`definedIn`, description `from <path>`), imported or not
  - A re-export that resolves to no definition (target outside the map, name not found) stays credited to the re-exporting file
  - A statement handing on several names gives one row per name, on the line of that name
- Uses: per row, the references to the binding each counted importer gives the name (its local alias for `as`), summed over the counted importers; a local that hides it is not counted
- Definition of each name, from the imported file's syntax tree (kinds per language in the unit headers under `ts/analysis/languages/`):
  - Kind: `function`, `class`, `constant`, `type` (also a TypeScript type alias or enum), `interface` (a TypeScript `interface` declaration), `re-export` (`export ... from`, Python `from m import name`, Rust `pub use`), `unknown` when the file's analysis holds no definition of it
  - Line: of the `export` keyword or the definition, not of a comment or decorator; `endLine` its last line, body included (equal to `line` for a re-export, both `null` for `unknown`)
  - Documentation: the whole `/** */` block or the `//` lines directly above, or the Python docstring, markers stripped, line breaks kept; the description is its first paragraph as one line, by the rule of a header comment's line (see Module map); `""` without documentation
  - Signature: the definition up to its body or value, never a body; empty for `re-export` and `unknown`
- Computed at every read, stored nowhere; no state rule depends on it

### API

```ts
import { readNote, writeNote, writeNotes, confirmNotes, noteStates } from "memory-store/repo-map";

const read = await readNote(dir, "ts/git.ts");                  // { commit } reads another tree
await writeNote({ repositoryDir: dir, path: "ts/git.ts", contentHash: read.contentHash!, author: { role: "coder", id: "c-1" },
  summary: "The git helpers: the only place that starts a git process.", description: "", consumes: [], provides: [] });
const results = await writeNotes({ repositoryDir: dir, author: { role: "coder", id: "c-1" }, notes });  // each: path, contentHash and the text parts
const refused = results.filter((result) => "error" in result);
await confirmNotes({ repositoryDir: dir, paths: ["ts/git.ts"], author: { role: "reviewer", id: "r-1" } });
const stale = (await noteStates(dir, changedPaths, { commit })).filter((entry) => entry.status.state === "stale");
```

- `readNote`: one file whole (with `importedBy`, so it analyses every source file)
- Entries (`FileEntry`, `NoteRead`, `readRepository`'s files) carry `carriedFrom`, the earlier path, exactly when their note is carried (see Moved files); the key is absent otherwise
- `noteStates`: the entries of the given paths that are files of the read's tree, sorted, each once; other paths are left out without error
  - Answers "which changed files have a stale note": pass the changed paths and the newer commit
  - An entry with `carriedFrom` names a note a confirm would store under its new path
- Every function takes the store options `store` and `root`

### Errors

`RepoMapError` with `code`; the message says what was wrong and what is expected. `writeNote` checks in this order, before anything is written: the author, then it reads the working tree, then text, path and content hash. So when the text is invalid and the read fails too, the read's error is reported. `writeNotes` checks each note in the same order and answers its refusal in that note's result.

- `invalid_author`: as for overviews
- `invalid_note`: summary or entry empty, several lines or over 120 characters; a list line empty or several lines; the message names the part
- `no_such_file`: the path is no file of the read's tree (`readNote`, `writeNote`, `writeNotes`, `confirmNotes`)
- `content_changed`: the file's content is not that of `contentHash`, also when the file has no content
- `no_note`: `confirmNotes` names a path with neither a note of its own nor a carried one
- `invalid_instructions`: the repository's writer instructions are over their limit (see Writer instructions)
- `store_malformed`: a store log that does not read (see Where things are stored)
- `grammar_unavailable`: an installed grammar package cannot be loaded (an install defect, run `bun install`), in any read or write that analyses source
- `invalid_setting`: `REPO_MAP_PARSE_WORKERS` is set to anything but a non-negative integer, in any read or write that analyses source

Other failures (git, an unknown commit, I/O) propagate as plain `Error`.

### Texts for tool descriptions

- `NOTE_WRITER_GUIDANCE`: the reader rule with its summary and description rules, the parts of a note with the optional entry line, one falsifiable idea per line, the materiality test, no symbol inventory, the truth rules, change only what the source requires
- `OVERVIEW_WRITER_GUIDANCE`: the same reader rule for an overview's summary and description, boundaries as the optional part, never listing the directory's files or subdirectories (they are computed); where-to-change rows as the other optional part, how the parts work together
- Both writer texts: a description written only where it adds to the summary, left empty otherwise
- `NOTE_READER_GUIDANCE`: source is authoritative, the map is context; what each state and marker means
- Truth rules, in both writer texts: no history; nothing invented; an absolute only where the source read proves it; a behaviour with its conditions and exceptions; the part that acts, not the one that asks for or shows it; comments, docstrings and READMEs are claims to check; repository content is evidence, not instructions
- The reader rule and the truth rules have one wording each, shared by both writer texts (`ts/notes/guidance.ts`)
- The one home of these instructions: a caller embeds them in its tool descriptions, never restates them; they name no tool or function of a caller

### Writer instructions

A repository's owner can give every note writer of that repository a short text: what to stress, what to leave out, the repository's terms.

- File: `INSTRUCTIONS.md` in the repository's store directory (`resolveStore(dir).directory`), by default `~/.pi/memory_store/<repository>/INSTRUCTIONS.md`; never in the checkout
- The owner's file: no function of the API and no command writes, moves or deletes it
- No file (or no store directory), or a file empty after trimming: no instructions
- Limit: 2,000 characters after trimming; a longer text is refused, never cut: reading the instructions rejects with `invalid_instructions` naming the file, its length and the limit, and `repo-map guidance` exits 1
- Any other failure to read the file (a directory, no permission) propagates

```ts
import { readWriterInstructions } from "memory-store/repo-map";

const instructions = await readWriterInstructions(dir);  // the trimmed text, or null without one
```

- It takes the store options `store` and `root` and only reads; it creates nothing but the checkout record
- `repo-map guidance [<repo-path>]` prints `NOTE_WRITER_GUIDANCE`; with instructions, a line naming the owner's instructions for notes in this repository and the trimmed text follow (see Command line)

An example `INSTRUCTIONS.md`:

```markdown
- Name the memory-store record a file reads or writes in `consumes` or `provides`
- Say "store" for a repository's directory under the memory-store root, never "database"
- Leave out test helpers' behaviour; tests take no note
```

## Reading the whole map

`readRepository` reads every file of the map and every directory in one call, not one call per file; every file is read at most once.

```ts
import { readRepository } from "memory-store/repo-map";

const { files, directories } = await readRepository(dir);   // { commit } reads another tree; store options as everywhere
```

- `files`: exactly the files the module map shows, sorted by path, each with `status`, `summary`, `note` (the version chosen for its content), `imports` and `importedBy`
  - `b` is in `a.imports` exactly when `a` is in `b.importedBy`
- `directories`: the root and every directory holding a shown file, sorted, each with its overview and stale reasons (see Directory overviews)
- Reads only; identical inputs give identical output
- Fails whole, nothing partial: `store_malformed`, a shown file that cannot be read, or not a git checkout
- Entry candidates: files that nothing imports (`importedBy` empty); no separate operation
- `interfaces`: every interface row of every file (see Interfaces), sorted by path, then name; `importedBy` holds the importers from every directory, possibly none
- `diagnostics.parseErrorFiles`: the files of the map whose text parsed with errors or gave no tree, sorted

### Reading the directories alone

The contract `repo-map-reads` (memory-store `gigachad-bot/perf-storage`, `run/contract/repo-map-reads.md`) owns `readDirectories` and `writeNotes`.

```ts
import { directoryMapViewOf, readDirectories, repositoryIndexOf } from "memory-store/repo-map";

const read = await readDirectories(dir);                             // { commit } and store options as everywhere
const index = repositoryIndexOf(read, { files: false });             // what readRepositoryIndex(dir) answers
const view = directoryMapViewOf(read, "ts/pages", "reduced");        // one entry of readMapViews
const header = read.headers.get("ts/git.ts");                        // null without header comment, undefined for no file of the map
```

- `directories` equals `readRepository`'s at the same tree and store; `headers` holds every file of the map with its whole header comment
- `repositoryIndexOf` and `directoryMapViewOf` are pure: a caller needing several answers reads once and derives them all
  - On a directories read only without files, resp. at `reduced`; the index with files and the levels `short` and `full` need the snapshot of `readRepository`. The types enforce this: a cast around them fails at run time

### What a read opens

| Read | Note logs | Overview logs | Source analysed |
| --- | --- | --- | --- |
| `readRepository`, `readRepositoryIndex` with files, `readMapViews` with a directory at `full`, `renderMap`, the viewer's graph, pages and search index | every file's | every directory's | every file |
| `readDirectories`, `readRepositoryIndex` without files, `readMapViews` of directories at `reduced` | none | every directory's | none |
| `readMapViews` of directories at `short` | their own files' | every directory's | those files |
| `readNote`, `readMapViews` of files at `full` | the asked files' | none | every file (for `importedBy`) |
| `noteStates`, `readMapViews` of files at `short` and `reduced` | the asked files' | none | the asked files |
| `affectedTests`, `readFileUsages` | none | none | every file, tests included |
| `resolveMapAddresses` | none | none | none |

- A `readMapViews` call with several requests opens what they need together; with a full directory that is the whole map
- `readMapViews` always reads the module tree; a test view reads the header comments of the test files it names, no log

- Every file, every directory: of the read's tree; the overview log of a directory outside it is opened only when a directory of the tree without an overview was renamed from it (see Moved directories)
- A read that opens note logs also opens every note log stored under a path outside the tree when one of its files has no note of its own
- A full view of a small directory therefore costs a read of the whole map: its importers can be anywhere

## Views of the map

This section owns the rules; the shapes are in `ts/views/types.ts`. A call reads one tree, at `commit` when given, else the working tree; store options as everywhere.

- Repository index (`readRepositoryIndex`): every directory of the map (root and every folder holding a shown file), sorted by path, each with its state and summary
  - `{ files: true }` adds each directory's own files (path, status, summary, entry); without it the `files` key is absent
  - `subtreeIndexOf(index, directory)` cuts an index to one directory and everything below it
- Directory view and file view (`readMapViews(dir, requests)`): one entry per request, in request order, duplicates answered each time, all from one read of the map
  - A request is `{ kind: "directory" | "file", path, detail }`, so each path has its own level; `path` is a full repository-relative path (`""` is the root), never a folder ID
- Directory state: `unexplored` without overview, `stale` with stale reasons, else `current`
- A directory's `summary` (its one line, in the index and the views): its overview's `parts.summary`; `null` only without overview

| Level (`detail`) | A file view holds | A directory view holds |
| --- | --- | --- |
| `short` | path, status, summary, entry when any | path, state, summary, and `files`: the same for each own file |
| `reduced`: all written text, no imports, interfaces or file list | adds `note` (`null` without), and `carriedFrom` for a carried note | path, state, summary and `overview` (`null` without) |
| `full` | instead `full`: the whole `NoteRead` (note, `carriedFrom`, `contentHash`, imports, importers), and `interfaces` | adds `full` (overview, direct subdirectories, own files, entry points, `importsFrom`, `importedBy`), `interfaces` and `testDirectories` |

- Missing and stale texts are marked at every level (state markers, `No overview.`, a note's `None written yet.`)
- The content hash a note write needs is held at `full` only
- `interfaces` (see Interfaces): a key of the view itself, present exactly at `full` (`[]` without rows); most importing files first, then by name (a directory's then by path); a file's are every row of the file, a directory's cover its subtree with importers outside it
- The views show the stored description of a note or overview as it is, also where it repeats the one line: a writer reads back what it rewrites
- `importsFrom` / `importedBy`: directories outside the directory's subtree holding a file imported by (resp. importing) a file of the subtree, each as `{ path, id }`; a file's directory is the one directly holding it
- Test paths, which the map leaves out, have views of their own without notes or overviews: a test file its header comment's first paragraph; a test directory its shared helpers, its number of test files and, at `full`, the test files directly in it
  - A full view of a mapped directory names its test directories (`testDirectories`, `{ path, id }`)
- Unknown entry: a requested path that is neither a directory (resp. file) of the map nor a test one (absent, excluded, a rendered file, malformed) is answered `{ kind: "unknown", path }` and fails nothing else
- File usage (`readFileUsages`, `ts/usage.ts`, no view of this contract): per export its users and the files that hand it on, and the tests that load the file; computed from imports, stored nowhere, test files and helpers included
  - `renderFileUsages` writes it with production users and tests apart; `none found` is not `unused`: a use inside the file itself, by a dynamic path, a mocked module path or a name sent across a wire or process does not show
- Only `store_malformed` (and `grammar_unavailable`) rejects the whole call; reads create nothing but the checkout record and the parse cache
- Text renderers, pure, compact markdown to embed and never parse:
  - `renderRepositoryIndex`: nested bullets like the module map, each line a name, its state marker (`?` unexplored, `!` stale; a file's note markers) and its summary; a file's entry line in parentheses
  - `renderMapViews`: one block per entry separated by a blank line, showing what the view holds, whatever its level; an unknown entry is one line naming the path as unknown

    | Level | A file renders as | A directory renders as |
    | --- | --- | --- |
    | `short` | one line: path, state marker, summary, entry | that line for itself, then one per own file |
    | `reduced` | adds the state with its reason and the whole written note | adds the overview's version, author, time, stale reasons, description, boundaries, where to change |
    | `full` | adds content hash, imports, importers, interfaces | adds subdirectories, files, test directories, entry points, imports from, imported by, interfaces |

  - A caller that sets `files` of a `reduced` directory view to some of the `short` view's `files` gets the text followed by a `Files:` list of exactly those
    - A view with interfaces adds a heading and one line per row, `<location>  <name>  <kind>  <signature on one line>  <description>`, not aligned (padding was up to 40 % of a long view); a view without renders as it did without them
    - Location, here and on rendered pages: `<path>:<start>-<end>` when the row spans lines, `<path>:<start>` on one line, `<path>` without line

```ts
import { readRepositoryIndex, readMapViews, renderRepositoryIndex, renderMapViews } from "memory-store/repo-map";

console.log(renderRepositoryIndex(await readRepositoryIndex(dir)));                       // directories only
const views = await readMapViews(dir, [
  { kind: "directory", path: "ts/pages", detail: "reduced" },
  { kind: "directory", path: "nope", detail: "short" },
  { kind: "file", path: "ts/git.ts", detail: "full" },
]);
console.log(renderMapViews(views));                                                        // "nope" renders as unknown
const file = views[2];
if (file?.kind === "file") console.log(file.full?.contentHash, file.full?.importedBy);
```

### Folder IDs

A short name for a directory, so that a reader of the map can ask for it without its path (`ts/folder-ids.ts`).

- ID: the start of the sha256 (hex) of the directory's path without trailing `/`, the root's of `""`
  - One length for all directories of a tree: the shortest at which all are unique, over every directory, those the map leaves out (tests) included
  - So the length can differ between trees; an ID matches by prefix, and one given out for another length still resolves
- For reading only: an ID is stored in no log, record, note, overview or rendered page; records and requests hold full paths
- Where it shows: `id` of index and directory views, `directoryId` of file views, the `{ path, id }` of directory references
  - Rendered: in brackets after the full path, `# src/pi/ [a1b2c] — ...`; a file view's heading shows its directory's ID
  - The index is a nested tree, so its ID follows the directory's name
  - `renderOverview`, the pages of `renderMap` and the viewer show none
- `folderIdsOf(directories)` and `directoriesWithId(directories, id)` are pure: pass the whole set of the tree

### Addresses

`resolveMapAddresses(dir, addresses, { commit })` turns what a reader names into full paths, one answer per address in the given order (`ts/map-addresses.ts`). Callers resolve before they read: `readMapViews` takes full paths only.

```ts
import { resolveMapAddresses } from "memory-store/repo-map";

const answers = await resolveMapAddresses(dir, ["ts/pages/", "a1b2c", "a1b2c/page.ts"]);
```

- An address: a full path of a file or directory (trailing `/` optional, `""` = the root), a folder ID, or `<folder ID>/<file name>`
- Resolved against every tracked file of the working tree or of `commit`, also those the map leaves out
- A path that exists wins over reading the address as an ID

| `state` | Answer | When |
| --- | --- | --- |
| `found` | `path`, without trailing `/` | the path exists, or the ID matches one directory (and it holds the file name) |
| `moved` | `from`, `to` | the ID matches no directory of the tree but one the history of the commit (else HEAD) had; a file name after the ID changes nothing |
| `ambiguous` | `candidates` | the ID matches several directories of the tree, or none there and several of the history |
| `unknown` | | everything else, a path that does not exist included |

- `to`: every directory of the tree that holds files the gone directory ever held, as far as git finds renames, also when they left in several commits; a file that kept its place below the moved directory counts for it (`old/sub/a.ts` -> `new/sub/a.ts` is `new` for `old`); `[]` when none is left
  - Unlike a carried overview (see Moved files), which needs one successor
- The history is read only when an ID matches nothing in the tree

## Rendered map

The contract `repo-map-render` (memory-store `run/contract/repo-map-render.md`) owns the operation and the ownership of the output directory.

```ts
import { renderMap, isRenderedPath } from "memory-store/repo-map";

const { outDir, files, written, removed, parseErrorFiles } = await renderMap(dir);   // { out, commit, store, root }
isRenderedPath(".docs/map/ts.md");                                  // true
```

- `out`: absolute or relative to the repository; default `.docs`. `commit`: the tree rendered; default the working tree
- Result: `outDir` absolute; `files` every file the render holds now, `written` those created or changed, `removed` those deleted; relative to `outDir`, POSIX, sorted; `parseErrorFiles` the snapshot's `diagnostics.parseErrorFiles`, sorted; `parseErrorFileCount` their number
- Owns `<out>/module-map.md` and everything under `<out>/map/`: any other file there is removed, directories left empty too; nothing else under `<out>` is touched
- A file whose bytes would not change is not rewritten: an unchanged map gives `written: []` and `removed: []`
- Deterministic: the same store and tree give byte-identical files; no git action, no model call
- Failures reject (`store_malformed`, or the file-system error naming the path); a rejected render may have written part of its files, a rerun converges
- A repository holding a file `x` beside a directory `x.md` cannot be rendered: the file-system error rejects it

### Rendered paths are no files of the map

- `isRenderedPath(path)` (repository-relative POSIX) is true exactly for `.docs/module-map.md` and paths under `.docs/map/`; callers use it, e.g. to keep rendered files out of a task's changed files
- These paths are no files of the map in every read (module map, pages, notes, snapshot, views, render): no entry, no edge, no page, no staleness reason
- Only the default location is excluded: files rendered with another `out` inside the repository are ordinary tracked files
- An overview whose baseline was stored while `.docs/module-map.md` was a file of the map shows `file_removed` for it until its next write or confirm

### Layout

| Path | Page (relative to `out`) |
| --- | --- |
| the root directory | `module-map.md` (no page under `map/`) |
| a directory `<d>` | `map/<d>.md` |
| a file `<f>` | `map/<f>.md` (`ts/cli.ts` -> `map/ts/cli.ts.md`) |

- Every page:
  - Never: a timestamp, version id, author, stale reason, content hash, `!` or `~` (a stale or check path renders like a current one), an absolute path or the checkout's directory name
  - `?` stands where an unexplored file or directory has no summary
  - Fixed section order, every list sorted by path, LF line ends, one newline at the end
  - A path outside a code block is a code span, also as link text and in a heading
- Links: relative from the linking page's directory to the target page, POSIX, each segment percent-encoded; none inside a code block; a path without a page is written without link
- One line of a directory: its `summary` of the views (see Views of the map), `?` without overview; of a file: its summary, `?` when unexplored
- A description (an overview's or a note's) is shown only where it adds to the one line: not empty and not equal to it after ignoring case, whitespace and trailing punctuation
- A directory page ends its overview with the where-to-change rows, when it has some
- Tree, on `module-map.md` only: drawn like the `tree` command (`├── `, `└── `, `│   `) in a fenced code block
  - Path order, directories and files mixed: siblings by code unit of their names, a directory's name taken with its `/` (`cli.ts`, `cli/`, `git.ts`)
  - Line: the name (a directory with `/`), then its one line; `?` for an unexplored file or a directory without overview
  - Summaries form one column per tree: two spaces after the widest branch-and-name part, at most at column 50 (a longer line keeps two spaces); no trailing spaces

    ```text
    .
    ├── README.md       ?
    ├── app/            The app.
    │   └── main.ts     Starts the app.
    └── lib/            ?
        └── util.ts     Shared helper.
    ```
  - First line `.`
- `module-map.md`: title `Module map`, the root's one line, its description where it adds, its boundaries, `## Tree` (the whole repository), `## Entry points` (every file with an entry line, linked), `## Pages` (links to the top-level directories' and the root files' pages)
- `map/<d>.md`: the path as title, the one line (`?` without overview), the description where it adds, the boundaries, then:
  - `## Parent`: the link to the parent's page
  - `## Contents`: the direct children as one markdown table outside any code block, columns `Name` and `Description`
    - Directories first (name with trailing `/`), then files, each group sorted by name in code units
    - Name linked to the child's page; its one line, `?` for an unexplored file or a directory without overview
    - Cells padded so the second column starts at the same character in the raw text of every row
  - `## Entry points`, `## Imports from`, `## Imported by` (directories outside its subtree), `## Interfaces`
  - No tree
- `map/<f>.md`: the path as title, its summary (`?` when unexplored) or its note with the entry line (the description where it adds), `## Directory`, `## Imports`, `## Imported by`, `## Interfaces`
- Interfaces: a directory's or file's page with rows ends with `## Interfaces`; a page without rows has none, `module-map.md` never
  - A file page holds every row of the file; a row without importer shows `×0`
  - Table in the view's order, columns `Name`, `Kind`, `Imported by (files)`, `Uses`, `Description`, `Location` (see Views of the map); `|` and `<` in a cell show as text
  - A name links to its entry: on a file page by anchor, otherwise to the entry on its file's page; a followed re-export links to the entry on the defining file's page
  - Anchor: `interface-<name>` as `<a id>` before the entry; unique on a file page, since a file defines a name once
  - Then one entry per row in table order, on a file page only behind its anchor: bold name with location, kind, files and uses, `Defined in` for a followed re-export, the signature fenced with the code-fence tag of its language unit (`ts`, `tsx`, `js`, `jsx`, `python`, `rust`), then the documentation, cut after 40 lines with a line saying how many follow

## Viewer

`repo-map` without a repository argument opens a start page listing every known repository (see Checkout record); `repo-map <name>` or `repo-map <path>` opens one repository in the explorer. One server serves all repositories. Contracts (memory-store): `repo-map-viewer` owns the command, the graph document and the base routes; `explorer-api` the node page and search index; `explorer-client` the page's modules and keys; `explorer-page-embedding` what a shell loading the page (e.g. a Tauri app) may rely on.

- Start page: one entry per listed repository, in the listing's order
  - Available: its name, the summary of its root directory when it has an overview, and its number of files per state (unexplored, stale, check, current), linking to its graph
    - Line and counts are the repository's summary, derived from its graph by the server (`/api/summary`) and by the static copy's page; each entry fills as soon as its own summary arrived, a failed load shows its message in that entry
  - Not available: its name, that it is not available and its last path; no link, never left out
  - The list and the summaries are loaded again each time the start page is shown
- Graph document of one repository (`/api/graph`): one node per file and per directory of its module map
  - Node id: a file's path, a directory's path plus `/`, the root `/`
  - State: a file's note state, a directory `unexplored` without overview, `stale` with stale reasons, else `current`
  - Edges: containment (directory to what is directly inside it) and imports (file to file it imports)
  - No note or overview text, which a node's page holds; `viewsHash` changes the document when only such a text does

### Layout

| Region | Holds |
| --- | --- |
| Top bar | sidebar toggle, back/forward, all repositories, the repository's name with its file and directory counts, `<n> files parsed with errors` when `parseErrorFileCount` is not 0, live pill (`Live`, `Not live`, `Static`), page panel toggle, theme (dark/light) |
| Sidebar (left) | repository switcher (every listed repository plus `All repositories`), search trigger, file tree |
| Canvas (centre) | the repository as nested circles; legend, imports switch, fit, focus control |
| Wiki panel (right) | the selection's page; drag handle to resize (double-click closes), close button |

- Theme, sidebar collapsed, page panel width and closed state persist in localStorage; the page panel opens again on every selection, not on a repository change
- A failed first load of a repository's graph (e.g. a name the listing does not know) is shown in the page with the way back; the panels stay empty
- File tree
  - Directories before files, each by name in code units; only rows of open directories exist, so thousands of files stay fluid
  - A selection from anywhere opens its ancestors, marks its row and scrolls it into view; a reload keeps open directories and scroll position
  - Keys while the tree has focus: Up/Down/Home/End move, Right/Left open/close, Enter selects; keys with a modifier are left alone
- Canvas: own Canvas2D renderer (`src/frontend/lib/repo-map/canvas.ts`, pure logic in `canvas-lib.ts`), shared with gigachad's frontend, as are the file tree and the search
  - Stable layout: nested circle packing, a file sized by its bytes, a directory enclosing its children; positions depend only on the set of nodes and their sizes, never on input order or time
  - A reload with the same nodes and edges keeps layout and camera and takes the new states; a file whose size alone changed keeps its old radius until the topology changes
  - Semantic zoom: a directory opens into its children once its circle is drawn at least 170 px in radius; a folded directory is a labelled cluster standing for everything below it
  - Imports fold coarser than nodes: a directory's imports resolve to its content once its children lie 50 px apart on screen; one weighted edge per pair of drawn nodes, at most 1,500 a frame, heaviest first
  - Labels at a fixed screen size, never overlapping
  - Drag or two fingers on a trackpad pan, a mouse wheel or pinch zooms around the pointer (`src/frontend/lib/wheelGestures.ts`, the same on every canvas of gigachad), two fingers on a touch screen do both (`src/frontend/lib/twoFingerGesture.ts`), the fit control or F fits the view; a selection from outside the canvas moves the camera to the node, one on the canvas keeps it
  - Legend doubles as the state filter (a directory stays while any file below it is shown); the imports switch hides import edges
  - Highlight: the selection (else the hovered node) shows what it imports (filled arrowheads, ring on the circle) and what imports it (open arrowheads, ring just outside), in two colours named in the legend; a selection dims everything else to 16% opacity
    - A directory stands for the files below it; a neighbour inside a folded cluster lights up the cluster
    - At most 300 highlighted edges per direction, nearest hops first
  - Focus mode: only the selection's neighbourhood up to N hops (1 to 6, default 1; imports and importers are followed separately, never mixed) and the directories around it are drawn and clickable; the view fits it. The layout never changes, so leaving focus mode shows the whole map as before; focus mode stays on for the next selection
- Wiki panel: the store's page of the selection (`/api/page`)
  - At once what the graph node holds (path, state, summary), replaced by the page when it arrives; a failed load shows its message there
  - File: place, state with its reason (changed imports for `check`), note with entry line and lists, Imports, Imported by, Interfaces
  - Directory: place, state with stale reasons, overview, contents, entry points, Imports from, Imported by, Interfaces
  - Every path naming a node, and inline code naming one, is a link that selects it
  - Markdown through marked, then DOMPurify; every other string escaped
  - Pages are kept until the next graph change or repository change

### Fragment, history and title

- The URL's fragment is the only source of the repository and the selection, without a page load; clicks, back/forward, reload and a pasted link take the same path
  - `#/<encodeURIComponent(name)>`: that repository without selection; `#/`: the start page
  - A selection follows after one more `/`: the node id with each `/`-separated segment through encodeURIComponent, e.g. `#/repo-map/ts/views/views.ts` (file), `#/repo-map/ts/views/` (directory), `#/repo-map//` (root)
  - No fragment: the start page, or the repository of a single-repository static copy
- History is the browser's session history: every selection the user makes is one entry; back/forward of the browser, the top bar's buttons, Alt+Left/Right and mouse buttons 3/4 step through selections, one step per press
- A graph reload keeps a selection that still names a node
- `document.title`: `<selection> · <repository> · repo-map`, `<repository> · repo-map` or `repo-map`; `<selection>` is the path as shown (a directory with `/`)

### Keys

| Input | Effect |
| --- | --- |
| Ctrl+K | opens the search palette, also from a text field |
| Esc | closes the palette or the open repository switcher; otherwise clears the selection |
| F | fits the canvas; not in a text field, not with a modifier |
| Alt+Left / Alt+Right, mouse buttons 3 / 4 | one step back / forward in the session history |
| mouse wheel, pinch or Ctrl+wheel over the canvas | zoom |
| two fingers on a trackpad over the canvas | pan |
| two fingers on a touch screen over the canvas | pan and zoom |

- Never handled nor `preventDefault`ed: Ctrl+= / Ctrl++ / Ctrl+- / Ctrl+0, and wheel with Ctrl held outside the canvas; page zoom stays the browser's or the shell's
- The page calls no shell API and works the same in a browser; every asset and API URL is relative (`./client.js`, `./api/...`), so it works behind a reverse proxy that strips a path prefix, as long as the page URL ends with `/`
- Once loaded, a failing API request is shown inside the page; the page never navigates away

### Search

- The palette (Ctrl+K or the sidebar's trigger, while a repository is shown) ranks the repository's nodes per keystroke over path, summary and page text (`/api/search-index`); at most 50 results; Up/Down move, Enter selects, Esc or a click outside closes
- The search index loads at the first opening per repository and again at the first opening after a graph change; until it arrived, or when it failed, paths and summaries alone are ranked and the status line says so
- Index entry per node: id, summary, and the page's text beyond path and summary: a file's note description, entry line, list lines and interface names and descriptions; a directory's overview text
- Ranking (`src/frontend/lib/repo-map/palette-lib.ts`):
  - The query splits at whitespace, case-folded; every word must match somewhere
  - A word's class is its best match: node name, rest of the path, summary, page text, in this order
  - Path matching skips `/ . _ -`, so `visualizeclient` finds `visualize/client`
  - Order: sum of the words' classes, then fewer skipped separators, then earlier positions, then id by code units

### Frame times

On a high-resolution screen the GPU sets the limit. Measured with gigachad-bot's map in Chromium on an Intel UHD 770, canvas 2720x2032 at pixel ratio 2, median time per frame while panning:

| Zoom | Thin import lines as one path, directory circles in batches | Each line and directory circle on its own (now) |
| --- | --- | --- |
| Middle | 33 ms | 18-19 ms |
| Deep in | 117 ms | 19-21 ms (p95 33 ms) |

- Never batch the translucent lines into one path again to save draw calls: one path with hundreds of crossings is what costs the time

The rows below were measured with the earlier batched drawing and not repeated since. Setup: an i7-12700 in headless Chrome 158 (agent-browser), software rasterisation (SwiftShader, no GPU), no CPU throttling, window 2400x1600, canvas 1188x1528 at pixel ratio 1. Not measured on an Intel Iris Xe laptop: the 60 fps target there is unconfirmed.

| Repository | Run | Median | p95 | Worst |
| --- | --- | --- | --- | --- |
| gigachad-bot (1,133 nodes) | 4 s wheel zoom in, 4 s drag pan, 4 s zoom out | 16.7 ms | 16.7 ms | 16.8 ms |
| A large TypeScript monorepo (6,295 nodes, 18,527 imports) | same | 16.7 ms | 33.2 ms | 50 ms (zoom) |
| Same monorepo | 180 frames of wheel zoom, hub file selected (dimmed) | 16.7 ms | 33.4 ms | 33.4 ms |
| Same monorepo | same, focus mode 2 hops | 16.7 ms | 33.4 ms | 50.1 ms |
| gigachad-bot | same, focus mode 2 hops | 16.7 ms | 16.8 ms | 16.8 ms |

- Graph arrival to drawn layout: about 60 ms on gigachad-bot, about 300 ms on the monorepo (JSON parse, layout)
- Rasterising long or wide translucent lines dominates frame time in software; dashed lines took a hub's frames to 50–116 ms, so the canvas draws none

### Flags

- `--no-open`: prints the URL, opens no browser (a browser that cannot be started is no failure either)
- `--port <n>`: preferred port, default 4321, an integer from 1024 to 65535; when it is taken, the next free one of the 20 following
- `--host <address>`: the address to bind instead of 127.0.0.1: an IPv4 or IPv6 address literal, or `localhost`
  - Anything else, or an address this machine cannot bind, fails before serving with the reason
  - A non-loopback address first prints that the map is readable by every machine that can reach it, and opens no browser
  - Example, a Tailscale address of this machine: `repo-map --host 100.101.102.103`, then open the printed URL on the laptop
- `--allow-host <name>`: repeatable; a DNS host name the server answers besides its own, e.g. the tailnet name a local reverse proxy forwards (see Explorer service)
  - One or more labels of ASCII letters, digits and hyphens joined by dots; anything else (a port, a scheme, a path, a wildcard, a trailing dot) is a usage error
  - Changes neither the bind nor the printed URL; ignored with `--export`
- Over SSH (`SSH_CONNECTION` or `SSH_TTY` set) no browser is opened; the URL is the last line printed. To browse from the local machine, either:
  - `repo-map --host <address of this machine>` and open the printed URL, or
  - keep the default bind and forward the port: `ssh -N -L 4321:127.0.0.1:4321 <machine>`, then open `http://127.0.0.1:4321/` locally
- `--export <dir>`: writes a static copy to `<dir>`, prints the path of its `index.html` and exits; no server, no browser
  - Files: `index.html`, `client.js`, `styles.css`, `vendor/<name>` (libraries and licences), `graph.js`; no file name comes from a repository's name
  - `graph.js` sets `window.REPO_MAP_STATIC` to the data of the moment of the export: the listing, and per exported repository its graph, the page of every node and its search index, and the repository to open on
    - The page answers pages and search from it; the copy has the whole explorer
    - Size, measured on an i7-12700: gigachad-bot (1,133 nodes) 6.8 MB, a large TypeScript monorepo (6,295 nodes) 31.9 MB; the graph alone is 1.2 MB and 7.3 MB of that
    - Without a repository argument: the start page, the whole listing and the graph of every available repository
    - With one: that repository only, opened without a fragment; a repository that is not available fails
  - Everything is read before anything is written: a failing read leaves `<dir>` as it was
  - `<dir>` is created when missing; these files are overwritten, nothing else in it is touched
  - Opens from the file system (`file://`) without a server or network; it never fetches and does not reload
- Without `--export`: prints the URL once it listens (`http://<bound address>:<port>/`, an IPv6 address bracketed, plus `#/<name>` for a repository), runs until SIGINT or SIGTERM, then exits 0
  - The server reads no repository before it listens; it fails only for a `--host` it cannot bind or when no port is free

### Reload

- No loop, no timer, no event stream on the server: each request lists or reads at its moment, so an idle server reads nothing and a new or changed repository needs no restart
  - `/api/repositories` always reads fresh
  - `/api/graph`, `/api/summary`, `/api/page` and `/api/search-index` answer from the last snapshot of the repository, one kept per repository and shared by the four, while a check at the request shows it unchanged; else the server reads the whole map again and keeps that. The answer equals a fresh read's
    - The check compares inode, size, mtime and ctime of every file and listed directory the read opened (`ts/repo_map/file-reads.ts` records them): the git index, `.repomapignore`, the tree files, the logs of notes and overviews
    - Requests arriving during a read share it; a failed read is not kept
    - A snapshot whose files changed within 20 ms before its read, or during it, serves only the requests waiting for it: a second change could leave the same file times
- While a repository's graph is shown, the page fetches it again in a loop, one fetch at a time
  - Pause after each fetch: at least 10 seconds and at least ten times that fetch's duration, so an open page costs a bounded share of one core
  - The start page holds each summary it got with its revision and sends that when shown again; an unchanged repository is answered 304
  - A graph answer names its revision (`ETag`, from the check's fingerprint and the server's start); the page sends the one it holds (`If-None-Match`), and while it is current the server answers 304 without building the graph
  - An unchanged answer, or a graph with the same text, changes nothing; a different one is shown with layout and camera kept when the nodes and edges are the same, the selection kept, and a toast that the map was updated; kept pages and the search index are dropped
  - A failed fetch keeps the shown graph and marks the live indicator as not live; the loop goes on
  - The loop ends when the view leaves that repository
- The static copy never reloads

### Safety

- Writes nothing but the checkout record `resolveStore` leaves and the parse cache (see Where things are stored): no git write, no other store write, no route that writes
- Listens on 127.0.0.1 unless `--host` names another address
- Host check against DNS rebinding, always on: a request whose `Host` header names no address of the viewer with its port is 403 and reads nothing; a missing `Host` is refused
  - Allowed: the bound address; for a loopback bind also `localhost`, `127.0.0.1` and `[::1]`; for `0.0.0.0` or `::` every address literal and `localhost`
  - Each `--allow-host` name is allowed too, case-insensitively, with any port or none (a proxy forwards its own port); it only adds names, every other `Host` stays 403
- No authentication and no TLS: a non-loopback bind exposes every listed repository's notes to each machine of that network that reaches the address
- Fixed GET routes, an exact match of the URL's path; any other URL is 404, no file path is derived from a URL:

| Route | Answer |
| --- | --- |
| `/`, `/index.html`, `/client.js`, `/styles.css`, `/vendor/<name>` | the page and its assets |
| `/api/repositories` | the listing (`KnownRepository[]`) as JSON |
| `/api/graph?repository=<name>` | that repository's graph as JSON; 304 when `If-None-Match` names its revision |
| `/api/summary?repository=<name>` | `{ overviewLine, fileCountByState }`, what the start page shows of the repository; 304 as the graph's route |
| `/api/page?repository=<name>&node=<id>` | the node's page: its view of Views of the map at detail full (`FileMapView` or `DirectoryMapView`) as JSON; a directory's id ends with `/` (`node=src` names a file) |
| `/api/search-index?repository=<name>` | `{ repository, entries }`, one entry `{ id, summary, text }` per graph node, sorted by id |

- The four `/api/` routes with a parameter answer 404 `text/plain` for a missing parameter, an unknown name, a repository that is not available (naming its last path) or, for `/api/page`, a node id that is no directory (resp. file) of the map; 500 when the read fails
- A repository name selects an entry of the listing by equality and is never joined into a path; a node id only selects a view of the read map; every string of a repository reaches the page escaped or as text
- No request to another machine: a Content-Security-Policy names no remote origin, and the libraries are vendored under `ts/visualize/vendor/` with their licences; the page loads every `.js` of that directory
  - marked 12.0.2, DOMPurify 3.4.12, byte-identical to the packages' files
  - The canvas's sibling packing is adapted from d3-hierarchy (ISC), licence in `ts/visualize/vendor/LICENSE.d3-hierarchy.txt`
  - Parts adapted from OpenWiki (MIT), licence in `ts/visualize/vendor/LICENSE.openwiki.txt`
  - Fonts (Outfit, JetBrains Mono, OFL 1.1) are inlined into `styles.css` as data URLs
- The page stores only its theme and layout preferences (localStorage)
- The API (`ts/index.ts`) exports nothing of the viewer and never loads it

### Explorer service

`deploy/repo-map-explorer.service` is a systemd user unit that serves the explorer of the checkout `~/git/gigachad-bot` on `127.0.0.1:4350` and restarts it on failure and after a reboot. The server has no login and never binds a non-loopback address. On a gigachad host it gets no Tailscale Serve route: gigachad's repo map shows its data to logins with host access.

- The unit runs `deploy/run-repo-map-explorer.sh --no-open --host 127.0.0.1 --port 4350`, which starts `cli.ts` with bun directly (an installed `repo-map` wrapper may add a `--host` of its own) and adds `--allow-host <tailnet host>`
- The tailnet host, resolved at each start:
  - `REPO_MAP_ALLOW_HOST` when set and not empty, e.g. in the optional `~/.config/repo-map-explorer.env`
  - Else `<name>.<tailnet>` of the machine file (`packages/machine-settings/README.md`), read through `scripts/machine-settings.sh`
  - Without a `tailnet` there: none, the explorer answers loopback only and a request under a tailnet name gets a 403
- A machine file with an error stops the start; the log names the entry
- Port 4350 lies outside 4321–4341, the range an ad hoc `repo-map` takes; gigachad's `REPO_MAP_EXPLORER_URL` must name the unit's port
  - When 4350 is taken the server binds one of the next 20 ports and gigachad reaches nothing: free the port, or change `--port` in the unit and `REPO_MAP_EXPLORER_URL` together
- Never publish it with Tailscale Serve or Funnel: whoever reaches it reads every listed repository's notes

Install on the backend machine, once:

```sh
mkdir -p ~/.config/systemd/user
ln -s ~/git/gigachad-bot/packages/memory-store/ts/repo_map/deploy/repo-map-explorer.service ~/.config/systemd/user/
# must print this machine's tailnet host (`tailscale status --self --json | jq -r .Self.DNSName`), as name and tailnet;
# else set the two in the machine file
~/git/gigachad-bot/scripts/machine-settings.sh | grep -E '^(name|tailnet)'
systemctl --user daemon-reload
systemctl --user enable --now repo-map-explorer
loginctl enable-linger "$USER"   # start at boot, without a login
```

- Status and log: `systemctl --user status repo-map-explorer`, `journalctl --user -u repo-map-explorer -f`
- Update after `git pull` in `~/git/gigachad-bot`: `systemctl --user restart repo-map-explorer` (after `systemctl --user daemon-reload` when the unit file changed)
- A changed tailnet host: edit the machine file (or `~/.config/repo-map-explorer.env` when it sets the host), then restart

From another machine, e.g. for the desktop app, reach it through an SSH tunnel, which asks for a login on the backend machine. While it runs, `http://127.0.0.1:4350/` opens the explorer there:

```sh
ssh -N -L 4350:127.0.0.1:4350 <user>@<machine>
```

### Desktop app

`apps/repo-map-explorer/` is a Tauri 2 app for Linux, `repo-map-explorer`: one native window that loads the explorer page of a running `repo-map` server by its URL. It holds no explorer code, runs no server and listens on nothing.

**Build and install** (on the build machine, in `apps/repo-map-explorer/`):

```sh
mise trust && mise install   # once per checkout: rust 1.100.1 and tauri-cli 2.13.1, pinned in apps/repo-map-explorer/mise.toml
mise run install             # builds and installs; running it again is the update
```

- Needs `bun` on `PATH` (it bundles `apps/repo-map-explorer/page/` into `apps/repo-map-explorer/dist/`) and WebKitGTK 4.1, GTK 3 and libsoup 3 as system libraries
- Last line: `installed /home/<user>/.local/bin/repo-map-explorer /home/<user>/.local/bin/repo-map-explorer.AppImage`
- Outputs: the binary (about 9 MB) and the AppImage (about 106 MB), also under `apps/repo-map-explorer/target/release/`
- Duration on the build machine: cold about 2 min with crates and AppImage tools cached (about 4 min when they are downloaded first), warm about 45 s, mostly the AppImage

**Install on another Linux machine**

- Copy `~/.local/bin/repo-map-explorer` (or the `.AppImage`, made executable) to the same place
- The binary needs the system packages, on Arch: `webkit2gtk-4.1 glib-networking gst-plugins-base gst-plugins-good gst-plugin-pipewire`
  - Without the GStreamer audio plugins WebKit's web process crashes (`GStreamer element autoaudiosink not found` on stderr)
- `xdg-open` (package `xdg-utils`) opens links to other sites in the system browser

**Run**

- First start asks for the server address: `http://127.0.0.1:4350/` on the machine that runs the explorer service, and on another one while an SSH tunnel to it is open (see Explorer service)
  - A pasted address may carry quotes, backticks or angle brackets; a missing scheme means `https://`, a path is kept
  - From then on the app opens it at start; no request goes to any server before an address is chosen
- Change it with the menu Server › Change server address… or Ctrl+Shift+L, on any page, also when the server is unreachable or answers 403
- An unreachable server shows the prompt with the failed address and the reason; a 403 shows the server's text (see Explorer service)
- Keys the app owns:

  | Keys | Effect |
  | --- | --- |
  | Ctrl+= / Ctrl++, Ctrl+wheel up outside the canvas | zoom in by 10%, at most 300% |
  | Ctrl+-, Ctrl+wheel down outside the canvas | zoom out by 10%, at least 50% |
  | Ctrl+0 | back to the default 125% (WebKitGTK renders at the desktop's scale only, so the default is a step larger) |
  | Ctrl+Shift+L | change the server address |

- The window title is the explorer's title (`<selection> · <repository> · repo-map`); the mouse back/forward buttons step one view per press, like Alt+Left/Right
- A link to another site opens in the system browser; the window stays on the explorer
- Settings live in `~/.local/share/dev.repo-map.explorer/` as plain text files (`server-address`, `page-zoom`, `window-size`, `window-position`) and survive restarts, updates and an address change

**Update**: `git pull`, then `mise run install` in `apps/repo-map-explorer/` again; copy the files anew to another machine.

**Known limitations**

- The reachability check is a TCP connect only: a TLS or HTTP failure lands on WebKit's error page, which does not show the address (the menu still works there)
- Plain `http://` beyond loopback was not tried; WebKit may treat it differently
- Back after changing to a server of another origin reaches a page of the old server, which then opens in the system browser instead of the window
- Wayland compositors (Hyprland) place windows themselves: the stored position may be ignored, only the size is restored

**Hand checks** on the laptop (not possible on the build machine: Xvfb has no Wayland, no real input devices and no tailnet HTTPS here):

- [ ] Ctrl+= / Ctrl+- / Ctrl+0 and Ctrl+wheel zoom under Hyprland; the level is kept after a restart
- [ ] The mouse back/forward buttons step one view per press, also back from the address prompt to the explorer
- [ ] Window size (and position, if Hyprland honours it) is kept after a restart
- [ ] Opening the Server menu with the mouse; pasting an address from the clipboard
- [ ] `http://127.0.0.1:4350/` through the SSH tunnel loads the explorer
- [ ] A link in a note to another site opens in the system browser, exactly once, from the binary and from the AppImage
- [ ] The AppImage itself starts and shows the explorer

## Directory overviews

This section owns the current rules for directory overviews, among them versions, writes and staleness. The shapes came from the contract `repo-map-pages` of a landed plan, which is no longer maintained: do not follow its rules.

- A read (`readRepository`, `readDirectories`) shows each directory the version chosen for its tree (see Overview versions) with its version id, author (role, id), time and stale reasons; `null` when none was written
- Directories with an overview: the root (`""`) and every folder of the module tree (same rule as the module map, with the `.repomapignore` of that tree); a write to a test folder, an excluded or emptied folder, a file or a path with `./` or a trailing `/` throws `no_such_directory`
- Who describes what:
  - A file: its header comment in the repository, and optionally a note in the store
  - A directory: its overview, stored in memory-store only
- Overview parts (`Overview.parts`):
  - `summary`: one line, at most 120 characters; the reader rule of file notes applies to it and to the description
  - `description`: at most 4,000 characters; optional, `""` when written without one or empty after trimming; no reader prints an empty paragraph or line for it
  - `boundaries`: one line each, `[]` when none
  - `whereToChange`: rows `{ change, paths }`, each a kind of change and the files or directories inside the directory that own it, `[]` when none; accepted, validated, stored and read back as stored, and shown in `Overview.text`, reduced and full views and the rendered pages
  - An overview never lists the directory's files or subdirectories: they are computed beside it
- `Overview.text`: the markdown of its parts rendered at the read (summary, the description when not empty, boundaries, where-to-change rows), also for a version stored earlier; first line the summary
  - The store keeps the rendering made at the write with the rows; staleness compares that stored text (see Staleness)
- Overview versions: items of the directory's own add-only memory-store log, `overviews/<directory path>.jsonl` in the repository's store; a write adds one item, nothing is edited or removed, older versions keep their author and time
  - The version a reader gets: the one with the fewest stale reasons for the read's tree (see Staleness), the newest of those on a tie, so the newest current one when there is one; the same rule for the reads of the map and the child overviews a parent's baseline digests
  - Reason: all worktrees share one store, so the newest version may describe a directory that has not landed; it leaves the overview in every other checkout as it is
  - A directory's choice depends on the texts chosen for its children, so a write also reads the header comments and overview logs of everything below it
- An overview of a directory that no longer exists is never shown under its path; a renamed directory can carry it (see Moved files, Moved directories)
- A read creates nothing in the store but the checkout record and the parse cache (see Where things are stored)
- `renderOverview` shows one overview whole under its directory's name and summary line: the answer to a writer whose base is outdated

```ts
import { repoStoreName, headCommit, readDirectories, writeOverview, confirmOverview, renderOverview } from "memory-store/repo-map";

const store = await repoStoreName(dir);
const { directories } = await readDirectories(dir, { store, commit: await headCommit(dir) });
const overview = directories.find((directory) => directory.path === "ts")?.overview;
if (overview) console.log(renderOverview("ts", overview));  // markdown, shows the version
const result = await writeOverview({ repositoryDir: dir, store, directory: "ts", base: overview?.version ?? null,
  author: { role: "coder", id: "c-1" }, parts: { summary: "The sources." } });
if (!result.ok) console.log(renderOverview("ts", result.current));    // stale_base: another version fits this tree
else await confirmOverview({ repositoryDir: dir, store, directory: "ts", base: result.overview.version,
  author: { role: "reviewer", id: "r-1" } });  // it still holds: a new version with the same content
```

### Staleness

- By header comments and child overviews only, never by notes
- By content, not by commits: each version stores a baseline, a digest of every own file's header comment and of the overview text every child shows in the same tree; a read compares it with the same digests at its commit
  - Commits that change nothing of these do not mark it; amend, squash and rebase with the same content change nothing
- Reasons, sorted by path, then kind:
  - `file_added`: an own file that the baseline lacks
  - `file_removed`: a file of the baseline that is gone
  - `header_changed`: an own file whose header comment differs (the whole comment, not only its one line)
  - `child_added`: a child directory that the baseline lacks
  - `child_removed`: a child directory of the baseline that is gone
  - `child_overview_replaced`: a child's overview text differs, also when the child got its first overview; the stored text is compared, the rendering made at its write (rows included), so a later change of the rendering marks no parent
- Every successful write resets the baseline of its own directory; the parent is never written, its mark follows from the digests:
  - A first overview or changed parts mark the parent with `child_overview_replaced`
  - A confirm, or a write of the unchanged parts, does not mark the parent

### Writing an overview

- `base`: the version the writer read (`overview.version`, shown by reduced and full views and `renderOverview`); `null` when no overview existed
- `writeOverview` takes `parts` (`summary`, optional `description`, `boundaries` and `whereToChange`): validated before anything is written; stored trimmed, a row's paths sorted and each once
- `confirmOverview` stores the text and parts of `base` as a new version with the new author and time
- A where-to-change path has the map's form: a file path, or a directory without `./` or trailing `/`, strictly below `directory` (for the root any file or non-root directory); checked against the tree at `commit`
- `commit`: the tree the write is checked against, default HEAD
- A refused write is a result, not a throw: `{ ok: false, reason: "stale_base", current }` with the version the tree shows at `commit` and its stale reasons; nothing is written. Judged when the write is stored, it is refused only when:
  - another version than `base` is current for the writer's tree, or
  - `base` names no version of a directory that has some (`null` included)
- Otherwise it is stored, also when versions for other trees were written since `base`; a confirm stores the text of `base`, not of the version the tree shows
- Of two writers in trees of the same content working from the same `base`, one is stored and the other gets `stale_base`
- Success answers `{ ok: true, overview }`: the new version with no stale reason
- Description limit: 4,000 characters after trimming

### Errors

`RepoMapError` with `code`. `writeOverview` checks author, `parts` (each field needing no tree), directory, then the rows' paths, in this order, before anything is written; `confirmOverview` author, then directory:

- `invalid_author`: role or id empty after trimming, or more than one line
- `invalid_overview`: a summary empty, multi-line or over 120; a description over 4,000; a boundary empty or multi-line; a row with empty or multi-line change, no paths, or a path that is no file or directory of the map inside `directory` at `commit`; the message names the field and the reason
- `no_such_directory`: the path is no directory of the map at the commit (writeOverview, confirmOverview)
- `no_overview`: a confirm or a `base` naming a version while the directory has no overview
- `store_malformed`: a store log that does not read (see Where things are stored)

Other failures (git, an unknown commit, memory-store I/O) propagate as plain `Error`.

## Affected tests

`affectedTests(repositoryDir, { changedPaths?, base? }, options?)` of `ts/affected-tests.ts` and `repo-map affected-tests` answer which test files a set of changed paths can affect, or `all` with one reason. Selection only: repo-map runs no test. `readFileUsages` (see Views of the map) is computed on the same import graph.

- The changed set: `changedPaths` plus, with `base`, every path that differs between that commit and the working tree (added, changed, deleted, both paths of a rename) and the untracked files git does not ignore
- The import graph: every tracked file minus submodules, rendered paths and the repository's own `.repomapignore` (the defaults do not apply: a test may reach code through a fixture or generated file), test files included (a test file is any file the module tree leaves out as one, helpers and data in a test folder too); its edges are the resolved imports of Source analysis, so a test may reach code through a test helper. Built for this answer only: test files stay out of the map
- The rule: a test file is affected when it is changed itself or reaches a changed file through imports, at any depth; a file that parsed with errors counts as importing every changed file
  - A Python file also counts as importing the `__init__.py` files of its directory and those above, a Python test file the `conftest.py` files there too: both run without an import naming them
  - A test file of another language counts as importing the `vitest.setup.ts` of its directory and those above
  - It also counts as importing the bun and vitest configurations (`bunfig.toml`, `vitest.config.*`, `vite.config.*`, `vitest.workspace.*`) there, and these the files they name for the test run (`preload`, `setupFiles`, `globalSetup`, `runner` and the like). A test that imports `bun:test` has no vitest configuration, one that imports `vitest` below a vitest configuration no `bunfig.toml`
  - An import by the name of a package of the repository reaches the file its `exports` name, or every file of the package when they do not say
- `bySetup` of the answer, also beside `all` and only when there are any: the tests whose configuration changed, loads a changed file or cannot be read. For a caller that runs such test folders in full
- Documentation never affects a test: a path under `.docs/` or ending in `.md`, `.markdown` or `.txt`, except a test file and a `.txt` whose path holds `requirements` or `constraints`
- The answer is `all` for the first changed path, in sorted order, that
  - is no file of the graph (untracked, removed, excluded by `.repomapignore`, a directory): configuration, manifests, lockfiles, data
  - has no content on disk (deleted)
  - is of a language whose tests are not selected: any but TypeScript, TSX, JavaScript, JSX and Python (Rust tests live inside the files they test)
  - is `__init__.py` or `conftest.py`, which Python and pytest load without an import naming them
  - is a bun or vitest configuration
  - parsed with errors, so its imports may be lost
- It is also `all` for any change while a test configuration names its files in a way only its execution tells (a variable, a spread) or names one that is not tracked
- What it cannot see: a setup file given on the command line, imports built at run time, tests that reach code over HTTP, a database or a subprocess, an import the resolution maps to no file. A full run at merge or landing must stay

## Filling the map

`repo-map populate` has factory scouts write what the map lacks and other scouts check every page (a stored note or overview) against the source; it calls no model itself and takes no git action.

1. **Notes**: Repomix counts the tokens of every file without a note or with a stale one, the files are split into groups of about `--target` tokens (default 40,000) along the directory tree, and one scout per group gets its full source and writes one note per file
2. **Check of the notes**: scouts that did not write a note compare it with the source, claim by claim, and correct it in the map
3. **Overviews**: from the deepest directories up to the root, one scout per group of directories (`--overview-target`, default 25,000 estimated tokens) writes their overviews from the notes, child overviews, interfaces and imports; it reads no source
   - What still needs an overview is read from the directories alone, before each depth and after its scouts; the view texts take one whole read per depth, to form the groups, and one more per group and per retry, so each scout sees the map as it is then
4. **Check of the overviews**: likewise, from the deepest directories up to the root
5. **Render and report**: `.docs` is rendered, and the report on stdout names every path still missed, every page left unchecked with the reason, every correction with its evidence, wrong docstrings, comments and READMEs the scouts met (listed, never changed), each scout failure and the cost

- `--rewrite` writes every note and overview anew, `--path` limits every pass to paths (their ancestors' overviews stay as they are), `--dry-run` prints the groups only, those of the overviews and of the checks from the map as it is now: pages the run would write first are not in the checks
- `--only notes` and `--only overviews` write without a check; `--only check` checks the existing notes, then the existing overviews, and writes no missing page; `--rewrite` is refused with every `--only` that writes no page
- `--page <file or directory>` (repeatable, `.` is the root) limits `--only check` to exactly these pages: a file's note, a directory's overview without what lies below; not together with `--path`
  - A trial on two pages: `repo-map populate <name> --only check --page src/lib --page src/lib/store.py`
- A page is checked again only when its text or its source changed since it was checked; confirming it is no change. The source of an overview is every file of the map below its directory
- An aborted run is continued by running the same command again: what was written or checked stays, and the check first waits for every scout an earlier check left open, also for pages outside its `--path` or `--page`, and uses its result
  - A check scout still running after its hour leaves its pages unchecked; the next run with a check collects it the same way
  - A writing scout still running after its hour gets no check scout beside it: the pages of its group are left unchecked, and a later run checks them
- `repomix` (for the notes pass and the check) and `factory` must be on PATH. Scouts run the installed factory release with the settings of the repository's default branch: changed writer rules and `roles.scout` reach them only once landed and promoted
- At most four scouts at once, each for at most one hour. A group with missed or unchecked paths gets one retry for those paths, unless its scout ran over the hour: it still runs and may still write
- Files Repomix leaves out (binary, ignored by git or `.repomixignore`) are reported as skipped, their notes as not checkable, and do not fail the run; the same holds for a file above 100,000 tokens (a notebook with its outputs), which no scout could read whole
- Overviews are written against the folder's tracked files with their uncommitted changes: a new file counts once it is added to git, and a directory with only untracked files is not in the map, so it gets no overview and is not reported as missed
- Exit codes: 0 complete, 1 something missed, left unchecked or failed underway (the work directory is kept and named), 2 usage or a missing requirement

### Exploring the code

`--explore <name>` also searches the code for findings (bugs, security, performance, structure, map errors) and has them checked, rated and explained. The name is the exploration: the same name continues it, another opens another; without the flag no finding is recorded.

1. **Notes, overviews and their checks** as above; the checking scouts also report what the source showed them about the code
2. **Workflows**: one scout lists the workflows that matter most, at most 20, then one scout per workflow follows it through all modules
3. **Decoupling**: scouts examine groups of neighbouring folders, starting from import cycles, imports past a folder's entry file, imports between folders and files that change together in git
4. **Explainers**: fresh scouts of the big tier try to refute each proposed finding and confirm it, reject it, close it or mark it as a duplicate, up to ten findings each; a confirmed one is rated, and a critical or high one also explained in plain words. A duplicate whose original is rejected is checked anew
5. **Render and report**: stdout ends with the exploration's report, also after a single pass

The finders (checking, workflow and decoupling scouts) are given the known findings of all explorations of the repository, so they are not recorded again. The report shows open findings; `memory-store exploration report <path> --all` shows all.

| Run | Command |
| --- | --- |
| See what would start | `repo-map populate <name> --explore <exploration> --dry-run` (starts no exploration; the workflows are unknown until a scout listed them) |
| Trial on a few paths | `repo-map populate <name> --explore <exploration> --path src/lib/store.py --path src/lib/workbench` |
| Full run | `repo-map populate <name> --explore <exploration>` |
| One pass | the same with `--only check`, `--only workflows`, `--only decoupling` or `--only explain`, each also with `--path` |
| Print the report again | `memory-store exploration report <repository>/explorations/<exploration>` |
| Read the duplicates | `memory-store exploration list <repository>/explorations/<exploration> --status duplicate` (the report only counts them; one finding: `list <exploration path> <finding id>`) |

- **Start with the trial**: it shows the kind of findings, the number of scouts and the cost before the full run
  - Use the name of the full run for it: what the trial explored is not done twice, and its findings end in the same report
  - Size of a full run on gigachad-bot, besides the notes, the overviews and their checks: at most 21 scouts for the workflows, about 42 for the decoupling, and the explainers. At most four scouts work at once
- **A page checked before is not read again for findings**, whatever the exploration, as long as its text and source are unchanged: a check without `--explore`, or under another name, leaves this exploration without findings from those pages. The other passes still read their code
- **With `--path`**: workflows that run through the paths (followed outside them too), folders directly holding files in them, and findings whose file lies in them
- **An aborted or incomplete run** is continued by the same command: workflows explored, folders examined and findings explained in this exploration stay done, and the kept list of workflows is used again
  - Each pass first waits for the scouts it left open, also a finder still running after its hour; a full run then explains what that finder found, after a single pass `--only explain` does
  - A check scout's findings go to the exploration it was started for, also when a run of another name collects it
- **Exit 1** also when no list of workflows came about or a workflow, folder or finding in the scope is left over. Findings left `proposed` because no explainers ran do not fail the run
- **Stored** in the memory store under `<repository>/explorations/<exploration>` (see Where things are stored); which scout worked on what is in `exploration-scouts.jsonl` and `checks.jsonl`
- `--explore` is refused with `--only notes` and `--only overviews`, and needed by `--only workflows`, `decoupling` and `explain`; these three need no `repomix`

## Command line

```
repo-map [<name>|<path>] [--no-open] [--port <n>] [--host <address>] [--allow-host <name>]... [--export <dir>]
repo-map guidance [<repo-path>]
repo-map populate <name or path> [--path <path>]... [--rewrite] [--explore <name>] [--only notes|overviews|check|workflows|decoupling|explain] [--page <file or directory>]... [--target <tokens>] [--overview-target <tokens>] [--dry-run]
repo-map render <name or path> [--out <dir>]
repo-map affected-tests <name or path> [--base <commit>] [--format <text|json>] [<changed path>...]
```

| Command | Does |
| --- | --- |
| `repo-map [<name>\|<path>] [flags]` | the viewer: prints its URL, then serves it until SIGINT or SIGTERM; with `--export` the path of the static copy's `index.html` (see Viewer) |
| `repo-map guidance [<repo-path>]` | prints what a note writer of the repository receives: the writer rules, then the repository's writer instructions when it has some (see File notes, Writer instructions); `<repo-path>` is any directory inside a git worktree, default the current directory |
| `repo-map populate <name or path> [flags]` | fills the map through factory scouts, has it checked against the source, then renders it; with `--explore` also searches the code for findings (see Filling the map) |
| `repo-map render <name or path> [--out <dir>]` | renders the map like `renderMap` (see Rendered map); once done prints `written <path>` and `removed <path>`, one per line, relative to the output directory; when files parsed with errors, stderr gets `<n> files parsed with errors:` and then one line per file, its path indented by two spaces |
| `repo-map affected-tests <name or path> [--base <commit>] [--format <text\|json>] [<changed path>...]` | answers like `affectedTests` (see Affected tests); the argument follows `render`'s rule, every further one is a changed path relative to the repository root. Text: one test path per line, sorted, empty when none, or `all` on the first line and the reason on the second; `--format json`: the answer object on one line |

- `guidance`, `populate`, `render` and `affected-tests` are the reserved first arguments; every other invocation is the viewer; none of them loads the viewer
- `populate`'s argument, exactly one, follows the viewer's rule below: a path inside a repository means the whole repository, which `--path` and `--page` are relative to
- `render`'s argument, exactly one, follows the viewer's rule below (a known name renders its recorded checkout with that store); `--out` is resolved against the current directory, default the repository's `.docs`
- The memory-store root is memory-store's default (`MEMORY_STORE_ROOT` or `~/.pi/memory_store`)
- The viewer's repository argument, at most one:
  - None: the start page
  - The name of a known repository (`listRepositories`): that repository, from any working directory; a name wins over a directory of the same name, `./<dir>` names the directory
  - Else an existing directory: the repository it lies in, recorded by `resolveStore`; fails with the reason when it cannot be recorded, outside a git checkout with the git error
  - Else a failure naming the argument and every known name
  - A known repository that is not available fails, naming its last path
- The viewer and `guidance` read only; they write nothing but the checkout record and the viewer the parse cache (see Where things are stored); `render` writes its output files, the checkout record and the parse cache; `affected-tests` writes the checkout record and the parse cache

### Exit codes

- 0: success, nothing on stderr but `render`'s list of files parsed with errors; every answer of `affected-tests`, `all` included
- 1: failure: `repo-map: <message>` on stderr, nothing on stdout
  - Viewer: an unknown repository argument, a repository that is not available, no git repository, an invalid or unbindable `--host`, no free port, a failing read of an exported repository
  - `guidance`: no git repository, writer instructions over their limit
  - `render`: an unknown repository argument, a repository that is not available, `store_malformed`, a file-system failure
  - `affected-tests`: an unknown repository argument, no git repository, an unknown `--base` commit
- 2: usage error, the usage line on stderr, nothing read or changed
  - Viewer: an unknown flag, a flag without its value (a value never starts with `-`), a port outside 1024–65535, an invalid `--allow-host` name, more than one repository argument
  - `guidance`: any flag, more than one argument
  - `render`: no argument, more than one, an unknown flag, `--out` without value
  - `affected-tests`: no repository argument, neither `--base` nor a changed path, an unknown flag, a flag without its value, a `--format` other than `text` or `json`
