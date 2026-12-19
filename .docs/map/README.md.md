# `README.md`

The reference manual of repo-map: store layout, module map, notes, analysis, views, rendering, viewer, pages and CLI.

The authoritative prose description of behaviour: where stores live, states of notes, import resolution per language, parallel parsing and the parse cache, interface rows, rendered layout, viewer routes and safety, overview staleness, affected tests, and CLI exit codes. Code and contracts agree with it section by section.

Provides:
- Install and test commands (`bun install`, `bun test`, `bun run types`)
- Description of the store files under the memory-store root and the checkout record
- State rule table (unexplored, current, stale, check)
- The REPO_MAP_PARSE_WORKERS setting, the worker count rule (floor(sqrt(files / 62.5)), at most the setting, none below two) and what a failing or dying parse worker does
- The parse cache's layout, key, checkpoint and bound (a write trims its shard only when it takes it over 64 entries)
- Measured read times of gigachad-t3code and gigachad-bot: single-threaded query-compilation change (cold, resumed, warm) and worker threads (cold one thread vs default, warm), with method, content digests, and where the remaining time goes
- Why native parsers were not added: every language stays on WebAssembly
- CLI usage and exit codes (0 success, 1 failure, 2 usage)
- Rendered page layout of `module-map.md` and `map/<path>.md`

Facts:
- Names the contracts repo-map-repositories, repo-map-interfaces, repo-map-map-views, repo-map-render, repo-map-viewer, repo-map-pages as owners of shapes
- The README's own Module map example shows rendered line format with ★ entry markers
- The read-time subsection names no repo-map commit, only the measured repositories' commits (gigachad-t3code d1ff458, gigachad-bot 48ba6e0)
- The worker-thread figures were measured with bun 1.4.5 on 20 cores: default starts 3 workers on gigachad-bot and 8 on gigachad-t3code

## Directory

- [`.`](../module-map.md)
