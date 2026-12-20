# `README.md`

The reference manual of repo-map: store layout, module map, notes, analysis, views, rendering, viewer, pages and CLI.

The authoritative prose description of behaviour: where stores live, states of notes, import resolution per language, parallel parsing and the parse cache, interface rows, rendered layout, the explorer viewer with its tailnet service and desktop app, overview staleness, affected tests, and CLI exit codes. Code and contracts agree with it section by section.

Provides:
- Install and test commands (`bun install`, `bun test`, `bun run types`)
- Description of the store files under the memory-store root and the checkout record
- State rule table (unexplored, current, stale, check)
- The REPO_MAP_PARSE_WORKERS setting, the worker count rule (floor(sqrt(files / 62.5)), at most the setting, none below two) and what a failing or dying parse worker does
- The parse cache's layout, key, checkpoint and bound (a write trims its shard only when it takes it over 64 entries)
- Measured read times of gigachad-t3code and gigachad-bot: single-threaded query-compilation change (cold, resumed, warm) and worker threads (cold one thread vs default, warm), with method, content digests, and where the remaining time goes
- Why native parsers were not added: every language stays on WebAssembly
- CLI usage and exit codes (0 success, 1 failure, 2 usage, an invalid --allow-host name included)
- Rendered page layout of `module-map.md` and `map/<path>.md`
- Viewer section: explorer layout (top bar, sidebar with switcher and file tree, Canvas2D canvas with semantic zoom, highlight and focus mode, wiki panel), URL fragment with selection, session history, title, keys left to the browser or a shell, search palette and its ranking
- Viewer flags including repeatable --allow-host, and the Host check with its allow list (names match case-insensitively with any port, only add to the allowed names)
- Viewer routes table including /api/page and /api/search-index, the kept-snapshot rule for those two routes and vendored libraries (marked 12.0.2, DOMPurify 3.4.12, d3-hierarchy packing adapted)
- Install steps of the explorer service on the tailnet: deploy/repo-map-explorer.service on 127.0.0.1:4350, tailnet name in ~/.config/repo-map-explorer.env, enable, linger, log, restart after a pull, Tailscale Serve on HTTPS port 8448, the laptop URL
- Desktop app section (app/): build and install with mise (`mise run install` in app/, outputs and durations), install on another Linux machine with the Arch packages, run (server address, changing it, keys the app owns with zoom steps and range), settings files, update, known limitations and the owner's hand checks
- Static copy contents (graph, every node's page and search index in graph.js) with measured sizes, and measured canvas frame times with the machine and rendering setup

Facts:
- Names the contracts repo-map-repositories, repo-map-interfaces, repo-map-map-views, repo-map-render, repo-map-viewer, repo-map-pages, explorer-api, explorer-client and explorer-page-embedding as owners of shapes
- The README's own Module map example shows rendered line format with ★ entry markers
- The read-time subsection names no repo-map commit, only the measured repositories' commits (gigachad-t3code d1ff458, gigachad-bot 48ba6e0)
- The worker-thread figures were measured with bun 1.4.5 on 20 cores: default starts 3 workers on gigachad-bot and 8 on gigachad-t3code
- Viewer frame times and graph.js sizes were measured on an i7-12700 with software rasterisation in headless Chrome, not on the Iris Xe target
- The service's port 4350 lies outside 4321-4341 and must equal the Tailscale Serve target; the service is tailnet only, never Funnel, without auth
- The desktop app's settings are plain text files in ~/.local/share/dev.repo-map.explorer/ (server-address, page-zoom, window-size, window-position)

## Directory

- [`.`](../module-map.md)
