# Page load and script size

**Look at**
- `browser.interaction`: `app_load.*`, per `device`
- `bench.bundle_size`: script bytes per page

**Benchmark**: `npm --prefix src/frontend run build`, then at once `uv run python -m perf.bench.bundle_size`. It refuses a build older than the commit. `--allow-old` prints one without recording it

**Code**: `src/frontend/next.config.mjs`. Heavy parts load on demand: the Markdown renderer through `components/content/markdown/loadRenderer.ts`, Plotly, MathJax and Mermaid

**Baselines** (build of 2026-12-20)
- `/` 2,992 KB, 981 KB compressed. `/m/thread` 1,391 KB, 427 KB compressed

**Pitfalls**
- Scripts are cached for good: a download costs once per deploy, parsing them on every load. For load time the uncompressed size matters more
- The development server's sizes and times say nothing about production
- A static import anywhere on the way from a page pulls a heavy part into its first load: compare pages, not only the total
