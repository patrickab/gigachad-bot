# `.github/dependabot.yml`

Schedules weekly dependency update pull requests for the Python backend, the frontend and the C4 service.

Consumes:
- The uv project at the root and the npm projects in src/frontend and src/c4

Provides:
- Update pull requests with a named reviewer, whose lockfile diff is to be read before merging

Invariants:
- The 7-day cooldown matches `exclude-newer` in pyproject.toml and `min-release-age` in .npmrc: change all three together

Facts:
- The bun workspace (genai-host and packages/*) and the desktop app's Rust crates are not covered

## Directory

- [`.github/`](../.github.md)
