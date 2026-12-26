# `.github/dependabot.yml`

Schedules weekly dependency update pull requests for the Python projects, the frontend and the bun workspace.

Consumes:
- The uv project at the root the npm project in src/frontend and the bun workspace at the root
- The uv project in src/heavy_jobs, with a lockfile of its own

Provides:
- Update pull requests with a named reviewer, whose lockfile diff is to be read before merging

Invariants:
- The 7-day cooldown matches `exclude-newer` in pyproject.toml `min-release-age` in src/frontend/.npmrc and `minimumReleaseAge` in bunfig.toml: change all of them together

Facts:
- The desktop app's Rust crates are not covered

## Directory

- [`.github/`](../.github.md)
