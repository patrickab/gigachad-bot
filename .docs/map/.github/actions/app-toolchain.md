# `.github/actions/app-toolchain`

GitHub action that sets up what one build of the app needs: system packages, Rust, the Tauri CLI and a crate cache.

Rust and the Tauri CLI come in the versions that `src/desktop/mise.toml` pins (action.yml).

## Parent

- [`.github/actions/`](../actions.md)

## Contents

| Name                                        | Description |
| ------------------------------------------- | --- |
| [`action.yml`](app-toolchain/action.yml.md) | GitHub action that prepares a runner for one app build: Rust, Tauri CLI, system packages, cache and web export. |
