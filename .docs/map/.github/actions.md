# `.github/actions`

The repository's own GitHub actions: the shared setup of a machine that builds the app.

The setup installs the system packages, Rust, the Tauri CLI (the build tool of the native app) and a cache of Rust crates. Rust and the Tauri CLI come in the versions `src/desktop/mise.toml` pins (app-toolchain/action.yml), so a version is changed there.

## Parent

- [`.github/`](../.github.md)

## Contents

| Name                                         | Description |
| -------------------------------------------- | --- |
| [`app-toolchain/`](actions/app-toolchain.md) | GitHub action that sets up what one build of the app needs: system packages, Rust, the Tauri CLI and a crate cache. |
