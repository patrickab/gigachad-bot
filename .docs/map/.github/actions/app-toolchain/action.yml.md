# `.github/actions/app-toolchain/action.yml`

GitHub action that prepares a runner for one app build: Rust, Tauri CLI, system packages, cache and web export.

It keeps the setup the app's build jobs share in one place. The frontend is built once by another job of the same workflow run, and this action waits for its export.

Consumes:
- The `rust` and `tauri-cli` versions pinned in src/desktop/mise.toml, read with sed from lines `name = "value"`
- Prebuilt x86_64 Tauri CLI archives of the Tauri GitHub releases
- A job named `web` in the same workflow run that uploads an artifact named `web`

Provides:
- The pinned toolchain for later steps through `RUSTUP_TOOLCHAIN`, and `cargo tauri` in ~/.cargo/bin
- The frontend's static export in src/frontend/out
- Optional inputs: an extra Rust target and apt packages

Invariants:
- The export job and its artifact keep the name `web`, or the wait fails or misses the job's failure

Facts:
- The wait polls 75 times with 8 s between, slowly on purpose: three jobs poll at once and the token allows 1000 requests an hour for the repository
- On Windows it unpacks with System32's tar, because Git Bash has no unzip and its tar reads no zip
- apt runs in the background beside the Rust install

## Directory

- [`.github/actions/app-toolchain/`](../app-toolchain.md)
