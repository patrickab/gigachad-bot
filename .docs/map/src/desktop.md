# `src/desktop`

?

## Parent

- [`src/`](../src.md)

## Contents

| Name                                            | Description |
| ----------------------------------------------- | --- |
| [`capabilities/`](desktop/capabilities.md)      | ? |
| [`src/`](desktop/src.md)                        | ? |
| [`.gitignore`](desktop/.gitignore.md)           | Keeps the desktop app's build output and generated Tauri schemas and permissions out of git. |
| [`Cargo.toml`](desktop/Cargo.toml.md)           | Rust package manifest of the Linux desktop app: Tauri, its plugins and the crates for probing a server. |
| [`build.rs`](desktop/build.rs.md)               | Build step of the desktop app: embeds its configuration and puts its own commands under access control. |
| [`mise.toml`](desktop/mise.toml.md)             | Pins the Rust and Tauri CLI versions the desktop app is built with, installed by `mise install`. |
| [`tauri.conf.json`](desktop/tauri.conf.json.md) | Main configuration of the desktop app: window, bundled frontend, update source and Linux packages. |
