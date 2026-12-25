# `src/desktop/capabilities`

Permissions of the Linux desktop app: which native functions its own bundled page may call.

The desktop app is built with Tauri, where a page can call a native function, such as notifications or updates, only when a capability, from a file or added at runtime, allows it. The grant here covers the bundled frontend in the main window. A page loaded from a server in dev mode gets its grant at runtime from `src/mode.rs` instead, and both permission lists must stay equal.

## Parent

- [`src/desktop/`](../desktop.md)

## Contents

| Name                                           | Description |
| ---------------------------------------------- | --- |
| [`default.json`](capabilities/default.json.md) | Grants the desktop app's bundled page the native functions it may call, such as notifications and updates. |
