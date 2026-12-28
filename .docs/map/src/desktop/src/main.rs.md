# `src/desktop/src/main.rs`

Entry point of the app's desktop program, which only starts the app defined in the crate's library.
Entry: The desktop program

Consumes:
- The `run` function of the app library (`src/lib.rs`)

Provides:
- The executable of the desktop builds

Facts:
- Android never runs this file, so anything every platform needs belongs in the library
- Release builds on Windows open no console window

## Directory

- [`src/desktop/src/`](../src.md)
