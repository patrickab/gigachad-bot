# `.github/workflows/desktop.yml`

Builds the Linux desktop app as a signed AppImage and publishes it as the update installed apps pick up.
Entry: Desktop app release build

Every push to master that touches the frontend or the desktop app produces a newer build. All builds go to one rolling GitHub release, whose latest.json tells installed apps where the current version is.

Consumes:
- The Rust and Tauri versions pinned in src/desktop/mise.toml, read by text match
- The signing key and its password from the repository's secrets; the matching public key is in tauri.conf.json
- The frontend's static export

Provides:
- The release `desktop-latest` with the AppImage, its signature and latest.json

Invariants:
- latest.json is uploaded after the AppImage and its signature, so it never points at a missing file
- The version comes from the run number, so each build is newer than the last
- Runs do not overlap and are not cancelled midway

Facts:
- It builds on Ubuntu 22.04 on purpose: an AppImage runs only where glibc is at least the build machine's
- The tag desktop-latest is force-moved on each run, and AppImages of earlier builds are deleted
- Reformatting the `rust` or `tauri-cli` line in mise.toml breaks the pin reading and fails the run

## Directory

- [`.github/workflows/`](../workflows.md)
