# `.github/workflows/desktop.yml`

Builds the desktop and phone apps for Linux, Windows and Android and publishes them as updates for installed apps.
Entry: App release builds

A push to master that touches the frontend or the desktop app, or a run started by hand, produces a newer build. One job exports the frontend once, a job per system builds from that export and publishes by itself to one rolling GitHub release, whose per-system manifest tells installed apps where the current version is.

Consumes:
- The shared setup in .github/actions/app-toolchain: Rust and the Tauri CLI as src/desktop/mise.toml pins them (read by text match), and the wait for the frontend's export
- The publishing script .github/scripts/publish-app.sh
- From the repository's secrets: the Tauri signing key and password for the Linux and Windows updates, the keystore and password for the Android APK
- The frontend's static export, built with APP_RELEASE_BUILD=1

Provides:
- The release `desktop-latest` with a signed AppImage and latest.json, a signed Windows installer and latest-windows.json, an APK and latest-android.json

Invariants:
- The version comes from the run number, so each build is newer than the last; renaming the file restarts the count and installed apps would see no newer version
- Only the step that signs gets the signing secrets: installed apps trust whatever carries the signature
- A system's manifest is uploaded after its built file, so it does not name an asset that is not there yet

Facts:
- Linux builds on Ubuntu 22.04 on purpose: an AppImage runs only where glibc is at least the build machine's
- A system that fails does not hold up the others, so the release can hold different versions per system
- Publishing deletes that system's older builds from the release
- Builds of one system share a concurrency group; runs as a whole have none
- A system job fails when the web job ends without an export, or when none arrives within about 10 minutes of waiting
- Reformatting the `rust` or `tauri-cli` line in mise.toml breaks the pin reading and fails the build jobs

## Directory

- [`.github/workflows/`](../workflows.md)
