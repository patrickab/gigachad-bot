# `.github/scripts/publish-app.sh`

Publishes one built app and its update manifest to the rolling GitHub release that installed apps update from.

It also creates that release when it does not exist and removes the system's older builds from it.

Consumes:
- `VERSION`, `RELEASE_TAG`, `GH_TOKEN` and GitHub's `GITHUB_REPOSITORY` and `GITHUB_SHA`
- A `.sig` signature beside a Linux or Windows build
- For Android, the versionCode in src/desktop/gen/android/app/tauri.properties, which the Tauri build writes
- `gh` and `jq`

Provides:
- latest.json (linux-x86_64) and latest-windows.json (windows-x86_64) with version, URL and signature
- latest-android.json with version, URL and versionCode, without a signature

Invariants:
- It runs from the repository root
- The manifest is uploaded after the asset, so it never names a missing file

Facts:
- Older builds are found by the new asset's extension: every other asset containing `.<extension>` is deleted, so two systems must not share an extension
- A manifest name other than the three known ones exits 2

## Directory

- [`.github/scripts/`](../scripts.md)
