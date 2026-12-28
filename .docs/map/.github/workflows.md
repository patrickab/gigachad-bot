# `.github/workflows`

GitHub automation that builds the app for Linux, Windows and Android and publishes the updates installed apps fetch.

Installed apps update themselves from what is published here. A push to master that touches the web frontend, the native app or its publishing steps, or a run started by hand, exports the frontend once and builds the AppImage (a single-file Linux program), the Windows installer and the Android APK around it. Each system publishes by itself to one rolling GitHub release, so a failed build of one does not hold up the others; the file that announces the new version is uploaded after the download it names, and that system's older builds are then deleted.

## Parent

- [`.github/`](../.github.md)

## Contents

| Name                                      | Description |
| ----------------------------------------- | --- |
| [`desktop.yml`](workflows/desktop.yml.md) | Builds the desktop and phone apps for Linux, Windows and Android and publishes them as updates for installed apps. |

## Entry points

- [`.github/workflows/desktop.yml`](workflows/desktop.yml.md) — App release builds
