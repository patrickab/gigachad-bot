# `.github/workflows`

GitHub automation that builds and publishes the Linux desktop app whenever its code or the frontend changes on master.

Installed desktop apps update themselves from what is published here. A push to master that touches the frontend or the desktop app builds a signed AppImage (a single-file Linux program) and uploads it to one rolling GitHub release. The file that announces the new version is uploaded after the AppImage it names, so a new version is announced only once its download is there; the AppImages of earlier builds are deleted after that.

## Parent

- [`.github/`](../.github.md)

## Contents

| Name                                      | Description |
| ----------------------------------------- | --- |
| [`desktop.yml`](workflows/desktop.yml.md) | Builds the Linux desktop app as a signed AppImage and publishes it as the update installed apps pick up. |

## Entry points

- [`.github/workflows/desktop.yml`](workflows/desktop.yml.md) — Desktop app release build
