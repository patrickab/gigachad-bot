# `.github/scripts`

Script that publishes a built app as an update to the rolling GitHub release installed apps fetch from.

It works per system: it uploads one built app with that system's update manifest, the file that announces the new version, and then removes that system's older builds.

## Parent

- [`.github/`](../.github.md)

## Contents

| Name                                          | Description |
| --------------------------------------------- | --- |
| [`publish-app.sh`](scripts/publish-app.sh.md) | Publishes one built app and its update manifest to the rolling GitHub release that installed apps update from. |
