# `packages/memory-store/ts/repo_map/deploy`

Service and launch script that keep the map viewer running permanently on a host, reachable over Tailscale.

A systemd user service runs the map viewer, the web page for browsing a repository's map, from the main checkout and restarts it when it fails. It starts the viewer through a script that adds the host name of the private network (tailnet) under which the viewer is to answer, taken from the environment or the machine's settings file. The viewer listens on loopback only; Tailscale Serve, a reverse proxy, makes it reachable from the private network. The install steps are in repo-map's own README, `packages/memory-store/ts/repo_map/README.md`.

## Boundaries

- The port must match the Tailscale Serve target and the default address at which the app's backend asks the viewer (`src/backend/routes/repo_map.py`), and stay outside 4321-4341, the range of viewers started by hand
- The host name of the private network never stands in the service file

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                                               | Description |
| ------------------------------------------------------------------ | --- |
| [`repo-map-explorer.service`](deploy/repo-map-explorer.service.md) | systemd user service that keeps the map viewer running for access over the Tailscale network. |
| [`run-repo-map-explorer.sh`](deploy/run-repo-map-explorer.sh.md)   | Launches the repo-map explorer so that it also answers to this machine's tailnet name, not only to loopback. |

## Entry points

- [`packages/memory-store/ts/repo_map/deploy/repo-map-explorer.service`](deploy/repo-map-explorer.service.md) — Permanent map viewer service
- [`packages/memory-store/ts/repo_map/deploy/run-repo-map-explorer.sh`](deploy/run-repo-map-explorer.sh.md) — Launch script of the repo-map explorer
