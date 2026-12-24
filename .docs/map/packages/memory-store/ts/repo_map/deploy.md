# `packages/memory-store/ts/repo_map/deploy`

Service definition that keeps the map viewer running permanently on a host and reachable over Tailscale.

This systemd user service runs the map viewer from the main checkout and restarts it when it fails. The viewer listens on loopback only; Tailscale Serve, a reverse proxy, makes it reachable from the private network. The service starts a script that looks up the machine's host name in that network and has the viewer answer it; without one the viewer answers loopback names only. The install steps are in the package README.

## Boundaries

- The port must match the Tailscale Serve target and stay outside 4321-4341, the range of viewers started by hand
- The host name of the private network comes from the machine file or the user's environment file, never from this directory

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                                               | Description |
| ------------------------------------------------------------------ | --- |
| [`repo-map-explorer.service`](deploy/repo-map-explorer.service.md) | systemd user service that keeps the map viewer running for access over the Tailscale network. |
| [`run-repo-map-explorer.sh`](deploy/run-repo-map-explorer.sh.md)   | Runs the repo-map explorer for repo-map-explorer.service with the given options, plus the tailnet host it answers. |

## Entry points

- [`packages/memory-store/ts/repo_map/deploy/repo-map-explorer.service`](deploy/repo-map-explorer.service.md) — Permanent map viewer service
