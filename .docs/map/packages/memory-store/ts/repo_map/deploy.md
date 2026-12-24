# `packages/memory-store/ts/repo_map/deploy`

Service definition that keeps the map viewer running permanently on a host and reachable over Tailscale.

This systemd user service runs the map viewer from the main checkout and restarts it when it fails. The viewer listens on loopback only; Tailscale Serve, a reverse proxy, makes it reachable from the private network. The install steps are in the package README.

## Boundaries

- The port must match the Tailscale Serve target and stay outside 4321-4341, the range of viewers started by hand
- The host name of the private network belongs in the user's environment file, never in this directory

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                                               | Description |
| ------------------------------------------------------------------ | --- |
| [`repo-map-explorer.service`](deploy/repo-map-explorer.service.md) | systemd user service that keeps the map viewer running for access over the Tailscale network. |

## Entry points

- [`packages/memory-store/ts/repo_map/deploy/repo-map-explorer.service`](deploy/repo-map-explorer.service.md) — Permanent map viewer service
