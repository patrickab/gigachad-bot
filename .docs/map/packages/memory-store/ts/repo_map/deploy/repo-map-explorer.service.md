# `packages/memory-store/ts/repo_map/deploy/repo-map-explorer.service`

systemd user service that keeps the map viewer running for access over the Tailscale network.
Entry: Permanent map viewer service

It runs the viewer from the main checkout on a loopback port; Tailscale Serve, a reverse proxy, makes it reachable from the tailnet. The install steps are in the package README.

Consumes:
- The checkout at `~/git/gigachad-bot`; without its repo-map command the unit does not start
- The start script beside it, which adds the tailnet host the viewer answers
- `~/.config/repo-map-explorer.env`, optional: a `REPO_MAP_ALLOW_HOST` there replaces the host of the machine file
- A bun installed through mise

Provides:
- The viewer on 127.0.0.1:4350, restarted when it fails

Invariants:
- The port must equal the Tailscale Serve target's port and the entry in deploy/addresses.json, and stay outside 4321-4341, the range of viewers started by hand
- The tailnet host name never stands in this file

Facts:
- PATH is set explicitly since the user manager's is bare: the start script runs bun, the server runs git

## Directory

- [`packages/memory-store/ts/repo_map/deploy/`](../deploy.md)
