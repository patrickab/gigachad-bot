# `packages/memory-store/ts/repo_map/deploy/repo-map-explorer.service`

systemd user service that keeps the map viewer running for access over the Tailscale network.
Entry: Permanent map viewer service

It runs the viewer from the main checkout on a loopback port; Tailscale Serve, a reverse proxy, makes it reachable from the tailnet. The install steps are in the package README.

Consumes:
- The checkout at `~/git/gigachad-bot`; without its repo-map command the unit does not start
- `~/.config/repo-map-explorer.env`, which sets `REPO_MAP_ALLOW_HOST` to the tailnet host name
- A bun installed through mise

Provides:
- The viewer on 127.0.0.1:4350, restarted when it fails

Invariants:
- The port must equal the Tailscale Serve target's port and stay outside 4321-4341, the range of viewers started by hand
- The tailnet host name belongs in the environment file, never in this file

Facts:
- It calls the command file with bun directly because an installed `repo-map` wrapper may add a `--host` of its own
- PATH is set explicitly since the user manager's is bare and the server runs git

## Directory

- [`packages/memory-store/ts/repo_map/deploy/`](../deploy.md)
