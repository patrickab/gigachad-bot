# `deploy/tailscale-serve.sh`

Opens a local port to the private Tailnet over HTTPS, for the backend or the preview gate.
Entry: Tailnet access setup, run by hand for production and by run-backend.sh --tailscale in development

Devices in the user's Tailscale network reach production through this HTTPS entry; nothing becomes public. For production it is run once per service, and a repeated run replaces the earlier setting.

Consumes:
- The tailscale CLI on a node that has joined the Tailnet; forwarding the capability grant needs v1.92 or later

Provides:
- A persistent HTTPS listener that forwards to a loopback port, by default on 443
- The host capability grant as a request header, which the backend's identity check reads

Invariants:
- It uses Tailscale Serve, never Funnel: Funnel would make the service public
- The capability name gigachad.local/cap/host is the one the backend's identity check reads

Facts:
- The caller names the ports: the script does not read deploy/addresses.json, and the ports in its usage text are examples
- Usual calls: `8002` for the backend, `30185 8445` for the preview gate
- The Serve port may be any port; the limit to 443, 8443 and 10000 applies to Funnel only

## Directory

- [`deploy/`](../deploy.md)
