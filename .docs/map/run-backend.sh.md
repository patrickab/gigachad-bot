# `run-backend.sh`

Starts the backend together with its database, architecture, Jupyter and plugin services, for dev or production.
Entry: Backend with its helper services

The backend needs these helpers to answer its routes, so they live and die together: when the backend, or the architecture, Jupyter or plugin service, ends by itself, the script stops the rest and fails, and in production systemd brings them all back. A stop by signal once the script is running exits with 0. run.sh uses it for development, the gigachad-bot.service unit for production.

Consumes:
- deploy/lib.sh for addresses, secrets, waiting and stopping process trees, and deploy/load-env.sh for settings
- The database password of the profile from ~/.secrets or the environment
- compose.yaml for the PostgreSQL container
- src/backend/install_deps.py for the C4 service's npm install

Provides:
- The backend and its C4 service on the addresses deploy/addresses.json gives the development or, with `--prod`, the production profile
- Unix sockets for the Jupyter and plugin services in ~/.local/share/gigachad-bot/run, in a folder only this user can enter
- Optional Tailnet HTTPS access in development with `--tailscale`
- An exit status systemd's Restart=on-failure acts on: the backend's own when it ended with a failure, 1 when it ended with 0 unasked

Invariants:
- The environment name is set explicitly per profile: development trusts requests without a login header as the local user, which must never happen in production
- Previews' databases are made on the development server, never on production's
- The Jupyter and plugin services run as one process each without reload, since all backend workers share them
- GIGACHAD_ENV is exported before the C4 install, which keeps production from regenerating a lock file

Facts:
- uvicorn with several workers exits 0 even when their startup failed, so the backend's 0 counts as a failure too
- Development leaves its PostgreSQL container running on exit because previews and app slots use it; production stops the one it started
- Production does not default the owner of adopted terminal sessions: without GIGACHAD_SESSION_OWNER_LOGIN nothing is adopted there
- Both profiles install the C4 service's packages only when package.json, the lock or .npmrc changed since the last successful install; a node_modules that drifted under a current stamp is not repaired
- PATH is extended with mise, ~/.local/bin and linuxbrew because units started at boot lack them and the backend runs the factory's command line
- The development reloader watches only src/backend and src/lib, and allows 1 s for shutdown because open websockets would hold a reload

## Directory

- [`.`](../module-map.md)
