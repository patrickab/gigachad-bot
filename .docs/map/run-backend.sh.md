# `run-backend.sh`

Starts the backend together with its database, architecture, Jupyter and plugin services, for dev or production.

The backend needs these helpers to answer its routes, so they live and die together: when the backend, or the architecture, Jupyter or plugin service, ends by itself, the script stops the rest and fails, and in production systemd brings them all back. A stop by signal once the script is running exits with 0. run.sh uses it for development, the gigachad-bot.service unit for production.

Consumes:
- deploy/lib.sh for addresses, secrets, waiting and stopping process trees, and deploy/load-env.sh for settings
- The database password of the profile from ~/.secrets or the environment
- compose.yaml for the PostgreSQL container
- The root bun workspace's packages for the C4 service, installed through deploy/lib.sh

Provides:
- The backend and its C4 service on the addresses deploy/addresses.json gives the development or, with `--prod`, the production profile
- Unix sockets for the Jupyter and plugin services in ~/.local/share/gigachad-bot/run, in a folder only this user can enter
- Optional Tailnet HTTPS access in development with `--tailscale`
- An exit status systemd's Restart=on-failure acts on: the backend's own when it ended with a failure, 1 when it ended with 0 unasked
- The heavy jobs' environment (src/heavy_jobs/.venv) of its own checkout, installed in the background at every start: the backend does not wait for it, a failure is a warning

Invariants:
- The environment name is set explicitly per profile: development trusts requests without a login header as the local user, which must never happen in production
- Previews' databases are made on the development server, never on production's
- The Jupyter and plugin services run as one process each without reload, since all backend workers share them
- GIGACHAD_ENV is exported before the Python sync, whose lock repair depends on it
- GIGACHAD_PERF_INSTANCE, which turns on performance recording, is exported only right before the backend starts, so the C4, Jupyter and plugin services do not inherit the value set here

Facts:
- `docker compose up` for PostgreSQL runs at every start, also when the container already runs, because only `up` recreates a container whose settings changed in compose.yaml; a container that does not become healthy ends the script with 1
- uvicorn with several workers exits 0 even when their startup failed, so the backend's 0 counts as a failure too
- Development leaves its PostgreSQL container running on exit because previews and app slots use it; production stops it only when it was not running before this start
- Production does not default the owner of adopted terminal sessions: without GIGACHAD_SESSION_OWNER_LOGIN nothing is adopted there
- Both profiles install the root workspace before the C4 service starts, only when node_modules is missing or older than its manifests or bun.lock
- An src/c4/node_modules that npm installed is deleted first, recognised by its .package-lock.json: Node would take its packages before the root's
- PATH is extended with mise, ~/.local/bin and linuxbrew because units started at boot lack them and the backend runs the factory's command line
- The development reloader watches only src/backend and src/lib, and allows 1 s for shutdown because open websockets would hold a reload
- The background install is not stopped with the other children: it ends by itself long before the script does, so its pid could belong to another process by then

## Directory

- [`.`](../module-map.md)
