# `run-backend.sh`

Starts the backend (development or --prod) with PostgreSQL, C4 and Jupyter services; any one ending stops the rest.

Decides worker count and which background jobs run: production uvicorn runs `${GIGACHAD_UVICORN_WORKERS:-2}` workers with the session sweep off; development runs one uvicorn process with `--reload` and the sweep on.

Consumes:
- deploy/lib.sh
- deploy/load-env.sh

Provides:
- Environment for the backend: GIGACHAD_ENV, GIGACHAD_DEV_USER, GIGACHAD_SESSION_SWEEP, GIGACHAD_SESSION_OWNER_LOGIN

Invariants:
- Production exports GIGACHAD_ENV=production and GIGACHAD_SESSION_SWEEP=0 whatever is inherited (lines 119-126)
- Development exports GIGACHAD_ENV=development, GIGACHAD_DEV_USER=$(whoami), GIGACHAD_SESSION_SWEEP=1

Facts:
- Production backend port 8002, development 8001
- Development reload watches only src/backend and src/lib

## Directory

- [`.`](../module-map.md)
