# `run-backend.sh`

Starts the backend (development or --prod) with PostgreSQL, C4 and Jupyter services; any one ending stops the rest.

Decides worker count and the session sweep's environment: production runs `${GIGACHAD_UVICORN_WORKERS:-2}` uvicorn workers, development one process with `--reload`. The sweep runs in both profiles; GIGACHAD_SESSION_SWEEP only governs imports, and the owner login decides whose threads imported and adopted sessions become.

Consumes:
- deploy/lib.sh
- deploy/load-env.sh

Provides:
- Environment for the backend: GIGACHAD_ENV, GIGACHAD_DEV_USER, GIGACHAD_SESSION_SWEEP, GIGACHAD_SESSION_OWNER_LOGIN (development)

Invariants:
- Production exports GIGACHAD_ENV=production and GIGACHAD_SESSION_SWEEP=0 whatever is inherited, so imports never run there
- Development exports GIGACHAD_ENV=development, GIGACHAD_DEV_USER=$(whoami), GIGACHAD_SESSION_SWEEP=1
- GIGACHAD_SESSION_OWNER_LOGIN defaults to the dev user in development only; production passes an inherited value through and never defaults it, so without it nothing is adopted there

Facts:
- Production backend port 8002, development 8001
- Development reload watches only src/backend and src/lib

## Directory

- [`.`](../module-map.md)
