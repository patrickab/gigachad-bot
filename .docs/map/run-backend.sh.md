# `run-backend.sh`

Starts the backend (development or --prod) with PostgreSQL, C4 and Jupyter services; any one ending stops the rest.

Decides worker count and the backend's environment: production runs `${GIGACHAD_UVICORN_WORKERS:-2}` uvicorn workers, development one process with `--reload`. The session sweep runs in both profiles and adopts; the owner login decides whose threads adopted sessions become.

Consumes:
- deploy/lib.sh
- deploy/load-env.sh

Provides:
- Environment for the backend: GIGACHAD_ENV, GIGACHAD_DEV_USER, GIGACHAD_SESSION_OWNER_LOGIN (development), GIGACHAD_PREVIEW_DATABASE_URL (production)

Invariants:
- Production exports GIGACHAD_ENV=production whatever is inherited
- Development exports GIGACHAD_ENV=development and GIGACHAD_DEV_USER=$(whoami)
- GIGACHAD_SESSION_OWNER_LOGIN defaults to the dev user in development only; production passes an inherited value through and never defaults it, so without it nothing is adopted there
- Production always sets GIGACHAD_PREVIEW_DATABASE_URL to the development database, without POSTGRES_PASSWORD_DEV as a URL without password, so previews never fall back to production's server

Facts:
- Production backend port 8002, development 8001
- Development reload watches only src/backend and src/lib

## Directory

- [`.`](../module-map.md)
