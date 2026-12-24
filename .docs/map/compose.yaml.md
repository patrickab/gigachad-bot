# `compose.yaml`

Defines the PostgreSQL 17 container that holds the app's database, for development and production alike.

The backend launcher starts it before the backend and keeps the two profiles apart by running it under different Compose project names, which gives each its own container and data volume.

Consumes:
- POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_HOST and POSTGRES_PORT from the environment; a missing one stops Compose with an error

Provides:
- A `gigachad` database reachable on the given host address and port
- A health check that `up --wait` relies on to return only once PostgreSQL accepts connections

State:
- All database content lives in the named volume gigachad-postgres

Facts:
- A changed server setting does not reach a container that already runs: run-backend.sh calls `up` only when none is running, and development never stops its own
- The service name `postgres` is what run-backend.sh looks for to decide whether the container already runs
- max_connections is raised to 300, every other server setting is PostgreSQL's default; the parallel test runs the file gives as the reason have a container of their own, which factory/gates.sh starts
- The half-second probe during start keeps launches short: without it `up --wait` returns only at the next 5 s probe

## Directory

- [`.`](../module-map.md)
