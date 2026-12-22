# `compose.yaml`

Docker Compose definition of the PostgreSQL 17 container behind the backend.

One `postgres` service whose host, port, user and password come from the environment run-backend.sh exports; project names `gigachad-dev` and `gigachad-prod` give each profile its own container and volume.

Consumes:
- POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_HOST, POSTGRES_PORT (all required)

Provides:
- postgres service with a healthcheck so `compose up --wait` returns when it is ready
- volume gigachad-postgres

## Directory

- [`.`](../module-map.md)
