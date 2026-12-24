# `scripts/setup-postgres.sh`

Sets up the local development database: creates its password if needed and starts PostgreSQL in Docker.
Entry: Command `scripts/setup-postgres.sh`

`run.sh` runs it when no development password is set, and it can be run by hand; it does not start the application servers.

Consumes:
- `POSTGRES_PASSWORD_DEV` from `~/.secrets`, else from the environment
- Docker and the repository's compose file, under project name `gigachad-dev`

Provides:
- PostgreSQL at `127.0.0.1:5432` with database `gigachad`, checked by a login from inside the container
- A password not yet in `~/.secrets` saved there, with mode 600

Invariants:
- Docker's volumes are listed before the password is written, so a Docker that does not answer leaves the secrets file untouched; a failure to start the container comes after the write

Facts:
- Asks before generating a password; any answer but yes ends with exit code 0 and no changes
- Refuses to generate a password when a development volume already exists, since the old password would be needed

## Directory

- [`scripts/`](../scripts.md)
