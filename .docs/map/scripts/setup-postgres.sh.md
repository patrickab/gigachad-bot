# `scripts/setup-postgres.sh`

Sets up the local development database: creates its password if needed and starts PostgreSQL in Docker.
Entry: Command `scripts/setup-postgres.sh`

Run once before the app's first start; it does not start the application servers.

Consumes:
- `POSTGRES_PASSWORD_DEV` from `~/.secrets`, else from the environment
- Docker and the repository's compose file, under project name `gigachad-dev`

Provides:
- PostgreSQL at the development address of deploy/addresses.json with database `gigachad`, checked by a login with the password
- The password saved in `~/.secrets` with mode 600

Invariants:
- Docker is queried before the password is written, so a Docker failure leaves the secrets file untouched

Facts:
- Asks before generating a password; any answer but yes ends with exit code 0 and no changes
- Refuses to generate a password when a development volume already exists, since the old password would be needed

## Directory

- [`scripts/`](../scripts.md)
