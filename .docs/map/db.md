# `db`

Definition of the app's PostgreSQL database, which holds user content, settings and records about agent threads.

The backend applies the schema steps when it starts, so a database reaches the current state without a separate migration command. The exception is a database from before the base (the step that creates the whole schema) that lacks steps the base replaced: it is refused until the upgrade of an older commit has run on it. Steps after the base change what it made, so the current state follows from all of them together. The database also announces each change to user content that the backend records in the change log, from which a user's other devices learn what to fetch.

## Parent

- [`.`](../module-map.md)

## Contents

| Name                      | Description |
| ------------------------- | --- |
| [`schema/`](db/schema.md) | The app's PostgreSQL schema: a base step that creates every table, then numbered SQL steps that change it. |
