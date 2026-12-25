# `db`

Definition of the app's PostgreSQL database, which holds user content, settings and records about agent threads.

The backend applies the schema steps when it starts, so a database reaches the current state without a separate migration command. Later steps change or drop what earlier ones made: the current state of a table follows only from all steps together. The database also announces each change to user content that the backend records in the change log, from which a user's other devices learn what to fetch.

## Parent

- [`.`](../module-map.md)

## Contents

| Name                      | Description |
| ------------------------- | --- |
| [`schema/`](db/schema.md) | The PostgreSQL schema of the app's database, as numbered SQL steps that build on one another. |
