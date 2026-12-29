# `db/schema`

The app's PostgreSQL schema: a base step that creates every table, then numbered SQL steps that change it.

The database holds what users store (documents, files, settings, share links) and what the backend records about agent threads, their scheduled prompts and workspace reviews, questions to the owner, usage costs and the owner's Claude accounts. It also holds what the user's machines need to keep each other in step: when a setting or login last changed, and copies of the other machines' usage records. The backend brings the schema up to date when it starts.

The first step, the base, creates every table of a new database. Later steps change that schema or rewrite stored data, so what a table looks like now follows from the base together with the later steps. An applied step is recorded with its checksum and an upgrade refuses one that was edited, the base included, so a change is a new numbered file. All pending steps apply together or not at all. A database from before the base goes on from it only when it has every step the base replaced; any other is refused unchanged, with the commit whose upgrade to run on it first. Some tables and a column are no longer used; the base keeps the factory's old tables because databases in use hold rows in them.

When the backend writes a user's documents, assets or list of vault folders, it adds a row to a change log in the same transaction; settings, share links and refreshed derived data get none. The number a row gets when it is inserted is provisional: when the write commits, a trigger gives it the final one, so a user's changes are numbered in the order they become visible. The same trigger announces the row as a notification with metadata only, from which the user's other devices learn what to fetch; a row superseded within its own transaction is not announced. Most tables about agent threads hang off one row that names the thread's owner, and are deleted with it.

## Boundaries

- The base's comments name, for most agent thread tables, the backend library module that writes them

## Where to change

- Change a table or its checks, such as the kinds of stored asset or what a link can share: add the next numbered step: `db/schema/0057_schema.sql`
- Add a field to the change notification: a new step restates the whole function that announces changes: `db/schema/0057_schema.sql`

## Parent

- [`db/`](../db.md)

## Contents

| Name                                                                                 | Description |
| ------------------------------------------------------------------------------------ | --- |
| [`0057_schema.sql`](schema/0057_schema.sql.md)                                       | The base of the schema: creates every table of a new database, grouped by what they serve. Only the steps numbered… |
| [`0058_follow_up_field_names.sql`](schema/0058_follow_up_field_names.sql.md)         | Pending follow-ups and worktree requests under the field names of their models in… |
| [`0059_model_default_keys.sql`](schema/0059_model_default_keys.sql.md)               | Drop the retired keys from the stored default models: the settings sync refuses a file that holds any but the current… |
| [`0060_drop_decision_asks.sql`](schema/0060_drop_decision_asks.sql.md)               | Nothing asks the owner through `decision_asks` anymore. A table that still holds questions stays, so none is lost. |
| [`0061_drop_decided_entries.sql`](schema/0061_drop_decided_entries.sql.md)           | Agents no longer record decisions through `decided_entries`. A table that still holds some stays, so none is lost. |
| [`0062_drop_unused_factory_parts.sql`](schema/0062_drop_unused_factory_parts.sql.md) | The factory keeps its repositories and tasks itself. A table that still holds rows stays, so none is lost. |
