# `db/schema`

The app's PostgreSQL schema: a base step, then numbered SQL steps that add tables and change them.

The database holds what users store (documents, files, settings, share links) and what the backend records about agent threads, their scheduled prompts and workspace reviews, usage costs and the owner's Claude accounts. It also holds which entries of the owner's password managers agents may use, as references and never as the secrets themselves, and what the user's machines need to keep each other in step: when a setting or login last changed, and copies of the other machines' usage records. The backend brings the schema up to date when it starts.

The first step, the base, creates the schema a new database starts from. Later steps add tables and columns, change that schema or rewrite stored data, so what the database looks like now follows from the base together with the later steps. An applied step is recorded with its checksum and an upgrade refuses one that was edited, the base included, so a change is a new numbered file. All pending steps apply together or not at all. A database from before the base goes on from it only when it has every step the base replaced; any other is refused unchanged, with the commit whose upgrade to run on it first. The tables for questions to the owner, recorded decisions and the factory's repositories and tasks are no longer used: later steps drop such a table only where it holds no rows, so no data is lost (0060_drop_decision_asks.sql, 0061_drop_decided_entries.sql, 0062_drop_unused_factory_parts.sql). The tables of a session's reports, open decisions and topics (0063_thread_log_entries.sql, 0067_thread_topics.sql) are still created, though no code in `src/` reads or writes them.

When the backend writes a user's documents, assets, list of vault folders or settings, it adds a row to a change log in the same transaction; share links and refreshed derived data get none. The number a row gets when it is inserted is provisional: when the write commits, a trigger gives it the final one, so a user's changes are numbered in the order they become visible. The same trigger announces the row as a notification with metadata only, from which the user's other devices learn what to fetch; a row superseded within its own transaction is not announced. Most tables about agent threads hang off one row that names the thread's owner, and are deleted with it.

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
| [`0057_schema.sql`](schema/0057_schema.sql.md)                                       | The base of the database schema: creates every table of a new database, grouped by what they serve. |
| [`0058_follow_up_field_names.sql`](schema/0058_follow_up_field_names.sql.md)         | Schema step that renames the fields of threads' stored pending follow-ups and worktree requests. |
| [`0059_model_default_keys.sql`](schema/0059_model_default_keys.sql.md)               | Schema step that removes retired keys from each user's stored default models. |
| [`0060_drop_decision_asks.sql`](schema/0060_drop_decision_asks.sql.md)               | Schema step that drops the unused table of agents' questions to the owner, if it holds none. |
| [`0061_drop_decided_entries.sql`](schema/0061_drop_decided_entries.sql.md)           | Schema step that drops the unused table of decisions agents took for the owner, if it holds none. |
| [`0062_drop_unused_factory_parts.sql`](schema/0062_drop_unused_factory_parts.sql.md) | Schema step that removes unused factory tables, if empty, and database columns nothing reads or writes. |
| [`0063_thread_log_entries.sql`](schema/0063_thread_log_entries.sql.md)               | What a session's agent told the user about its work, one row per report; the newest row heads the session's briefing.… |
| [`0064_claude_account_limits.sql`](schema/0064_claude_account_limits.sql.md)         | What the limit watch learned of each Claude account while Pi used it: Anthropic tells only the quota of the account in… |
| [`0065_thread_limit_waits.sql`](schema/0065_thread_limit_waits.sql.md)               | Threads whose last turn failed on a used-up usage limit and that go on by themselves once there is quota again. Written… |
| [`0066_child_sessions.sql`](schema/0066_child_sessions.sql.md)                       | Sessions an agent session started to work for it. Written only by `threads/child_sessions.py`. |
| [`0067_thread_topics.sql`](schema/0067_thread_topics.sql.md)                         | The history of a session in topics: what the user reads of it once they have seen the reports. The agent rewrites a… |
| [`0068_stuck_follow_up_told.sql`](schema/0068_stuck_follow_up_told.sql.md)           | The follow-up or worktree request, as it was stored, whose repeated failure the user was told of; NULL once a step… |
| [`0069_canvas_diagrams.sql`](schema/0069_canvas_diagrams.sql.md)                     | Canvases hold diagram shapes and the connections between them. |
| [`0069_vault_access.sql`](schema/0069_vault_access.sql.md)                           | What agents may use from the owner's password managers: only references (`bw://`, `op://`), never a secret itself.… |
| [`0070_thread_read_at.sql`](schema/0070_thread_read_at.sql.md)                       | When the owner last read the thread: one that changed since is unread, and the inbox keeps a read one for 8 hours from… |
| [`0071_setting_changes_sync.sql`](schema/0071_setting_changes_sync.sql.md)           | The change log also names the user settings that changed, so that open pages read them again. Only widens what is… |
| [`0072_failed_merge_plan.sql`](schema/0072_failed_merge_plan.sql.md)                 | The turn the agent planned for after a merge that failed (`wake_notes` and `wakes_in_new_worktree` of its `follow_up`),… |

## Entry points

- [`db/schema/0057_schema.sql`](schema/0057_schema.sql.md) — Database schema
