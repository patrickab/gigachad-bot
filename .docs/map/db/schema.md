# `db/schema`

?

## Parent

- [`db/`](../db.md)

## Contents

| Name                                                                                             | Description |
| ------------------------------------------------------------------------------------------------ | --- |
| [`0001_postgres_storage.sql`](schema/0001_postgres_storage.sql.md)                               | ? |
| [`0002_change_notify.sql`](schema/0002_change_notify.sql.md)                                     | Publish every committed change-log row so other devices learn about it without polling. The payload is metadata only:… |
| [`0003_sandbox_asset_kind.sql`](schema/0003_sandbox_asset_kind.sql.md)                           | Allow SandboxService to persist sandbox assets. |
| [`0004_canvas_mutation_log.sql`](schema/0004_canvas_mutation_log.sql.md)                         | Canvas snapshots remain in documents; this idempotent log orders fine-grained collaboration. A canvas's revision is its… |
| [`0005_canvas_shares.sql`](schema/0005_canvas_shares.sql.md)                                     | One revocable edit link per canvas. Only the SHA-256 of the link secret is stored; revoking deletes the row, and the… |
| [`0007_model_reasoning_levels.sql`](schema/0007_model_reasoning_levels.sql.md)                   | Last resolved reasoning levels per LiteLLM model id, served instantly while a live lookup (OMP registry, Ollama… |
| [`0008_project_rename_events.sql`](schema/0008_project_rename_events.sql.md)                     | ? |
| [`0009_drop_project_rename_events.sql`](schema/0009_drop_project_rename_events.sql.md)           | ? |
| [`0010_memory_topics.sql`](schema/0010_memory_topics.sql.md)                                     | Memory "category" becomes "topic": rename storage keys and JSON fields (description -> summary, category -> topic). |
| [`0011_document_meta_and_hash.sql`](schema/0011_document_meta_and_hash.sql.md)                   | Derived document data next to the content, so hot reads skip parsing or hashing it. Every change is additive: code that… |
| [`0013_prune_superseded_changes.sql`](schema/0013_prune_superseded_changes.sql.md)               | Sync replay sends only the latest change per resource, so every older row of the same (user, kind, key) is redundant.… |
| [`0014_change_moved_to.sql`](schema/0014_change_moved_to.sql.md)                                 | A renamed resource's vacated change row names the key it moved to, so devices showing the old key follow it. |
| [`0015_change_operation.sql`](schema/0015_change_operation.sql.md)                               | A change names its operation (write, move, delete), so devices can tell a deleted resource from a rewritten one. |
| [`0016_drop_model_reasoning_levels.sql`](schema/0016_drop_model_reasoning_levels.sql.md)         | Effort ladders come from the Pi gateway's `/v1/models`, cached in process, so no stored copy remains. |
| [`0017_factory_tasks.sql`](schema/0017_factory_tasks.sql.md)                                     | The agent factory on Pi sessions: the repos it serves with their settings, and its tasks. `repo` is the absolute path… |
| [`0018_repositories.sql`](schema/0018_repositories.sql.md)                                       | Where Pi sessions may start: the folders `pi_host.scan_repositories` finds under `~`, host-wide (no user). A cache of… |
| [`0019_user_animated_background.sql`](schema/0019_user_animated_background.sql.md)               | ? |
| [`0020_factory_rows_migrated.sql`](schema/0020_factory_rows_migrated.sql.md)                     | The factory's rows move into the factory core one by one (`lib/factory_migration.py`): `migrated_at` marks a row that… |
| [`0020_share_links.sql`](schema/0020_share_links.sql.md)                                         | Revocable links granting one stored resource of its owner to whoever holds the secret. Only the secret's SHA-256 is… |
| [`0021_share_links_derived_access.sql`](schema/0021_share_links_derived_access.sql.md)           | What a link allows follows from its resource (`lib.share_links.ShareTarget.access`), so it is not stored. |
| [`0022_agent_threads.sql`](schema/0022_agent_threads.sql.md)                                     | The one owner of each agent thread; the engine knows nothing of users. Written only by `lib/thread_owners.py`.… |
| [`0022_decision_asks.sql`](schema/0022_decision_asks.sql.md)                                     | Decision asks and "Decided for you" entries (`lib/decision_asks.py`), host-wide (no user) like `repositories`. An… |
| [`0023_imported_threads.sql`](schema/0023_imported_threads.sql.md)                               | Table of threads made from old Pi/OMP session files, continuable or read-only. |
| [`0023_thread_secret_requests.sql`](schema/0023_thread_secret_requests.sql.md)                   | Secrets an agent thread asked the user for; written only by `lib/thread_secrets.py`. Holds references (`bw://`,… |
| [`0024_thread_secret_values.sql`](schema/0024_thread_secret_values.sql.md)                       | A secret request may be answered with a literal value: pi-host holds that value in memory, the row records only that it… |
| [`0025_thread_ui_parts.sql`](schema/0025_thread_ui_parts.sql.md)                                 | Long tool output for people, never model context: pi-host's UI-only parts of agent threads, written only by… |
| [`0026_thread_side_questions.sql`](schema/0026_thread_side_questions.sql.md)                     | The Pi tab's /btw side questions: each is a hidden fork of a thread (contract thread-tab-parts, "Side-question… |
| [`0027_thread_tool_status.sql`](schema/0027_thread_tool_status.sql.md)                           | Status lines tool servers set on agent threads (pi-host's tool-server `status` items), written only by… |
| [`0027_user_settings.sql`](schema/0027_user_settings.sql.md)                                     | Per-user settings (`lib/user_settings.py`): only the settings the user changed, keyed by setting name; the frontend… |
| [`0028_thread_factory_sessions.sql`](schema/0028_thread_factory_sessions.sql.md)                 | Table of factory agent sessions imported as hidden engine threads (t3 import sweep). |
| [`0029_usage_records.sql`](schema/0029_usage_records.sql.md)                                     | Token and cost usage read from every harness's session files (Pi, OMP, Claude Code, Codex): the usage dashboard's data.… |
| [`0030_imported_threads_synced.sql`](schema/0030_imported_threads_synced.sql.md)                 | Adds synced_last_entry to imported_threads: how far an engine copy follows its original file. |
| [`0031_thread_configs.sql`](schema/0031_thread_configs.sql.md)                                   | Each agent thread's configuration record (contract thread-config): its role name and its deviations from the places'… |
| [`0032_thread_workspaces.sql`](schema/0032_thread_workspaces.sql.md)                             | The factory workspace each agent thread works in (contract thread-workspaces). Written only by… |
| [`0033_adopted_threads.sql`](schema/0033_adopted_threads.sql.md)                                 | Table of Pi-engine sessions adopted as threads of the owner login. |
| [`0034_thread_workspace_follow_ups.sql`](schema/0034_thread_workspace_follow_ups.sql.md)         | What the backend still does by itself after a click on Review (contract workspace-follow-ups), on the row of the thread… |
| [`0035_thread_workspace_continuation.sql`](schema/0035_thread_workspace_continuation.sql.md)     | True from the moment a thread whose work landed was moved to a fresh workspace until a message that says so reached its… |
| [`0036_thread_workspace_review_rounds.sql`](schema/0036_thread_workspace_review_rounds.sql.md)   | Reviews the thread's agent started since the user last had a say (contract workspace-follow-ups): the backend refuses… |
| [`0037_thread_workspace_merge_call_off.sql`](schema/0037_thread_workspace_merge_call_off.sql.md) | True from the moment a user's message called off a merge until a message that says so reached the thread's agent… |
