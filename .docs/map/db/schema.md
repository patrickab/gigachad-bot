# `db/schema`

The PostgreSQL schema of the app's database, as numbered SQL steps that build on one another.

The database holds what users store (documents, files, settings, share links) and what the backend records about agent threads, their scheduled prompts and workspace reviews, questions to the owner, usage costs and the owner's Claude accounts. It also holds what the user's machines need to keep each other in step: when a setting or login last changed, and copies of the other machines' usage records. The backend brings the schema up to date when it starts.

Later steps change, replace or drop what earlier ones made, so a single file does not show the current state: some tables and columns created here no longer exist. When the backend writes a user's documents, assets or list of vault folders, it adds a row to a change log in the same transaction; settings, share links and refreshed derived data get none. The number a row gets when it is inserted is provisional: when the write commits, a trigger gives it the final one, so a user's changes are numbered in the order they become visible. The same trigger announces the row as a notification with metadata only, from which the user's other devices learn what to fetch; a row superseded within its own transaction is not announced. Most tables about agent threads hang off one row that names the thread's owner, and are deleted with it.

## Boundaries

- Most agent thread tables are written only by the one backend library their step names

## Where to change

- Add a field to the change notification: a new step restates the whole function now in force: `db/schema/0039_change_commit_order.sql`
- Allow a new kind of stored asset: a new step repeats the full list of kinds: `db/schema/0003_sandbox_asset_kind.sql`
- Make another kind of resource shareable by link: `db/schema/0020_share_links.sql`, `db/schema/0021_share_links_derived_access.sql`
- Store something new about an agent thread, tied to its owner row: `db/schema/0022_agent_threads.sql`
- Store something new about how an agent thread is configured: `db/schema/0031_thread_configs.sql`, `db/schema/0046_thread_agents.sql`
- Store something new about the workspace a thread works in or its reviews: `db/schema/0032_thread_workspaces.sql`, `db/schema/0051_workspace_reviews.sql`

## Parent

- [`db/`](../db.md)

## Contents

| Name                                                                                                 | Description |
| ---------------------------------------------------------------------------------------------------- | --- |
| [`0001_postgres_storage.sql`](schema/0001_postgres_storage.sql.md)                                   | Creates the base tables: users, devices, documents, binary assets, vault folders and the change log. |
| [`0002_change_notify.sql`](schema/0002_change_notify.sql.md)                                         | Announces every new change-log row over PostgreSQL notifications, so devices sync without polling. |
| [`0003_sandbox_asset_kind.sql`](schema/0003_sandbox_asset_kind.sql.md)                               | Allows files produced by the code sandbox to be stored as assets. |
| [`0004_canvas_mutation_log.sql`](schema/0004_canvas_mutation_log.sql.md)                             | Adds the ordered log of single canvas edits that lets several devices draw on one canvas together. |
| [`0005_canvas_shares.sql`](schema/0005_canvas_shares.sql.md)                                         | Superseded table for edit links to single canvases; share links replaced it. |
| [`0007_model_reasoning_levels.sql`](schema/0007_model_reasoning_levels.sql.md)                       | Superseded table that cached which reasoning levels each model offers; a later step drops it. |
| [`0008_project_rename_events.sql`](schema/0008_project_rename_events.sql.md)                         | Superseded step that let project renames be written to the change log; the next step takes it back. |
| [`0009_drop_project_rename_events.sql`](schema/0009_drop_project_rename_events.sql.md)               | Removes project renames from the change log again and restores its three allowed resource kinds. |
| [`0010_memory_topics.sql`](schema/0010_memory_topics.sql.md)                                         | Rewrites stored memory files from `category` to `topic`: file names and JSON fields. |
| [`0011_document_meta_and_hash.sql`](schema/0011_document_meta_and_hash.sql.md)                       | Stores derived data beside documents, a content hash and chat tree details, so frequent reads stay cheap. |
| [`0013_prune_superseded_changes.sql`](schema/0013_prune_superseded_changes.sql.md)                   | Trims the change log to the latest entry per resource and adds the index that keeps it trimmed. |
| [`0014_change_moved_to.sql`](schema/0014_change_moved_to.sql.md)                                     | Records where a renamed resource went, so devices that show the old name follow it. |
| [`0015_change_operation.sql`](schema/0015_change_operation.sql.md)                                   | Adds the kind of operation to change notifications, so devices can tell a deletion from an edit. |
| [`0016_drop_model_reasoning_levels.sql`](schema/0016_drop_model_reasoning_levels.sql.md)             | Drops the stored cache of model reasoning levels. |
| [`0017_factory_tasks.sql`](schema/0017_factory_tasks.sql.md)                                         | Creates the first tables for the agent factory's repositories and tasks, which no code reads any more. |
| [`0018_repositories.sql`](schema/0018_repositories.sql.md)                                           | Creates the cached list of code folders on the host in which an agent session can start. |
| [`0019_user_animated_background.sql`](schema/0019_user_animated_background.sql.md)                   | Superseded column for one user preference, the animated background; general user settings replaced it. |
| [`0020_factory_rows_migrated.sql`](schema/0020_factory_rows_migrated.sql.md)                         | Marks which old factory rows have moved from the database into the factory's own store. |
| [`0020_share_links.sql`](schema/0020_share_links.sql.md)                                             | Creates revocable links that give whoever holds the secret access to one document or asset. |
| [`0021_share_links_derived_access.sql`](schema/0021_share_links_derived_access.sql.md)               | Stops storing whether a share link allows viewing or editing; the kind of resource decides it. |
| [`0022_agent_threads.sql`](schema/0022_agent_threads.sql.md)                                         | Records which user owns each agent thread, which the engine that runs the threads does not know. |
| [`0022_decision_asks.sql`](schema/0022_decision_asks.sql.md)                                         | Stores questions agents put to the owner, decisions they took for the owner, and the owner's overrules. |
| [`0023_imported_threads.sql`](schema/0023_imported_threads.sql.md)                                   | Records which agent threads were imported from old Pi or OMP session files, and whether they can go on. |
| [`0023_thread_secret_requests.sql`](schema/0023_thread_secret_requests.sql.md)                       | Stores the secrets an agent thread asked the user for, as password-manager references, never as values. |
| [`0024_thread_secret_values.sql`](schema/0024_thread_secret_values.sql.md)                           | Lets the user answer an agent's secret request with a typed value, of which only the fact is recorded. |
| [`0025_thread_ui_parts.sql`](schema/0025_thread_ui_parts.sql.md)                                     | Stores output of agent threads that is shown to people beside the conversation, such as long tool output. |
| [`0026_thread_side_questions.sql`](schema/0026_thread_side_questions.sql.md)                         | Marks the hidden threads behind side questions, which a user asks beside a running agent thread (/btw). |
| [`0027_thread_tool_status.sql`](schema/0027_thread_tool_status.sql.md)                               | Stores the status lines tool servers show on an agent thread, only the latest text of each. |
| [`0027_user_settings.sql`](schema/0027_user_settings.sql.md)                                         | Gives each user one flexible settings record that holds only what the user changed. |
| [`0028_thread_factory_sessions.sql`](schema/0028_thread_factory_sessions.sql.md)                     | Marks threads imported from the factory's own agents, kept for later analysis and hidden from the lists. |
| [`0029_usage_records.sql`](schema/0029_usage_records.sql.md)                                         | Stores token and cost usage of the coding agents on the host, as the data behind the usage dashboard. |
| [`0030_imported_threads_synced.sql`](schema/0030_imported_threads_synced.sql.md)                     | Records how far an imported agent thread has caught up with its original session file. |
| [`0031_thread_configs.sql`](schema/0031_thread_configs.sql.md)                                       | Stores each agent thread's role and the settings in which it deviates from the defaults. |
| [`0032_thread_workspaces.sql`](schema/0032_thread_workspaces.sql.md)                                 | Links each agent thread to the factory workspace (a branch in its own worktree) it works in. |
| [`0033_adopted_threads.sql`](schema/0033_adopted_threads.sql.md)                                     | Marks agent threads that had no owner in the engine and were given to the host's owner login. |
| [`0034_thread_workspace_follow_ups.sql`](schema/0034_thread_workspace_follow_ups.sql.md)             | Stores what the backend still has to do by itself after a review or merge of a thread's workspace was asked for. |
| [`0035_thread_workspace_continuation.sql`](schema/0035_thread_workspace_continuation.sql.md)         | Remembers that a thread moved to a fresh workspace and its agent has not been told yet. |
| [`0036_thread_workspace_review_rounds.sql`](schema/0036_thread_workspace_review_rounds.sql.md)       | Counts the reviews an agent started on its own, so a review and fix loop always returns to the user. |
| [`0037_thread_workspace_merge_call_off.sql`](schema/0037_thread_workspace_merge_call_off.sql.md)     | Unused column for a merge the user called off before the thread's agent was told of it. |
| [`0038_thread_workspace_worktree_request.sql`](schema/0038_thread_workspace_worktree_request.sql.md) | Database step that stores a read-only agent's pending request for a worktree of its own to make changes in. |
| [`0039_change_commit_order.sql`](schema/0039_change_commit_order.sql.md)                             | Number a user's changes in the order they become visible, so a device that reads on from the last `seq` it saw misses… |
| [`0040_removed_mounts.sql`](schema/0040_removed_mounts.sql.md)                                       | Folders the user unmounted, which listing threads must not mount again; mounting one by hand deletes its row. Apart… |
| [`0041_canvas_mutation_retention.sql`](schema/0041_canvas_mutation_retention.sql.md)                 | Schema step that marks which rows of the canvas edit log may be pruned later. |
| [`0041_setting_changes.sql`](schema/0041_setting_changes.sql.md)                                     | When each synced setting last changed, for the exchange between the user's hosts (`lib/settings_sync.py`, the only… |
| [`0042_usage_hosts.sql`](schema/0042_usage_hosts.sql.md)                                             | Usage of every host of the network: each host keeps a copy of the others' records (`lib/usage_sync.py`), so a request… |
| [`0043_login_changes.sql`](schema/0043_login_changes.sql.md)                                         | When each synced Pi login of this machine last changed (`lib/login_sync.py`): the newest wins on every host. digest: of… |
| [`0044_usage_daily_host.sql`](schema/0044_usage_daily_host.sql.md)                                   | Schema step that records on which host each daily usage sum was used. |
| [`0045_login_choices.sql`](schema/0045_login_choices.sql.md)                                         | When the owner last switched the Claude account Pi uses (`lib/login_sync.py`), NULL when never: the latest switch… |
| [`0045_scheduled_tasks.sql`](schema/0045_scheduled_tasks.sql.md)                                     | Prompts the backend sends to agent threads on a schedule (lib.threads.scheduled_tasks), and their runs… |
| [`0046_thread_agents.sql`](schema/0046_thread_agents.sql.md)                                         | The agent a thread runs as on top of its role (contract thread-agents), fixed when the thread starts: `{"id",… |
| [`0047_thread_workspace_told_reading.sql`](schema/0047_thread_workspace_told_reading.sql.md)         | What a thread's agent was last told of reading the main checkout (contract reading-session): the workspace and how its… |
| [`0048_thread_spares.sql`](schema/0048_thread_spares.sql.md)                                         | Threads prepared ahead of use, so that a new one starts at once. Written only by `lib/threads/spare_threads.py` and… |
| [`0049_thread_spare_start.sql`](schema/0049_thread_spare_start.sql.md)                               | What a ready spare's process was started with (`lib/threads/spare_threads.py`): a claim compares it with now. |
| [`0050_scheduled_tasks_biweekly.sql`](schema/0050_scheduled_tasks_biweekly.sql.md)                   | A weekly cron schedule that skips every other week (`lib/threads/scheduled_tasks.py`), which cron itself cannot say. |
| [`0051_workspace_reviews.sql`](schema/0051_workspace_reviews.sql.md)                                 | Every review of a workspace with what its agent made of the findings (contract workspace-reviews): the factory keeps… |
| [`0052_claude_api_keys.sql`](schema/0052_claude_api_keys.sql.md)                                     | API keys of the owner's Claude accounts, whose credits pay once every subscription is used up, and what they paid for.… |
| [`0053_claude_limit_finding.sql`](schema/0053_claude_limit_finding.sql.md)                           | ? |
| [`0054_claude_switching_host.sql`](schema/0054_claude_switching_host.sql.md)                         | Whether this host may switch the Claude accounts, as its last look found: if not, a refused call asks the other hosts. |
| [`0055_workspace_review_failure.sql`](schema/0055_workspace_review_failure.sql.md)                   | Why a review failed, so that nothing was judged (contract review-findings): such a round has no verdict and no… |
| [`0056_workspace_review_translation.sql`](schema/0056_workspace_review_translation.sql.md)           | A review in plain language for the user (contract finding-translation). |
| [`0057_workspace_review_rulings.sql`](schema/0057_workspace_review_rulings.sql.md)                   | What became of a review's findings, by their ids (contract finding-answers). `findings` holds all that are open after… |
