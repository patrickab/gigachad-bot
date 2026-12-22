# Module map

?

## Tree

```text
.
├── .agents/                                      ?
│   └── place.md                                  ?
├── .factory/                                     ?
│   ├── .gitignore                                ?
│   └── agents/                                   ?
│       ├── coder.md                              ?
│       └── reviewer.md                           ?
├── .githooks/                                    ?
│   └── pre-commit                                Refuses a commit that leaves the frontend's API types (src/frontend/lib/client/generated/openapi.ts) behind the…
├── .github/                                      ?
│   ├── dependabot.yml                            .github/dependabot.yml Every update PR is a supply-chain change: review the lockfile diff before merging. The 7-day…
│   └── workflows/                                ?
│       └── desktop.yml                           Builds the Linux desktop app (src/desktop, Tauri 2) as a signed AppImage and publishes it to the one rolling release…
├── .gitignore                                    ?
├── .gitmodules                                   ?
├── .python-version                               ?
├── .repomixignore                                Committed files that carry no context for a repomix pack. Gitignored files are skipped already.
├── .vscode/                                      ?
│   └── launch.json                               ?
├── AGENTS.md                                     ?
├── CONTEXT.md                                    ?
├── DECISIONS.md                                  ?
├── LICENSE                                       ?
├── LICENSE-EXCEPTION                             ?
├── PRODUCT.md                                    ?
├── README.md                                     ?
├── bun.lock                                      ?
├── bunfig.toml                                   ?
├── compose.yaml                                  Docker Compose definition of the PostgreSQL 17 container behind the backend.
├── db/                                           ?
│   └── schema/                                   ?
│       ├── 0001_postgres_storage.sql             ?
│       ├── 0002_change_notify.sql                Publish every committed change-log row so other devices learn about it without polling. The payload is metadata only:…
│       ├── 0003_sandbox_asset_kind.sql           Allow SandboxService to persist sandbox assets.
│       ├── 0004_canvas_mutation_log.sql          Canvas snapshots remain in documents; this idempotent log orders fine-grained collaboration. A canvas's revision is its…
│       ├── 0005_canvas_shares.sql                One revocable edit link per canvas. Only the SHA-256 of the link secret is stored; revoking deletes the row, and the…
│       ├── 0007_model_reasoning_levels.sql       Last resolved reasoning levels per LiteLLM model id, served instantly while a live lookup (OMP registry, Ollama…
│       ├── 0008_project_rename_events.sql        ?
│       ├── 0009_drop_project_rename_events.sql   ?
│       ├── 0010_memory_topics.sql                Memory "category" becomes "topic": rename storage keys and JSON fields (description -> summary, category -> topic).
│       ├── 0011_document_meta_and_hash.sql       Derived document data next to the content, so hot reads skip parsing or hashing it. Every change is additive: code that…
│       ├── 0013_prune_superseded_changes.sql     Sync replay sends only the latest change per resource, so every older row of the same (user, kind, key) is redundant.…
│       ├── 0014_change_moved_to.sql              A renamed resource's vacated change row names the key it moved to, so devices showing the old key follow it.
│       ├── 0015_change_operation.sql             A change names its operation (write, move, delete), so devices can tell a deleted resource from a rewritten one.
│       ├── 0016_drop_model_reasoning_levels.sql  Effort ladders come from the Pi gateway's `/v1/models`, cached in process, so no stored copy remains.
│       ├── 0017_factory_tasks.sql                The agent factory on Pi sessions: the repos it serves with their settings, and its tasks. `repo` is the absolute path…
│       ├── 0018_repositories.sql                 Where Pi sessions may start: the folders `pi_host.scan_repositories` finds under `~`, host-wide (no user). A cache of…
│       ├── 0019_user_animated_background.sql     ?
│       ├── 0020_factory_rows_migrated.sql        The factory's rows move into the factory core one by one (`lib/factory_migration.py`): `migrated_at` marks a row that…
│       ├── 0020_share_links.sql                  Revocable links granting one stored resource of its owner to whoever holds the secret. Only the secret's SHA-256 is…
│       ├── 0021_share_links_derived_access.sql   What a link allows follows from its resource (`lib.share_links.ShareTarget.access`), so it is not stored.
│       ├── 0022_agent_threads.sql                The one owner of each agent thread; the engine knows nothing of users. Written only by `lib/thread_owners.py`.…
│       ├── 0022_decision_asks.sql                Decision asks and "Decided for you" entries (`lib/decision_asks.py`), host-wide (no user) like `repositories`. An…
│       ├── 0023_imported_threads.sql             Threads made from old Pi and OMP session files (contract imported-threads). Written only by `lib/thread_imports.py`.…
│       ├── 0023_thread_secret_requests.sql       Secrets an agent thread asked the user for; written only by `lib/thread_secrets.py`. Holds references (`bw://`,…
│       ├── 0024_thread_secret_values.sql         A secret request may be answered with a literal value: pi-host holds that value in memory, the row records only that it…
│       ├── 0025_thread_ui_parts.sql              Long tool output for people, never model context: pi-host's UI-only parts of agent threads, written only by…
│       ├── 0026_thread_side_questions.sql        The Pi tab's /btw side questions: each is a hidden fork of a thread (contract thread-tab-parts, "Side-question…
│       ├── 0027_thread_tool_status.sql           Status lines tool servers set on agent threads (pi-host's tool-server `status` items), written only by…
│       ├── 0027_user_settings.sql                Per-user settings (`lib/user_settings.py`): only the settings the user changed, keyed by setting name; the frontend…
│       ├── 0028_thread_factory_sessions.sql      Factory agent sessions (coder, scout, reviewer, …) imported as engine threads: kept for later analysis, hidden from…
│       ├── 0029_usage_records.sql                Token and cost usage read from every harness's session files (Pi, OMP, Claude Code, Codex): the usage dashboard's data.…
│       ├── 0030_imported_threads_synced.sql      How far a continuable import's engine copy follows its original file. Written only by `lib/thread_imports.py`.…
│       ├── 0031_thread_configs.sql               Each agent thread's configuration record (contract thread-config): its role name and its deviations from the places'…
│       ├── 0032_thread_workspaces.sql            The factory workspace each agent thread works in (contract thread-workspaces). Written only by…
│       └── 0033_adopted_threads.sql              Sessions the Pi engine listed that no user owned, made threads of the owner login. Written only by…
├── deploy/                                       ?
│   ├── backup-learnharness.sh                    Backs up learn mode's LearnHarness data, or restores one backup into an empty home.
│   ├── gigachad-bot-learnharness-backup.service  ?
│   ├── gigachad-bot-learnharness-backup.timer    ?
│   ├── gigachad-bot-learnharness-gate.service    ?
│   ├── gigachad-bot-learnharness.service         ?
│   ├── gigachad-bot-pi-engine.service            systemd user unit for the keeper of harness-bridge's Pi engine service.
│   ├── gigachad-bot-pi-host.service              systemd user unit running production pi-host on port 8301.
│   ├── gigachad-bot-preview-gate.service         ?
│   ├── gigachad-bot-t3-engine.service            systemd user unit for the t3 engine, shared by development and production.
│   ├── gigachad-bot.service                      ?
│   ├── install-systemd-service.sh                Install the user services from a production worktree. It never starts them, retired ones it stops and removes.
│   ├── lib.sh                                    Shared helpers for the launcher scripts. Source it, do not run it.
│   ├── load-env.sh                               Sourced by launchers to load the gigachad env file into the shell without overriding inherited variables.
│   ├── run-production-learnharness.sh            Production learn mode, picked by the argument:
│   ├── run-production-pi-host.sh                 Production pi-host (run-pi-host.sh): the completion gateway, usage service and engine bridge of the production backend,…
│   └── tailscale-serve.sh                        Configures Tailnet-only HTTPS ingress; it never makes the backend public.
├── factory.yaml                                  What the agent factory needs to know about this repo: hooks, gates, protected paths and the preview. Per-repo settings…
├── factory/                                      ?
│   ├── gates.sh                                  The test pipeline: one entry for local runs, the factory's gates (factory.yaml) and checks before a redeploy.
│   └── preview.sh                                The factory's review preview of a task (factory.yaml `review_preview`, contract review-preview).
├── learnharness-overlay/                         ?
│   ├── embed/                                    ?
│   │   ├── bridge.tsx                            ?
│   │   ├── channel.ts                            ?
│   │   ├── chrome.tsx                            ?
│   │   ├── drive.ts                              ?
│   │   ├── freeze.ts                             ?
│   │   ├── mode.tsx                              ?
│   │   ├── model.tsx                             ?
│   │   ├── routes.ts                             ?
│   │   ├── session-picker.tsx                    ?
│   │   ├── settings.ts                           The Providers settings section stays hidden: provider keys live in gigachad-bot and reach LearnHarness through the…
│   │   └── theme.ts                              ?
│   ├── framing.ts                                ?
│   ├── next.config.ts                            ?
│   ├── overrides/                                ?
│   │   └── components/                           ?
│   │       ├── ai-elements/                      ?
│   │       │   └── message.tsx                   ?
│   │       ├── model-picker.tsx                  ?
│   │       ├── sidebar.tsx                       No "use client": the root layout, a server component, imports `AppShell` and `SidebarProvider` from here, and a client…
│   │       └── top-bar.tsx                       ?
│   ├── root.tsx                                  ?
│   ├── seams.patch                               ?
│   └── theme/                                    ?
│       ├── chrome.css                            Upstream's chrome while the shell drives the frame (`html.cf-shell-drive`): the shell's sidebar and learn tabs stand in…
│       ├── fonts.css                             gigachad-bot's faces over LearnHarness's, embedded only (`html.cf-embed`).
│       ├── index.ts                              Overlay theme, imported once by root.tsx.
│       ├── palette.css                           Role colours while embedded in gigachad-bot (`html.cf-embed`), the only place colours are chosen.
│       ├── prose.css                             gigachad-bot's markdown, code and chat look over LearnHarness's transcript, embedded only (`html.cf-embed`).
│       ├── radius.css                            gigachad-bot's corner radii over LearnHarness's ladder, embedded only (`html.cf-embed`).
│       ├── settings.css                          Every place LearnHarness takes a provider key or subscription, embedded or not: provider keys live in gigachad-bot and…
│       ├── tokens.css                            LearnHarness's colour tokens (`app/globals.css`, `:root` and `.dark`) expressed through the role colours in…
│       └── type.css                              gigachad-bot's type sizes over LearnHarness's ladder, embedded only (`html.cf-embed`).
├── package.json                                  ?
├── packages/                                     ?
│   ├── agent-factory/                            ?
│   │   ├── .docs/                                ?
│   │   │   ├── map/                              ?
│   │   │   │   ├── .gitignore.md                 ?
│   │   │   │   ├── AGENTS.md.md                  ?
│   │   │   │   ├── README.md.md                  ?
│   │   │   │   ├── VIEWS.md.md                   ?
│   │   │   │   ├── bun.lock.md                   ?
│   │   │   │   ├── bunfig.toml.md                ?
│   │   │   │   ├── defaults.yaml.md              ?
│   │   │   │   ├── factory.yaml.md               ?
│   │   │   │   ├── package.json.md               ?
│   │   │   │   ├── roles.md                      ?
│   │   │   │   ├── roles/                        ?
│   │   │   │   │   ├── architect.role.md.md      ?
│   │   │   │   │   ├── coder.role.md.md          ?
│   │   │   │   │   ├── committer.role.md.md      ?
│   │   │   │   │   ├── orchestrator.role.md.md   ?
│   │   │   │   │   ├── read-only-shell.md.md     ?
│   │   │   │   │   ├── reviewer.role.md.md       ?
│   │   │   │   │   └── scout.role.md.md          ?
│   │   │   │   ├── scripts.md                    ?
│   │   │   │   ├── scripts/                      ?
│   │   │   │   │   ├── answer-samples.ts.md      ?
│   │   │   │   │   ├── backfill-wave-tables.ts.md  ?
│   │   │   │   │   ├── changed-tests.ts.md       ?
│   │   │   │   │   ├── migrate-repo-settings.ts.md  ?
│   │   │   │   │   ├── tool-sizes.ts.md          ?
│   │   │   │   │   └── waves-list-sample.ts.md   ?
│   │   │   │   ├── src.md                        ?
│   │   │   │   ├── src/                          ?
│   │   │   │   │   ├── actions.md                ?
│   │   │   │   │   ├── actions/                  ?
│   │   │   │   │   │   ├── action.ts.md          ?
│   │   │   │   │   │   ├── actions-brainstorm.ts.md  ?
│   │   │   │   │   │   ├── actions-contexts.ts.md  ?
│   │   │   │   │   │   ├── actions-contracts.ts.md  ?
│   │   │   │   │   │   ├── actions-decisions.ts.md  ?
│   │   │   │   │   │   ├── actions-gates.ts.md   ?
│   │   │   │   │   │   ├── actions-grants.ts.md  ?
│   │   │   │   │   │   ├── actions-help.ts.md    ?
│   │   │   │   │   │   ├── actions-insights.ts.md  ?
│   │   │   │   │   │   ├── actions-map.ts.md     ?
│   │   │   │   │   │   ├── actions-notices.ts.md  ?
│   │   │   │   │   │   ├── actions-plans.ts.md   ?
│   │   │   │   │   │   ├── actions-release.ts.md  ?
│   │   │   │   │   │   ├── actions-scouts.ts.md  ?
│   │   │   │   │   │   ├── actions-settings.ts.md  ?
│   │   │   │   │   │   ├── actions-tasks.ts.md   ?
│   │   │   │   │   │   ├── actions-waves.ts.md   ?
│   │   │   │   │   │   ├── actions-workspaces.ts.md  ?
│   │   │   │   │   │   ├── factory-tool.ts.md    ?
│   │   │   │   │   │   └── namespaces.ts.md      ?
│   │   │   │   │   ├── agent-call.ts.md          ?
│   │   │   │   │   ├── agents.md                 ?
│   │   │   │   │   ├── agents/                   ?
│   │   │   │   │   │   ├── agent-contexts.ts.md  ?
│   │   │   │   │   │   ├── agent-roles.ts.md     ?
│   │   │   │   │   │   ├── agent-runs.ts.md      ?
│   │   │   │   │   │   ├── context-launcher.ts.md  ?
│   │   │   │   │   │   ├── context-map.ts.md     ?
│   │   │   │   │   │   ├── map-use.ts.md         ?
│   │   │   │   │   │   ├── metrics.ts.md         ?
│   │   │   │   │   │   ├── prompts.ts.md         ?
│   │   │   │   │   │   ├── role-child.ts.md      ?
│   │   │   │   │   │   ├── scout-runner.ts.md    ?
│   │   │   │   │   │   ├── scouts.ts.md          ?
│   │   │   │   │   │   ├── session-figures.ts.md  ?
│   │   │   │   │   │   ├── thread-transcript.ts.md  ?
│   │   │   │   │   │   ├── tool-server-runner.ts.md  ?
│   │   │   │   │   │   ├── tool-server.ts.md     ?
│   │   │   │   │   │   └── wave-flow.ts.md       ?
│   │   │   │   │   ├── answer-samples.ts.md      ?
│   │   │   │   │   ├── answer-shapes.json.md     ?
│   │   │   │   │   ├── answers.ts.md             ?
│   │   │   │   │   ├── base.md                   ?
│   │   │   │   │   ├── base/                     ?
│   │   │   │   │   │   ├── card.ts.md            ?
│   │   │   │   │   │   ├── config.ts.md          ?
│   │   │   │   │   │   ├── decision-ask.ts.md    ?
│   │   │   │   │   │   ├── dependency-checkouts.ts.md  ?
│   │   │   │   │   │   ├── draft.ts.md           ?
│   │   │   │   │   │   ├── engine.ts.md          ?
│   │   │   │   │   │   ├── factory.template.yaml.md  ?
│   │   │   │   │   │   ├── git.ts.md             ?
│   │   │   │   │   │   ├── job.ts.md             ?
│   │   │   │   │   │   ├── lock.ts.md            ?
│   │   │   │   │   │   ├── models.ts.md          ?
│   │   │   │   │   │   ├── run-facts.ts.md       ?
│   │   │   │   │   │   ├── run.ts.md             ?
│   │   │   │   │   │   ├── session-move.ts.md    ?
│   │   │   │   │   │   ├── settings.ts.md        ?
│   │   │   │   │   │   ├── spawn.ts.md           ?
│   │   │   │   │   │   ├── store-test-kit.ts.md  ?
│   │   │   │   │   │   ├── store.ts.md           ?
│   │   │   │   │   │   └── util.ts.md            ?
│   │   │   │   │   ├── cli.ts.md                 ?
│   │   │   │   │   ├── core.ts.md                ?
│   │   │   │   │   ├── notify.md                 ?
│   │   │   │   │   ├── notify/                   ?
│   │   │   │   │   │   ├── decisions.ts.md       ?
│   │   │   │   │   │   ├── notice-look.ts.md     ?
│   │   │   │   │   │   ├── notified.ts.md        ?
│   │   │   │   │   │   └── notify.ts.md          ?
│   │   │   │   │   ├── pi.md                     ?
│   │   │   │   │   ├── pi/                       ?
│   │   │   │   │   │   ├── agent-tools.ts.md     ?
│   │   │   │   │   │   ├── agent-values.ts.md    ?
│   │   │   │   │   │   ├── brainstorm-session.ts.md  ?
│   │   │   │   │   │   ├── cards-tui.ts.md       ?
│   │   │   │   │   │   ├── defaults-command.ts.md  ?
│   │   │   │   │   │   ├── factory-agent.ts.md   ?
│   │   │   │   │   │   ├── feedback-tool.ts.md   ?
│   │   │   │   │   │   ├── git-tool.ts.md        ?
│   │   │   │   │   │   ├── index.ts.md           ?
│   │   │   │   │   │   ├── map-tools.ts.md       ?
│   │   │   │   │   │   ├── notifier.ts.md        ?
│   │   │   │   │   │   ├── read-only-bash.ts.md  ?
│   │   │   │   │   │   ├── reviewer-tool.ts.md   ?
│   │   │   │   │   │   ├── scout-map-write.ts.md  ?
│   │   │   │   │   │   ├── scout-tool.ts.md      ?
│   │   │   │   │   │   ├── supervisor-session.ts.md  ?
│   │   │   │   │   │   ├── task-detail-tui.ts.md  ?
│   │   │   │   │   │   ├── task-session.ts.md    ?
│   │   │   │   │   │   ├── thread-supervisors.ts.md  ?
│   │   │   │   │   │   └── tool.ts.md            ?
│   │   │   │   │   ├── plan.md                   ?
│   │   │   │   │   ├── plan/                     ?
│   │   │   │   │   │   ├── architect-runner.ts.md  ?
│   │   │   │   │   │   ├── architect.ts.md       ?
│   │   │   │   │   │   ├── brainstorm-graph.ts.md  ?
│   │   │   │   │   │   ├── brainstorm.ts.md      ?
│   │   │   │   │   │   ├── feedback.ts.md        ?
│   │   │   │   │   │   ├── owner-notes.ts.md     ?
│   │   │   │   │   │   ├── plan-approval.ts.md   ?
│   │   │   │   │   │   ├── plan-landing.ts.md    ?
│   │   │   │   │   │   ├── plan-points.ts.md     ?
│   │   │   │   │   │   ├── plan-stage.ts.md      ?
│   │   │   │   │   │   ├── plan-state.ts.md      ?
│   │   │   │   │   │   ├── plan-store.ts.md      ?
│   │   │   │   │   │   ├── plan-views.ts.md      ?
│   │   │   │   │   │   ├── sync-facts.ts.md      ?
│   │   │   │   │   │   └── target-sync.ts.md     ?
│   │   │   │   │   ├── pool.md                   ?
│   │   │   │   │   ├── pool/                     ?
│   │   │   │   │   │   ├── pi-slot-host-runner.ts.md  ?
│   │   │   │   │   │   ├── pi-slot-host.ts.md    ?
│   │   │   │   │   │   ├── pi-slots-folder.ts.md  ?
│   │   │   │   │   │   ├── pi-slots.ts.md        ?
│   │   │   │   │   │   ├── pool.ts.md            ?
│   │   │   │   │   │   └── test-slots.ts.md      ?
│   │   │   │   │   ├── release.ts.md             ?
│   │   │   │   │   ├── scenarios.md              ?
│   │   │   │   │   ├── scenarios/                ?
│   │   │   │   │   │   └── scenario-kit.ts.md    ?
│   │   │   │   │   ├── stats.md                  ?
│   │   │   │   │   ├── stats/                    ?
│   │   │   │   │   │   ├── cold-resumes.ts.md    ?
│   │   │   │   │   │   ├── insights-errors.ts.md  ?
│   │   │   │   │   │   ├── insights-roles.ts.md  ?
│   │   │   │   │   │   ├── insights-runtime.ts.md  ?
│   │   │   │   │   │   ├── insights-specs.ts.md  ?
│   │   │   │   │   │   ├── insights.ts.md        ?
│   │   │   │   │   │   ├── plan-report.ts.md     ?
│   │   │   │   │   │   └── tool-failures.ts.md   ?
│   │   │   │   │   ├── task.md                   ?
│   │   │   │   │   ├── task/                     ?
│   │   │   │   │   │   ├── commit-writer.ts.md   ?
│   │   │   │   │   │   ├── commitmsg.ts.md       ?
│   │   │   │   │   │   ├── core-test-kit.ts.md   ?
│   │   │   │   │   │   ├── gates.ts.md           ?
│   │   │   │   │   │   ├── land-hook.ts.md       ?
│   │   │   │   │   │   ├── launch.ts.md          ?
│   │   │   │   │   │   ├── map-gaps.ts.md        ?
│   │   │   │   │   │   ├── merge.ts.md           ?
│   │   │   │   │   │   ├── move-target.sh.md     ?
│   │   │   │   │   │   ├── ops.ts.md             ?
│   │   │   │   │   │   ├── output-limits.ts.md   ?
│   │   │   │   │   │   ├── pipeline.ts.md        ?
│   │   │   │   │   │   ├── review-browser.ts.md  ?
│   │   │   │   │   │   ├── reviewer.ts.md        ?
│   │   │   │   │   │   ├── runner.ts.md          ?
│   │   │   │   │   │   ├── session-inbox.ts.md   ?
│   │   │   │   │   │   ├── state.ts.md           ?
│   │   │   │   │   │   ├── task-shape.ts.md      ?
│   │   │   │   │   │   ├── task-steps.ts.md      ?
│   │   │   │   │   │   ├── task-views.ts.md      ?
│   │   │   │   │   │   ├── tasks.ts.md           ?
│   │   │   │   │   │   ├── thread-task.ts.md     ?
│   │   │   │   │   │   ├── tool-outbox.ts.md     ?
│   │   │   │   │   │   └── worktree-sync.ts.md   ?
│   │   │   │   │   ├── test-preload.ts.md        ?
│   │   │   │   │   ├── views.md                  ?
│   │   │   │   │   ├── views/                    ?
│   │   │   │   │   │   ├── agent-view.ts.md      ?
│   │   │   │   │   │   ├── brainstorm-answer.ts.md  ?
│   │   │   │   │   │   ├── cards.ts.md           ?
│   │   │   │   │   │   ├── plan-answer.ts.md     ?
│   │   │   │   │   │   ├── plan-card.ts.md       ?
│   │   │   │   │   │   ├── session-widget.ts.md  ?
│   │   │   │   │   │   ├── task-detail.ts.md     ?
│   │   │   │   │   │   ├── tree-input.ts.md      ?
│   │   │   │   │   │   ├── view-fixtures.ts.md   ?
│   │   │   │   │   │   ├── view-rows.ts.md       ?
│   │   │   │   │   │   └── wave-answers.ts.md    ?
│   │   │   │   │   ├── wave.md                   ?
│   │   │   │   │   ├── wave/                     ?
│   │   │   │   │   │   ├── contracts.ts.md       ?
│   │   │   │   │   │   ├── gates-prove.ts.md     ?
│   │   │   │   │   │   ├── orchestrator-session.ts.md  ?
│   │   │   │   │   │   ├── orchestrator.ts.md    ?
│   │   │   │   │   │   ├── release-promotion.ts.md  ?
│   │   │   │   │   │   ├── review-each.ts.md     ?
│   │   │   │   │   │   ├── review-preview.ts.md  ?
│   │   │   │   │   │   ├── role-figures.ts.md    ?
│   │   │   │   │   │   ├── scout-caller.ts.md    ?
│   │   │   │   │   │   ├── wave-build.ts.md      ?
│   │   │   │   │   │   ├── wave-cancel.ts.md     ?
│   │   │   │   │   │   ├── wave-declare.ts.md    ?
│   │   │   │   │   │   ├── wave-fixes.ts.md      ?
│   │   │   │   │   │   ├── wave-kept.ts.md       ?
│   │   │   │   │   │   ├── wave-message.ts.md    ?
│   │   │   │   │   │   ├── wave-process.ts.md    ?
│   │   │   │   │   │   ├── wave-proof-gate.ts.md  ?
│   │   │   │   │   │   ├── wave-queue.ts.md      ?
│   │   │   │   │   │   ├── wave-record.ts.md     ?
│   │   │   │   │   │   ├── wave-remove.ts.md     ?
│   │   │   │   │   │   ├── wave-retry.ts.md      ?
│   │   │   │   │   │   ├── wave-review.ts.md     ?
│   │   │   │   │   │   ├── wave-runner.ts.md     ?
│   │   │   │   │   │   ├── wave-store.ts.md      ?
│   │   │   │   │   │   ├── wave-table.ts.md      ?
│   │   │   │   │   │   ├── wave-task-start.ts.md  ?
│   │   │   │   │   │   ├── wave-task-steps.ts.md  ?
│   │   │   │   │   │   ├── wave-tasks.ts.md      ?
│   │   │   │   │   │   ├── wave-test-kit.ts.md   ?
│   │   │   │   │   │   ├── wave-update.ts.md     ?
│   │   │   │   │   │   ├── wave-views.ts.md      ?
│   │   │   │   │   │   └── wave-wait.ts.md       ?
│   │   │   │   │   ├── workspace.md              ?
│   │   │   │   │   └── workspace/                ?
│   │   │   │   │       ├── workspace-land-runner.ts.md  ?
│   │   │   │   │       ├── workspace-land.ts.md  ?
│   │   │   │   │       ├── workspace-review-runner.ts.md  ?
│   │   │   │   │       ├── workspace-review.ts.md  ?
│   │   │   │   │       ├── workspace-sync.ts.md  ?
│   │   │   │   │       └── workspaces.ts.md      ?
│   │   │   │   └── tsconfig.json.md              ?
│   │   │   └── module-map.md                     ?
│   │   ├── .gitignore                            ?
│   │   ├── AGENTS.md                             ?
│   │   ├── README.md                             ?
│   │   ├── VIEWS.md                              ?
│   │   ├── bunfig.toml                           ?
│   │   ├── defaults.yaml                         The factory's default model tiers and the tier each role runs on; a repository's settings resolve over them.…
│   │   ├── package.json                          ?
│   │   ├── roles/                                ?
│   │   │   ├── architect.role.md                 ?
│   │   │   ├── coder.role.md                     ?
│   │   │   ├── committer.role.md                 ?
│   │   │   ├── orchestrator.role.md              ?
│   │   │   ├── read-only-shell.md                ?
│   │   │   ├── reviewer.role.md                  ?
│   │   │   └── scout.role.md                     ?
│   │   ├── scripts/                              ?
│   │   │   ├── answer-samples.ts                 Writes `src/answer-samples.ts`, the published sample answers of `agent-factory/answer-samples`, from `answerSamples`…
│   │   │   ├── backfill-wave-tables.ts           One-time backfill of `Kept.table` (contract agent-table): `bun scripts/backfill-wave-tables.ts`, run once by the…
│   │   │   ├── changed-tests.ts                  The test gate (`task_gates`, `merge_gates`): runs the test files repo-map says the change can affect (contract…
│   │   │   ├── migrate-repo-settings.ts          One-time move of the per-repository settings out of the core store (contract factory-yaml-settings): `bun…
│   │   │   ├── tool-sizes.ts                     Prints a markdown report of the size of every tool the factory registers, per agent role and for the supervisor.
│   │   │   └── waves-list-sample.ts              Prints one real `waves.list {origin}` full view as JSON on stdout (contract waves-list-answer, the published sample):…
│   │   ├── src/                                  ?
│   │   │   ├── actions/                          ?
│   │   │   │   ├── action.ts                     An action as one typed value: `action()` declares its JSON (summary, help, params, mutates, repair) beside its run,…
│   │   │   │   ├── actions-brainstorm.ts         The brainstorm namespace: the views' access to the repository's brainstorm (`brainstorm.ts`) as the human role `user`,…
│   │   │   │   ├── actions-contexts.ts           The contexts namespace: `contexts.get`, the recorded first contexts of an agent, by its handle (contract…
│   │   │   │   ├── actions-contracts.ts          The contracts namespace: `contracts.apply`, parts of a contract changed and the waves listing it told (`contracts.ts`).
│   │   │   │   ├── actions-decisions.ts          The decisions namespace: `decisions.list`, a session's decisions in order, and `decisions.record`, a decision the…
│   │   │   │   ├── actions-gates.ts              The gates namespace: `gates.prove`, a branch's merge_gates proven in the background (`gates-prove.ts`), and the notices…
│   │   │   │   ├── actions-grants.ts             The grants namespace: the CLI-only steps through which a thread outside the factory's process (a gigachad thread)…
│   │   │   │   ├── actions-help.ts               The help namespace: one action's full text, or every action one line each, rendered by `agentActions` (`action.ts`).
│   │   │   │   ├── actions-insights.ts           The insights namespace: `insights`, the waves' tables aggregated (`stats/insights.ts`, contracts insights-answer and…
│   │   │   │   ├── actions-map.ts                The map namespace: `map.agentView`, what an agent of a role sees of a repository's map (`agentMapView`), part by part…
│   │   │   │   ├── actions-notices.ts            The notices namespace: the notifier's look in the core (contract plugin-calls). `notices.pending` claims what is due to…
│   │   │   │   ├── actions-plans.ts              The plans namespace: `plans.finish`, `plans.get`, `plans.report` and `points.close` over the plan's domain…
│   │   │   │   ├── actions-release.ts            The release namespace: `release.status`, the factory's release against its repository's master, and `release.promote`,…
│   │   │   │   ├── actions-scouts.ts             The scouts namespace: `scouts.start` and `scouts.get` over the scout domain (`scouts.ts`), and the notice of an ended…
│   │   │   │   ├── actions-settings.ts           The settings namespace: what a repository is set up with: models, repositories, branches, settings, `factory.yaml`.
│   │   │   │   ├── actions-tasks.ts              The tasks namespace: every `tasks.*` action over the task's steps (`task-steps.ts`, `wave/wave-task-steps.ts`), the…
│   │   │   │   ├── actions-waves.ts              The waves namespace: every `waves.*` action over the wave's steps (`wave-declare.ts`, `wave-update.ts`,…
│   │   │   │   ├── actions-workspaces.ts         The workspaces namespace (contract `workspaces`): an outside agent's long-lived worktree, opened, read, synced, landed,…
│   │   │   │   ├── factory-tool.ts               The `factory` tool as Pi offers it: description, schema and answer, built from `ACTIONS`.
│   │   │   │   └── namespaces.ts                 The namespace modules (`action.ts`), one line each: settings, tasks, waves first, then the others sorted. Their order…
│   │   │   ├── agent-call.ts                     `bun agent-call.ts <tool> --session <engine session id>`: runs one tool for a t3 thread, as the tool server's child…
│   │   │   ├── agents/                           ?
│   │   │   │   ├── agent-contexts.ts             Context records (contract `agent-context`): per agent session, what its launches got as context, and the cache share of…
│   │   │   │   ├── agent-roles.ts                The one role table: `ROLES` holds per agent role its launch contexts, its tools, its Pi extension and its plan value;…
│   │   │   │   ├── agent-runs.ts                 Agent records (contract agent-records): one record per launch of an agent, in its caller's log `<factory…
│   │   │   │   ├── context-launcher.ts           The one home of every role's initial context: the ordered parts of its system prompt and of its first message.
│   │   │   │   ├── context-map.ts                The map parts of a launch context, from the `repo-map` package's index and views, with the directories whose views they…
│   │   │   │   ├── map-use.ts                    The map-use log of a plan: one line per map delivery (launch contexts), read (`map_read`) and write (`map_write`).
│   │   │   │   ├── metrics.ts                    The factory's metrics, their one home (contract `metrics`): what a model call in a Pi session file is, one run per…
│   │   │   │   ├── prompts.ts                    The factory's own prompt fragments, one constant each: its rules and fixed texts per role. Which role gets which, in…
│   │   │   │   ├── role-child.ts                 The run of every read-only role child (reviewer, orchestrator, architect, scout, committer): an agent that reads its…
│   │   │   │   ├── scout-runner.ts               `bun scout-runner.ts <scout dir>`: one scout's detached runner (`scouts.ts` spawns it).
│   │   │   │   ├── scouts.ts                     Scouts: read-only explorers of a caller's working directory that write its repository's map (`repo-map` package) and…
│   │   │   │   ├── session-figures.ts            An agent's figures from the entries of its Pi session files (contract `agent-table`), without I/O.
│   │   │   │   ├── thread-transcript.ts          A t3 thread's transcript in Pi's shapes, so every reader of Pi messages, entries and usage reads a thread as a Pi…
│   │   │   │   ├── tool-server-runner.ts         The machine-wide tool server: `bun tool-server-runner.ts`, started on demand by its client (`tool-server.ts`) with…
│   │   │   │   ├── tool-server.ts                The client of the machine-wide tool server (`tool-server-runner.ts`): two MCP servers under the name `factory`, on…
│   │   │   │   └── wave-flow.ts                  How a wave's time flowed between its tasks and agents (contract agent-table `WaveFlow`), pure over spans in ms since…
│   │   │   ├── answer-samples.ts                 Generated by `bun scripts/answer-samples.ts` from `answerSamples` (`view-fixtures.ts`); do not edit by hand. One sample…
│   │   │   ├── answer-shapes.json                ?
│   │   │   ├── answers.ts                        `agent-factory/answers`: the answer types of `waves.list`, `brainstorm.get`, `plans.get`, `insights`, `workspaces.get`,…
│   │   │   ├── base/                             ?
│   │   │   │   ├── card.ts                       The card model: the one view model of every factory event (contract `cards`), its types and `card()`, which builds one.…
│   │   │   │   ├── config.ts                     The repo's side of a factory task: `factory.yaml` and the role prompts `.factory/agents/<role>.md`, as the task's base…
│   │   │   │   ├── decision-ask.ts               Structured asks to the supervisor (contract decision-ask): the optional params both ask tools add beside `question`…
│   │   │   │   ├── dependency-checkouts.ts       Cross-repository dependencies of a plan wave as read-only shared checkouts, linked into every directory where the…
│   │   │   │   ├── draft.ts                      The draft `factory.yaml`: the shipped template, its gates filled from `factory/gates.sh` when the checkout has it.
│   │   │   │   ├── engine.ts                     The t3 engine of this process, through `harness-bridge/t3` only: no t3 type reaches the factory.
│   │   │   │   ├── factory.template.yaml         What the agent factory needs to know about this repo. Fill it in, then commit it. gates (the type check) run after…
│   │   │   │   ├── git.ts                        Git facts a factory task needs, as thin calls over the command runner (`Exec`).
│   │   │   │   ├── job.ts                        Detached jobs: the one lifecycle of every detached runner but a task's and a wave's (gate proofs, land hooks, scouts,…
│   │   │   │   ├── lock.ts                       Processes and the pid locks of the factory's runners (a task's, a wave's, a proof's, a scout's).
│   │   │   │   ├── models.ts                     The factory's models: one user-level list of `provider/model` ids every task and repository picks from…
│   │   │   │   ├── run-facts.ts                  The recorded run facts (contract run-facts): their types and enumerations, the one writer (`recordRunFact`,…
│   │   │   │   ├── run.ts                        Commands of the pipeline (hooks, gates, git, the reviewer child), each in its own process group.
│   │   │   │   ├── session-move.ts               A pi session works in its own folder: a symlink beside its session file, pointed at the pi-slot it runs in. Pi keeps…
│   │   │   │   ├── settings.ts                   Per-repository task settings, so a task can start without a caller supplying them.
│   │   │   │   ├── spawn.ts                      The detached spawn of a factory runner, in its own process group, its output appended to a log file.
│   │   │   │   ├── store-test-kit.ts             Seeds and reads memory stores for tests in memory-store's on-disk format, synchronously, under a test's own root.
│   │   │   │   ├── store.ts                      The memory store: the one place that calls the `memory-store` library in-process.
│   │   │   │   └── util.ts                       Small helpers every factory module shares: the error clients see, error text, record check, the end of a command's…
│   │   │   ├── cli.ts                            `factory`: every core action (`core.ts`) on the command line. It only parses arguments, calls `callAction` and prints…
│   │   │   ├── core.ts                           The factory core, the one module clients import: `ACTIONS` and `callAction`, plain JSON in and out. Both live with the…
│   │   │   ├── notify/                           ?
│   │   │   │   ├── decisions.ts                  Decisions: a supervisor's action that settles something, the notice key it answers read from state at call time, and…
│   │   │   │   ├── notice-look.ts                The notifier's look (`lookNotices`, `notices.pending`): what is due to a Pi session claimed and answered with what the…
│   │   │   │   ├── notified.ts                   The sendings of notices so far (invariant 12: once per event, across restarts of the session or of Pi):…
│   │   │   │   └── notify.ts                     Notifications: what the factory tells the Pi session that started a task or declared a wave, without being asked. Pure:…
│   │   │   ├── pi/                               ?
│   │   │   │   ├── agent-tools.ts                The agent tool table: every factory tool a t3 thread may get, Pi-free, by name. The tool server…
│   │   │   │   ├── agent-values.ts               The values an agent's tools and hooks read: only from the assignment file of a slot's host pi, or, for a t3 thread's…
│   │   │   │   ├── brainstorm-session.ts         The repository's brainstorm inside a factory session: a Pi session that holds no task and whose origin (session id) is…
│   │   │   │   ├── cards-tui.ts                  Factory cards in Pi's TUI: the readable form of every factory notice and `factory` tool result. The only module that…
│   │   │   │   ├── defaults-command.ts           `/factory-defaults`: shows the repository's tiers and roles and where each comes from: the `settings` section of…
│   │   │   │   ├── factory-agent.ts              The extension every factory pi loads first. One pi serves any role: the role (`FACTORY_AGENT_ROLE`) and the other agent…
│   │   │   │   ├── feedback-tool.ts              The tool `feedback {kind, what, cost?, suggestion?}`: an agent reports a problem that cost runtime or context.
│   │   │   │   ├── git-tool.ts                   A scout's read-only `git` tool: runs `git <args>` without a shell, for the history the read tools cannot see.
│   │   │   │   ├── index.ts                      Agent factory's Pi extension: chooses the session's kind and runs the hooks of that kind only.
│   │   │   │   ├── map-tools.ts                  The map tools of every agent over the `repo-map` package: `map_read` and `map_write`.
│   │   │   │   ├── notifier.ts                   Delivery of notifications into the Pi session that started a task or declared a wave, and into every supervisor session…
│   │   │   │   ├── read-only-bash.ts             The read-only guard of `bash` for the roles that never write (reviewers, orchestrator, architect, scout): a command…
│   │   │   │   ├── reviewer-tool.ts              The factory tools of the role children: the wave's reviewer, orchestrator, architect (`factory-agent.ts` loads it). A…
│   │   │   │   ├── scout-map-write.ts            The scout's factory tools in Pi, loaded by the factory entry (`factory-agent.ts`).
│   │   │   │   ├── scout-tool.ts                 The `scout` tool for supervisor sessions and factory agents: `scouts.start` with the caller's choice to wait. Refused…
│   │   │   │   ├── supervisor-session.ts         A session that holds no task (`pi/index.ts` chooses it): the notifier, the waves widget above the editor, the…
│   │   │   │   ├── task-detail-tui.ts            A detail over the terminal UI, in a framed window that scrolls: a task (`taskDetail`), a wave's orchestrator…
│   │   │   │   ├── task-session.ts               A factory task's own session (`pi/index.ts` chooses it): the pipeline of the task, run inside its Pi session, its tools…
│   │   │   │   ├── thread-supervisors.ts         Delivery of factory notices to thread supervisors (contract supervisor-delivery, Notice delivery): one notifier…
│   │   │   │   └── tool.ts                       The `factory` tool in Pi: every core action for an agent, one tool call per action. Its name, description, schema and…
│   │   │   ├── plan/                             ?
│   │   │   │   ├── architect-runner.ts           `bun architect-runner.ts <store> <origin or "">`: the architect's detached runner, the main of its job (`architectJob`,…
│   │   │   │   ├── architect.ts                  The architect of a plan store: a read-only child (`runRoleChild`, role `architect`) that reads the plan, the map and…
│   │   │   │   ├── brainstorm-graph.ts           The brainstorm's relation graph: brainstorm records, waves of its plans and tasks as nodes, each with the ids it comes…
│   │   │   │   ├── brainstorm.ts                 The repository's brainstorm: one store `<repo dir>/brainstorm` of seven Logs (idea, question, decision, plan,…
│   │   │   │   ├── feedback.ts                   Feedback the agents give about the factory's work (`pi/feedback-tool.ts`): one brainstorm `feedback` record per entry,…
│   │   │   │   ├── owner-notes.ts                The plan's owner notes (contract `owner-notes`): `owner-notes.md` in the plan's store, what the owner of the change…
│   │   │   │   ├── plan-approval.ts              The approval of a plan's specifications: `startApprovedPlan` (idempotent) gives an approved plan a store per…
│   │   │   │   ├── plan-landing.ts               A plan's landing (`plans.finish`, `actions-plans.ts`): its central branch, synced with its target and proven green,…
│   │   │   │   ├── plan-points.ts                A plan's list of points: brainstorm `point` records whose `from` is the plan record and whose wave is of the plan…
│   │   │   │   ├── plan-stage.ts                 The wave runner's plan stage: after every final wave the plan's approval (dependents of other repositories may start…
│   │   │   │   ├── plan-state.ts                 A plan store's own log and its kept fold (contract `plan-state`): whether a plan was declared, landed, failed to land…
│   │   │   │   ├── plan-store.ts                 A plan's store: its memory store with its central branch and worktree, its specifications and its sync with its target.…
│   │   │   │   ├── plan-views.ts                 A plan's own agents (architect, plan scouts) as clients see them; the architect's turn sessions from the plan's agent…
│   │   │   │   ├── sync-facts.ts                 The facts a target sync is built from (contract target-sync), deterministic and without a model: whether a target…
│   │   │   │   └── target-sync.ts                Keeps every branch the factory forked below a repository's target up to date with its source, recursively and without a…
│   │   │   ├── pool/                             ?
│   │   │   │   ├── pi-slot-host-runner.ts        The host of a pi-slot: `bun pi-slot-host-runner.ts <slot dir> <host lock>`, started by `startAgent` with `startRunner`.
│   │   │   │   ├── pi-slot-host.ts               The caller side of a pi-slot's host: `startAgent` runs one agent in the slot's warm pi (`pi-slot-host-runner.ts`).
│   │   │   │   ├── pi-slots-folder.ts            The folder side of the pi-slot pool (`pi-slots.ts` calls it while it holds the slot's lease).
│   │   │   │   ├── pi-slots.ts                   The registry side of the pi-slot pool: which pi-slot folders exist, who holds each, the machine-wide cap and the queue.
│   │   │   │   ├── pool.ts                       The one slot queue (contract slot-pool): pi-slots and the test and gates queues are built on it.
│   │   │   │   └── test-slots.ts                 Queues shared machine-wide by every repository this factory serves, so runs share the machine instead of each taking…
│   │   │   ├── release.ts                        Releases of the factory (contract `factory-release`): the code the `factory` command, every runner and Pi's plugin run…
│   │   │   ├── scenarios/                        ?
│   │   │   │   └── scenario-kit.ts               The scenario kit: a factory run end to end in a temp dir of its own. Real git, the real runners, the real `pi` with the…
│   │   │   ├── stats/                            ?
│   │   │   │   ├── cold-resumes.ts               Cold resumes of a plan's sessions (`run/cold-resumes.jsonl` of its store, a `Log` of `memory-store`): requests sent…
│   │   │   │   ├── insights-errors.ts            The `insights` answer's failure sections (contract insights-sections): failed tool calls per tool from the tool-failure…
│   │   │   │   ├── insights-roles.ts             The per-role sections of the `insights` answer (contract insights-sections): context cost, tool input share,…
│   │   │   │   ├── insights-runtime.ts           The `runtime` section of the `insights` answer (contract insights-sections): each covered wave's wall time split into…
│   │   │   │   ├── insights-specs.ts             The `specifications` section of the `insights` answer (contract insights-sections): per specification served by the…
│   │   │   │   ├── insights.ts                   The `insights` answer (contract insights-answer): what the waves' tables hold, aggregated per role, per task and per…
│   │   │   │   ├── plan-report.ts                A plan's numbers per wave and task, and its agents' failed tool calls: `waveReport` builds a wave's once for the action…
│   │   │   │   └── tool-failures.ts              Tool calls that ended in an error, recorded by every agent's pi (`recordToolFailures`: `pi/factory-agent.ts` for the…
│   │   │   ├── task/                             ?
│   │   │   │   ├── commit-writer.ts              The committer child: a read-only agent that writes the conventional commit message of a change no factory coder made (a…
│   │   │   │   ├── commitmsg.ts                  The commit message of a task's merge commit, without Pi, git or I/O.
│   │   │   │   ├── core-test-kit.ts              What the tests that run the factory's processes share: real git repos in a temp dir and one fake `pi` (never a model,…
│   │   │   │   ├── gates.ts                      The one gate runner (contract gate-runner): `runGates` runs a list of gate commands on a tree, in order, up to the…
│   │   │   │   ├── land-hook.ts                  What follows a landing once a target branch fast-forwarded: a plan's landing (`plans.finish`) and a lone task's merge…
│   │   │   │   ├── launch.ts                     Starts a factory task without an interactive session, and sends its session more messages.
│   │   │   │   ├── map-gaps.ts                   The map gaps of a change (contract map-turn-check): changed code files without a header comment, and overviews the…
│   │   │   │   ├── merge.ts                      The merge step of a passed task or wave: commit, bring the target in, merge gates, then the target's guarded move…
│   │   │   │   ├── move-target.sh                Moves the main branch to the task's commit; `merge.ts` (`moveBranch`) runs it under the merge lock. Arguments: $1…
│   │   │   │   ├── ops.ts                        The operations of a factory task (start, retry, cancel, init) and the run bookkeeping they share with the event…
│   │   │   │   ├── output-limits.ts              Output limits of a task's agent (coder, documenter), counted over its Pi session branch, without Pi or I/O.
│   │   │   │   ├── pipeline.ts                   The pipeline of one round, as control flow over injected steps (`PipelineSteps`). No Pi, no git, no spawn of its own.
│   │   │   │   ├── review-browser.ts             The reviewer's browser on the running preview: the values a review with a ready preview gets, the one agent-browser…
│   │   │   │   ├── reviewer.ts                   The reviewer child: an agent that sees the diff through `read_diff` and answers only with its verdict, on Pi through…
│   │   │   │   ├── runner.ts                     The detached process that runs a task's Pi session for one message in a pi-slot, then releases the slot: `bun runner.ts…
│   │   │   │   ├── session-inbox.ts              What is read of a task's Pi session from outside it: its session file's entries (factory states, the task's main…
│   │   │   │   ├── state.ts                      Factory task state, without Pi, git or I/O.
│   │   │   │   ├── task-shape.ts                 The body of a wave's task: one text, or the fields `change`, `contracts`, `tests`. No I/O.
│   │   │   │   ├── task-steps.ts                 The steps of a task that need nothing of its wave: what removing it drops, a command to it at rest, and its diff.
│   │   │   │   ├── task-views.ts                 The task as clients see it (`TaskView`), read from the task's session file, and its timeline.
│   │   │   │   ├── tasks.ts                      The factory's own list of tasks, kept outside any Pi session: one JSON file per task, `<factoryHome>/tasks/<id>.json`.
│   │   │   │   ├── thread-task.ts                A task's coder or documenter as a t3 thread (contract thread-coders): the task flow the factory Pi extension runs for a…
│   │   │   │   ├── tool-outbox.ts                A thread coder's tool outbox: what its tools (`pi/agent-tools.ts`, in the tool server's process) hand to the task…
│   │   │   │   └── worktree-sync.ts              Brings a running coder's worktree up to a commit of its mainBranch (contract target-sync, task side). A merge, never a…
│   │   │   ├── test-preload.ts                   Loaded before every test file (`bunfig.toml`): a `systemd-run` first on PATH that runs its command as it is, so no test…
│   │   │   ├── views/                            ?
│   │   │   │   ├── agent-view.ts                 The agent's text beside the cards (`cards.ts`): what holds for every text an agent reads, and its errors. Pure: no I/O.…
│   │   │   │   ├── brainstorm-answer.ts          The brainstorm answer of `waves.list` and `brainstorm.get` (`brainstormAnswer`): its logs and the relation graph…
│   │   │   │   ├── cards.ts                      Cards: the card of each factory event, built on the model of `base/card.ts`. A surface (Pi's TUI, gigachad-bot) renders…
│   │   │   │   ├── plan-answer.ts                The answer of `plans.get` (`planAnswer`) and what the plan's views and report share of it: a plan's stage, its waves…
│   │   │   │   ├── plan-card.ts                  The plan's landing card for the supervisor (`planCard`): landing commit, the plan's cost and time, and for the waves…
│   │   │   │   ├── session-widget.ts             The session's widget above its editor (`pi/index.ts`). Pure: no I/O, no colours (the canvas's `paint`), no clock…
│   │   │   │   ├── task-detail.ts                A task for its reader, as markdown: its brief, its final message once it is finished, then what was said to and by its…
│   │   │   │   ├── tree-input.ts                 The factory tree's input (`treeInput`, contract wave-metrics-specification-40/assembly): the one assembly of…
│   │   │   │   ├── view-fixtures.ts              Fixture views for the tests of the agent view and the cards: one full view per action, as `callAction` answers it.
│   │   │   │   ├── view-rows.ts                  The factory tree and the agents table: the one view model every surface renders (`waves.list` answers it, the Pi widget…
│   │   │   │   └── wave-answers.ts               The answers of `waves.get` (`waveDetail`) and `waves.list` (`listWaveAnswer`): wave looks (`wave-views.ts`) joined with…
│   │   │   ├── wave/                             ?
│   │   │   │   ├── contracts.ts                  Contracts: memory-store facts a wave's tasks work by (`<store>/run/contract/<name>/<fact>`, or one document…
│   │   │   │   ├── gates-prove.ts                The gate proof: `merge_gates` of a branch's `factory.yaml` run on its tip in a worktree of its own, in the background,…
│   │   │   │   ├── orchestrator-session.ts       A wave's orchestrator session as a look reads it (`readWaveOrchestrator`): its turns with their calls, answers and…
│   │   │   │   ├── orchestrator.ts               A wave's orchestrator: turns the wave's goal into its contracts and tasks. One Pi session per orchestrated wave, stored…
│   │   │   │   ├── release-promotion.ts          The factory's release against its repository's master (`release.status`) and a promotion started by an action…
│   │   │   │   ├── review-each.ts                Review per task: the wave's runner has the wave's reviewer judge each task resting `reviewing`, one after another…
│   │   │   │   ├── review-preview.ts             The running preview around one task review (contracts review-preview, review-ui-checks): when the task's change touches…
│   │   │   │   ├── role-figures.ts               The role figures of a wave's table (contract agent-table) that come from the wave's records and git, one function per…
│   │   │   │   ├── scout-caller.ts               Who starts a scout (`scoutCallerOf`): the owner of the pi-slot folder it is started in (a wave, a plan, a task), else…
│   │   │   │   ├── wave-build.ts                 The wave runner's stages orchestrating and building: one loop of looks (`build`) for both. Each look hands over the…
│   │   │   │   ├── wave-cancel.ts                A wave cancelled (`cancelWave`, `waves.cancel`) and the clean-up after it: its scouts and tasks cancelled, a conflict…
│   │   │   │   ├── wave-declare.ts               Declaring a wave (`declareWave`) and adding its tasks (`addWaveTasks`), with the checks of their params.
│   │   │   │   ├── wave-fixes.ts                 The fix tasks the factory adds itself: a wave's conflict tasks and the reviewer's `fix:` tasks. The fix of a plan's…
│   │   │   │   ├── wave-kept.ts                  The kept record of a final wave: its runs and its tasks' facts as its look computed them and its table (`keptOf`, the…
│   │   │   │   ├── wave-message.ts               `waves.message`: a message to a wave's orchestrator (`messageOrchestrator`), one `message` event on its log.
│   │   │   │   ├── wave-process.ts               What the wave runner process's steps share: its `CommandRunner` and stop flag, the log, stage changes, the held review…
│   │   │   │   ├── wave-proof-gate.ts            The proof gate of a wave: its tasks start only once the gate proof of its base passed (`proofGate`), and `waves.retry`…
│   │   │   │   ├── wave-queue.ts                 The queue of waves that wait for others (`after`): resolving the names `after` gives, the look at the waves a wave…
│   │   │   │   ├── wave-record.ts                A wave's record: its declaration types, its events and the fold from them to its state, with the stage table and the…
│   │   │   │   ├── wave-remove.ts                `waves.remove`: a wave's record deleted with its tasks (`removeWaveWithTasks`), and its branch when nothing of it can…
│   │   │   │   ├── wave-retry.ts                 `waves.retry`: a blocked or interrupted wave run again (`retryWave`), with its interrupted tasks.
│   │   │   │   ├── wave-review.ts                The wave runner's stages reviewing and merging: the wave review, its gates and suites, the merge as one commit. The…
│   │   │   │   ├── wave-runner.ts                The detached process that drives one wave to rest: `bun wave-runner.ts <wave id>`. No Pi session: the pure steps…
│   │   │   │   ├── wave-store.ts                 A wave's files and runner: its log with the kept fold, the per-repository index, the markers, the plan-store scans and…
│   │   │   │   ├── wave-table.ts                 A wave's table (contract agent-table): one row per agent of its look with its session figures, wall time, cost and its…
│   │   │   │   ├── wave-task-start.ts            Starting a wave's tasks (`startWaveTasks`), the wave runner's scheduler: which tasks may start is `wave-tasks.ts`'s,…
│   │   │   │   ├── wave-task-steps.ts            The steps of a task that read or change its wave: the one lookup of a task (an id or a unique prefix, or a wave and the…
│   │   │   │   ├── wave-tasks.ts                 A wave's tasks: when each may start (from the wave's fold and its tasks' states) and the checks of the task specs a…
│   │   │   │   ├── wave-test-kit.ts              What the wave runner's tests share: real git repos in a temp dir, the wave's tasks as records with sessions of their…
│   │   │   │   ├── wave-update.ts                A declared wave adjusted: `updateTask` (`tasks.update`) and `updateWave` (`waves.update`), a coder's handover…
│   │   │   │   ├── wave-views.ts                 The wave as clients see it: its look (`lookWave`), its tasks' views (`taskView`, `waveTaskViews`), its agents' rows…
│   │   │   │   └── wave-wait.ts                  `tasks.wait`, the supervisor's completion signal: `waitForTasks` polls the watched tasks, waves and gate proofs until…
│   │   │   └── workspace/                        ?
│   │   │       ├── workspace-land-runner.ts      `bun workspace-land-runner.ts <workspace id>`: the detached runner of one workspace's land job (`landJob`). `startLand`…
│   │   │       ├── workspace-land.ts             `workspaces.land`: lands a workspace's work on its target as a detached job (`landJob`, runner…
│   │   │       ├── workspace-review-runner.ts    `bun workspace-review-runner.ts <workspace id>`: the detached runner of one workspace review (`workspace-review.ts`…
│   │   │       ├── workspace-review.ts           `workspaces.review`: the factory reviewer judges a workspace's diff against its base, as a detached job (contract…
│   │   │       ├── workspace-sync.ts             `workspaces.sync`: brings the target's green tip into a workspace's worktree at its agent's turn boundary (contract…
│   │   │       └── workspaces.ts                 Workspaces (contract `workspaces`): the record of an outside agent's long-lived worktree, its store and its open and…
│   │   └── tsconfig.json                         ?
│   ├── harness-bridge/                           ?
│   │   ├── .docs/                                ?
│   │   │   ├── map/                              ?
│   │   │   │   ├── .gitignore.md                 ?
│   │   │   │   ├── AGENTS.md.md                  ?
│   │   │   │   ├── README.md.md                  ?
│   │   │   │   ├── bun.lock.md                   ?
│   │   │   │   ├── docs.md                       ?
│   │   │   │   ├── docs/                         ?
│   │   │   │   │   └── pi-engine-audit.md.md     ?
│   │   │   │   ├── factory.yaml.md               ?
│   │   │   │   ├── package.json.md               ?
│   │   │   │   ├── src.md                        ?
│   │   │   │   ├── src/                          ?
│   │   │   │   │   ├── conformance.md            ?
│   │   │   │   │   ├── conformance/              ?
│   │   │   │   │   │   ├── browser.ts.md         ?
│   │   │   │   │   │   ├── capabilities.ts.md    ?
│   │   │   │   │   │   ├── checkpoints.ts.md     ?
│   │   │   │   │   │   ├── commands.ts.md        ?
│   │   │   │   │   │   ├── contextBreakdown.ts.md  ?
│   │   │   │   │   │   ├── contextEdits.ts.md    ?
│   │   │   │   │   │   ├── contextInjection.ts.md  ?
│   │   │   │   │   │   ├── contextUsage.ts.md    ?
│   │   │   │   │   │   ├── definitions.ts.md     ?
│   │   │   │   │   │   ├── dialogs.ts.md         ?
│   │   │   │   │   │   ├── events.ts.md          ?
│   │   │   │   │   │   ├── harnesses.ts.md       ?
│   │   │   │   │   │   ├── index.ts.md           ?
│   │   │   │   │   │   ├── injectedContext.ts.md  ?
│   │   │   │   │   │   ├── modelSwitch.ts.md     ?
│   │   │   │   │   │   ├── notices.ts.md         ?
│   │   │   │   │   │   ├── pendingMessages.ts.md  ?
│   │   │   │   │   │   ├── removeTurn.ts.md      ?
│   │   │   │   │   │   ├── runHooks.ts.md        ?
│   │   │   │   │   │   ├── sessionDeletion.ts.md  ?
│   │   │   │   │   │   ├── sessionImport.ts.md   ?
│   │   │   │   │   │   ├── sessionListing.ts.md  ?
│   │   │   │   │   │   ├── sessionResync.ts.md   ?
│   │   │   │   │   │   ├── setAgent.ts.md        ?
│   │   │   │   │   │   ├── statusItems.ts.md     ?
│   │   │   │   │   │   ├── structuredOutput.ts.md  ?
│   │   │   │   │   │   ├── subagents.ts.md       ?
│   │   │   │   │   │   ├── subject.ts.md         ?
│   │   │   │   │   │   ├── toolServer.ts.md      ?
│   │   │   │   │   │   ├── transcript.ts.md      ?
│   │   │   │   │   │   ├── turnControl.ts.md     ?
│   │   │   │   │   │   ├── turns.ts.md           ?
│   │   │   │   │   │   └── usage.ts.md           ?
│   │   │   │   │   ├── contextBreakdown.ts.md    ?
│   │   │   │   │   ├── contract.ts.md            ?
│   │   │   │   │   ├── index.ts.md               ?
│   │   │   │   │   ├── pi.md                     ?
│   │   │   │   │   ├── pi/                       ?
│   │   │   │   │   │   ├── agentDir.ts.md        ?
│   │   │   │   │   │   ├── catalogue.ts.md       ?
│   │   │   │   │   │   ├── client.ts.md          ?
│   │   │   │   │   │   ├── contextEdits.ts.md    ?
│   │   │   │   │   │   ├── definition.ts.md      ?
│   │   │   │   │   │   ├── engine.ts.md          ?
│   │   │   │   │   │   ├── files.ts.md           ?
│   │   │   │   │   │   ├── ids.ts.md             ?
│   │   │   │   │   │   ├── index.ts.md           ?
│   │   │   │   │   │   ├── launch.ts.md          ?
│   │   │   │   │   │   ├── marks.ts.md           ?
│   │   │   │   │   │   ├── piExtension.ts.md     ?
│   │   │   │   │   │   ├── piProcess.ts.md       ?
│   │   │   │   │   │   ├── runHooks.ts.md        ?
│   │   │   │   │   │   ├── service.md            ?
│   │   │   │   │   │   ├── service/              ?
│   │   │   │   │   │   │   ├── checkpoints.ts.md  ?
│   │   │   │   │   │   │   ├── commands.ts.md    ?
│   │   │   │   │   │   │   ├── contextEdits.ts.md  ?
│   │   │   │   │   │   │   ├── contextUsage.ts.md  ?
│   │   │   │   │   │   │   ├── dialogs.ts.md     ?
│   │   │   │   │   │   │   ├── eventLog.ts.md    ?
│   │   │   │   │   │   │   ├── fork.ts.md        ?
│   │   │   │   │   │   │   ├── images.ts.md      ?
│   │   │   │   │   │   │   ├── injectedContext.ts.md  ?
│   │   │   │   │   │   │   ├── lifecycle.ts.md   ?
│   │   │   │   │   │   │   ├── liveSession.ts.md  ?
│   │   │   │   │   │   │   ├── main.ts.md        ?
│   │   │   │   │   │   │   ├── marks.ts.md       ?
│   │   │   │   │   │   │   ├── modelSwitch.ts.md  ?
│   │   │   │   │   │   │   ├── models.ts.md      ?
│   │   │   │   │   │   │   ├── outsideWriters.ts.md  ?
│   │   │   │   │   │   │   ├── paths.ts.md       ?
│   │   │   │   │   │   │   ├── protocol.ts.md    ?
│   │   │   │   │   │   │   ├── runUsage.ts.md    ?
│   │   │   │   │   │   │   ├── search.ts.md      ?
│   │   │   │   │   │   │   ├── server.ts.md      ?
│   │   │   │   │   │   │   ├── sessionDeletion.ts.md  ?
│   │   │   │   │   │   │   ├── sessionMethods.ts.md  ?
│   │   │   │   │   │   │   ├── sessions.ts.md    ?
│   │   │   │   │   │   │   ├── setAgent.ts.md    ?
│   │   │   │   │   │   │   ├── structuredOutput.ts.md  ?
│   │   │   │   │   │   │   ├── toolHooks.ts.md   ?
│   │   │   │   │   │   │   ├── turnControl.ts.md  ?
│   │   │   │   │   │   │   ├── usageMeters.ts.md  ?
│   │   │   │   │   │   │   └── writerLock.ts.md  ?
│   │   │   │   │   │   ├── sessionFile.ts.md     ?
│   │   │   │   │   │   ├── structuredOutput.ts.md  ?
│   │   │   │   │   │   ├── toolHookExtension.ts.md  ?
│   │   │   │   │   │   └── transcriptItems.ts.md  ?
│   │   │   │   │   ├── places.md                 ?
│   │   │   │   │   ├── places/                   ?
│   │   │   │   │   │   ├── layer.ts.md           ?
│   │   │   │   │   │   ├── layerFile.ts.md       ?
│   │   │   │   │   │   ├── merge.ts.md           ?
│   │   │   │   │   │   ├── piAgentDir.ts.md      ?
│   │   │   │   │   │   ├── projectFile.ts.md     ?
│   │   │   │   │   │   ├── resolvePlace.ts.md    ?
│   │   │   │   │   │   └── types.ts.md           ?
│   │   │   │   │   ├── roles.md                  ?
│   │   │   │   │   ├── roles/                    ?
│   │   │   │   │   │   ├── loadRole.ts.md        ?
│   │   │   │   │   │   ├── role.ts.md            ?
│   │   │   │   │   │   └── runRole.ts.md         ?
│   │   │   │   │   ├── t3.md                     ?
│   │   │   │   │   ├── t3/                       ?
│   │   │   │   │   │   ├── agentDefinition.ts.md  ?
│   │   │   │   │   │   ├── browser.ts.md         ?
│   │   │   │   │   │   ├── checkpoints.ts.md     ?
│   │   │   │   │   │   ├── claudeToolHooks.ts.md  ?
│   │   │   │   │   │   ├── commands.ts.md        ?
│   │   │   │   │   │   ├── contextBreakdown.ts.md  ?
│   │   │   │   │   │   ├── contextEdits.ts.md    ?
│   │   │   │   │   │   ├── contextUsage.ts.md    ?
│   │   │   │   │   │   ├── dialogs.ts.md         ?
│   │   │   │   │   │   ├── engine.ts.md          ?
│   │   │   │   │   │   ├── errors.ts.md          ?
│   │   │   │   │   │   ├── events.ts.md          ?
│   │   │   │   │   │   ├── index.ts.md           ?
│   │   │   │   │   │   ├── injectedContext.ts.md  ?
│   │   │   │   │   │   ├── mapping.ts.md         ?
│   │   │   │   │   │   ├── modelSelection.ts.md  ?
│   │   │   │   │   │   ├── nativeImport.ts.md    ?
│   │   │   │   │   │   ├── pendingMessages.ts.md  ?
│   │   │   │   │   │   ├── piToolHooks.ts.md     ?
│   │   │   │   │   │   ├── removeTurn.ts.md      ?
│   │   │   │   │   │   ├── runHooks.ts.md        ?
│   │   │   │   │   │   ├── sessionDeletion.ts.md  ?
│   │   │   │   │   │   ├── sessionListing.ts.md  ?
│   │   │   │   │   │   ├── sessionSetup.ts.md    ?
│   │   │   │   │   │   ├── statusItems.ts.md     ?
│   │   │   │   │   │   ├── threadRuns.ts.md      ?
│   │   │   │   │   │   ├── toolHookExtension.ts.md  ?
│   │   │   │   │   │   ├── transcript.ts.md      ?
│   │   │   │   │   │   ├── transcriptItems.ts.md  ?
│   │   │   │   │   │   ├── turnControl.ts.md     ?
│   │   │   │   │   │   ├── usage.ts.md           ?
│   │   │   │   │   │   ├── wire.ts.md            ?
│   │   │   │   │   │   └── wireTypes.ts.md       ?
│   │   │   │   │   ├── tools.md                  ?
│   │   │   │   │   └── tools/                    ?
│   │   │   │   │       ├── index.ts.md           ?
│   │   │   │   │       ├── listTools.ts.md       ?
│   │   │   │   │       ├── mcp.ts.md             ?
│   │   │   │   │       ├── sessionEvents.ts.md   ?
│   │   │   │   │       ├── tokenStore.ts.md      ?
│   │   │   │   │       ├── toolServer.ts.md      ?
│   │   │   │   │       └── types.ts.md           ?
│   │   │   │   ├── t3-fork.pin.md                ?
│   │   │   │   └── tsconfig.json.md              ?
│   │   │   └── module-map.md                     ?
│   │   ├── .gitignore                            ?
│   │   ├── AGENTS.md                             ?
│   │   ├── README.md                             ?
│   │   ├── docs/                                 ?
│   │   │   └── pi-engine-audit.md                ?
│   │   ├── package.json                          ?
│   │   ├── src/                                  ?
│   │   │   ├── conformance/                      ?
│   │   │   │   ├── browser.ts                    Conformance suite: the stream of the browser a session's agent drives.
│   │   │   │   ├── capabilities.ts               Conformance suite: a capability the subject's harness does not declare (as `harnesses()` lists it) makes every…
│   │   │   │   ├── checkpoints.ts                Conformance suite: `checkpoints`, `rewind`, `fork` and `diff` on sessions whose turns write files to the workspace. One…
│   │   │   │   ├── commands.ts                   Conformance suite: listing and running a session's harness commands; runs only when the subject's harness declares…
│   │   │   │   ├── contextBreakdown.ts           Conformance suite: `contextBreakdown` splits a session's used tokens into the parts of its agent definition and the…
│   │   │   │   ├── contextEdits.ts               Conformance suite: `context_pruned` and `context_folded` items of a harness declaring `contextPrune` / `contextFold`,…
│   │   │   │   ├── contextInjection.ts           Conformance suite: a turn's context blocks reach the harness's prompt, at a turn's start and with a steer into a…
│   │   │   │   ├── contextUsage.ts               Conformance suite: `contextUsage` answers zero tokens before any turn and used tokens after one, the session's event…
│   │   │   │   ├── definitions.ts                Conformance suite: a session's harness starts with exactly the agent definition it was created from.
│   │   │   │   ├── dialogs.ts                    Conformance suite: extension dialogs. A dialog the harness asks arrives as `dialog.requested`, is listed by…
│   │   │   │   ├── events.ts                     Conformance suite: live, resumable `events` for both scopes. Turn events and status changes of a turn arrive live, a…
│   │   │   │   ├── harnesses.ts                  Conformance suite: the engine lists the subject's harness with the subject's model, and no listed harness declares a…
│   │   │   │   ├── index.ts                      Entry `harness-bridge/conformance`: registers the `bun:test` suites an engine adapter must pass to be compatible. Each…
│   │   │   │   ├── injectedContext.ts            Conformance suite: injecting context for a session's agent (`injectContext`, `idleContext`). Not to be confused with…
│   │   │   │   ├── modelSwitch.ts                Conformance suite: changing a session's model and thinking level with `setModel`; runs only when the subject's harness…
│   │   │   │   ├── notices.ts                    Conformance suite: a notice a harness raises in a turn is a `notice` item, live and in the transcript, never a `native`…
│   │   │   │   ├── pendingMessages.ts            Conformance suite: `pendingMessages` and the `pending.updated` events of a harness declaring `steer` or `queue`.
│   │   │   │   ├── removeTurn.ts                 Conformance suite: `removeTurn` on a harness declaring `checkpoints`. One session runs three file-writing turns; its…
│   │   │   │   ├── runHooks.ts                   Conformance suite: run hooks (`createSession`'s `hooks`, `attachHooks`) on every subject. `onRunEnd` is checked against…
│   │   │   │   ├── sessionDeletion.ts            Conformance suite: `deleteSession` on a session with a running turn, a written workspace file and (with `fork`) a fork.…
│   │   │   │   ├── sessionImport.ts              Conformance suite: `importNative` turns a native session file of the subject's harness into an idle session that…
│   │   │   │   ├── sessionListing.ts             Conformance suite: `list` (order, paging, filters), `archive` and `pin` (flags in `getSession` and `list`) and `search`…
│   │   │   │   ├── sessionResync.ts              Conformance suite: `resyncNative` appends to an idle session made by `importNative` the exchanges written to its…
│   │   │   │   ├── setAgent.ts                   Conformance suite: replacing a session's agent definition (`setAgent`).
│   │   │   │   ├── statusItems.ts                Conformance suite: `status` items a harness declaring `statusItems` emits, live and in the transcript. A key's first…
│   │   │   │   ├── structuredOutput.ts           Conformance suite: a turn sent with an output schema ends with the typed value, or fails `output_invalid` /…
│   │   │   │   ├── subagents.ts                  Conformance suite: a harness's own subagent shows in the spawning session as a `subagent` item, in the stored…
│   │   │   │   ├── subject.ts                    What a conformance suite is run against, plus the engine connection and event reader every suite file shares.
│   │   │   │   ├── toolServer.ts                 Conformance suite: the tool server kit end to end through an engine. A session started with `runRole` from a role whose…
│   │   │   │   ├── transcript.ts                 Conformance suite: `transcript` reads a session's items oldest first with their turns, tool calls paired with their…
│   │   │   │   ├── turnControl.ts                Conformance suite: `interrupt`, `send` while a turn runs, `steer` and `queue`. Busy turns come from…
│   │   │   │   ├── turns.ts                      Conformance suite: one turn runs end to end on a fresh session, and the session summary reads as the contract says. A…
│   │   │   │   └── usage.ts                      Conformance suite: the subscription meters of a harness; runs only when the subject's harness declares `usage`.
│   │   │   ├── contextBreakdown.ts               The one mapping of a session's used tokens onto the parts of a context breakdown (`contextBreakdown`, capability…
│   │   │   ├── contract.ts                       The engine contract: every type a consumer or adapter of harness-bridge compiles against, plus EngineError. Provides:…
│   │   │   ├── index.ts                          harness-bridge: the only seam between gigachad-bot / agent-factory and an agent engine. This entry (`harness-bridge`)…
│   │   │   ├── pi/                               ?
│   │   │   │   ├── agentDir.ts                   Builds the Pi agent dir of one session with a setup, from scratch at every start of its Pi process.
│   │   │   │   ├── catalogue.ts                  Session catalogue: the one place that maps a Pi `SessionId` to its session file and answers what each session file…
│   │   │   │   ├── client.ts                     The client side of the Pi service: reaches the service of a `stateDir` (starting it detached when none runs), calls its…
│   │   │   │   ├── contextEdits.ts               Maps pi-context-prune fold and prune custom messages of a Pi session file into context_folded and context_pruned items.
│   │   │   │   ├── definition.ts                 Validates a definition for pi-bare and resolves it into the prompt, tools, skills, MCP servers and extras for a launch.
│   │   │   │   ├── engine.ts                     The Engine of the Pi engine: every operation is one named call to the Pi service over a connection.
│   │   │   │   ├── files.ts                      File handling shared by the Pi engine's state files (in `stateDir`) and its readers of JSONL files.
│   │   │   │   ├── ids.ts                        The Pi engine's ids: `TurnId`, `CheckpointId`, transcript item ids and `ImageId`, encoded and decoded only here.
│   │   │   │   ├── index.ts                      Entry `harness-bridge/pi`: the Pi engine, answering the contract's `Engine` on Pi's own session files. Provides…
│   │   │   │   ├── launch.ts                     Describes how to start the Pi process of one session: command, argv, environment and working directory.
│   │   │   │   ├── marks.ts                      A session's marks (archived, pinned): their storage in `stateDir`, the read side the service lays over the catalogue's…
│   │   │   │   ├── piExtension.ts                The Pi engine's own Pi extension, loaded into every Pi process the service starts (`--extension <this file>`).
│   │   │   │   ├── piProcess.ts                  One Pi process in RPC mode (`pi --mode rpc`): LF-delimited JSON commands on its stdin, responses and events on its…
│   │   │   │   ├── runHooks.ts                   Client-side run hooks of one Pi engine connection, built on the engine's own events, transcript and service long polls.
│   │   │   │   ├── service/                      ?
│   │   │   │   │   ├── checkpoints.ts            Operation group of `checkpoints`, `rewind` and `removeTurn` (capability `checkpoints`, contract `pi-session-tree`).
│   │   │   │   │   ├── commands.ts               Operation group of commands: the session's harness commands (Pi's extension commands, prompt templates and skills) and…
│   │   │   │   │   ├── contextEdits.ts           Operation group of context folds and prunes (capabilities `contextFold`, `contextPrune`): pi-context-prune's fold and…
│   │   │   │   │   ├── contextUsage.ts           Operation group of context usage: `contextUsage` and `contextBreakdown` of a session (capability `contextUsage`).
│   │   │   │   │   ├── dialogs.ts                Operation group of Pi's extension UI: the dialogs an extension asks as `DialogRequest`s and their answers (capability…
│   │   │   │   │   ├── eventLog.ts               The Pi service's durable event log: every `EngineEvent` the service's session code appends, readable by scope from a…
│   │   │   │   │   ├── fork.ts                   Operation group of `fork` (capability `fork`, contract `pi-session-tree`, "Fork").
│   │   │   │   │   ├── images.ts                 Operation group of images: `image` by its `ImageId`, and images in a sent message (capability `images`).
│   │   │   │   │   ├── injectedContext.ts        Pi service operation group for injectContext: delivers an injection to a running or idle Pi session.
│   │   │   │   │   ├── lifecycle.ts              Operation group of a session's Pi process lifecycle (contract `pi-engine`, "Durability"): closing idle Pi processes,…
│   │   │   │   │   ├── liveSession.ts            A session whose Pi process the service runs: the process, the session's parsed conversation kept while it lives, and…
│   │   │   │   │   ├── main.ts                   Entry of the detached Pi service process: `bun main.ts '<ServiceLaunch as JSON>'`, started by `client.ts`. Registers…
│   │   │   │   │   ├── marks.ts                  Operation group of `archive` and `pin` (capabilities `archive`, `pin`): setting and clearing a session's marks.
│   │   │   │   │   ├── modelSwitch.ts            Operation group of the model switch: `setModel`, a session's model and thinking level (capability `modelSwitch`).
│   │   │   │   │   ├── models.ts                 The models `pi-bare` offers, read from Pi's `get_available_models` (contract `pi-facts`): ids `<provider>/<id>`, as the…
│   │   │   │   │   ├── outsideWriters.ts         Which Pi process outside the service holds a session (contract `pi-open-elsewhere`): the decision behind the `conflict`…
│   │   │   │   │   ├── paths.ts                  Where a Pi service keeps its state inside its `stateDir`, and where its unix socket lies.
│   │   │   │   │   ├── protocol.ts               The wire between a Pi service and its clients: one JSON frame per line over the service's unix socket.
│   │   │   │   │   ├── runUsage.ts               Operation group of a running turn's live usage, which the client's `onUsage` hook (`../runHooks.ts`) long-polls. No…
│   │   │   │   │   ├── search.ts                 Operation group of `search` (capability `search`): finds the sessions whose conversation holds a query, newest session…
│   │   │   │   │   ├── server.ts                 The Pi service: one long-lived process per `stateDir` that answers its clients over a unix socket and owns the durable…
│   │   │   │   │   ├── sessionDeletion.ts        Operation group of `deleteSession` (capability `delete`): the one operation of the Pi engine that removes a session…
│   │   │   │   │   ├── sessionMethods.ts         The service module of the Pi engine's sessions and the registry of its operation groups.
│   │   │   │   │   ├── sessions.ts               The Pi service's sessions: what the session methods (`sessionMethods.ts`) answer, and the state every session operation…
│   │   │   │   │   ├── setAgent.ts               Operation group of `setAgent`: replacing a session's stored setup (contract `engine-setup-and-injection`). No…
│   │   │   │   │   ├── structuredOutput.ts       Operation group of structured output: `send` with an `outputSchema` (capability `structuredOutput`).
│   │   │   │   │   ├── toolHooks.ts              Pi service operation group for beforeTool: stores gated sessions and holds the tool calls their Pi processes wait on.
│   │   │   │   │   ├── turnControl.ts            The Pi service's turn control: `send` with every delivery, `awaitTurn`, `interrupt`, `pendingMessages` and the…
│   │   │   │   │   ├── usageMeters.ts            Operation group of `usage`, a harness's usage meters (capability `usage`).
│   │   │   │   │   └── writerLock.ts             The per-session writer lock of the Pi service: every write to a session file (Pi's own turns and the engine's…
│   │   │   │   ├── sessionFile.ts                Reading a Pi session file: its header, its entries and the active branch, as Pi 1.11 writes them (contract pi-facts).
│   │   │   │   ├── structuredOutput.ts           Structured output of the Pi engine, pure: how a turn asks the agent for a JSON value and how the turn's result is read…
│   │   │   │   ├── toolHookExtension.ts          Pi extension file loaded into gated Pi-engine sessions that puts each tool call to the service for a decision.
│   │   │   │   └── transcriptItems.ts            The one mapping of a Pi conversation to turns and transcript items, shared by the stored path (a session file's active…
│   │   │   ├── places/                           ?
│   │   │   │   ├── layer.ts                      `PlaceLayer`: one place file's (or the thread deviations') contribution with every path resolved (contract…
│   │   │   │   ├── layerFile.ts                  Place files and role files read into `PlaceLayer` values (contract `places-internals`, format of contract `places`).…
│   │   │   │   ├── merge.ts                      Merges place layers (global, role, project, thread) into one agent definition with provenance.
│   │   │   │   ├── piAgentDir.ts                 The user's Pi agent dir (contract `places`): where Pi keeps its settings, extensions and prompts. Pure apart from…
│   │   │   │   ├── projectFile.ts                The project place (contract `places`): which `.agents/place.md` applies to a cwd, read as committed on the default…
│   │   │   │   ├── resolvePlace.ts               `resolvePlace` (contract `places`): gathers a thread's layers, merges them and stamps the result with its config…
│   │   │   │   └── types.ts                      Public types and `PlaceError` of contract `places`: place layers, thread deviations, the resolved place with its…
│   │   │   ├── roles/                            ?
│   │   │   │   ├── loadRole.ts                   `loadRole`: reads a `<name>.role.md` file into a `Role` (contract `role-files`, section "Format"; `include` and `hide`…
│   │   │   │   ├── role.ts                       Role file types: the loaded `Role`, the per-run input, the run result and the two failure classes. Provides the shapes…
│   │   │   │   └── runRole.ts                    `runRole`: starts a session from a `Role` on any `Engine` and answers it with the role's handoff (contract…
│   │   │   ├── t3/                               ?
│   │   │   │   ├── agentDefinition.ts            Decides whether the t3 fork can honour an agent definition and translates and holds it per thread.
│   │   │   │   ├── browser.ts                    The stream of a t3 session's browser (`browser`, capability `browser`): the fork's preview stream WebSocket.
│   │   │   │   ├── checkpoints.ts                Checkpoints on the t3 fork: listing them, rewinding to one, forking from one and diffing between them.
│   │   │   │   ├── claudeToolHooks.ts            The Claude part of `beforeTool` on the t3 fork: how a claude-bare session's approval requests look and are answered.
│   │   │   │   ├── commands.ts                   A t3 session's harness commands: listing them and running one (`commands`, `runCommand`, capability `commands`).
│   │   │   │   ├── contextBreakdown.ts           A session's context breakdown on the t3 fork (`contextBreakdown`, capability `contextUsage`): finds what the breakdown…
│   │   │   │   ├── contextEdits.ts               Maps pi-context-prune fold and prune records stored by the t3 fork into context_folded and context_pruned items.
│   │   │   │   ├── contextUsage.ts               A session's context usage on the t3 fork: the token usage the fork records on each provider turn when it finalizes.
│   │   │   │   ├── dialogs.ts                    Extension dialogs of a t3 session (`pendingDialogs`, `answerDialog`, capability `dialogs`) and the one mapping of the…
│   │   │   │   ├── engine.ts                     The Engine on the t3 fork: each operation delegates to an operation-group module over one wire connection.
│   │   │   │   ├── errors.ts                     Turns the wire client's failures into the contract's `EngineError`, so no `WireError` leaves the adapter. A failed RPC…
│   │   │   │   ├── events.ts                     Live, resumable events on the t3 fork: scope `{ session }` follows the thread's `orchestration.subscribeThread` stream,…
│   │   │   │   ├── index.ts                      Entry `harness-bridge/t3`: connects to a local t3 fork server and answers it as the contract's `Engine`. Provides…
│   │   │   │   ├── injectedContext.ts            injectContext on the t3 fork: wraps an injection as a fork message and steers or starts a turn with it.
│   │   │   │   ├── mapping.ts                    Pure translation of the fork's records into contract shapes: session summaries, turn results, harnesses and the…
│   │   │   │   ├── modelSelection.ts             Changing a t3 session's model and thinking level (`setModel`, capability `modelSwitch`) on the fork's…
│   │   │   │   ├── nativeImport.ts               Native import on the t3 fork: one Pi session file becomes an idle `pi-bare` session continuing on a copy of it.
│   │   │   │   ├── pendingMessages.ts            Pending messages on the t3 fork (`pendingMessages`): the steer and follow-up messages the harness has not read.
│   │   │   │   ├── piToolHooks.ts                How a pi-bare session on the t3 fork is gated and how its tool approval requests are read and answered.
│   │   │   │   ├── removeTurn.ts                 Removing a turn on the t3 fork (`removeTurn`, capability `checkpoints`): a rollback to the checkpoint before it.
│   │   │   │   ├── runHooks.ts                   Client-side run hooks (onRunEnd, onUsage, beforeTool) of one t3 Engine connection, driven by the fork's thread stream.
│   │   │   │   ├── sessionDeletion.ts            Deleting a t3 session (`deleteSession`, capability `delete`): the fork's harness-neutral `thread.delete`.
│   │   │   │   ├── sessionListing.ts             Finding and organising sessions on the t3 fork: listing, search, archive and pin.
│   │   │   │   ├── sessionSetup.ts               Replacing a t3 session's agent definition (`setAgent`); declares no capability: `setAgent` needs none.
│   │   │   │   ├── statusItems.ts                Status lines on the t3 fork (capability `statusItems`): Pi's extension status lines as `status` transcript items.
│   │   │   │   ├── threadRuns.ts                 Follows one thread's runs over the fork's `orchestration.subscribeThread` stream until a condition holds. One…
│   │   │   │   ├── toolHookExtension.ts          Pi extension file loaded into t3-run pi-bare sessions that asks the adapter to approve each gated tool call.
│   │   │   │   ├── transcript.ts                 A session's transcript on the t3 fork and the images it references.
│   │   │   │   ├── transcriptItems.ts            Pure mapping of one fork turn item to the contract's transcript items. Used by `transcript.ts` for stored items and…
│   │   │   │   ├── turnControl.ts                Turn control on the t3 fork: starting a turn with its delivery (`send`, `steer`, `queue`) and `interrupt`.
│   │   │   │   ├── usage.ts                      The subscription meters of the logins a t3 harness uses (`usage`, capability `usage`).
│   │   │   │   ├── wire.ts                       The t3 adapter's client for the fork's wire: one authenticated WebSocket speaking Effect RPC with JSON serialization,…
│   │   │   │   └── wireTypes.ts                  The t3 fork's payload fields the adapter reads, declared by hand: only those fields, in their encoded JSON form. Source…
│   │   │   └── tools/                            ?
│   │   │       ├── index.ts                      Entry `harness-bridge/tools`: the tool server kit, built on the engine contract only (no t3 adapter import).
│   │   │       ├── listTools.ts                  Lists the tools an HTTP MCP server offers, with the size of each tool's definition in characters.
│   │   │       ├── mcp.ts                        The MCP side of the tool server (contract `tool-server`, "/mcp"), on the official `@modelcontextprotocol/sdk`: one…
│   │   │       ├── sessionEvents.ts              Wake lines, UI-only parts, status lines and notices of sessions the engine does not wake (fixed-token clients), served…
│   │   │       ├── tokenStore.ts                 The tool server's tokens (contract `tool-server`, "Tokens"): issued tokens (one per thread, bound to its session) and…
│   │   │       ├── toolServer.ts                 Creates the tool server (contract `tool-server`): one loopback HTTP server that is the MCP server of every thread.
│   │   │       └── types.ts                      Types of the tool server kit (`harness-bridge/tools`): one MCP server over HTTP that serves a consumer's tools to every…
│   │   ├── t3-fork.pin                           ?
│   │   └── tsconfig.json                         ?
│   └── memory-store/                             ?
│       ├── .docs/                                ?
│       │   ├── map/                              ?
│       │   │   ├── .gitignore.md                 ?
│       │   │   ├── DECISIONS.md.md               ?
│       │   │   ├── README.md.md                  ?
│       │   │   ├── bun.lock.md                   ?
│       │   │   ├── factory.yaml.md               ?
│       │   │   ├── package.json.md               ?
│       │   │   ├── ts.md                         ?
│       │   │   ├── ts/                           ?
│       │   │   │   ├── cli.md                    ?
│       │   │   │   ├── cli/                      ?
│       │   │   │   │   └── main.ts.md            ?
│       │   │   │   ├── index.ts.md               ?
│       │   │   │   ├── lock.ts.md                ?
│       │   │   │   ├── log.md                    ?
│       │   │   │   ├── log/                      ?
│       │   │   │   │   ├── index.ts.md           ?
│       │   │   │   │   └── records.ts.md         ?
│       │   │   │   ├── render.md                 ?
│       │   │   │   ├── render/                   ?
│       │   │   │   │   ├── sync.ts.md            ?
│       │   │   │   │   └── tree.ts.md            ?
│       │   │   │   ├── store.md                  ?
│       │   │   │   ├── store/                    ?
│       │   │   │   │   ├── index.ts.md           ?
│       │   │   │   │   ├── memory.ts.md          ?
│       │   │   │   │   ├── paths.ts.md           ?
│       │   │   │   │   ├── read.ts.md            ?
│       │   │   │   │   └── write.ts.md           ?
│       │   │   │   ├── user_memory.md            ?
│       │   │   │   ├── user_memory/              ?
│       │   │   │   │   ├── edit.ts.md            ?
│       │   │   │   │   ├── index.ts.md           ?
│       │   │   │   │   ├── lines.ts.md           ?
│       │   │   │   │   ├── pages.ts.md           ?
│       │   │   │   │   ├── prompt.ts.md          ?
│       │   │   │   │   ├── tools.ts.md           ?
│       │   │   │   │   └── topics.ts.md          ?
│       │   │   │   └── util.ts.md                ?
│       │   │   └── tsconfig.json.md              ?
│       │   └── module-map.md                     ?
│       ├── .gitignore                            ?
│       ├── DECISIONS.md                          ?
│       ├── README.md                             ?
│       ├── apps/                                 ?
│       │   └── repo-map-explorer/                ?
│       │       ├── .gitignore                    ?
│       │       ├── Cargo.lock                    ?
│       │       ├── Cargo.toml                    Linux desktop shell of the repo-map explorer: one Tauri window over the explorer page of a chosen server.
│       │       ├── build.rs                      Tauri build step: embeds tauri.conf.json, the capabilities and the icons into the binary, and declares the app's…
│       │       ├── capabilities/                 ?
│       │       │   └── default.json              ?
│       │       ├── icons/                        ?
│       │       │   ├── 128x128.png               ?
│       │       │   ├── 256x256.png               ?
│       │       │   ├── 32x32.png                 ?
│       │       │   ├── 512x512.png               ?
│       │       │   └── icon.svg                  ?
│       │       ├── mise.toml                     Build toolchain and the build-and-install command of the repo-map explorer app. Once per checkout: `mise trust && mise…
│       │       ├── page/                         ?
│       │       │   ├── address.ts                Normalises an explorer server address as a user pastes it into the absolute page URL the app's window loads.
│       │       │   ├── index.html                ?
│       │       │   ├── main.ts                   The app's own page: asks for the explorer server's address, stores it and replaces itself with the explorer page.
│       │       │   ├── shell.ts                  The script the app runs at the start of every page its window shows: the explorer and the app's own page.
│       │       │   └── zoom.ts                   The page zoom the app's keys and Ctrl+wheel ask for (contract explorer-app, "Keys the app owns").
│       │       ├── src/                          ?
│       │       │   └── main.rs                   ! Opens the app's one window over the explorer page and keeps its settings (contract explorer-app). ! ! - The window…
│       │       └── tauri.conf.json               ?
│       ├── package.json                          ?
│       ├── ts/                                   ?
│       │   ├── cli/                              ?
│       │   │   └── main.ts                       The memory-store command: parses argv, makes one store call, renders its result.
│       │   ├── index.ts                          memory-store library entry.
│       │   ├── lock.ts                           Pid lock files for one writer process at a time per path, Linux only (/proc).
│       │   ├── log/                              ?
│       │   │   ├── index.ts                      Log surface: the log primitive (records).
│       │   │   └── records.ts                    The append-only log primitive: typed records, Log class with folds, schemas for audiences, and the tool-facing Role.
│       │   ├── render/                           ?
│       │   │   ├── sync.ts                       Make a folder hold exactly a set of rendered pages (contract markdown-sync): the one page sync of the user_memory…
│       │   │   └── tree.ts                       Renders a nested-bullet tree of nodes with one-line descriptors (contract tree-render); pure, no I/O.
│       │   ├── repo_map/                         ?
│       │   │   ├── DECISIONS.md                  ?
│       │   │   ├── README.md                     ?
│       │   │   ├── affected-tests.ts             Affected tests: which test files a set of changed paths can affect, or `all` with one reason (contract…
│       │   │   ├── analysis/                     ?
│       │   │   │   ├── cache.ts                  Content-keyed parse cache of tree-sitter extractions under the store's .repo-map-cache directory.
│       │   │   │   ├── extract.ts                The per-file pass: text + language unit -> extraction. The only code that holds a syntax tree.
│       │   │   │   ├── fixtures/                 ?
│       │   │   │   │   └── faulty-worker.ts      Test-only parse worker entry (ts/analysis/pool.test.ts): extracts like ../worker.ts, except for a path naming a fault,…
│       │   │   │   ├── grammars.ts               The tree-sitter runtime and its grammars: the only code that imports web-tree-sitter and locates tree-sitter-wasms.
│       │   │   │   ├── index.ts                  The source analysis of repo-map (contract repo-map-source-analysis): language support, imports resolved to files,…
│       │   │   │   ├── languages/                ?
│       │   │   │   │   ├── comments.ts           The documentation of units whose doc comment is a `/** … *\/` block or a run of line comments directly above a…
│       │   │   │   │   ├── fixtures/             ?
│       │   │   │   │   │   ├── python/           ?
│       │   │   │   │   │   │   ├── definitions.py  ?
│       │   │   │   │   │   │   ├── exported.py   ?
│       │   │   │   │   │   │   ├── shadowing.py  ?
│       │   │   │   │   │   │   └── syntax_error.py  ?
│       │   │   │   │   │   ├── rust/             ?
│       │   │   │   │   │   │   ├── Cargo.toml    ?
│       │   │   │   │   │   │   └── src/          ?
│       │   │   │   │   │   │       ├── app.rs    ?
│       │   │   │   │   │   │       ├── app/      ?
│       │   │   │   │   │   │       │   └── handler.rs  ?
│       │   │   │   │   │   │       ├── broken.rs  ?
│       │   │   │   │   │   │       ├── lib.rs    ?
│       │   │   │   │   │   │       ├── store.rs  ?
│       │   │   │   │   │   │       └── util/     ?
│       │   │   │   │   │   │           ├── mod.rs  ?
│       │   │   │   │   │   │           └── shape.rs  ?
│       │   │   │   │   │   └── typescript/       ?
│       │   │   │   │   │       ├── import-like-text.js  ?
│       │   │   │   │   │       ├── imports-and-exports.ts  ?
│       │   │   │   │   │       ├── shadowing.ts  ?
│       │   │   │   │   │       ├── syntax-error-with-imports.ts  ?
│       │   │   │   │   │       └── syntax-error.ts  ?
│       │   │   │   │   ├── index.ts              The registry of language units: every unit of contract repo-map-language-units, found by file extension.
│       │   │   │   │   ├── python.ts             The unit python (.py).
│       │   │   │   │   ├── rust.ts               The unit rust (.rs).
│       │   │   │   │   ├── typescript.ts         The units typescript (.ts .mts .cts), tsx (.tsx), javascript (.js .mjs .cjs) and jsx (.jsx): one set of queries,…
│       │   │   │   │   └── unit.ts               The shape of a language unit: what the generic layer (ts/analysis/extract.ts, ts/analysis/resolve.ts) needs to read one…
│       │   │   │   ├── pool.ts                   Extraction of a read's files on worker threads (contract parallel-parse): the files the parse cache lacks are extracted…
│       │   │   │   ├── resolve.ts                Resolution: extraction + path + context -> FileAnalysis. Runs on every call; reads nothing but its arguments.
│       │   │   │   ├── types.ts                  The shapes of repo-map's source analysis (contract repo-map-source-analysis): what ts/analysis/index.ts answers per…
│       │   │   │   └── worker.ts                 Entry of a parse worker started by ./pool.ts: extracts each file sent to it with ./extract.ts, the language unit found…
│       │   │   ├── cli.ts                        ★ The command repo-map: `repo-map guidance [<repo-path>]`, `repo-map render <name or path> [--out <dir>]`, `repo-map…
│       │   │   ├── cli/                          ?
│       │   │   │   ├── affected-tests.ts         `repo-map affected-tests <name or path> [--base <commit>] [--format <text|json>] [<changed path>...]`: prints the test…
│       │   │   │   ├── guidance.ts               `repo-map guidance [<repo-path>]`: prints what a note writer of the repository receives (readWriterGuidance).
│       │   │   │   ├── render.ts                 `repo-map render <name or path> [--out <dir>]`: writes the map of one repository as markdown (renderMap of the contract…
│       │   │   │   ├── repository.ts             The repository argument of the commands `repo-map [<name>|<path>]` and `repo-map render <name or path>`.
│       │   │   │   └── visualize.ts              `repo-map [<name>|<path>] [--no-open] [--port <n>] [--host <address>] [--allow-host <name>]... [--export <dir>]`: the…
│       │   │   ├── deploy/                       ?
│       │   │   │   └── repo-map-explorer.service  systemd user unit: serves the repo-map explorer of the checkout ~/git/gigachad-bot on 127.0.0.1:4350 for Tailscale…
│       │   │   ├── git.ts                        The git helpers of repo-map: the only place that starts a git process.
│       │   │   ├── index.ts                      repo-map: directory pages with structured overviews, the module map, file notes with entry lines (read, write, confirm,…
│       │   │   ├── module-map/                   ?
│       │   │   │   ├── index.ts                  Module map entry: the tree, the entry of each shown file and rendering, composed into one read.
│       │   │   │   ├── module-lines.ts           The line of each file of the module map: the first paragraph of its header comment, joined into one line.
│       │   │   │   ├── render.ts                 Renders the module map text and picks the paths of a narrow map; pure, no I/O.
│       │   │   │   ├── test-support.ts           Shared test helpers of repo-map: temporary repositories and temporary directories (e.g. a memory-store root), removed…
│       │   │   │   └── tree.ts                   The tree of the module map: every tracked file and its folders, minus test files and what .repomapignore excludes.
│       │   │   ├── notes/                        ?
│       │   │   │   ├── guidance.ts               The texts that tell writers of file notes and directory overviews, and readers of notes, how to use them, for tool…
│       │   │   │   ├── interfaces.ts             The interface rows of a repository: every name each file offers, with the files importing it.
│       │   │   │   ├── read.ts                   Reads of file notes: each file of the module tree with its note, state and import edges, on the working tree or at a…
│       │   │   │   ├── render.ts                 Renders file notes as compact markdown for agents (tool answers, contexts) and people (the CLI).
│       │   │   │   ├── snapshot.ts               One read of a repository's whole map: every file with its note, state and edges, every directory with its overview.
│       │   │   │   ├── status.ts                 The single state rule of a file of the map, by content only; pure, no I/O.
│       │   │   │   ├── types.ts                  The public shapes of file notes: states, notes, file views, the repository snapshot and write requests.
│       │   │   │   ├── versions.ts               Stored versions of file notes: one add-only log per file, confirmations stored without text.
│       │   │   │   └── write.ts                  The writing of file notes: `writeNote` and `confirmNotes` of the notes contract.
│       │   │   ├── pages/                        ?
│       │   │   │   ├── overviews.ts              Stored versions of directory overviews: one add-only log per directory, with compare-and-append against a base version.
│       │   │   │   ├── page.ts                   The page of a directory at a commit and the writing of its overview: `readPage` and `writeOverview`.
│       │   │   │   ├── render.ts                 Renders a directory page as compact markdown for agents (tool answers, contexts) and people (the CLI).
│       │   │   │   └── staleness.ts              The single staleness rule of overviews: the baseline of a page and the reasons between two baselines. Pure, no I/O.
│       │   │   ├── render/                       ?
│       │   │   │   ├── pages.ts                  Build every rendered page of a repository's map from one RepositorySnapshot; pure, no I/O.
│       │   │   │   └── render.ts                 Render a repository's map as markdown files into an output directory: `renderMap` of the contract repo-map-render.
│       │   │   ├── store.ts                      Locates a repository's repo-map store under the memory-store root and gives the checked read of a store log.
│       │   │   ├── types.ts                      The shapes of repo-map's directory pages: data, write request and result, and the error class.
│       │   │   ├── views/                        ?
│       │   │   │   ├── render.ts                 Renders the repository index and the map views as compact markdown for agents and people; pure, no I/O, never parsed.
│       │   │   │   ├── types.ts                  The shapes of the views on the computed map: the repository index and the views of directories and files by detail…
│       │   │   │   └── views.ts                  The views on the computed map: the repository index and the views of directories and files by detail level.
│       │   │   └── visualize/                    ?
│       │   │       ├── assets.ts                 The viewer's assets: `loadViewerAssets` of the contract repo-map-visualize, the only code reading the package's own…
│       │   │       ├── client-lib.ts             The viewer page's pure helpers shared by several browser modules: escaping, state order/colours/labels, the URL…
│       │   │       ├── client.ts                 The entry of the viewer's browser bundle: creates the app store, mounts the shell and the four panels, and owns the…
│       │   │       ├── client/                   ?
│       │   │       │   ├── app.ts                The explorer's app store (contract explorer-client): state, events, URL fragment navigation, history, title, theme,…
│       │   │       │   ├── canvas-lib.ts         The canvas's pure logic: the deterministic layout of the directory tree, folding (which node stands for which at a…
│       │   │       │   ├── canvas.css            The canvas's content (client/canvas.ts), inside #canvas: the drawing surface, the fit, imports and focus controls, and…
│       │   │       │   ├── canvas.ts             The centre canvas (region `#canvas`): the repository as nested circles on an infinite canvas with semantic zoom, its…
│       │   │       │   ├── data.ts               The one home of "static copy or served": the static copy's document, or GET requests to the server's API.
│       │   │       │   ├── dom.ts                DOM helpers every browser module of the viewer shares: element lookup and the one place HTML reaches the DOM.
│       │   │       │   ├── palette-lib.ts        The search palette's pure logic: ranking the search index's entries for a query and marking what matched.
│       │   │       │   ├── palette.css           The search palette (client/palette.ts) inside #palette: a blurred backdrop over the page and a floating card with the…
│       │   │       │   ├── palette.ts            The search palette (region `#palette`): an overlay that ranks the shown repository's nodes as the user types and…
│       │   │       │   ├── shell.ts              The page's frame around the regions: the top bar's buttons, the left sidebar's collapse and the right page panel's…
│       │   │       │   ├── sidebar-lib.ts        The sidebar's pure logic: the file tree model of a graph document and the rows a set of open directories shows.
│       │   │       │   ├── sidebar.css           The sidebar (client/sidebar.ts) inside #sidebar: the sticky header with the repository switcher and the search trigger,…
│       │   │       │   ├── sidebar.ts            The left sidebar (region `#sidebar`): the repository switcher, the search trigger and the repository's file tree.
│       │   │       │   ├── test-fixtures.ts      Graph nodes, a small graph and a note shared by the tests of the viewer's pure browser logic; never bundled.
│       │   │       │   ├── wiki-lib.ts           The wiki panel's pure logic: the HTML of a node's page (contract explorer-api `NodePage`) and of the stand-in the panel…
│       │   │       │   ├── wiki.css              The wiki panel's page (client/wiki.ts and wiki-lib.ts), inside #wiki: head, sections, path lists, interfaces and…
│       │   │       │   └── wiki.ts               The right panel (region `#wiki`): the store's page of the selected node (contract explorer-api `NodePage`).
│       │   │       ├── export.ts                 The viewer's static copy: `exportViewer` of the contract repo-map-viewer writes the page, its assets and the documents…
│       │   │       ├── fonts/                    ?
│       │   │       │   ├── JetBrainsMono-Variable.woff2  ?
│       │   │       │   ├── LICENSE.OFL-1.1.txt   ?
│       │   │       │   └── Outfit-Variable.woff2  ?
│       │   │       ├── graph.ts                  The viewer's document builder: a repository snapshot as the graph of files and directories the page draws.
│       │   │       ├── page.ts                   The viewer's HTML: one template for the served page and the static copy, plus the content security policy both carry.
│       │   │       ├── server.ts                 The viewer's server: `startViewer` of the contract repo-map-viewer serves the page, its assets and every known…
│       │   │       ├── styles.css                The viewer's look follows gigachad-bot's UI: warm near-black or warm paper surfaces, ink instead of a colour accent,…
│       │   │       ├── types.ts                  The viewer's shared shapes: the graph document of a repository, the static copy's document and the assets.
│       │   │       └── vendor/                   ?
│       │   │           ├── LICENSE.d3-hierarchy.txt  ?
│       │   │           ├── LICENSE.dompurify-apache-2.0.txt  ?
│       │   │           ├── LICENSE.dompurify-mpl-2.0.txt  ?
│       │   │           ├── LICENSE.marked.txt    ?
│       │   │           ├── LICENSE.openwiki.txt  ?
│       │   │           ├── marked.min.js         marked v12.0.2 - a markdown parser Copyright (c) 2011-2024, Christopher Jeffrey. (MIT Licensed)…
│       │   │           └── purify.min.js         ! @license DOMPurify 3.4.12 | (c) Cure53 and other contributors | Released under the Apache license 2.0 and Mozilla…
│       │   ├── store/                            ?
│       │   │   ├── index.ts                      Store surface: wave ts/store exports the memory store API here.
│       │   │   ├── memory.ts                     The memory file on disk.
│       │   │   ├── paths.ts                      Path validation and resolution: segments, root, memory_stores, declared targets of reads and writes.
│       │   │   ├── read.ts                       Listing and reading of memory_stores; takes no lock and writes nothing.
│       │   │   └── write.ts                      Mutating operations of the memory store: create a memory_store and apply add/update/retire ops under the root lock.
│       │   ├── user_memory/                      ?
│       │   │   ├── edit.ts                       Every write of the user_memory plugin: batched topic edits, all-or-nothing per topic, under one writer lock.
│       │   │   ├── index.ts                      Library entry of the user_memory plugin, published as `memory-store/user-memory` (package.json `exports`).
│       │   │   ├── lines.ts                      The one line format of every text the user_memory plugin answers agents (contract user-memory-text).
│       │   │   ├── pages.ts                      Markdown pages of user memory (contract user-memory-plugin, section Markdown pages): one page per topic, for a person…
│       │   │   ├── prompt.ts                     The memory rules and a thread's prompt block of the user_memory plugin (contracts user-memory-plugin and…
│       │   │   ├── tools.ts                      The user_memory plugin's four agent tools: definitions for MCP and one call entry (contracts user-memory-plugin and…
│       │   │   └── topics.ts                     Topics of the user_memory plugin: the entry's data types, its error, where topics live and the reads (contract…
│       │   └── util.ts                           Shared helpers of the library: the one error class, tolerant JSON-lines parsing and atomic file writes.
│       └── tsconfig.json                         ?
├── pi-extensions/                                The repository's own Pi extensions, loaded into Pi threads by the roles that list them, or into terminal Pi.
│   ├── README.md                                 ?
│   ├── files.ts                                  `/files`: pick a file the current branch changed through `edit` or `write`, then open it.
│   ├── tool-server-wake.ts                       Wakes terminal Pi for gigachad's MCP tool server: the server's wake lines start a turn, its UI-only parts show in the…
│   └── tsconfig.json                             ?
├── pi-host/                                      pi-host: the Bun service holding the completion gateway, engine bridge, MCP tool server, user memory and browsers.
│   ├── extensions/                               Pi extensions pi-host ships for the t3 engine's Pi threads: the gateway provider and the user memory prompt block.
│   │   ├── gateway-provider.ts                   Pi extension every role (`roles/*.role.md`) loads into the t3 engine's Pi threads: the provider `gateway`, pi-host's…
│   │   └── user-memory.ts                        Pi extension the remembering roles (`roles/*.role.md` that list the user memory tools) load into their Pi threads:…
│   ├── package.json                              Manifest of pi-host, a member of the root bun workspace.
│   ├── src/                                      Source of pi-host, the Bun service for the completion gateway, engine bridge, tool server, memory and browsers.
│   │   ├── auth.ts                               Loads pi-host's two bearer tokens and checks Origin and token on every request.
│   │   ├── engine/                               Serves the chosen agent engine (t3, or Pi composed with t3) to the backend and turns a thread's place into its setup.
│   │   │   ├── engineChoice.ts                   The agent engine pi-host serves, chosen once at start from `GIGACHAD_ENGINE` (contract engine-choice, "The setting").
│   │   │   ├── factoryGrants.ts                  Issues, binds and revokes threads' grants on agent-factory's tool server via the factory CLI, recording bound grants.
│   │   │   ├── index.ts                          Serves harness-bridge's Engine (the t3 engine) to the backend: call, resolve and image routes and an event socket.
│   │   │   ├── piService.ts                      Keeper of the Pi engine service: run by run-pi-engine.sh as the main process of gigachad-bot-pi-engine.service (or of…
│   │   │   ├── piThreads.ts                      The Engine pi-host serves on the Pi engine (contract engine-choice, "Ids on pi"): harness-bridge's Pi engine composed…
│   │   │   ├── roleDefinition.ts                 Resolves a role thread's place through harness-bridge and completes its agent definition and tool grants.
│   │   │   └── threadSetup.ts                    Turn-start refresh: re-resolves a role thread's place before each turn and applies it when its config version changed.
│   │   ├── gateway/                              ?
│   │   │   ├── completions.ts                    `POST /v1/chat/completions`: OpenAI chat completions over pi-ai, stream and non-stream.
│   │   │   ├── extension.ts                      Absolute path of the `gateway-provider` Pi extension that points a Pi child at this pi-host's `/v1`.
│   │   │   ├── index.ts                          OpenAI-compatible completion gateway (/v1/models, /v1/chat/completions) and /usage over Pi's model runtime.
│   │   │   ├── models.ts                         Model listing and lookup for the completion gateway, limited to the allowed providers and the user's Vibe plan.
│   │   │   ├── omp.ts                            OMP gateway: Anthropic chat completions through `omp auth-gateway`, the path that worked before the Pi migration.
│   │   │   ├── openai.ts                         OpenAI chat-completions wire types the gateway accepts and the HTTP error it maps to a status.
│   │   │   ├── pi-usage-meters.d.ts              Types for the two `pi-usage-meters` core helpers pi-host uses (the package ships plain JS).
│   │   │   ├── previewModel.ts                   Environment pin (GIGACHAD_PREVIEW_MODEL) that forces every model call of one pi-host onto a single model.
│   │   │   ├── request.ts                        OpenAI request -> pi-ai context and stream options.
│   │   │   ├── response.ts                       pi-ai results -> OpenAI chat-completion bodies and SSE chunks.
│   │   │   ├── runtime.ts                        Pi's model runtime for the gateway and /usage: Pi's registry, `auth.json` and token refresh.
│   │   │   └── usage.ts                          `GET /usage`: the subscription quota of every configured provider, cached process-wide for 60 s.
│   │   ├── json.ts                               True for a plain JSON object (not null, not an array).
│   │   ├── memory/                               ?
│   │   │   └── routes.ts                         The Memory window's routes (contract user-memory-wiring, "pi-host Memory routes"): a thin translation of HTTP to…
│   │   ├── server.ts                             pi-host's Bun HTTP+WS server entry: auth, then the gateway, engine, memory, tool server and browser stream routes.
│   │   └── tools/                                ?
│   │       ├── backend.ts                        pi-host's side of the backend's secrets, UI-only parts and tool-server thread items (contract gigachad-tool-server,…
│   │       ├── browser.ts                        The `browser` tool of gigachad's MCP tool server (contract session-browser): the model drives its thread's own Chrome…
│   │       ├── browserSessions.ts                The adapter to agent-browser (contract session-browser): one headless Chrome per agent thread, driven by the `browser`…
│   │       ├── browserStream.ts                  Browser stream route `WS /browser/stream?session=<SessionId>` (contract session-browser, "pi-host stream route").
│   │       ├── childEnv.ts                       The environment a tool process or pi-host's `pi --version` inherits: an allowlist over pi-host's own environment.
│   │       ├── deps.ts                           The seam of gigachad's MCP tool server (contract gigachad-tool-server, "Seam types"): what every tool module…
│   │       ├── host.ts                           Starts pi-host's gigachad MCP tool server with its tools, persistent token state and secret handling.
│   │       ├── index.ts                          Registry of the tool factories served by gigachad's MCP tool server; a role may list only tools from these.
│   │       ├── intercom.ts                       The `intercom` tool of gigachad's MCP tool server (contract gigachad-tool-server): sessions of any harness message each…
│   │       ├── memory.ts                         The user-memory MCP tools (tree, read, remember, edit) as a thin adapter over memory-store.
│   │       ├── process.ts                        The `terminal` tool of gigachad's MCP tool server (contract gigachad-tool-server): long-running and interactive…
│   │       ├── secrets.ts                        The request_secret and list_secrets MCP tools; neither ever returns a secret value.
│   │       └── web.ts                            The web_search and web_fetch MCP tools, ported from pi-web-access, configured by the owner's web-search.json.
│   └── tsconfig.json                             ?
├── pyproject.toml                                ?
├── redeploy.sh                                   The one production deploy entry point, from a clean environment (`env -i`), so nothing inherited from the calling shell…
├── roles/                                        Agent role files: templates over harness-bridge's places giving each thread role its gigachad-specific setup.
│   ├── coding.role.md                            Base role of agent threads: gigachad's defaults, built-in tools, tool server and repository Pi extensions.
│   ├── supervisor.role.md                        Role of supervisor threads: includes coding, adds agent-factory's MCP tools, hides memory and the factory Pi extension.
│   ├── workbench-canvas.role.md                  Role of the canvas workbench chat: includes coding, adds the kind's prompt as a context file, hides user memory.
│   ├── workbench-latex.role.md                   Role of the latex workbench chat: includes coding, adds the kind's prompt as a context file, hides user memory.
│   ├── workbench-markdown.role.md                Role of the markdown workbench chat: includes coding, adds the kind's prompt as a context file, hides user memory.
│   ├── workbench-notebook.role.md                Role of the notebook workbench chat: includes coding, adds the kind's prompt as a context file, hides user memory.
│   └── workbench-pdf.role.md                     Role of the pdf workbench chat: includes coding, adds the kind's prompt as a context file, hides user memory.
├── run-backend.sh                                Starts the backend (development or --prod) with PostgreSQL, C4 and Jupyter services; any one ending stops the rest.
├── run-frontend.sh                               Starts the frontend dev server on 127.0.0.1:2999 after installing its Python and frontend dependencies.
├── run-learnharness.sh                           Serves LearnHarness, the learn mode's teaching surface.
├── run-pi-engine.sh                              Starts the Pi engine: harness-bridge's long-lived Pi service, holding the Pi processes of the threads pi-host's engine…
├── run-pi-host.sh                                Starts pi-host (pi-host/): the completion gateway, usage service and engine bridge the backend talks to.
├── run-preview-gate.sh                           Serves the factory preview gate on 127.0.0.1:30185, the one address a browser reaches every factory preview through…
├── run-t3-engine.sh                              Starts the t3 engine: the gigachad t3 fork's headless server, which runs the agent threads pi-host's engine bridge…
├── run.sh                                        Starts the development stack: the Pi engine, pi-host, the t3 engine, the preview gate, backend, frontend and…
├── scripts/                                      ?
│   ├── check.sh                                  Moved to factory/gates.sh. Kept for factory tasks started before the move: their `factory.yaml` still names this path.
│   ├── dev-db-from-prod.sh                       Replace the dev database with a copy of production's, so the dev stack can try anything on real data. Reads production…
│   ├── setup-postgres.sh                         Bootstrap only the development database, never the application servers.
│   └── sync-factory-answers.sh                   Copies the installed factory release's answer types into src/frontend/lib/factory-answers/, which the frontend imports…
├── src/                                          ?
│   ├── backend/                                  The FastAPI backend: app assembly, identity and access gates, background services and one router file per route family.
│   │   ├── __init__.py                           ?
│   │   ├── http_plumbing.py                      HTTP plumbing shared by the routes: exception-to-status mapping, SSE responses, inline image decoding and response…
│   │   ├── identity.py                           Trusted Tailnet identity and browser-device registration.
│   │   ├── install_deps.py                       Dev-time installer of the locked Python and npm dependencies, repairing a stale lock outside production.
│   │   ├── jupyter_service.py                    The Jupyter service: the one process that runs the Jupyter Server, its kernels and the map from notebook to kernel.
│   │   ├── learnharness_gate.py                  Tailnet identity gate in front of LearnHarness, for browsers on other devices.
│   │   ├── preview_gate.py                       Identity gate proxying every factory preview through one loopback port, admitting only host-capable logins.
│   │   ├── reverse_proxy.py                      Reverse-proxy plumbing shared by the Tailnet gates (LearnHarness, factory previews) and the Jupyter proxy route.
│   │   ├── routes/                               FastAPI routers of the backend: one file per route family, mounted by server.py under /api.
│   │   │   ├── __init__.py                       ?
│   │   │   ├── architecture.py                   HTTP boundary for per-project LikeC4 architecture workspaces.
│   │   │   ├── assets.py                         Authenticated byte serving for stored assets, always scoped to the requesting user's store.
│   │   │   ├── canvases.py                       HTTP and SSE adapters for transactional collaborative canvas mutations.
│   │   │   ├── chat.py                           The non-Pi chat's completion route: one SSE turn, plain or through the built-in tool loop.
│   │   │   ├── config.py                         `/api/config`: the login's model defaults and host-only capabilities. `/api/settings`: the user's settings.
│   │   │   ├── decisions.py                      `/api/decisions/*`: decision asks and "Decided for you" entries for logins with host access (contract…
│   │   │   ├── deploy.py                         ?
│   │   │   ├── deps.py                           FastAPI dependencies shared by the routes: per-request user stores, services and access checks.
│   │   │   ├── dictation.py                      Dictation: a browser recording is transcribed by the host's voxtype, which uses the host's own (GPU) transcription…
│   │   │   ├── documents.py                      Document routes for the file-tree document feature.
│   │   │   ├── factory.py                        `/api/factory/*`: the factory core's actions for logins with host access (`backend.identity.HOST_CAPABILITY`).
│   │   │   ├── factory_preview.py                `/api/factory/tasks/{id}/preview*`: start, read and stop the preview of a factory task, for logins with host access.
│   │   │   ├── file_attach.py                    Attaching file-root files to chats and projects as live references.
│   │   │   ├── file_git.py                       Git views of file roots: working-tree diffs against HEAD, and the worktrees of a mounted clone.
│   │   │   ├── file_roots.py                     File-root routes: mounts, their trees, host browsing, and reading and writing mounted files. The API owns every…
│   │   │   ├── file_watch.py                     Live file change reports for signed-in logins: `WS /api/files/watch`.
│   │   │   ├── files.py                          `/api/files`: a chat's uploads: store one, parse several for attachment, delete one with what was derived from it.
│   │   │   ├── fileviewer.py                     Generic file-viewer routes backing the reusable ``FileViewer`` primitive.
│   │   │   ├── histories.py                      Chat history routes: list, search, load, save, move, branch, merge and delete chats of the login.
│   │   │   ├── jupyter.py                        Jupyter notebooks for logins with host access (`backend.identity.HOST_CAPABILITY`), kernels run as the host user.
│   │   │   ├── latex.py                          LaTeX builds and tex projects (a folder holding a root `.tex` file), for logins with host access.
│   │   │   ├── learn.py                          ?
│   │   │   ├── models.py                         Model catalog, model settings, provider usage and prompt routes.
│   │   │   ├── neovim.py                         Neovim terminal sessions for logins with host access (`backend.identity.HOST_CAPABILITY`).
│   │   │   ├── ocr.py                            ?
│   │   │   ├── pi.py                             Pi-tab support routes: start-folder list (`/repos`), packages, file completion, pastes and memory editing.
│   │   │   ├── projects.py                       Project routes: catalog by slug, kanban cards, chat tabs, rename, archive, delete.
│   │   │   ├── schemas.py                        Request and response models shared across routes.
│   │   │   ├── share_links.py                    Share links over HTTP (`lib.share_links`).
│   │   │   ├── sync.py                           Server-sent delivery of the Postgres change log.
│   │   │   ├── terminal.py                       Shell terminal sessions for logins with host access (`backend.identity.HOST_CAPABILITY`).
│   │   │   ├── theme.py                          ?
│   │   │   ├── thread_workspace.py               `/api/threads/{thread_id}/workspace`: a thread's factory workspace and its live preview (contract thread-workspaces).
│   │   │   ├── threads.py                        The browser's /api/threads HTTP routes and sockets over the engine client, incl. imported threads and session import.
│   │   │   ├── tool_server.py                    Internal routes pi-host calls: secret requests, allow-listed secrets, UI parts, status items, thread config records.
│   │   │   ├── upstream.py                       ?
│   │   │   └── workbench.py                      Workbench files on disk and the chat threads of each file, opened as role workbench-<kind> in the file's folder.
│   │   ├── server.py                             Assembles the FastAPI backend: middleware, routers and the lifespan that starts its background tasks.
│   │   ├── sync.py                               Fan PostgreSQL change notifications out to per-user subscribers.
│   │   └── websocket_origin.py                   Which browser origins may reach the host (terminals, file watching, Jupyter kernels): WebSocket upgrades and changing…
│   ├── c4/                                       ?
│   │   ├── .npmrc                                Supply-chain hardening: no dependency install scripts, and only releases at least 7 days old.
│   │   ├── ast.ts                                Narrow types for the LikeC4 syntax-tree nodes the editor reads. Every grammar `$type` string and property shape lives…
│   │   ├── fqn.ts                                Dotted element FQNs (`shop.api.db`): parent, name and ancestry.
│   │   ├── layout.ts                             Saved positions, stored the LikeC4 way: one `.likec4/<viewId>.likec4.snap` per view, holding the whole laid-out view as…
│   │   ├── ops/                                  ?
│   │   │   ├── apply.ts                          Applies a batch of operations all or nothing, checking each edited model before moving on and carrying saved positions…
│   │   │   ├── context.ts                        What every planner works against: the parsed workspace, the window's file, and the syntax-tree-aware edit builders they…
│   │   │   ├── ids.ts                            Element ids: derived from titles, made unique.
│   │   │   ├── operation.ts                      The structured edits the UI requests, and what planning one produces.
│   │   │   ├── pins.ts                           Saved positions: following renames and applying `layout` patches.
│   │   │   ├── plan-delete.ts                    Planners that delete elements and connections, taking every use along.
│   │   │   ├── plan-elements.ts                  Planners that add elements and connections or edit their properties in place.
│   │   │   ├── plan-files.ts                     Planners that create whole files: systems, modules, saved views, a file's view.
│   │   │   ├── plan-move.ts                      Planner that moves an element, rewriting every reference to it.
│   │   │   ├── plan-views.ts                     Planners that edit a view's `include`/`exclude` rules, and the follow-up that makes a gesture's visible effect match…
│   │   │   ├── plan.ts                           One planner per operation: what source edits and position changes it makes.
│   │   │   └── text.ts                           Pure source-text helpers: edits, offsets, indentation and LikeC4 literals.
│   │   ├── package-lock.json                     ?
│   │   ├── package.json                          ?
│   │   ├── payload.ts                            Projects a parsed workspace into the plain JSON the backend and UI consume.
│   │   ├── server.ts                             Loopback-only JSON API for the FastAPI backend. Stateless: every request carries the workspace sources and every answer…
│   │   ├── tsconfig.json                         ?
│   │   └── workspace.ts                          Parses a LikeC4 workspace held in memory and indexes the syntax-tree nodes that ops/ edits surgically; payload.ts…
│   ├── config.py                                 Backend settings read from the environment: storage roots, CORS origins, production checks, the session sweep.…
│   ├── desktop/                                  ?
│   │   ├── .gitignore                            ?
│   │   ├── Cargo.lock                            ?
│   │   ├── Cargo.toml                            Linux desktop shell of GigaChad Bot: one Tauri window over the frontend's static export or, in dev mode, a server's…
│   │   ├── build.rs                              Tauri build step: embeds tauri.conf.json, the capabilities and the icons into the binary. The app manifest puts the…
│   │   ├── capabilities/                         ?
│   │   │   └── default.json                      ?
│   │   ├── icons/                                ?
│   │   │   ├── 128x128.png                       ?
│   │   │   ├── 256x256.png                       ?
│   │   │   ├── 32x32.png                         ?
│   │   │   └── 512x512.png                       ?
│   │   ├── mise.toml                             Pinned build toolchain of the desktop app, installed per user by `mise install` (see .docs/desktop.md).
│   │   ├── src/                                  ?
│   │   │   ├── main.rs                           ! Opens the app's one window in the stored mode and registers the plugins and app commands the frontend's ! platform…
│   │   │   ├── mode.rs                           ! The desktop app's two modes and its one stored setting, the server origin (contract desktop-mode). ! ! - prod: the…
│   │   │   └── updates.rs                        ! The two app commands through which the frontend updates the app from the rolling GitHub release. ! ! - The one…
│   │   └── tauri.conf.json                       ?
│   ├── frontend/                                 ?
│   │   ├── .npmrc                                Supply-chain hardening: no dependency install scripts, and only releases at least 7 days old.
│   │   ├── AGENTS.md                             BEGIN:nextjs-agent-rules
│   │   ├── CLAUDE.md                             ?
│   │   ├── app/                                  ?
│   │   │   ├── _components/                      ?
│   │   │   │   ├── App.tsx                       ?
│   │   │   │   ├── AppChrome.tsx                 ?
│   │   │   │   ├── AppEntry.dev.tsx              The app entry under `next dev` (aliased in `next.config.mjs` in place of `AppEntry.tsx`): rendered in the browser only.
│   │   │   │   ├── AppEntry.tsx                  The app as `app/page.tsx` renders it: server-rendered, then hydrated; the desktop app without a server address shows…
│   │   │   │   ├── AppShell.tsx                  The app's shell: the providers around the tabs, the tab manager with its chrome, and app-wide watchers.
│   │   │   │   ├── AppSidebar.tsx                Renders the app's one Sidebar for the tab in front, apart from every chat, so streamed tokens never re-render…
│   │   │   │   ├── TabContent.tsx                One tab's content: its chat, or the workspace item it shows (canvas, document, Pi thread, workbench, factory, learn)…
│   │   │   │   ├── WorkspaceSurface.tsx          The workspace's top bar and the surface of the tab's current mode (chat, Pi, canvas, document, workbench, factory,…
│   │   │   │   ├── deepLink.ts                   ?
│   │   │   │   └── useTabChat.ts                 One tab's chat: history, turns, attachments and shortcuts, run in every mode so the chat survives mode switches.
│   │   │   ├── fonts/                            ?
│   │   │   │   ├── ArchitectsDaughter-Regular.woff2  ?
│   │   │   │   ├── JetBrainsMono-Variable.woff2  ?
│   │   │   │   ├── Outfit-Variable.woff2         ?
│   │   │   │   ├── SymbolsNerdFont-LICENSE       ?
│   │   │   │   └── SymbolsNerdFontMono-Regular.woff2  ?
│   │   │   ├── globals.css                       The app's global stylesheet: theme tokens (dark default, `.light`), the Tailwind token mapping, glass mode and app-wide…
│   │   │   ├── layout.tsx                        The root layout of every page: fonts, metadata, and the inline head scripts that must run before hydration (UUID…
│   │   │   ├── m/                                ?
│   │   │   │   ├── canvas/                       ?
│   │   │   │   │   └── page.tsx                  The phone's canvas view `/m/canvas?key=`: one canvas full screen, read-only, by stored key or disk path.
│   │   │   │   ├── canvases/                     ?
│   │   │   │   │   └── page.tsx                  The phone's canvas channel `/m/canvases`: the global and per-project canvases, each opening `/m/canvas`.
│   │   │   │   ├── chat/                         ?
│   │   │   │   │   └── page.tsx                  The phone's chat session `/m/chat?file=<history file>` (contract mobile-ui): one saved chat in `ChatConversation`,…
│   │   │   │   ├── document/                     ?
│   │   │   │   │   └── page.tsx                  The phone's workbench document `/m/document?path=<listed path>` (contract mobile-ui): its rendered view and chat sheet.
│   │   │   │   ├── file/                         ?
│   │   │   │   │   └── page.tsx                  The phone's full-screen view of a canvas attachment window, `/m/file?kind=document|pdf|architecture&path=<path>`…
│   │   │   │   ├── layout.tsx                    The layout of the phone UI under `/m` (contract mobile-ui): a phone viewport drawn edge to edge (`viewport-fit=cover`),…
│   │   │   │   ├── page.tsx                      The phone UI's entry `/m`: a client redirect to the sessions channel (a static export has no server redirect).
│   │   │   │   ├── sessions/                     ?
│   │   │   │   │   └── page.tsx                  The phone's sessions channel `/m/sessions`: agent sessions and chats in one searchable list…
│   │   │   │   ├── thread/                       ?
│   │   │   │   │   └── page.tsx                  The phone's thread session `/m/thread?id=<thread id>` (contract mobile-ui): one agent thread in `ThreadConversation`,…
│   │   │   │   └── workbench/                    ?
│   │   │   │       └── page.tsx                  The phone's workbench channel `/m/workbench`: each project's Markdown and LaTeX documents, each opening `/m/document`.
│   │   │   ├── page.tsx                          The app's page: installs the data layer's browser/desktop platform before any request, then renders the app entry.
│   │   │   ├── present/                          ?
│   │   │   │   └── page.tsx                      The presentation window page (`/present?pdf=…&role=…&channel=…`) the LaTeX workbench's Present button opens.
│   │   │   └── share/                            ?
│   │   │       └── page.tsx                      The share link page (`/share#<secret>`): shows the one resource a link grants, full page.
│   │   ├── components/                           ?
│   │   │   ├── content/                          ?
│   │   │   │   ├── AssistantChat.tsx             A stateless-backend assistant chat: the whole history and system prompt go with every turn, one reply streams at a time.
│   │   │   │   ├── LaTeXMarkdown.tsx             Markdown renderer with KaTeX math, Mermaid and markmap diagrams, local file links and optional checkbox toggling.
│   │   │   │   ├── LazyPdfViewer.tsx             ?
│   │   │   │   ├── PdfViewer.tsx                 ?
│   │   │   │   ├── PlotElement.tsx               ?
│   │   │   │   ├── pdf/                          ?
│   │   │   │   │   ├── PdfPageSlot.tsx           ?
│   │   │   │   │   ├── PdfPages.tsx              ?
│   │   │   │   │   ├── PdfZoomControls.tsx       ?
│   │   │   │   │   ├── pdfCanvas.ts              ?
│   │   │   │   │   ├── pdfLayout.ts              ?
│   │   │   │   │   ├── pdfPageRegions.ts         ?
│   │   │   │   │   ├── pdfText.ts                ?
│   │   │   │   │   ├── pdfjsWorker.ts            ?
│   │   │   │   │   ├── usePdfPageWindow.ts       ?
│   │   │   │   │   └── usePdfZoom.ts             ?
│   │   │   │   └── plotTheme.ts                  ?
│   │   │   └── ui/                               ?
│   │   │       ├── AmbientCopy.tsx               ?
│   │   │       ├── ArchitectureIcon.tsx          Layered-plane glyph: a gridded top layer over two plain ones, drawn like lucide icons.
│   │   │       ├── BoardColumn.tsx               ?
│   │   │       ├── Collapse.tsx                  ?
│   │   │       ├── CommandPicker.tsx             ?
│   │   │       ├── Composer.tsx                  The composer card and its parts: the draft editor (`ComposerEditor`) over an action row with dictation and send/stop.…
│   │   │       ├── ComposerEditor.tsx            The draft editor of every composer: one CodeMirror 6 editor in markdown mode, controlled by its owner's draft string.
│   │   │       ├── ConnectionStatus.tsx          The data layer's aggregate connection state as an ambient indicator, hidden while it is `open`.
│   │   │       ├── ContainerCard.tsx             ?
│   │   │       ├── ContentArea.tsx               ?
│   │   │       ├── Dialog.tsx                    ?
│   │   │       ├── Disclosure.tsx                ?
│   │   │       ├── DocumentLoadState.tsx         ?
│   │   │       ├── ElevatedContainer.tsx         ?
│   │   │       ├── ErrorBoundary.tsx             ?
│   │   │       ├── ErrorText.tsx                 ?
│   │   │       ├── Field.tsx                     ?
│   │   │       ├── FloatingWindow.tsx            ?
│   │   │       ├── IconButton.tsx                ?
│   │   │       ├── InlineConfirm.tsx             ?
│   │   │       ├── InlineText.tsx                ?
│   │   │       ├── MenuPopover.tsx               ?
│   │   │       ├── ModalBackdrop.tsx             ?
│   │   │       ├── PanelToggleButton.tsx         ?
│   │   │       ├── PillPopover.tsx               Pill trigger with an animated popover panel, inline or portaled to `document.body` at the trigger. Traps: a portaled…
│   │   │       ├── PillTabs.tsx                  PillTabs: a row of rounded pill buttons choosing one value; plain buttons, or an ARIA tablist when given `tabs`.
│   │   │       ├── PopoverSelector.tsx           ?
│   │   │       ├── SaveAsModal.tsx               ?
│   │   │       ├── SelectionBubble.tsx           ?
│   │   │       ├── SidePanel.tsx                 Sidebar primitives: `SidePanel`, a floating card anchored to a window edge whose width eases open and closed and can be…
│   │   │       ├── Skeleton.tsx                  ?
│   │   │       ├── StatusDot.tsx                 ?
│   │   │       ├── StyledSelect.tsx              ?
│   │   │       ├── Switch.tsx                    ?
│   │   │       ├── TopBarFit.tsx                 What a conversation's top bar tells its controls about the room it has: `TopBar` (features/navigation) measures it and…
│   │   │       ├── TreeGuides.tsx                The tree look shared by the Plans tab's plan tree (features/pi/PlanTree.tsx) and the Docs tab's map tree…
│   │   │       ├── ViewSwitch.tsx                ?
│   │   │       ├── WorktreesIcon.tsx             Hierarchy glyph: one node branching into three, drawn like lucide icons.
│   │   │       ├── columnResize.tsx              Drag-to-resize helpers: the chat column's stored width with side edges, and a stored max-height hook with a top edge.
│   │   │       ├── composerEditor/               ?
│   │   │       │   ├── composerHighlighting.ts   Composer highlighting: colours the markdown draft as typed and marks skill, command and mention tokens.
│   │   │       │   ├── liveMath.ts               Composer live math: `$…$` and `$$…$$` render with KaTeX in place while no cursor or selection touches them, and show…
│   │   │       │   └── markdownEditing.ts        Markdown editing keys and typing aids for the composer's CodeMirror editor.
│   │   │       └── file-tree/                    ?
│   │   │           ├── FileTree.tsx              ?
│   │   │           ├── useFileTree.ts            ?
│   │   │           └── useInlineRename.ts        ?
│   │   ├── contexts/                             ?
│   │   │   ├── HostScaleContext.ts               ?
│   │   │   ├── ProjectContext.tsx                Project mutations (create, rename, archive, delete, document rename) bound to the shared project list.
│   │   │   ├── SettingsContext.tsx               App-wide settings from the backend config: tab defaults, the Neovim editor setting, host access; loads the per-user…
│   │   │   ├── StartupReadContext.tsx            Bounds the app's startup reads, reports failures in one banner and retries them without remounting the workspace.
│   │   │   ├── TabContext.tsx                    Defines a workspace tab and its item (what it shows), item builders, and the React contexts giving components their tab.
│   │   │   ├── UndoDeleteContext.tsx             ?
│   │   │   └── tabWorkingDirectory.ts            ?
│   │   ├── eslint.config.mjs                     Next's recommended React, hooks, a11y and TypeScript rules, plus folder boundaries: features own their domain, shared…
│   │   ├── features/                             ?
│   │   │   ├── ambient/                          ?
│   │   │   │   └── AmbientBackdrop.tsx           ?
│   │   │   ├── chat/                             ?
│   │   │   │   ├── ChatContainer.tsx             ?
│   │   │   │   ├── ChatPair.tsx                  ?
│   │   │   │   ├── ChatPicker.tsx                The Alt+C chat picker: every chat of the login grouped by project, searchable, with a preview of the highlighted one.
│   │   │   │   ├── ChatPreview.tsx               Read-only preview of a chat in the picker: its last turns read from its history file, cached per file version.
│   │   │   │   ├── ComposerDock.tsx              ?
│   │   │   │   ├── ContextUsage.tsx              The chat's context readout in the top bar: the last turn's tokens against the selected model's context window.
│   │   │   │   ├── EnabledToolsContext.tsx       ?
│   │   │   │   ├── attachToComposer.ts           Stages a file on the chat composer as a live reference; a failed read leaves the composer unchanged.
│   │   │   │   ├── attachments.ts                Chat attachment handling: normalizing stored URLs, the model-facing hidden content, and live reference re-reads.
│   │   │   │   ├── chatStore.ts                  A tab's chat state (messages, streaming flag, usage) and the one assistant reply streaming into it at a time.
│   │   │   │   ├── composer/                     ?
│   │   │   │   │   ├── AttachmentChip.tsx        ?
│   │   │   │   │   ├── ChatInput.tsx             The chat composer (chat tab, Pi tab, workbench chats): draft editor, attachments, staged chips, completions and…
│   │   │   │   │   ├── CompletionMenu.tsx        The menu above a composer's draft and its keyboard state: suggestions while typing (`useCompletions`) or a choice the…
│   │   │   │   │   ├── ComposerControls.tsx      ?
│   │   │   │   │   ├── DrawingAttach.tsx         The drawing attach dialog: a confirmed drawing becomes a chat attachment, or goes to the OCR panel as an image.
│   │   │   │   │   ├── DrawingCanvas.tsx         Full-screen drawing pad of the composer: pen and eraser strokes, confirmed as an uploaded image attachment.
│   │   │   │   │   ├── LazyDrawingCanvas.ts      ?
│   │   │   │   │   ├── TextChip.tsx              ?
│   │   │   │   │   ├── ToolMenuItem.tsx          ?
│   │   │   │   │   ├── composerChips.ts          Composer chips: labeled text staged above a composer's draft and sent with it. Used by `ChatInput`, `PiComposer` and…
│   │   │   │   │   ├── useComposerDraft.ts       The composer's unsent text per conversation, persisted in `localStorage` best effort. Used by `ChatInput`.
│   │   │   │   │   └── useDraftAttachments.ts    The composer's draft attachments: uploads in flight, intake of files and references, removal and preview.
│   │   │   │   ├── messages/                     ?
│   │   │   │   │   ├── ChatMessage.tsx           ?
│   │   │   │   │   ├── MessageAttachments.tsx    ?
│   │   │   │   │   └── SandboxOutputElement.tsx  Renders one sandbox output of a chat tool run: Plotly figures, images, tables, text and asset download links.
│   │   │   │   ├── preview/                      ?
│   │   │   │   │   ├── AttachmentHoverCard.tsx   Hover card previewing an attachment above its chip or history entry, sized against the composer and viewport.
│   │   │   │   │   ├── AttachmentPreview.tsx     ?
│   │   │   │   │   ├── AttachmentView.tsx        Attachment previews: icon, rendered (Markdown, editable task lists) and raw (images, PDFs, text) views.
│   │   │   │   │   └── NeovimAttachment.tsx      ?
│   │   │   │   ├── tokenPacer.ts                 Jitter buffer for streamed text: chunks go in as they arrive, `emit` gets them at a steady pace.
│   │   │   │   ├── toolRenderers.tsx             Renders a tool call's card in a chat message, choosing the renderer by the family `toolPayload` returns.
│   │   │   │   ├── toolRun.tsx                   Adapts a chat tool call record to Pi's tool row (call, run and stage timeline), built once per record.
│   │   │   │   ├── tools.ts                      The composer's tool table (labels, icons, defaults) and the label lookup for saved tool calls. Saved chats may hold…
│   │   │   │   ├── useAttachmentLabel.ts         ?
│   │   │   │   ├── useChatConfig.ts              The model and prompt config every tab shares, read and saved through the shared backend resources.
│   │   │   │   ├── useChatPersistence.ts         Saving a tab's chat: explicit save-as, quick save and chained autosaves once it has a history file.
│   │   │   │   ├── useChatPicker.ts              Data of the chat picker: every chat of the login, and debounced full-text search over them.
│   │   │   │   ├── useChatTurns.ts               A tab's chat turns: send, edit and delete pairs, building the request fields from the tab's config.
│   │   │   │   ├── useFilePicker.ts              The mounted-file picker of a chat: listing the roots, opening a file standalone in an empty chat, else staging it.
│   │   │   │   └── useProjectDocuments.ts        The document picker of a chat: project and global document lists, selection into attachments, the Alt+X shortcut.
│   │   │   ├── conversation/                     ?
│   │   │   │   ├── ConversationColumn.tsx        The scrolling column of a conversation's turn cards, shared by the chat and Pi (windowing, follow-the-end, keyboard…
│   │   │   │   ├── TurnQuestion.tsx              A conversation turn's question card and answer region with the shared copy, edit, delete and branch actions.
│   │   │   │   ├── WideModeToggle.tsx            ?
│   │   │   │   ├── tools/                        ?
│   │   │   │   │   ├── CodemodeTool.tsx          The `codemode` tool's row (contract codemode-calls): the default tool row with the script as highlighted JavaScript in…
│   │   │   │   │   ├── DiffView.tsx              Ported from kahme247/ompweb components/MessageView-diff-view.tsx (MIT, Copyright (c) 2026 agegr).
│   │   │   │   │   ├── HtmlFrame.tsx             Shows an untrusted HTML document from an agent's tool inline in a tool row.
│   │   │   │   │   ├── ProcessDetails.tsx        Ported from kahme247/ompweb components/ChatWindow-transcript-group-row.tsx (MIT, Copyright (c) 2026 agegr).
│   │   │   │   │   ├── ToolCallRow.tsx           Ported from kahme247/ompweb components/MessageView.tsx (MIT, Copyright (c) 2026 agegr). The default tool row of the Pi…
│   │   │   │   │   ├── format.ts                 Ported from kahme247/ompweb components/MessageView-tool-format.ts (MIT, Copyright (c) 2026 agegr).
│   │   │   │   │   ├── htmlOutput.tsx            Registers a text/html tool-output renderer that shows HTML documents or ```html fences in a sandboxed frame.
│   │   │   │   │   ├── patch.ts                  Ported from kahme247/ompweb lib/patch.ts (MIT, Copyright (c) 2026 agegr).
│   │   │   │   │   ├── renderers.ts              Extension points of tool rows shared by thread transcript and chat: per-tool renderers and per-kind output renderers.
│   │   │   │   │   ├── tools.css                 Ported from kahme247/ompweb app/globals.css (MIT, Copyright (c) 2026 agegr).
│   │   │   │   │   └── types.ts                  A tool call and its run as a tool row reads them: Pi's protocol shapes (`features/pi/types.ts` re-exports them), which…
│   │   │   │   └── useTextHighlights.ts          ?
│   │   │   ├── editor/                           ?
│   │   │   │   ├── AssistedConsoleEditor.tsx     ?
│   │   │   │   ├── ConsoleEditor.tsx             ?
│   │   │   │   ├── DocumentEditor.tsx            ?
│   │   │   │   ├── DocumentPicker.tsx            ?
│   │   │   │   ├── EditorShell.tsx               ?
│   │   │   │   ├── EditorSidebar.tsx             ?
│   │   │   │   ├── EditorViewSwitch.tsx          ?
│   │   │   │   ├── FilePanel.tsx                 A tab's right-hand file panel: its provider, slot, owner panel and the pinned tabs other features plug in.
│   │   │   │   ├── FileViewer.tsx                File finder with fuzzy search, folder drill-down and a preview of the highlighted file (image, PDF, Markdown, text).
│   │   │   │   ├── LazyDocumentEditor.ts         ?
│   │   │   │   ├── LazyOCRPanel.ts               ?
│   │   │   │   ├── NeovimEditor.tsx              Neovim in an xterm terminal over the backend's Neovim session socket, editing one file at a time.
│   │   │   │   ├── OCRPanel.tsx                  ?
│   │   │   │   ├── RawFileView.tsx               Shows an image or PDF from its raw file URL, the way the file finder previews them.
│   │   │   │   ├── RootFileView.tsx              ?
│   │   │   │   ├── ShellTerminal.tsx             Floating per-tab login shells on the backend host (xterm over the terminal WebSocket), opened by `t` or…
│   │   │   │   ├── TextDocumentEditor.tsx        Text document editor of a workspace file, and the `.c4` architecture source editor built on it.
│   │   │   │   ├── architecture/                 ?
│   │   │   │   │   ├── ArchitectureDiagramSurface.tsx  ?
│   │   │   │   │   ├── ArchitectureEdge.tsx      ?
│   │   │   │   │   ├── ArchitectureMenu.tsx      ?
│   │   │   │   │   ├── ArchitectureNodeCard.tsx  ?
│   │   │   │   │   ├── ArchitectureTree.tsx      The architecture window's tree of systems, modules and saved views, with create, rename and delete.
│   │   │   │   │   ├── ArchitectureViewPicker.tsx  ?
│   │   │   │   │   ├── ArchitectureWindow.tsx    An architecture window: the tree beside the LikeC4 diagram (or text) of the `.c4` file it is on.
│   │   │   │   │   ├── LazyArchitectureWindow.ts  ?
│   │   │   │   │   ├── RemoveReferenceDialog.tsx  ?
│   │   │   │   │   ├── architectureFlow.ts       The React Flow side of the architecture surface: node and edge shapes, and the conversion between the graph's absolute…
│   │   │   │   │   ├── architectureLabelWidth.ts  The narrowest card: resize floor and minimum drawn size; a card's labels raise it (`nodeMinWidth`).
│   │   │   │   │   ├── architectureSketch.ts     ?
│   │   │   │   │   ├── diagramGraph.ts           The graph the architecture surface draws, and the adapter between it and LikeC4: a parsed view becomes a graph, and an…
│   │   │   │   │   ├── graphEdits.ts             Pure edits the architecture surface applies to its graph: each takes the graph's nodes and returns the new list, with…
│   │   │   │   │   ├── useArchitectureView.ts    A `.c4` file's view of the project's shared architecture workspace, and the ordered, server-validated writes to it.
│   │   │   │   │   ├── useCardFit.ts             ?
│   │   │   │   │   ├── useCardText.ts            ?
│   │   │   │   │   ├── useEdgeGeometry.ts        ?
│   │   │   │   │   ├── useNodeClipboard.ts       ?
│   │   │   │   │   ├── useRemoveFromViewOffer.ts  ?
│   │   │   │   │   ├── useSurfaceCamera.ts       ?
│   │   │   │   │   └── useSurfaceDrawing.ts      ?
│   │   │   │   ├── canvas/                       ?
│   │   │   │   │   ├── CanvasContextMenu.tsx     ?
│   │   │   │   │   ├── CanvasDocumentEditor.tsx  Editor of a database-stored canvas: the collaboration hook loads and saves it.
│   │   │   │   │   ├── CanvasEditor.tsx          The infinite pan/zoom canvas of ink, frames, attachments and text notes, plain or bound to a collaboration.
│   │   │   │   │   ├── CanvasResizeHandle.tsx    ?
│   │   │   │   │   ├── CanvasTextNote.tsx        A text note on the desktop canvas: rendered Markdown, a source textarea while edited, with move and resize handles.
│   │   │   │   │   ├── CanvasToolbar.tsx         The desktop canvas toolbar: ink tools with their colours and widths, the pointer tool, view and undo/redo controls.
│   │   │   │   │   ├── CanvasWorkspace.tsx       The canvas mode of a tab: the scratch canvas persisted from the last session, or the selected canvas document.
│   │   │   │   │   ├── FileCanvasEditor.tsx      Full-screen editor of a file-root canvas: loads through the file viewer and autosaves to the same file.
│   │   │   │   │   ├── LazyCanvas.ts             ?
│   │   │   │   │   ├── SharedCanvas.tsx          A canvas opened through a share link: the owner's collaboration, through the link's routes.
│   │   │   │   │   ├── attachments/              ?
│   │   │   │   │   │   ├── CanvasAddMenu.tsx     The canvas's add menu: pages, images, PDFs, documents, architectures and canvases to place on it.
│   │   │   │   │   │   ├── CanvasAttachmentWindow.tsx  ?
│   │   │   │   │   │   ├── CanvasDocumentAttachment.tsx  Read-only canvas view of a generated chat artifact: a Mermaid or markmap note, or a Plotly figure.
│   │   │   │   │   │   ├── CanvasFrameView.tsx   A page or image frame on the canvas: pointer-transparent content with drag band, resize corner and delete button.
│   │   │   │   │   │   ├── canvasTransfer.ts     ?
│   │   │   │   │   │   ├── useCanvasAttachments.ts  ?
│   │   │   │   │   │   ├── useCanvasInsert.ts    Everything that puts new content on a canvas: pages, image frames, attachment windows and pasted images.
│   │   │   │   │   │   └── useCanvasScreenshot.ts  Canvas screenshots: rasterizes a canvas rectangle, hands it to the capture context and copies it as PNG.
│   │   │   │   │   ├── camera/                   ?
│   │   │   │   │   │   ├── CanvasDotGrid.tsx     ?
│   │   │   │   │   │   └── useCanvasCamera.ts    ?
│   │   │   │   │   ├── exportCanvasPdf.ts        Stores a canvas's pages as a PDF in its project; deliberately kept with no caller.
│   │   │   │   │   ├── ink/                      ?
│   │   │   │   │   │   ├── CanvasStrokeLayer.tsx  The desktop canvas's committed ink as SVG paths: highlights in one translucent group under the pen ink.
│   │   │   │   │   │   ├── canvasInk.ts          Ink tools of the desktop canvas editor: pen and highlighter presets, stroke building from pointer samples, which…
│   │   │   │   │   │   └── useInkSurface.ts      ?
│   │   │   │   │   ├── selection/                ?
│   │   │   │   │   │   ├── CanvasSelectionOverlay.tsx  Selection overlays of the desktop canvas: the lasso outline with its drag preview, the duplicate/delete buttons, the…
│   │   │   │   │   │   ├── canvasSelection.ts    ?
│   │   │   │   │   │   ├── useCanvasDrag.ts      ?
│   │   │   │   │   │   ├── useCanvasSelection.ts  ?
│   │   │   │   │   │   └── useRubberBand.ts      ?
│   │   │   │   │   ├── useCanvasHistory.ts       ?
│   │   │   │   │   ├── useCanvasPointer.ts       ?
│   │   │   │   │   ├── useCanvasTextNotes.ts     ?
│   │   │   │   │   ├── useCanvasView.ts          ?
│   │   │   │   │   └── useCollaborativeCanvas.ts  One canvas's collaboration: loads the snapshot, sends debounced per-entity mutations and applies the mutation stream.
│   │   │   │   ├── clipboardPaste.ts             Pasting into LaTeX and Markdown files: clipboard text, or a screenshot stored in `imgs/` beside the document.
│   │   │   │   ├── diff/                         ?
│   │   │   │   │   ├── DiffViewer.tsx            The workspace's folder diff: changed files, inline line notes and the review they form.
│   │   │   │   │   ├── FileSection.tsx           ?
│   │   │   │   │   ├── LazyDiffViewer.ts         ?
│   │   │   │   │   ├── ReviewAnnotations.tsx     ?
│   │   │   │   │   ├── diffSelection.ts          ?
│   │   │   │   │   ├── diffTree.tsx              ?
│   │   │   │   │   ├── review.ts                 ?
│   │   │   │   │   ├── useDiffLayout.ts          ?
│   │   │   │   │   ├── useDiffNeovim.ts          Opens one changed file of a root in Neovim against HEAD, from the diff view.
│   │   │   │   │   ├── useDiffScroll.ts          ?
│   │   │   │   │   ├── useReviewSession.ts       A diff's review session: persisted line notes, the open draft, and delivery of the formatted review to a target or the…
│   │   │   │   │   └── useRootDiff.ts            Polls the changed files of a root and fetches each file's patch whenever its stamp changes.
│   │   │   │   ├── neovimProtocol.ts             The JSON frames between the browser and a backend Neovim session, as `src/backend/routes/neovim.py` documents them.
│   │   │   │   ├── pdf/                          ?
│   │   │   │   │   ├── AnnotatedPdfViewer.tsx    PDF viewer with ink and highlighter annotations shared by every copy of the PDF, and the annotated PDF download.
│   │   │   │   │   ├── LazyAnnotatedPdfViewer.ts  ?
│   │   │   │   │   ├── LazyPdfAssistant.ts       ?
│   │   │   │   │   ├── PdfAssistant.tsx          The PDF assistant: MinerU text extraction (polled until done), selection cards and the side chat of a PDF.
│   │   │   │   │   ├── annotatedPdfExport.ts     Bakes PDF annotation ink into the PDF's pages as vector paths, for the annotated PDF download.
│   │   │   │   │   └── pdfInk.ts                 ?
│   │   │   │   ├── terminalSlot.ts               ?
│   │   │   │   ├── terminalTheme.ts              ?
│   │   │   │   ├── useEditorView.ts              How a text document opens in the editor: edit or rendered preview, which documents are tool artifacts (plots, mind…
│   │   │   │   ├── useOcrStream.ts               Streams the LaTeX OCR of an image with a model; a new image or model restarts it, unmount aborts it.
│   │   │   │   └── useWorkbenchEditor.ts         One Neovim session over a workbench's files: the shown file plus every file shown since, as hidden buffers.
│   │   │   ├── factory/                          ?
│   │   │   │   ├── AgentPanel.tsx                A factory task's agent beside its diff: the timeline and a message box to the coder.
│   │   │   │   ├── AgentWindow.tsx               A factory agent's floating window, opened by its handle `<role>:<id>` (contract agent-window): first the agent's…
│   │   │   │   ├── ConfigDraft.tsx               Editable generated `factory.yaml` of a repository without one, saved uncommitted into the checkout.
│   │   │   │   ├── FactoryBoard.tsx              The factory board: a repository's tasks as cards in state columns, with a resizable column gap.
│   │   │   │   ├── FactorySettingsDialog.tsx     A repository's factory settings dialog: rounds, preview, the tier models and the tier of each role.
│   │   │   │   ├── FactorySurface.tsx            A repo's factory tab: the board, or one task's view when the workspace item names a task.
│   │   │   │   ├── LazyFactory.ts                The factory's client-only entry points for the app shell: the factory surface (board, task view) and the floating agent…
│   │   │   │   ├── NewTaskDialog.tsx             The dialog that starts a lone factory task: title, request, images and a big model override.
│   │   │   │   ├── PreviewPane.tsx               A factory task's preview: started on demand, polled until ready and shown in a frame.
│   │   │   │   ├── ReviewStep.tsx                ?
│   │   │   │   ├── TaskDiff.tsx                  A factory task's diff: its changed files in a sidebar card beside per-file diff sections with review comments. Works…
│   │   │   │   ├── TaskHandoff.tsx               ?
│   │   │   │   ├── TaskSession.tsx               A factory agent's session, read-only, drawn by the thread view's transcript (`features/pi/ThreadTranscript`), so there…
│   │   │   │   ├── TaskTimeline.tsx              A task's pipeline, compact: totals, then each round's trigger, messages, gates, review and merge.
│   │   │   │   ├── TaskView.tsx                  One factory task's screen: header with its state, panes (session, brief, handoff, changes, preview) and the agent panel.
│   │   │   │   ├── WaveOutcome.tsx               What happened to a wave as a whole on the board: its reviews, failed gate runs and merged range. Consumes the factory's…
│   │   │   │   ├── WaveTree.tsx                  The tree of factory waves and their tasks: a container per track, milestone and wave.
│   │   │   │   ├── items.ts                      ?
│   │   │   │   ├── requestImages.tsx             Images attached to a factory request: picking and storing them, their paths appended to the text.
│   │   │   │   ├── states.ts                     What the factory screens show of a task's state. Consumes the core's task (`state`, `interrupted`, `running`), provides…
│   │   │   │   ├── styles.ts                     Class strings shared by the factory screens so controls keep one shape.
│   │   │   │   ├── taskBrief.ts                  A task for its reader, as markdown (the task view's Brief pane). Consumes the core's task and its timeline…
│   │   │   │   ├── taskReview.ts                 Review comments on a task's diff. Consumes the editor diff's review session (notes, drafts, delivery) and the core's…
│   │   │   │   ├── usage.ts                      Formats token counts and cost of factory tasks and waves for the timeline, board cards and wave containers.
│   │   │   │   ├── useFactoryRepos.ts            The repositories registered with the factory, read once while enabled; empty while the backend is down.
│   │   │   │   ├── useFactoryTasks.ts            Task and wave lists of the factory repos, shared by the board and the task view, and the starts still on their way.…
│   │   │   │   ├── useTaskDiff.ts                A task's changes. Consumes the backend's task diff, read from the task's branch (its changed files with line counts and…
│   │   │   │   ├── useTaskSession.ts             A factory agent's session as a read-only transcript. Consumes `GET /api/threads/legacy/<id>/items`…
│   │   │   │   ├── useTaskTimeline.ts            A task's timeline. Consumes the core's `tasks.timeline` (the task's session as entries, read on from a cursor),…
│   │   │   │   └── waveTree.ts                   The board's waves. Consumes the factory's waves (`waves.list`), provides the column a wave's container sits in…
│   │   │   ├── latex/                            ?
│   │   │   │   ├── AddSlide.tsx                  The LaTeX workbench's "Add slide" picker: slide primitives by group, the highlighted one previewed.
│   │   │   │   ├── DownloadPdfButton.tsx         The LaTeX workbench's download button: saves the built PDF under the document's name.
│   │   │   │   ├── LatexBuildStatus.tsx          The LaTeX workbench's build status in the top bar: a dot and a few words, a failure opening the parsed TeX errors and…
│   │   │   │   ├── LatexPdfPane.tsx              ?
│   │   │   │   ├── LatexRootPicker.tsx           ?
│   │   │   │   ├── LatexWorkbench.tsx            The desktop LaTeX workbench: Neovim over a project's files, its built PDF (`hooks/useLatexBuild`) with SyncTeX both…
│   │   │   │   ├── LazyLatexWorkbench.ts         ?
│   │   │   │   ├── present/                      ?
│   │   │   │   │   ├── PresentButton.tsx         ?
│   │   │   │   │   ├── PresentationWindow.tsx    ?
│   │   │   │   │   ├── PresenterView.tsx         ?
│   │   │   │   │   ├── SlideView.tsx             ?
│   │   │   │   │   ├── presentParams.ts          ?
│   │   │   │   │   ├── slideEmbeds.ts            Live frames and videos on presentation slides, placed from the PDF's link annotations.
│   │   │   │   │   ├── slideNotes.ts             The fields of a pdf.js annotation that carry a note.
│   │   │   │   │   ├── useAudienceWindow.ts      ?
│   │   │   │   │   └── useSlidePosition.ts       ?
│   │   │   │   ├── useLatexTemplates.ts          The template set of a LaTeX root: its theme and slide primitives when it is a presentation.
│   │   │   │   ├── useSynctex.ts                 SyncTeX forward and inverse search between LaTeX sources and the built PDF.
│   │   │   │   └── useTexProject.ts              The LaTeX project of a file: its folder, its root, or the candidate roots when it has none.
│   │   │   ├── learn/                            ?
│   │   │   │   ├── LazyLearn.ts                  ?
│   │   │   │   ├── LearnModel.tsx                ?
│   │   │   │   ├── LearnPlanButton.tsx           ?
│   │   │   │   ├── LearnProvider.tsx             ?
│   │   │   │   ├── LearnSessionLink.tsx          ?
│   │   │   │   ├── LearnSidebar.tsx              The sidebar's learn section: LearnHarness sessions filtered, searched and labelled by state.
│   │   │   │   ├── LearnSurface.tsx              ?
│   │   │   │   ├── bridge.ts                     ?
│   │   │   │   ├── items.ts                      ?
│   │   │   │   ├── model.ts                      ?
│   │   │   │   ├── useLearnPanels.ts             ?
│   │   │   │   └── useLearnSessions.ts           The learn sessions, read on start, on focus and every 15 s while useful.
│   │   │   ├── memory/                           ?
│   │   │   │   ├── EditableText.tsx              ?
│   │   │   │   ├── MemoryChrome.tsx              ?
│   │   │   │   ├── MemoryPage.tsx                An open topic of the Memory window: its descriptor and facts, newest change first, all editable in place.
│   │   │   │   ├── MemoryViewer.tsx              ?
│   │   │   │   ├── MemoryViewerContext.tsx       ?
│   │   │   │   ├── MemoryWindow.tsx              The Memory window (sidebar's memory button): the host's user memory as topic tree and open topic, edited by hand. State…
│   │   │   │   ├── Overview.tsx                  The Memory window's topic tree: one row per topic (name, descriptor, fact count), subtopics indented under their…
│   │   │   │   ├── memoryUtils.ts                Pure helpers of the Memory window over the user memory's topic tree and facts (shapes: lib/domain/memory.ts).
│   │   │   │   └── useMemoryLibrary.ts           The Memory window's state over the host's user memory (memory-store's user_memory plugin, through the backend relay):…
│   │   │   ├── mobile/                           ?
│   │   │   │   ├── MobileComposer.tsx            The phone composer (contract mobile-ui): a growing text field with Send, Stop while a run streams, and, where the…
│   │   │   │   ├── MobileScreen.tsx              The frame of every phone page under `/m` (contract mobile-ui): header with back link, title, actions and the data…
│   │   │   │   ├── PhoneOffer.tsx                The desktop root page's offer of the phone UI: a bottom banner linking to `/m`, shown only on a phone-sized screen…
│   │   │   │   ├── canvas/                       ?
│   │   │   │   │   ├── CanvasList.tsx            The phone's canvas channel list (`/m/canvases`): the global canvases, then each project's, grouped by project.
│   │   │   │   │   ├── CanvasViewer.tsx          The phone's read-only canvas (`/m/canvas`): the whole document full screen, panned with one finger, zoomed with two.
│   │   │   │   │   ├── canvasGeometry.ts         Geometry of the phone's canvas viewer: window sizes, the content's bounds and the camera that maps canvas to screen.
│   │   │   │   │   └── useCanvasDocument.ts      Loads one canvas for the phone's read-only viewer and keeps it current while shown.
│   │   │   │   ├── chat/                         ?
│   │   │   │   │   ├── ChatConversation.tsx      One saved chat at phone width: its messages with the thread view's transcript parts, and the composer with the model…
│   │   │   │   │   ├── ChatModelPicker.tsx       The phone's model picker of a chat: a native select over the model catalog, one group per provider in the saved order.
│   │   │   │   │   └── useChatSession.ts         One saved chat on the phone: its history read once, a turn sent at a time with its reply streamed in, saved after it.
│   │   │   │   ├── files/                        ?
│   │   │   │   │   ├── ArchitectureFileView.tsx  The phone's read-only view of an architecture window (`graph/<slug>/<source>.c4`): the view the source opens in, drawn…
│   │   │   │   │   ├── MarkdownFileView.tsx      The phone's read-only view of a document file (contract mobile-ui): markdown with math and diagrams through…
│   │   │   │   │   ├── PdfFileView.tsx           The phone's view of a PDF file (contract mobile-ui): the shared pdf.js viewer at phone width, zoomed by pinch or by 44…
│   │   │   │   │   ├── ViewControls.tsx          Floating touch controls of the phone's file views (zoom, fit): a bar in the view's bottom-right corner, above the safe…
│   │   │   │   │   ├── architectureGeometry.ts   Pure geometry of the phone's read-only architecture diagram: the camera that fits a view, and where connections run.
│   │   │   │   │   └── index.ts                  The phone's full-screen file views (contract mobile-ui), each taking only a path: shared by `/m/file` and `/m/document`.
│   │   │   │   ├── routes.ts                     Href builders of the phone UI's routes under `/m` (contract mobile-ui): the one place that names their paths and query…
│   │   │   │   ├── sessions/                     ?
│   │   │   │   │   ├── SessionList.tsx           The phone's sessions list (`/m/sessions`): agent sessions and chats in one list, newest first, filtered by the server…
│   │   │   │   │   └── sessionEntries.ts         The rows of the phone's sessions list: agent sessions (`SessionRow`, importable session files included) and chat…
│   │   │   │   ├── thread/                       ?
│   │   │   │   │   ├── ThreadConversation.tsx    One agent thread at phone width (contract mobile-ui): live transcript, open dialog and secret requests, held follow-ups…
│   │   │   │   │   ├── ThreadModelPicker.tsx     The phone's model picker of an agent thread: a native select over the harness catalog's models, grouped by harness.
│   │   │   │   │   ├── ThreadRequests.tsx        What an agent thread waits on the user for, answerable at phone width: its open extension dialog (select, confirm,…
│   │   │   │   │   ├── TranscriptList.tsx        The phone's scrolling transcript of one agent thread, smooth on thousands of items without a virtualization library.
│   │   │   │   │   └── transcriptParts.tsx       The phone's transcript building blocks (contract mobile-ui): messages as markdown, folded reasoning, one-line tool…
│   │   │   │   └── workbench/                    ?
│   │   │   │       ├── DocumentChatSheet.tsx     The chat of a workbench document as a bottom sheet over its view (`/m/document`): the file's thread as the desktop's…
│   │   │   │       ├── DocumentScreen.tsx        The phone's view of one workbench document (`/m/document`): prepared like the desktop's workbench (`prepareWorkbench`),…
│   │   │   │       └── WorkbenchList.tsx         The phone's workbench channel list (`/m/workbench`): each project's workbench documents (Markdown and LaTeX), grouped…
│   │   │   ├── navigation/                       The app's navigation chrome: sidebar with project and code trees, tab strip and pickers, top bar and usage dashboard.
│   │   │   │   ├── ArchiveSelector.tsx           ?
│   │   │   │   ├── BranchContext.tsx             The chat history list and branch metadata, with stable actions in their own context.
│   │   │   │   ├── ChatBranchPreview.tsx         ?
│   │   │   │   ├── FileMountPicker.tsx           Picker that mounts a folder or clones a git link as a file root, with path completion.
│   │   │   │   ├── ProviderUsage.tsx             The sidebar's provider usage meters and the five-minute poll that keeps them current.
│   │   │   │   ├── Sidebar.tsx                   The app sidebar: projects, notes, documents, file roots and their actions.
│   │   │   │   ├── SidebarContext.tsx            ?
│   │   │   │   ├── TabManager.tsx                The tab manager: open tabs (restored from sessionStorage), the active tab and the tab switcher's previews.
│   │   │   │   ├── TabPicker.tsx                 The tab picker (Space): every open tab most recently active first (`useMarkTabActivity`), drawn like the agent session…
│   │   │   │   ├── TopBar.tsx                    The floating single-row top bar and its control containers (`TopBarPill`, `TopBarTransparent`).
│   │   │   │   ├── TopBarSlots.tsx               Named places in a tab's top bar that surfaces render their controls into by portal.
│   │   │   │   ├── UsageDashboard.tsx            ?
│   │   │   │   ├── tabs.ts                       Pure tab logic of the tab manager: new tabs, follow-ups to project moves and file renames, which open tab already shows…
│   │   │   │   ├── useArchivedDirectories.ts     ?
│   │   │   │   ├── useCodeMounts.ts              Data hook of the sidebar's Code section: mounts, worktrees, git status, archive state and each workspace's Pi sessions.
│   │   │   │   ├── useDeleteChat.ts              ?
│   │   │   │   ├── useFileRename.ts              ?
│   │   │   │   ├── useGitStatus.ts               Git marks of changed files and their folders under the mounted roots, read when the sidebar opens and on focus.
│   │   │   │   ├── useProjectActions.ts          ?
│   │   │   │   ├── useWorkspaceDocuments.ts      The sidebar's loose notes and project documents, with the actions that create, move, upload and delete them.
│   │   │   │   ├── useWorkspaceSwitch.ts         ?
│   │   │   │   ├── useWorktrees.tsx              Lists, switches, creates and removes the git worktrees of each mounted clone for the sidebar's Worktrees folder.
│   │   │   │   └── workspaceTree.ts              Builds the sidebar's project/code tree rows: per project Chats, Canvases and Files, plus mounts.
│   │   │   ├── notebook/                         ?
│   │   │   │   ├── NotebookDocument.tsx          The notebook editor's mount point for the notebook workbench and the file panel, keyed so a rename keeps the editor.
│   │   │   │   ├── NotebookEditor.tsx            ?
│   │   │   │   ├── NotebookToolbar.tsx           ?
│   │   │   │   ├── empty.css                     Stand-in for stylesheets of the Jupyter packages the notebook editor does not use, see next.config.mjs.
│   │   │   │   ├── markdownRenderer.tsx          ?
│   │   │   │   ├── notebook-theme.css            gigachad-bot look for the notebook editor. Maps the app role tokens (--ink, --paper, --surface, --divider ...) onto…
│   │   │   │   ├── notebookSync.ts               Pure notebook file logic: nbformat text to and from the editor's content, and the merge of a change written on disk…
│   │   │   │   ├── notebookText.ts               The notebook as one plain text in the percent format (`# %%` markers), what Neovim edits, and the way back to the model.
│   │   │   │   ├── notebookTextStore.ts          The notebook as one plain text (percent format, `notebookText.ts`) for Neovim, held per Neovim session.
│   │   │   │   ├── serviceManager.ts             `@jupyterlab/services` pointed at the backend's Jupyter proxy; the real token stays on the backend.
│   │   │   │   ├── syntaxHighlight.ts            ?
│   │   │   │   ├── turbopack/                    ?
│   │   │   │   │   ├── emptyStylesheetLoader.cjs  Turbopack loader: a stylesheet of a Jupyter package the notebook editor does not use is empty, see next.config.mjs.
│   │   │   │   │   ├── stylesheetLoader.cjs      Turbopack loader: a stylesheet a Jupyter package imports as text (`?raw`) loads as a stylesheet of the page, which is…
│   │   │   │   │   └── svgMarkupLoader.cjs       Turbopack loader: an svg imported by a Jupyter package's script is the markup string JupyterLab's LabIcon expects, see…
│   │   │   │   ├── useKernelShutdown.ts          Shuts a notebook's kernel down when its last tab lets go of it; mounted once for the app.
│   │   │   │   ├── useNotebookFile.ts            Loads, saves and follows one notebook file, with debounced saves of the editor's shared model.
│   │   │   │   ├── useNotebookKernel.ts          The kernel of a notebook: lists environments and starts the default one, or reuses the backend's running kernel.
│   │   │   │   └── webpackGlobals.ts             `@datalayer/jupyter-react` assigns webpack's `__webpack_public_path__`, which only webpack declares. Under Turbopack it…
│   │   │   ├── pi/                               ?
│   │   │   │   ├── AgentLine.tsx                 One-line agent row: role, name, then tier, tokens in/out and cost; the whole row opens the agent window.
│   │   │   │   ├── BrainstormCards.tsx           The Brainstorm tab's flat cards (contract brainstorm-overview) and the record pieces its documents…
│   │   │   │   ├── BrainstormDiffNotice.tsx      Renders the Pi custom message `brainstorm-diff` (the brainstorm logs the supervisor received at a turn) as a collapsed…
│   │   │   │   ├── BrainstormDocument.tsx        One idea's or plan's document in the Brainstorm panel (contract brainstorm-document): a written page in place of the…
│   │   │   │   ├── BrowserPanel.tsx              The thread's browser as a pinned tab of the tab's file panel (`PinnedPanel`, a portal), contract session-browser.
│   │   │   │   ├── BtwPanel.tsx                  The `/btw` side-question panel, drawn as a pinned tab of the tab's file panel (`PinnedPanel`, a portal).
│   │   │   │   ├── ContextUsagePopover.tsx       The top bar's context readout as a trigger, opening what a thread's context is made of (the parts of ./contextUsage).
│   │   │   │   ├── DecideInbox.tsx               The Factory sidebar's Decide inbox: one collapsed row per item that waits on the owner (model ./decideInbox), expanding…
│   │   │   │   ├── DecidedForYou.tsx             The factory sidebar's "Decided for you" list: decisions taken on the owner's behalf (contract decision-asks-api, `GET…
│   │   │   │   ├── FactoryCard.tsx               ?
│   │   │   │   ├── FactoryDocs.tsx               The Factory sidebar's Docs tab (./FactorySidebar.tsx): what an agent of the chosen role loads of the session repo's map…
│   │   │   │   ├── FactoryNotices.tsx            The `factory-notice` custom message's renderer: a notice with a card shows as a factory event (./factoryView), others…
│   │   │   │   ├── FactoryRelease.tsx            The Factory sidebar's release indicator: whether the running factory is behind its repository's master, and promoting…
│   │   │   │   ├── FactorySidebar.tsx            The factory panel of a factory session (a Pi session or an agent thread, ./useThreadFactory), the first pinned tab of…
│   │   │   │   ├── FactoryTool.tsx               A `factory` tool call in a Pi transcript: its verb and params, then its result as a card, a rendered answer or text.
│   │   │   │   ├── FoldedContext.tsx             Folded context: ranges of the conversation a harness folded out of what the model sees, from the neutral…
│   │   │   │   ├── InjectedContext.tsx           The row of a `contextInjected` thread item (contract engine-choice, "A background process that ended"): one thin line…
│   │   │   │   ├── InsightBlockers.tsx           What blocks the factory, for the Analytics tab: failed calls, waiting share per role and the error log (contract…
│   │   │   │   ├── InsightCharts.tsx             Graphical charts for the Factory sidebar's Analytics tab: horizontal bars, bars switchable to box plots, stacked bars…
│   │   │   │   ├── InsightContext.tsx            The Analytics tab's context views (contract insights-metrics-ui): whether a role's context can be cache-optimised.
│   │   │   │   ├── InsightRuntime.tsx            The Analytics tab's runtime views (contract insights-metrics-ui): where a scope's wall time went, and how parallel it…
│   │   │   │   ├── InsightSpecifications.tsx     The Analytics tab's specifications table (contract insights-metrics-ui): each specification's inputs beside its outcome.
│   │   │   │   ├── InsightSwimlanes.tsx          Swimlanes of one wave's agents on a shared time axis, grouped by role, for the Analytics tab's "Where the time went".
│   │   │   │   ├── LegacySessionTab.tsx          Tab view for a Pi tab naming a pre-thread Pi session: resolves it to its thread or shows a read-only transcript.
│   │   │   │   ├── MemoryTool.tsx                ?
│   │   │   │   ├── PiComposer.tsx                The Pi tab's composer: `ChatInput` wired to a Pi session (prompts, `!` commands, steering and follow-ups, dialogs,…
│   │   │   │   ├── PiSearchBar.tsx               The search hit bar at a thread transcript's top edge: the shown hit's position, previous, next and clear.
│   │   │   │   ├── PiSessionPicker.tsx           The Alt+A panel over every Pi coding session: the user's threads and the interactive session files not imported yet…
│   │   │   │   ├── PiTab.tsx                     The Pi tab: shows one agent thread in tab layout, the new-thread launcher, or a placeholder for a pre-thread Pi session.
│   │   │   │   ├── PiTopBar.tsx                  The Pi tab's top bar pills and composer readouts for model, thinking, context, cost and cache share, plus the panel bar.
│   │   │   │   ├── PiWorkspacePicker.tsx         The project dropdown of an empty chat's composer: picks the folder the first message starts a Pi thread in, and lists…
│   │   │   │   ├── PlanTree.tsx                  A plan card's tree (contract plan-tree-model): the plan row, its specification and minors branches, their tasks and…
│   │   │   │   ├── PreviewAppView.tsx            A thread workspace's preview opened as the app (contract thread-workspaces): the preview fills the whole window above…
│   │   │   │   ├── PrunedContext.tsx             Pruned context: tool calls a harness took out of what the model sees, from the neutral `contextPruned` thread items (a…
│   │   │   │   ├── RepoWiki.tsx                  The wiki view of a repository's `.docs` (./repoWiki): opened from the repo label in a Pi composer (./PiTopBar), shown…
│   │   │   │   ├── ShellNotices.tsx              ?
│   │   │   │   ├── ShellOutput.tsx               A thread's `!`/`!!` run in the transcript (contract pi-tab-threads, "Shell commands"), as the Pi tab showed Pi's `!`…
│   │   │   │   ├── SubagentMessages.tsx          Renderers of the subagent extension's custom messages (`intercom_message`, `subagent-notify`) as folded cards.…
│   │   │   │   ├── SubagentRoster.tsx            The subagent roster above the Pi composer and its roster state (rows, dismissals, the clearing a new run does).
│   │   │   │   ├── ThreadPreviewPanel.tsx        A thread workspace's live preview as the `Preview` pinned tab of the tab's file panel (`PinnedPanel`, a portal),…
│   │   │   │   ├── ThreadTranscript.tsx          The one rendering of a thread's items (contract thread-view): turn cards, tool rows and the Pi item renderers. Used by…
│   │   │   │   ├── ThreadView.tsx                One agent thread's view (docked in a side panel or filling a Pi tab): header, transcript and composer on any harness.
│   │   │   │   ├── ThreadWorkspaceControls.tsx   A thread's workspace in the Pi tab's top bar (contract thread-workspaces): its state at a glance, the details in a…
│   │   │   │   ├── VideoPreview.tsx              ?
│   │   │   │   ├── WaveAnalytics.tsx             The Factory sidebar's Analytics tab: the factory's `insights` answer for all waves or one.
│   │   │   │   ├── agentWindow.ts                Opens an agent's floating window by its factory handle (`coder:<taskId>`, `orchestrator:<waveId>`, ...).
│   │   │   │   ├── agentsTable.ts                Model of the old agents table (columns, cell text, sort, hidden/ordered stored view); only SortDirection is still used.
│   │   │   │   ├── brainstormDocument.ts         The Brainstorm panel's documents (contract brainstorm-document): one idea's or plan's page, derived from the sections…
│   │   │   │   ├── brainstormOverview.ts         The Brainstorm tab's flat model (contract brainstorm-overview): every idea and plan once, as a card in one of the…
│   │   │   │   ├── btw.ts                        The `/btw` side questions of an agent thread shown by `BtwPanel` (`useThreadSideQuestion`).
│   │   │   │   ├── composerInput.ts              What a Pi composer send means (prompt, `!` command, `/compact`) and the composer's `/` and `@` suggestions, plus the…
│   │   │   │   ├── contextUsage.ts               What a thread's context is made of, as the top bar's context popover shows it: the parts of the harness-neutral…
│   │   │   │   ├── decideInbox.ts                The Factory sidebar's Decide inbox model: every item that needs the owner, each once. Pure, no React; DecideInbox.tsx…
│   │   │   │   ├── factoryCard.ts                The factory's card (contract `cards`, version 1): the readable form of a factory notice or `factory` tool result,…
│   │   │   │   ├── factoryDetail.ts              Pure markdown builders for the factory's agent windows (features/factory AgentWindow): an orchestrator's contracts,…
│   │   │   │   ├── factoryView.tsx               The Pi tab's factory view switch and the factory event cards and notices of a transcript.
│   │   │   │   ├── fastLaneCards.ts              The Plans tab's cards of fast-lane tasks: tasks started outside a plan's wave (`tasks.start`), from the parsed…
│   │   │   │   ├── mapAgentView.ts               What an agent loads of a repository's map (`map.agentView`), read for the Factory sidebar's Docs tab…
│   │   │   │   ├── notifications.ts              System notifications for agent thread runs, started once by `AppShell` (port of omp-web's notification rules, MIT,…
│   │   │   │   ├── openFile.tsx                  Pi's `/files` in a thread (`pi-extensions/files.ts`): its `open-file` custom message, a `custom/open-file` harness item…
│   │   │   │   ├── planTree.ts                   A plan card's tree: the model between the brainstorm graph and the plan card's view (contract plan-tree-model).
│   │   │   │   ├── renderers.ts                  Registry for Pi custom-message renderers that also registers each as a thread item renderer.
│   │   │   │   ├── repoWiki.ts                   The human pages of a repository's `.docs` folder for the wiki view (./RepoWiki.tsx), read from the mounted file tree.
│   │   │   │   ├── searchFocus.ts                The search hit a thread transcript is showing: the session picker sets it, the transcript scrolls to and paints it,…
│   │   │   │   ├── sortedByValue.ts              Stable sort of rows by one sortable value with nulls last, shared by the factory sidebar's tables.
│   │   │   │   ├── subagents.ts                  The subagent roster's data over a thread's items (contract thread-view, "Subagents"), folded into one row per child.
│   │   │   │   ├── tools/                        ?
│   │   │   │   │   ├── DiffView.tsx              ?
│   │   │   │   │   └── format.ts                 ?
│   │   │   │   ├── types.ts                      Pi message, command, model and dialog shapes the thread UI reads, plus leftovers of the removed Pi RPC protocol.
│   │   │   │   ├── useBrainstorm.ts              The brainstorm of a factory session and the owner's edits: add (e.g. the answer field's decision), edit and purge.…
│   │   │   │   ├── useFastLaneTasks.ts           The fast-lane cards of a repo for the Plans tab: the core's `tasks.list` as the parsed tasks, provides…
│   │   │   │   ├── usePiSidebar.tsx              Resolves each Pi session to its checkout; builds the sidebar Sessions folders the pickers share.
│   │   │   │   ├── useSessionWaves.ts            The data of a factory session's panel (a Pi session or an agent thread, by its id as the factory's origin). Consumes…
│   │   │   │   ├── useThreadBrowser.tsx          A thread's browser in the Pi tab (contract session-browser, "Frontend panel"): the `Browser` pinned tab of the file…
│   │   │   │   ├── useThreadContextBreakdown.ts  The context breakdown of one thread, for the top bar's context popover (contract thread-features-seams).
│   │   │   │   ├── useThreadFactory.tsx          The factory part of a Pi tab's thread (contract thread-tab-parts): the Factory panel for `ThreadView`'s `aside` and the…
│   │   │   │   ├── useThreadPreview.tsx          A thread's workspace preview in the Pi tab (contract thread-workspaces): the pinned `Preview` panel and "open as app".
│   │   │   │   ├── useThreadRoster.tsx           The Pi tab's subagent roster on a thread (contracts thread-tab-parts, pi-tab-threads): rows of `useThreadSubagents.ts`,…
│   │   │   │   ├── useThreadSideQuestion.tsx     `/btw` side questions on an agent thread (contracts pi-tab-threads, thread-tab-parts), shown in `BtwTab` as on a Pi…
│   │   │   │   ├── useThreadSubagents.ts         The subagent roster's rows for one thread (contract thread-view, "Subagents"): `rowsFromThreadItems` of `subagents.ts`…
│   │   │   │   ├── useThreadTurnActions.ts       The Pi tab's turn actions on a thread (contracts thread-tab-parts, pi-tab-threads, thread-features-seams): fork, edit,…
│   │   │   │   ├── useThreadWorkspace.tsx        A thread's workspace controls in the Pi tab's top bar (contract thread-workspaces): Review, Merge and the workspace's…
│   │   │   │   └── waveAnalytics.ts              Wave analytics table model (no React): the columns of a `waves.table` answer, their cell texts and the row sort.
│   │   │   ├── projects/                         ?
│   │   │   │   ├── LazyProjectDashboard.ts       ?
│   │   │   │   └── ProjectDashboard.tsx          A project's kanban board: cards drag between columns, click to advance, right-click to go back.
│   │   │   ├── settings/                         ?
│   │   │   │   ├── LazySettings.ts               ?
│   │   │   │   ├── ModelDropdown.tsx             ?
│   │   │   │   ├── ModelSettingsPanel.tsx        ?
│   │   │   │   ├── ParamSlider.tsx               ?
│   │   │   │   ├── PiPackageGallery.tsx          Pi package gallery of npm packages, see below; registry requests go to npm directly, outside the data layer.
│   │   │   │   ├── PromptEditor.tsx              Floating editor of prompt files: edit, reorder, create and delete, with `{{block}}` insertion.
│   │   │   │   ├── ReasoningSelector.tsx         The reasoning effort selector and the levels each model accepts.
│   │   │   │   ├── ServerAddress.tsx             The desktop app's server address and mode (contracts desktop-app, desktop-mode): the first-start prompt shown instead…
│   │   │   │   ├── SettingsMenu.tsx              The sidebar's settings popover: system prompt, Deep Research tuning, display switches, the desktop app's server…
│   │   │   │   ├── ThemeToggle.tsx               Light/dark theme toggle: the per-user `theme` setting.
│   │   │   │   ├── useCompactLabel.ts            ?
│   │   │   │   └── useModelSettings.tsx          State of the model admin view, kept for the dropdown's lifetime, and its save error line.
│   │   │   ├── sharing/                          ?
│   │   │   │   ├── ShareButton.tsx               The share panel of one resource: create, copy, replace or revoke its link.
│   │   │   │   └── useSharedResource.ts          What a share link opens: undefined while loading, null for an unknown, rotated or revoked link.
│   │   │   ├── threads/                          ?
│   │   │   │   ├── SecretRequestCard.tsx         One open secret request of an agent thread, answered with a reference (contract thread-view, "Secret requests").
│   │   │   │   ├── renderers.ts                  The thread view's extension points for harness items (contract thread-view-docked): native React UI for a…
│   │   │   │   ├── threadLists.ts                React bindings of the user's thread lists and the harness catalog (`@/lib/client`'s `state/threadLists.ts`).
│   │   │   │   ├── threadSessions.ts             React bindings of the Pi session lists (`@/lib/client`'s `state/sessionRows.ts`): the merged rows of a filter, kept…
│   │   │   │   ├── threadUsage.ts                React bindings of the usage readouts (`@/lib/client`'s `state/threadUsage.ts`): a thread's token sums, every harness's…
│   │   │   │   ├── threadWorkspace.ts            React binding of a thread's workspace and preview (`@/lib/client`'s `state/threadWorkspace.ts`, contract…
│   │   │   │   ├── useResource.ts                Thread-feature hook that subscribes to a client Resource and loads it on mount, returning value and first-load error.
│   │   │   │   ├── useThread.ts                  A view's hold on one agent thread: its live summary and transcript (`@/lib/client`'s `state/liveThread.ts`) plus the…
│   │   │   │   ├── useThreadFollowUps.ts         Follow-ups held while an agent thread runs (contract pi-tab-threads, "Queued (follow-up) messages"): the browser holds…
│   │   │   │   ├── useThreadReviewTarget.ts      Offers the user's threads working in a diff's folder as targets to send a review to, newest created first.
│   │   │   │   ├── useThreadSecrets.ts           The open secret requests of one agent thread (contract thread-view, "Secret requests"), for `SecretRequestCard`.
│   │   │   │   └── useThreadShell.ts             A thread's `!`/`!!` shell commands (contract pi-tab-threads, "Shell commands"): run in the thread's folder by the…
│   │   │   └── workbench/                        ?
│   │   │       ├── DocumentChat.tsx              The chat panel of a workbench file or viewed file: the docked `ThreadView` of the file's thread below a header holding…
│   │   │       ├── FileChat.tsx                  The chat of a file its owner only views (a PDF, a canvas): the file is prepared, then its thread shows in…
│   │   │       ├── LazyWorkbench.ts              ?
│   │   │       ├── MarkdownWorkbench.tsx         ?
│   │   │       ├── NotebookWorkbench.tsx         A notebook (`.ipynb`) in the workbench: the notebook view, optionally a Neovim buffer of its percent text, and the Pi…
│   │   │       ├── Workbench.tsx                 The desktop workbench frame for one file or LaTeX project: Neovim, the rendered pane the owner draws and the Pi chat…
│   │   │       ├── WorkbenchChat.tsx             A workbench's chat drawer: its thread (`useDocumentChat`, opened only while the drawer is open) and quotes into the…
│   │   │       ├── WorkbenchFrame.tsx            ?
│   │   │       ├── WorkbenchSplit.tsx            ?
│   │   │       ├── pages.ts                      The pages of the split view, the one source of their look.
│   │   │       ├── quote.ts                      ?
│   │   │       ├── usePreparedWorkbench.ts       Prepares workbench files on disk, asking the backend once per item across double effects and remounts.
│   │   │       └── useWorkbenchNotice.ts         ?
│   │   ├── hooks/                                ?
│   │   │   ├── useAsyncAction.ts                 ?
│   │   │   ├── useBusyCount.ts                   ?
│   │   │   ├── useConnectionState.ts             The data layer's connection health for React: what the ambient indicators show and composers block on.
│   │   │   ├── useDebouncedSave.ts               ?
│   │   │   ├── useDebouncedSearch.ts             ?
│   │   │   ├── useDebouncedValue.ts              ?
│   │   │   ├── useDocumentChat.ts                One file's chat as an agent thread (contract workbench-chat): which thread shows, the lead its first prompt owes, PDF…
│   │   │   ├── useElementSize.ts                 ?
│   │   │   ├── useEscapeLayer.ts                 ?
│   │   │   ├── useEventListener.ts               ?
│   │   │   ├── useFollowFiles.ts                 Calls back with every changed file of a watch set: disk files through the file watch, stored keys through the change…
│   │   │   ├── useFrameAttachment.ts             ?
│   │   │   ├── useFrameOverSlot.ts               ?
│   │   │   ├── useFrameThemeName.ts              ?
│   │   │   ├── useLatestRequest.ts               ?
│   │   │   ├── useLatexBuild.ts                  Builds a LaTeX project's root on demand and whenever a file in its folder changes; builds never overlap. Shared by the…
│   │   │   ├── useLoadWhile.ts                   ?
│   │   │   ├── useLoaded.ts                      ?
│   │   │   ├── useModeLabel.ts                   ?
│   │   │   ├── useNowMs.ts                       ?
│   │   │   ├── useOutsidePress.ts                ?
│   │   │   ├── usePolling.ts                     ?
│   │   │   ├── useRequiredContext.ts             ?
│   │   │   ├── useResetOnChange.ts               ?
│   │   │   ├── useResource.ts                    React bindings for the data layer's shared resources and resource families, loading them as startup reads or quietly.
│   │   │   ├── useRootFileDocument.ts            Load, edit, save and follow one file the backend serves, through a codec for its text.
│   │   │   ├── useSelectionAction.ts             ?
│   │   │   ├── useSpeechInput.ts                 Speech input: cuts the microphone stream at pauses and transcribes each segment once.
│   │   │   ├── useStore.ts                       ?
│   │   │   ├── useStoredJson.ts                  ?
│   │   │   ├── useStoredString.ts                ?
│   │   │   ├── useThemeName.ts                   ?
│   │   │   ├── useTwoFingerGesture.ts            ?
│   │   │   ├── useUndoRedoKeys.ts                ?
│   │   │   └── useViewportReframe.ts             ?
│   │   ├── lib/                                  ?
│   │   │   ├── ambientCanvas.ts                  The canvas the app background draws on, for windows that show the same picture (`AmbientCopy`).
│   │   │   ├── canvasExport.ts                   Renders a canvas (strokes, highlights and embedded images) to a PNG for export.
│   │   │   ├── canvasRender.ts                   Renders canvases to JPEG with their image frames, for screenshots, PDF export and attaching a canvas to a chat.
│   │   │   ├── chatTurn.ts                       The UI-free half of a chat turn, shared by the desktop chat (`features/chat/chatStore.ts`) and the phone's chat session…
│   │   │   ├── client/                           ?
│   │   │   │   ├── api/                          ?
│   │   │   │   │   ├── architecture.ts           Architecture model routes under /api/architecture, typed by the backend's schema through `apiClient`.
│   │   │   │   │   ├── canvases.ts               Canvas snapshot and mutation routes, typed by the backend's schema through `apiClient`.
│   │   │   │   │   ├── chat.ts                   Chat stream and chat history routes.
│   │   │   │   │   ├── decisions.ts              Decision asks and "Decided for you" routes (`/api/decisions`, contract decision-asks-api): one function per route.
│   │   │   │   │   ├── documents.ts              Project document routes under /api/documents, typed by the backend's schema through `apiClient`.
│   │   │   │   │   ├── factory.ts                Factory routes: every factory action through the core (`POST /api/factory/call`), and the task previews and task diffs…
│   │   │   │   │   ├── fileroots.ts              File root routes under /api/fileroots (and the file viewer's text read), typed by the backend's schema through…
│   │   │   │   │   ├── git.ts                    Git worktree and diff routes of mounted file roots, typed by the backend's schema through `apiClient`.
│   │   │   │   │   ├── index.ts                  The HTTP API of the backend, one module per route family: an `export` in a domain file is public, request helpers live…
│   │   │   │   │   ├── jupyter.ts                Jupyter notebook kernel routes.
│   │   │   │   │   ├── latex.ts                  LaTeX build, SyncTeX and template routes, typed by the backend's schema through `apiClient`.
│   │   │   │   │   ├── learn.ts                  Learn session routes (`backend/routes/learn.py`).
│   │   │   │   │   ├── memory.ts                 The host's user memory through the backend relay `/api/pi/memory/*` (contract user-memory-wiring); typed by the…
│   │   │   │   │   ├── models.ts                 Model catalog, model settings and prompt routes.
│   │   │   │   │   ├── pi.ts                     Pi agent routes: repositories, `@` completion, pasted videos, Pi packages and pi-host settings (`backend/routes/pi.py`).
│   │   │   │   │   ├── projects.ts               Project, kanban card and project tab routes under /api/projects, typed by the backend's schema through `apiClient`.
│   │   │   │   │   ├── references.ts             Live chat references: attach any app or disk file by path, re-read on every send, and write a text reference back to…
│   │   │   │   │   ├── shareLinks.ts             Share links (`backend/routes/share_links.py`): the owner's `/shares` routes and a secret's `/shared/<secret>` routes,…
│   │   │   │   │   ├── system.ts                 Backend config, user settings, provider usage, OCR stream, dictation and redeploy routes.
│   │   │   │   │   ├── threadWorkspace.ts        A thread's factory workspace and its live preview (`backend/routes/thread_workspace.py`, contract thread-workspaces).
│   │   │   │   │   ├── threads.ts                Agent-thread routes (`backend/routes/threads.py`, contract threads-http-api): the only browser code that knows their…
│   │   │   │   │   ├── uploads.ts                Chat upload routes under /files.
│   │   │   │   │   └── workbench.ts              Workbench preparation, chat and image routes (`backend/routes/workbench.py`, contract workbench-chat).
│   │   │   │   ├── generated/                    ?
│   │   │   │   │   └── openapi.ts                This file was auto-generated by openapi-typescript. Do not make direct changes to the file.
│   │   │   │   ├── http/                         ?
│   │   │   │   │   ├── bytes.ts                  Byte reads of URLs the backend handed out (raw files, PDFs, images, attachments, canvas export images).
│   │   │   │   │   ├── deviceId.ts               The per-install device id, kept in the platform's storage and sent as `X-Device-Id` on every request.
│   │   │   │   │   ├── request.ts                The layer's one HTTP client: `openapi-fetch` typed by the backend's schema (`generated/openapi.ts`), plus the transport…
│   │   │   │   │   ├── sse.ts                    Reads a `text/event-stream` response body into events, for the POST streams `EventSource` cannot open (chat, OCR).
│   │   │   │   │   └── streaming.ts              Decodes the chat stream's SSE events and folds them into the streamed assistant message.
│   │   │   │   ├── index.ts                      The frontend's UI-free data layer (contract client-data-layer): every feature reads and writes backend data only…
│   │   │   │   ├── setup.ts                      What the data layer needs from the platform it runs on (contract client-data-layer, "Setup"): the app installs one…
│   │   │   │   ├── state/                        Shared client-side resources and live state: thread lists, session rows, live transcripts, files, usage, workspaces.
│   │   │   │   │   ├── fileEvents.ts             In-page announcements of file moves, changes, removals and closes, merged with the change feed's document events from…
│   │   │   │   │   ├── liveThread.ts             One agent thread's live state on the shared socket (`threadSocket.ts`): summary, transcript, context usage, connection.
│   │   │   │   │   ├── resource.ts               Shared store for backend values every mounted tab reads, e.g. the model catalog. Consumes one read function per value.…
│   │   │   │   │   ├── resources.ts              The user-global backend values every tab shows: models, prompts, provider usage, reasoning levels per model, whether…
│   │   │   │   │   ├── sessionRows.ts            Builds the merged rows (threads plus importable files) of every Pi session list, with read marks and list resources.
│   │   │   │   │   ├── threadLists.ts            Shared resource of the user's thread summaries by filter, plus thread creation and forking that re-read it.
│   │   │   │   │   ├── threadTypes.ts            The engine-neutral thread model every agent view renders (contract thread-view): features import thread types from…
│   │   │   │   │   ├── threadUsage.ts            Usage readouts (contract thread-view "Usage") as shared resources: a thread's token sums and every harness's quota…
│   │   │   │   │   ├── threadWorkspace.ts        A thread's factory workspace and its preview (contract thread-workspaces) as one shared resource per thread.
│   │   │   │   │   └── transcript.ts             Pure mapping of the engine's transcript items and events onto `ThreadItem`s (contract thread-view, "Mapping engine…
│   │   │   │   ├── streams/                      ?
│   │   │   │   │   ├── canvas.ts                 The canvas mutation stream (SSE `<canvas endpoint>/stream`): accepted mutation batches after a known revision.
│   │   │   │   │   ├── changes.ts                The change feed (SSE `/sync/stream`): every change to the user's documents and assets, resumed from the last applied…
│   │   │   │   │   ├── connection.ts             The shared core of every stream client (contract client-data-layer, "Streams" and "Connection state"): reconnect with…
│   │   │   │   │   ├── factoryChanges.ts         The page's one WebSocket to the backend's factory change notices (`WS /api/factory/changes`,…
│   │   │   │   │   ├── fileWatch.ts              The file watch socket (`WS /api/files/watch`): disk files the open views follow, announced through…
│   │   │   │   │   ├── threadBrowser.ts          A thread's browser stream (`WS /api/threads/{thread_id}/browser`, contract session-browser): the agent's Chrome as JPEG…
│   │   │   │   │   └── threadSocket.ts           The page's one WebSocket for agent threads (`WS /api/threads/ws`, contract threads-http-api), shared by every watched…
│   │   │   │   └── urls.ts                       URL builders for the backend: query strings, asset and media URLs, SSE streams and WebSocket endpoints.
│   │   │   ├── clientSetup.ts                    The browser and desktop app's `ClientPlatform` for the data layer `@/lib/client` (contract client-data-layer, "Setup"):…
│   │   │   ├── diff.ts                           ?
│   │   │   ├── domain/                           ?
│   │   │   │   ├── architecture.ts               Wire types for /api/architecture: the LikeC4 workspace the C4 service returns and the operations it accepts. The `.c4`…
│   │   │   │   ├── architecturePaths.ts          Path helpers for architecture windows (`graph/<slug>/<source>.c4`) and the entry a window opens by default.
│   │   │   │   ├── brainstorm.ts                 The factory's brainstorm as `brainstorm.get {repo}` and `waves.list`'s `brainstorm` answer it, and what of it is…
│   │   │   │   ├── canvasAttachments.ts          Per-kind traits of canvas attachment windows: default size, fixed height, rename behaviour, export exclusion, titles.
│   │   │   │   ├── canvasDocument.ts             Canvas document model: frames, strokes, text notes, attachments, snapshot and mutation types, parse, apply and diff.
│   │   │   │   ├── decisions.ts                  Wire shapes of the decision asks and "Decided for you" API (`/api/decisions`, contract decision-asks-api): the…
│   │   │   │   ├── edgeRouting.ts                Connection routing with libavoid (WebAssembly, served from /libavoid.wasm): right-angled routes that keep clear of…
│   │   │   │   ├── factory.ts                    The factory core's JSON answers as `POST /api/factory/call` gives them, the backend's task preview, and the one cost…
│   │   │   │   ├── factoryAnswers.ts             The one parser of the factory answers `waves.list`, `brainstorm.get`, `plans.get`, `insights`, `release.status`,…
│   │   │   │   ├── files.ts                      File-root wire types (aliases of the backend's schema) and the tree helpers that read them.
│   │   │   │   ├── histories.ts                  Saved-chat wire shapes of `/api/chat-histories`: aliases of the backend's generated schema.
│   │   │   │   ├── historyFile.ts                Split `slug/filename` (project chat) into parts. A bare filename has no slug.
│   │   │   │   ├── jupyter.ts                    Wire shapes of the Jupyter kernel routes (`/api/jupyter`): the frontend's names for the generated schema types…
│   │   │   │   ├── latex.ts                      Wire shapes of the LaTeX routes (`/api/latex`) and the workbench image paste: the frontend's names for the generated…
│   │   │   │   ├── memory.ts                     Shapes of the host's user memory (memory-store's user_memory plugin, contract user-memory-plugin), served through the…
│   │   │   │   ├── memoryTool.ts                 The text of a memory tool call's row (`list_memories`, `read_memories`, `apply_memory_ops`), shared by the chat's tool…
│   │   │   │   ├── pairs.ts                      ?
│   │   │   │   ├── projects.ts                   Project wire types (aliases of the backend's schema, a few fields narrowed for the UI) and project lookups.
│   │   │   │   ├── threads.ts                    Wire shapes of the agent-thread routes (`/api/threads`, contract threads-http-api) and the thread socket's frames.
│   │   │   │   ├── types.ts                      The frontend's shared domain types: chat usage and messages, model catalogs, workspace views (Pi, learn) and the shapes…
│   │   │   │   ├── usageReport.ts                Usage dashboard report, the shape `GET /api/threads/usage/report` returns (`src/lib/usage_report.py`). Adapted from…
│   │   │   │   ├── viewport.ts                   ?
│   │   │   │   └── workbench.ts                  Decides which files open in the workbench: .tex/.bib/.sty/.cls are LaTeX, .md is Markdown, notes excluded.
│   │   │   ├── download.ts                       Saves a generated file (PDF, Markdown) to the user's device, in the browser and in the desktop app alike.
│   │   │   ├── drawing.ts                        Freehand ink shared by every canvas surface (desktop editor, PDF annotations, phone viewer, exports): stroke data,…
│   │   │   ├── factory-answers/                  ?
│   │   │   │   ├── actions.json                  ?
│   │   │   │   ├── answer-samples.ts             Generated by scripts/sync-factory-answers.sh from agent-factory 41d48b0de73f0bcf5a309154bf440a95ba05763e…
│   │   │   │   └── answers.ts                    Generated by scripts/sync-factory-answers.sh from agent-factory 41d48b0de73f0bcf5a309154bf440a95ba05763e…
│   │   │   ├── fileLinks.ts                      Local file links in agent answers, after kahme247/ompweb `lib/file-links.ts` (MIT, Copyright (c) 2026 agegr).
│   │   │   ├── fuzzy.ts                          ?
│   │   │   ├── latexBuildQueue.ts                Serializes LaTeX builds: one at a time, extra triggers during a build collapse into one follow-up (used by…
│   │   │   ├── models.ts                         Model selector helpers: Pi gateway ids, catalog offerings, display names, provider order and reasoning levels.
│   │   │   ├── palette.ts                        Fallback colors for `readToken` where no CSS custom property resolves (canvas fills, exports).
│   │   │   ├── pathTree.ts                       Compressed path-prefix tree over path segments, for browsing flat filepaths as directories. Chains of directories with…
│   │   │   ├── paths.ts                          Return the last segment of a slash-separated path.
│   │   │   ├── platform/                         ?
│   │   │   │   ├── browser.ts                    The browser platform, and the Web API helpers the desktop platform shares with it.
│   │   │   │   ├── desktop.ts                    The Tauri desktop platform, over the globals Tauri injects (no `@tauri-apps/*` package, contract desktop-app).
│   │   │   │   └── index.ts                      The frontend's one platform seam: the browser or the Tauri desktop app, resolved once at module load.
│   │   │   ├── pointer.ts                        Follows the pointer on `window` until it lifts or is cancelled, then runs `end`. The returned function ends the…
│   │   │   ├── retryImport.ts                    Lazy chunk loading that survives a rebuild: while the dev server recompiles (or a deploy swaps chunks) a chunk request…
│   │   │   ├── settings/                         ?
│   │   │   │   ├── deviceSettings.ts             Per-device settings: the one registry of settings that belong to this browser (layout, open folders), kept in…
│   │   │   │   └── userSettings.ts               The registry of per-user settings synced to the server, with their frontend defaults and legacy local-storage migration.
│   │   │   ├── storage.ts                        Best-effort `localStorage` access: reads, writes and removals never throw (server render, blocked or full storage).
│   │   │   ├── store.ts                          One value with listeners: `set` replaces it and calls every subscriber before it returns.
│   │   │   ├── themeTransition.ts                Color switches share one document, even when several workspace tabs are mounted.
│   │   │   ├── toolCalls.ts                      Reads tool-call records into the payload each renderer needs; the one place that knows tool names and their detail keys.
│   │   │   ├── utils.ts                          ?
│   │   │   └── workbenchLead.ts                  The file lead of a workbench chat (contract workbench-chat): the lines that name a chat's file to its thread, when a…
│   │   ├── mathjax.d.ts                          ?
│   │   ├── next-env.d.ts                         / <reference types="next" /> / <reference types="next/image-types/global" />
│   │   ├── next.config.mjs                       Next.js config: static export build, dev server on :2999 with the Jupyter seams for Turbopack and webpack.
│   │   ├── package-lock.json                     ?
│   │   ├── package.json                          ?
│   │   ├── packages/                             ?
│   │   │   ├── chat-ui/                          ?
│   │   │   │   ├── pack.mjs                      Builds what @gigachad/chat-ui ships (the learn protocol, the exported stylesheets, the fonts) and packs it as…
│   │   │   │   ├── package.json                  ?
│   │   │   │   ├── src/                          ?
│   │   │   │   │   ├── CodeBlock.tsx             ?
│   │   │   │   │   ├── MarkdownRenderer.tsx      Markdown renderer of chat, Pi and factory surfaces: Streamdown with KaTeX math, host code renderers, copy-as-markdown.
│   │   │   │   │   ├── MarkmapDiagram.tsx        ?
│   │   │   │   │   ├── MermaidDiagram.tsx        ?
│   │   │   │   │   ├── Turn.tsx                  ?
│   │   │   │   │   ├── code.css                  Fenced code and diagrams of @gigachad/chat-ui (`CodeBlock`, `MermaidDiagram`, `MarkmapDiagram`), the only copy: the…
│   │   │   │   │   ├── components.tsx            ?
│   │   │   │   │   ├── diagramPalette.ts         Mirrors the role colors in palette.css (sRGB of the oklch palette). Hardcoded because mermaid can't parse oklch() and…
│   │   │   │   │   ├── fonts.css                 gigachad-bot's UI typeface for hosts that do not load it themselves, `@gigachad/chat-ui/fonts.css`: the LearnHarness…
│   │   │   │   │   ├── fonts/                    ?
│   │   │   │   │   │   ├── Outfit-LICENSE        ?
│   │   │   │   │   │   ├── outfit-latin-ext-wght-normal.woff2  ?
│   │   │   │   │   │   └── outfit-latin-wght-normal.woff2  ?
│   │   │   │   │   ├── grammars/                 ?
│   │   │   │   │   │   └── likec4.tmLanguage.json  ?
│   │   │   │   │   ├── hints.css                 Click hint labels (`hints.ts`). Reads the host's role tokens (--surface-elevated, --ink, --ink-faint, --divider,…
│   │   │   │   │   ├── hints.ts                  Keyboard click hints, like Vimium's `f`: label every visible clickable, typing a label activates it.
│   │   │   │   │   ├── index.ts                  ?
│   │   │   │   │   ├── learn-protocol.ts         postMessage protocol between gigachad-bot's shell (parent window) and LearnHarness's overlay (`learnharness-overlay/`)…
│   │   │   │   │   ├── literalTags.ts            Raw HTML tags the markdown renderer shows as text: tags its sanitizer would drop, and allowed tags left unpaired.
│   │   │   │   │   ├── markdown.css              Prose presentation of @gigachad/chat-ui, the only copy: the shell imports this file from source, the LearnHarness…
│   │   │   │   │   ├── math.ts                   Pandoc-style dollar math for the markdown renderer: which `$` open math, `\( \)` delimiters, math inside raw HTML.
│   │   │   │   │   ├── modules.d.ts              ?
│   │   │   │   │   ├── palette.css               gigachad-bot's role colors per mode, the one place their values live.
│   │   │   │   │   ├── previewHead.ts            ?
│   │   │   │   │   ├── scheme.css                Fallback copy of the oh-lucy-evening scheme (Neovim/Pi), for installs without ~/.os. Edited by hand, no generator. With…
│   │   │   │   │   ├── selectionToMarkdown.ts    ?
│   │   │   │   │   ├── shikiBundle.ts            Shiki with every grammar and theme the code blocks use: one chunk `syntaxHighlighting` loads on the first highlight,…
│   │   │   │   │   ├── syntaxHighlighting.ts     ?
│   │   │   │   │   ├── turn.css                  Q&A turn cards (`Turn.tsx`), the one definition gigachad-bot's chat renders.
│   │   │   │   │   ├── useCopyFeedback.ts        ?
│   │   │   │   │   └── useHighlightedHtml.ts     ?
│   │   │   │   └── tsconfig.build.json           ?
│   │   │   └── deepfocus-ambient                 ?
│   │   ├── postcss.config.mjs                    ?
│   │   ├── public/                               ?
│   │   │   ├── assets/                           ?
│   │   │   │   └── icon.png                      ?
│   │   │   ├── icons/                            ?
│   │   │   │   ├── apple-touch-icon.png          ?
│   │   │   │   ├── icon-192.png                  ?
│   │   │   │   └── icon-512.png                  ?
│   │   │   └── manifest.webmanifest              ?
│   │   ├── tsconfig.json                         ?
│   │   ├── vitest.config.ts                      Vitest for the frontend: jsdom, the test setup, and the same path aliases as tsconfig.json (`@/`, the in-repo packages).
│   │   └── vitest.setup.ts                       Setup every vitest file runs first: jest-dom matchers, motion settled at once, the data layer set up with the browser's…
│   └── lib/                                      ?
│       ├── agent_sandbox_adapter.py              Adapt native sandbox calls to Gigachad's asynchronous runner seam.
│       ├── architecture_service.py               Validated architecture writes: read the workspace, apply through the C4 service, commit, retry on a lost race.
│       ├── architecture_workspace.py             Storage for LikeC4 architecture workspaces.
│       ├── asset_store.py                        PostgreSQL storage for binary application state (uploads, PDFs, drawings).
│       ├── async_utils.py                        Bridges from blocking code to asyncio.
│       ├── attachment_materialize.py             Shared attach/parse core for the documents/files/file_roots routes.
│       ├── attachments.py                        Chat attachments: uploads with their parsed-markdown sidecars, and mounted files attached as live references.
│       ├── c4_service.py                         Client for the loopback LikeC4 service in ``src/c4`` (parsing, layout, surgical edits).
│       ├── canvas_store.py                       Transactional authority for collaborative ``.canvas`` mutation batches.
│       ├── changes.py                            Per-user change log: `UserScope` (pool, user, device) writes rows, `latest_changes` and `head_cursor` read them for…
│       ├── chat_cleanup.py                       Release what deleted chats leave behind once a store deletion committed: uploads, derived data, sandbox state.
│       ├── chat_store.py                         Single seam for all chat-file I/O, validation, indexing, and cleanup.
│       ├── clock.py                              Shared timestamp helpers.
│       ├── completions.py                        Chat completions through pi-host's OpenAI-compatible gateway, the one path every backend model call takes.
│       ├── data_store.py                         Backend-neutral storage for application-owned data.
│       ├── db_schema.py                          Apply checksum-protected PostgreSQL schema steps.
│       ├── decision_asks.py                      Decision asks and "Decided for you" entries: their store, validation and delivery (contract decision-asks-api).
│       ├── disk_files.py                         Writes of file-root files that tell the user's other devices.
│       ├── document_library.py                   Helpers for document metadata and storage keys.
│       ├── document_service.py                   Where a stored document lives (the notes collection or one project's documents).
│       ├── engine.py                             The backend's one client of the agent engine: threads over pi-host's engine bridge.
│       ├── extract_queue.py                      Background MinerU extraction queue.
│       ├── factory_changes.py                    Notices that the factory's state changed on disk, for `WS /api/factory/changes` (contract pi-tab-threads).
│       ├── factory_cli.py                        Runs agent-factory's factory CLI actions for the backend; keeps no factory state.
│       ├── factory_images.py                     Images attached to a factory task's request or message, stored on the host where the coder's `read` tool opens them.
│       ├── factory_preview.py                    On-demand previews of a factory task's code, and where the browser reaches them.
│       ├── factory_revert.py                     Drop a merged factory task's code from its repository before the task is deleted.
│       ├── factory_sessions.py                   Factory agent sessions and terminal Pi sessions become engine threads: a background sweep imports each new one.
│       ├── factory_task_code.py                  A factory task's code and diff, computed from the repo's refs instead of the core's worktree folder.
│       ├── file_roots.py                         Per-user registry of mounted file roots (folders) and validated access to files under them.
│       ├── file_roots_repository.py              Stores a user's file root list as vault_roots rows.
│       ├── file_walk.py                          Ignore-aware listing of a directory, as the file tree and the flat file lists show it.
│       ├── file_watch.py                         Live reports of changed files: a replaceable set of files and folders watched with `watchfiles`.
│       ├── git.py                                One way to run git: captured output, a timeout, and a locale-independent environment.
│       ├── git_diff.py                           Working-tree changes of a git directory, as the file list and unified patches the diff viewer shows.
│       ├── git_worktree.py                       Clones and their worktrees: clone, list, create, remove, and delete branches.
│       ├── host_access.py                        What logins with host access reach outside the file roots: the home directory minus credential stores.
│       ├── identity_store.py                     Database users and browser devices behind a trusted login.
│       ├── image_paths.py                        Resolve chat upload filenames into image payloads.
│       ├── json_docs.py                          JSON documents over a ``DataStore``: one reader with a fallback, one writer in the stored byte format.
│       ├── json_io.py                            The stored JSON byte format, shared by ``JsonDocs`` and atomic multi-document writes.
│       ├── jupyter.py                            Jupyter notebooks on the host: a private Jupyter Server, kernelspecs, one kernel per notebook, and the proxy to reach…
│       ├── jupyter_service.py                    The backend workers' side of the Jupyter service (`backend.jupyter_service`), over its Unix socket…
│       ├── latex.py                              ?
│       ├── latex_references.py                   Repoints the references a LaTeX project holds to a file that was renamed.
│       ├── latex_templates.py                    ?
│       ├── learnharness.py                       Server-to-server client for LearnHarness, the learn mode's teaching surface.
│       ├── learnharness_config.py                Generator of LearnHarness's model configuration: its custom provider is pi-host's completion gateway.
│       ├── llm_json.py                           Extract JSON from chatty LLM responses.
│       ├── mime.py                               MIME types and image suffixes of stored and referenced document paths.
│       ├── mineru.py                             The MinerU PDF extraction engine.
│       ├── model_provider_store.py               User-managed model provider catalog and model defaults (small/vision) stored as YAML documents.
│       ├── naming.py                             Shared naming utilities.
│       ├── neovim_rpc.py                         Msgpack-RPC with a running Neovim, plus the Lua that bridges its `:w`, yanks and selections back to the caller.
│       ├── neovim_session.py                     Neovim in a PTY, editing private copies of documents.
│       ├── neovim_setup.lua                      ?
│       ├── ollama_models.py                      Installed Ollama chat models, served to chats through Pi as the custom provider `ollama`.
│       ├── os_theme.py                           The user's oh-lucy-evening scheme from `~/.config/theme/palette.json` (deployed by the ~/.os dotfiles), as CSS…
│       ├── pi_host.py                            The backend's only client of pi-host: URL, tokens, HTTP plumbing, secrets, memory, browser stream, repository scan.
│       ├── pi_models.py                          Pi as a model source: chats reach Pi's logins through pi-host's completion gateway.
│       ├── pi_models_json.py                     Locked read-change-write of Pi's models.json providers, the only thing the backend writes in Pi's agent dir.
│       ├── pi_pastes.py                          Videos pasted into a Pi composer, stored in the session folder's `.pi/pastes/` where the user's Pi extension…
│       ├── pi_session_files.py                   Read-only transcripts of Pi and OMP session files that are not threads (contract legacy-session-transcript).
│       ├── postgres_data_store.py                PostgreSQL implementation of the application DataStore contract.
│       ├── postgres_pool.py                      The process-wide PostgreSQL connection pool.
│       ├── process_owner.py                      Host processes the backend starts never outlive it: each carries its owner, which stops what is left of them.
│       ├── project_rename.py                     Rewrite stored references in one transaction: rename a project, or relocate one stored document to a new key or disk…
│       ├── project_store.py                      The project catalog: slug-named projects with kanban cards, chat tabs, files and an optional linked folder.
│       ├── prompt_store.py                       Prompt store backed by the database-native ``prompt`` namespace.
│       ├── prompts/                              ?
│       │   ├── __init__.py                       ?
│       │   └── non_user_prompts.py               ruff: noqa
│       ├── provider_usage.py                     Subscription quota usage of Pi's logins, read from pi-host's `/usage`.
│       ├── pty_process.py                        A child process on a pseudo-terminal: bytes in and out, resizes, and a hangup on close.
│       ├── reasoning_levels.py                   Which `reasoning_effort` levels a model accepts, read from the gateway's `/v1/models` `thinking_levels`.
│       ├── references.py                         What stored items reference, and the cleanup every delete runs to drop derived data nothing references any more.
│       ├── repository_index.py                   Host-wide list of folders where Pi sessions may start, stored in the repositories table.
│       ├── research.py                           Configure and execute serialized GPT-Researcher runs, its chat models served by pi-host's gateway.
│       ├── sandbox_plot.py                       Create interactive Plotly figures through the fast or persistent sandbox path.
│       ├── sandbox_service.py                    Coordinate workspace snapshots and durable rich sandbox outputs.
│       ├── sandbox_store.py                      Persist chat-scoped sandbox metadata.
│       ├── secret_allow_list.py                  Reads the owner's secret allow list file (secrets.env) that pi-host's tools may use by name.
│       ├── share_links.py                        Share links: a revocable secret granting one stored resource of its owner to whoever holds it.
│       ├── storage_namespace.py                  Canonical database namespaces for application-owned artifacts.
│       ├── synctex.py                            ?
│       ├── tex_source.py                         ?
│       ├── text_merge.py                         Three-way text merge through `git merge-file`, conflicting hunks take the other side's text.
│       ├── thread_configs.py                     Each agent thread's configuration record (contract thread-config): its role name and its deviations.
│       ├── thread_imports.py                     Threads made from old Pi and OMP session files: the `imported_threads` record and what gigachad serves from it.
│       ├── thread_owners.py                      Which user owns which agent thread: the one authoritative record, the `agent_threads` table.
│       ├── thread_secrets.py                     Per-thread secret requests: store, answer by reference (bw/op CLI) or value, and resolution at use.
│       ├── thread_shell.py                       The Pi tab's `!` and `!!` on agent threads: a shell command run by gigachad, not by the harness (contract…
│       ├── thread_tool_status.py                 Stores tool-server status lines of threads and relays their notices live over Postgres NOTIFY, never storing notices.
│       ├── thread_ui_parts.py                    UI-only parts of agent threads: long tool output for people (contract gigachad-tool-server), never model context.
│       ├── thread_workspaces.py                  Which factory workspace an agent thread works in (contract thread-workspaces), and its life from start to end.
│       ├── tool_context.py                       Request-owned settings and dependencies handed to one built-in tool call.
│       ├── toolcalling.py                        Offer, parse, dispatch, and answer with at most one tool call per turn.
│       ├── tools.py                              Bind Gigachad's built-in tools to the generic one-call runtime.
│       ├── ttl_cache.py                          A single value cached for a fixed number of seconds.
│       ├── upstream.py                           Shared HTTP plumbing of the server-to-server adapters (LearnHarness, the factory engine, C4, the Jupyter Server).
│       ├── usage_report.py                       Token and cost usage across every harness's session files, for the usage dashboard.
│       ├── user_settings.py                      Per-user settings kept in the users.settings jsonb column; only values the user changed are stored.
│       ├── web_search.py                         Plan queries and retrieve citation-ready Brave evidence.
│       ├── wiki_links.py                         Obsidian-style markdown to standard markdown: `![[embed]]`, `[[link]]` and relative images point at mounted files.
│       ├── workbench/                            ?
│       │   ├── __init__.py                       Disk layout of workbench documents: one chat directory per kind, one folder per document inside it.
│       │   ├── links.py                          The agent threads linked to each workbench file or LaTeX project folder, one user's in `workbench/chats.json` (G4).
│       │   └── prompts.py                        The kinds of workbench chat, one per role `workbench-<kind>` (contract workbench-chat).
│       └── workspace_preview.py                  Live previews of factory workspaces (contract thread-workspaces), on `lib.factory_preview`'s machinery.
├── templates/                                    ?
│   ├── latex/                                    ?
│   │   ├── AGENTS.md                             ?
│   │   ├── draft/                                ?
│   │   │   ├── STYLE.md                          ?
│   │   │   ├── beamerthemedraft.sty              ?
│   │   │   ├── skeleton.tex                      ?
│   │   │   └── template.toml                     ?
│   │   ├── letter/                               ?
│   │   │   ├── layout.lco                        ?
│   │   │   ├── sender.lco                        ?
│   │   │   ├── skeleton.tex                      ?
│   │   │   └── template.toml                     ?
│   │   ├── presentation/                         ?
│   │   │   ├── STYLE.md                          ?
│   │   │   ├── beamerthemepresentation.sty       ?
│   │   │   ├── example.pdf                       ?
│   │   │   ├── example.tex                       ?
│   │   │   ├── previews/                         ?
│   │   │   │   ├── figures/                      ?
│   │   │   │   │   ├── 01-fullbleed.png          ?
│   │   │   │   │   ├── 02-evidence.png           ?
│   │   │   │   │   ├── 03-annotated.png          ?
│   │   │   │   │   ├── 04-chart.png              ?
│   │   │   │   │   ├── 05-bars.png               ?
│   │   │   │   │   └── 06-figrow.png             ?
│   │   │   │   ├── numbers/                      ?
│   │   │   │   │   ├── 01-hero.png               ?
│   │   │   │   │   ├── 02-keyfigures.png         ?
│   │   │   │   │   ├── 03-keyequation.png        ?
│   │   │   │   │   └── 04-equations.png          ?
│   │   │   │   ├── process/                      ?
│   │   │   │   │   ├── 01-steps.png              ?
│   │   │   │   │   └── 02-gantt.png              ?
│   │   │   │   ├── tables/                       ?
│   │   │   │   │   ├── 01-datatable.png          ?
│   │   │   │   │   └── 02-decision.png           ?
│   │   │   │   └── text/                         ?
│   │   │   │       ├── 01-bullets.png            ?
│   │   │   │       ├── 02-cards.png              ?
│   │   │   │       ├── 03-statement.png          ?
│   │   │   │       └── 04-references.png         ?
│   │   │   ├── primitives/                       ?
│   │   │   │   ├── figures/                      ?
│   │   │   │   │   ├── 01-fullbleed.tex          ?
│   │   │   │   │   ├── 02-evidence.tex           ?
│   │   │   │   │   ├── 03-annotated.tex          ?
│   │   │   │   │   ├── 04-chart.tex              ?
│   │   │   │   │   ├── 05-bars.tex               ?
│   │   │   │   │   └── 06-figrow.tex             ?
│   │   │   │   ├── numbers/                      ?
│   │   │   │   │   ├── 01-hero.tex               ?
│   │   │   │   │   ├── 02-keyfigures.tex         ?
│   │   │   │   │   ├── 03-keyequation.tex        ?
│   │   │   │   │   └── 04-equations.tex          ?
│   │   │   │   ├── process/                      ?
│   │   │   │   │   ├── 01-steps.tex              ?
│   │   │   │   │   └── 02-gantt.tex              ?
│   │   │   │   ├── tables/                       ?
│   │   │   │   │   ├── 01-datatable.tex          ?
│   │   │   │   │   └── 02-decision.tex           ?
│   │   │   │   └── text/                         ?
│   │   │   │       ├── 01-bullets.tex            ?
│   │   │   │       ├── 02-cards.tex              ?
│   │   │   │       ├── 03-statement.tex          ?
│   │   │   │       └── 04-references.tex         ?
│   │   │   ├── skeleton.tex                      ?
│   │   │   └── template.toml                     ?
│   │   └── render.py                             Render each template set's primitives into example.tex, build example.pdf and one preview PNG per primitive.
│   ├── prompts/                                  ?
│   │   ├── _blocks/                              ?
│   │   │   ├── didactics.md                      ?
│   │   │   ├── format-emoji.md                   ?
│   │   │   ├── format-general.md                 ?
│   │   │   └── wiki-style.md                     ?
│   │   ├── _order                                ?
│   │   ├── advisor.md                            ?
│   │   ├── article.md                            ?
│   │   ├── concept-in-depth.md                   ?
│   │   ├── empty.md                              ?
│   │   ├── feynman.md                            ?
│   │   ├── quick-overview.md                     ?
│   │   └── tutor.md                              ?
│   └── workbench/                                ?
│       ├── canvas.md                             ?
│       ├── latex.md                              ?
│       ├── markdown.md                           ?
│       ├── notebook.md                           ?
│       └── pdf.md                                ?
└── uv.lock                                       ?
```

## Entry points

- [`pi-host/src/server.ts`](map/pi-host/src/server.ts.md) — pi-host service

## Pages

- [`.agents/`](map/.agents.md)
- [`.factory/`](map/.factory.md)
- [`.githooks/`](map/.githooks.md)
- [`.github/`](map/.github.md)
- [`.gitignore`](map/.gitignore.md)
- [`.gitmodules`](map/.gitmodules.md)
- [`.python-version`](map/.python-version.md)
- [`.repomixignore`](map/.repomixignore.md)
- [`.vscode/`](map/.vscode.md)
- [`AGENTS.md`](map/AGENTS.md.md)
- [`CONTEXT.md`](map/CONTEXT.md.md)
- [`DECISIONS.md`](map/DECISIONS.md.md)
- [`LICENSE`](map/LICENSE.md)
- [`LICENSE-EXCEPTION`](map/LICENSE-EXCEPTION.md)
- [`PRODUCT.md`](map/PRODUCT.md.md)
- [`README.md`](map/README.md.md)
- [`bun.lock`](map/bun.lock.md)
- [`bunfig.toml`](map/bunfig.toml.md)
- [`compose.yaml`](map/compose.yaml.md)
- [`db/`](map/db.md)
- [`deploy/`](map/deploy.md)
- [`factory/`](map/factory.md)
- [`factory.yaml`](map/factory.yaml.md)
- [`learnharness-overlay/`](map/learnharness-overlay.md)
- [`package.json`](map/package.json.md)
- [`packages/`](map/packages.md)
- [`pi-extensions/`](map/pi-extensions.md)
- [`pi-host/`](map/pi-host.md)
- [`pyproject.toml`](map/pyproject.toml.md)
- [`redeploy.sh`](map/redeploy.sh.md)
- [`roles/`](map/roles.md)
- [`run-backend.sh`](map/run-backend.sh.md)
- [`run-frontend.sh`](map/run-frontend.sh.md)
- [`run-learnharness.sh`](map/run-learnharness.sh.md)
- [`run-pi-engine.sh`](map/run-pi-engine.sh.md)
- [`run-pi-host.sh`](map/run-pi-host.sh.md)
- [`run-preview-gate.sh`](map/run-preview-gate.sh.md)
- [`run-t3-engine.sh`](map/run-t3-engine.sh.md)
- [`run.sh`](map/run.sh.md)
- [`scripts/`](map/scripts.md)
- [`src/`](map/src.md)
- [`templates/`](map/templates.md)
- [`uv.lock`](map/uv.lock.md)
