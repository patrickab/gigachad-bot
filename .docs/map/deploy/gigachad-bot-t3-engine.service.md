# `deploy/gigachad-bot-t3-engine.service`

systemd user unit for the t3 engine, shared by development and production.

Runs run-t3-engine.sh in the production worktree; the engine runs from the gigachad-t3code checkout. SuccessExitStatus=130 because the engine exits 130 after its finalizers on TERM.

Consumes:
- run-t3-engine.sh
- ~/.config/gigachad-bot/env (GIGACHAD_T3_DIR, GIGACHAD_T3_PORT)

Provides:
- The t3 engine on 127.0.0.1:${GIGACHAD_T3_PORT:-8310}

Invariants:
- redeploy.sh never restarts a running engine except after a gigachad-t3code landing, since a restart ends running threads

## Directory

- [`deploy/`](../deploy.md)
