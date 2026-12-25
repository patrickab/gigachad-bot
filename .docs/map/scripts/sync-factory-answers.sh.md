# `scripts/sync-factory-answers.sh`

Copies the installed agent factory's answer types and action schemas into the frontend.
Entry: Command `scripts/sync-factory-answers.sh`

The frontend talks to the agent factory and needs its types at build time, but a build must not depend on what is installed on the machine. The copies are therefore committed and refreshed by hand with this script.

Consumes:
- An installed factory release: `FACTORY_RELEASE`, else `factory/releases/current` in Pi's agent folder (PI_CODING_AGENT_DIR, default ~/.pi/agent)

Provides:
- `answers.ts`, `answer-samples.ts` and `actions.json` in `src/frontend/lib/factory-answers/`

Facts:
- Nothing checks the copies against the installed release: rerun after a promotion that changed an answer or an action's parameters
- It copies from the installed release, not from `packages/agent-factory`, so unpromoted changes are not picked up
- The commit in the generated header comes from the release's real path; a path without a 40-digit commit ends the script

## Directory

- [`scripts/`](../scripts.md)
