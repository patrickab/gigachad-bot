# `factory/preview.sh`

Starts and stops the copy of the app the factory's final review checks, and shows the owner's plans in a preview.
Entry: Review preview of a wave, called by the factory

A wave is a group of factory tasks that land together on one branch. Before a wave with user-visible changes lands, a reviewer tries the app as that branch builds it; the factory calls this script to bring that copy up and down. The script prepares the environment and hands over to the Python code that does the work; a started review preview is then fed with the owner's present plans.

Consumes:
- FACTORY_TASK_ID for `start` and `stop`: it holds the wave's id and serves only as a unique id for the checkout
- The development database password from ~/.secrets, since the factory's environment holds no gigachad settings
- The main checkout's .venv, because a worktree the factory adds itself has none

Provides:
- `start` blocks until the app serves, feeds it with the owner's plans and prints its URL as the last line of stdout
- `plans <preview url>` feeds a running preview or claimed app with the owner's plans and names the folder to start a thread in
- `stop` frees what start took and also succeeds when nothing runs
- `app` passes its arguments to the app slot manager and needs no task id

Invariants:
- The last stdout line of `start` is the URL: nothing may print after it
- The code that runs is the reviewed checkout's; the Python environment is the main checkout's, and the preview's setup copies the installed Node packages from there too

Facts:
- A feeding that fails or takes over 12 s is reported on stderr and does not fail `start`; the time fits what a start leaves of the factory's timeout
- The `app` tool runs the main checkout's script, whatever worktree claims
- Without the development database password it stops before starting anything
- The preview works on a throwaway database made on the development PostgreSQL server

## Directory

- [`factory/`](../factory.md)
