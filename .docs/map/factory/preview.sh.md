# `factory/preview.sh`

Starts and stops the app copy the factory's final review checks, and feeds previews with plans and sample findings.
Entry: Review preview of a wave, called by the factory

A wave is a group of factory tasks that land together on one branch. Before a wave with user-visible changes lands, a reviewer tries the app as that branch builds it; the factory calls this script to bring that copy up and down. The script prepares the environment and hands over to the code that does the work; a started review preview is then fed with the owner's present plans and with sample findings.

Consumes:
- FACTORY_TASK_ID for `start` and `stop`: it holds the wave's id and serves only as a unique id for the checkout
- The development database password from ~/.secrets, since the factory's environment holds no gigachad settings
- The main checkout's .venv, because a worktree the factory adds itself has none
- `bun`, which runs the sample findings feeding

Provides:
- `start` blocks until the app serves, feeds it with the owner's plans and then sample findings and prints its URL as the last line of stdout
- `plans <preview url>` feeds a running preview or claimed app with the owner's plans and names the folder to start a thread in
- `findings <preview url>` writes sample findings into the memory store of a running preview or claimed app
- `stop` frees what start took and also succeeds when nothing runs
- `app` passes its arguments to the app slot manager and needs no task id

Invariants:
- The last stdout line of `start` is the URL: nothing may print after it
- The code that runs is the reviewed checkout's; the Python environment is the main checkout's
- Of ~/.secrets only the database password reaches the programs started: the file is loaded in a subshell

Facts:
- In `start` the plans are fed first, because their feeding makes the throwaway repository the sample findings' files are copied into
- The two feedings of `start` share 12 s: the plans get at most 9, the findings what is left, at least 1 s; a failed one is reported on stderr and does not fail `start`
- The findings' time limit is never 0, since `timeout 0` sets no limit
- The file is not executable in git, so it is run as `bash factory/preview.sh`, as factory.yaml does
- Every mode but a bad call, `findings` included, stops before starting anything without the development database password
- The preview works on a throwaway database made on the development PostgreSQL server

## Directory

- [`factory/`](../factory.md)
