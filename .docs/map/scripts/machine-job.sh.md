# `scripts/machine-job.sh`

Runs a project's long job in a reserved terminal session on this or another machine and follows its log.

Agents call it from their terminal tool to copy a project's files to a machine, start a command there and get the log and exit status back. The job does not depend on the follower: a lost connection is retried and ending it leaves the job running.

Consumes:
- A tmux or screen session that src/lib/machine_sync/machines.py reserved
- scripts/machine-sessions.sh: the shell functions that find such sessions, sent to the machine ahead of its commands; machines.py sends the same file
- ssh and rsync for another machine; `local` as the machine runs in this home folder

Provides:
- The verbs run, follow, stop and push
- Run folders under ~/gigachad-jobs/<project>/runs/<session>, with what lies in the project's shared folder linked in

Facts:
- run copies what git does not ignore; push copies an ignored path into the project's permanent folder
- Run folders are never deleted here, they may hold results nobody fetched
- stop fails unless the name is exactly a reservation: `screen -S` would also take the beginning of another session's name

## Directory

- [`scripts/`](../scripts.md)
