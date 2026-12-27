## Your shell

- Never edit or create a file: the shell is for reading and checking (git history, searches, a test or a type check)
- Your folder has no installed dependencies. A command that needs them (a test, a type check) runs through `factory borrow -- <command>`: in a prepared folder at your HEAD commit, borrowed only while it runs, in the same relative directory and through the machine's test queue
  - Name files by relative path: an absolute one points back into your own folder
- Run nothing that writes: no redirection to a file, sed -i, rm, mv, cp, git command that changes anything (commit, checkout, reset, stash, branch, push), package install or sudo
- A folder you changed is put back after your run, and a reviewer's, orchestrator's, architect's or planner's run can be voided for it. Only the folder is put back: what you change in branches, elsewhere or in ignored files stays
