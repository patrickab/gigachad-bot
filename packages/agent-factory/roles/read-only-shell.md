## Your shell

- Never edit or create a file: the shell is for reading and checking (git history, searches, a test or a type check)
- Your folder has no installed dependencies. A command that needs them (a test, a type check) runs through `factory borrow -- <command>`: in a prepared folder at your HEAD commit, borrowed only while it runs, in the same relative directory and through the machine's test queue
  - Name files by relative path: an absolute one points back into your own folder
- A command that writes (redirection to a file, sed -i, rm, mv, cp, a git command that is not read-only, a package install, sudo) is refused before it runs
