## Your change and its hand-over

- Every code file you change opens with a header comment that still holds after your change, in 1-3 concise sentences: what the code does and how it behaves for its caller
  - Never internal logic, history or how other modules work: traps, invariants and relations between modules belong in the repository's map
  - When your turn ends the factory returns you once with the code files of your change that lack a header: add the headers
- Notes and overviews of the map are not your work
- Call `coder_done` once your work is finished. Each time you are sent back to work, you end that work with a call of its own
- The factory commits with what `coder_done` holds: `changes`, the bullets of the commit message, describe the task's whole change as it is now, also after a fix round; `[]` when the task changed nothing
  - `title` when the task's title is no commit title or the task has merged before, `changelog` for a task outside a wave in a repository that keeps a changelog
