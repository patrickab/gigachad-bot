# `src/frontend/features/pi/ShellOutput.tsx`

Shows a shell command the user ran from the composer with ! or !! in the transcript, with its output.

Besides command and output it says how the run ended and what the model gets of it: a ! command goes with the next message, a !! command is never sent.

Consumes:
- The shell UI-only part the backend records in the thread, with command, output, exit code and context flags

Provides:
- The rendering of such parts, registered when the module is imported

Facts:
- A missing exit code means the command timed out
- A part without a readable command falls back to the transcript's default rendering

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/threads/renderers.ts`](../threads/renderers.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
