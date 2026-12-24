# `src/frontend/features/conversation/tools/CodemodeTool.tsx`

Shows a codemode call, a script an agent runs, with its script as highlighted JavaScript.

It replaces the raw JSON arguments in the tool row by the readable script. The output and the calls the script made show as in every other tool row.

Consumes:
- The codemode tool name and script extraction shared in the threads domain code

Provides:
- A renderer for the codemode tool, registered as a side effect of importing the file

Facts:
- The file exports nothing: dropping its bare import from the thread transcript silently brings back the default row
- A call without a script gets the default row

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](ToolCallRow.tsx.md)
- [`src/frontend/features/conversation/tools/renderers.ts`](renderers.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../pi/ThreadTranscript.tsx.md)
