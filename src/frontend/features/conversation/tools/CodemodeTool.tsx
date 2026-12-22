// The `codemode` tool's row (contract codemode-calls): the default tool row with the script as highlighted JavaScript
// in place of its JSON arguments; the output and the calls the script made show as on every row (`ToolCallRow.tsx`).
// - Registered on import, by the Pi thread transcript (`features/pi/ThreadTranscript.tsx`)
// - A call without a script (`{ code }`) gets the default row
"use client"

import { Code2 } from "lucide-react"
import { CODEMODE_TOOL, codemodeScriptOf } from "@/lib/domain/threads"
import { registerToolRenderer, type ToolDisplay } from "./renderers"
import { ToolCallRow } from "./ToolCallRow"

const CODEMODE_DISPLAY: ToolDisplay = { label: CODEMODE_TOOL, icon: Code2 }

registerToolRenderer(CODEMODE_TOOL, (call, run, next) => {
  const script = codemodeScriptOf(call.name, call.arguments)
  if (script === null) return next()
  return <ToolCallRow call={call} run={run} display={CODEMODE_DISPLAY} code={{ text: script, language: "javascript" }} />
})
