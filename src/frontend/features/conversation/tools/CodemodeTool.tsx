// The `codemode` tool's row, registered on import: the default row with the script as highlighted JavaScript.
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
