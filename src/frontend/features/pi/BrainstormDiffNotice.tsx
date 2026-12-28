// The card of a `brainstorm-diff` message: which brainstorm logs the agent received, one row per log with new entries.
// Importing this module registers it; malformed details fall back to the next renderer.
"use client"

import { BRAINSTORM_DIFF_TYPE, DIFF_RECORDS } from "@/lib/domain/brainstorm"
import { isRecord } from "@/lib/utils"
import { FactoryCard } from "./FactoryCard"
import { factoryCard } from "./factoryCard"
import { registerMessageRenderer, textOf } from "./renderers"

const isSeq = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value)

registerMessageRenderer(BRAINSTORM_DIFF_TYPE, (message, next) => {
  const details = message.details
  if (!isRecord(details) || typeof details.repo !== "string" || !isRecord(details.logs)) return next()
  const logs = details.logs
  const rows = DIFF_RECORDS.flatMap((record) => {
    const range = logs[record]
    if (!isRecord(range) || !isSeq(range.from_seq) || !isSeq(range.to_seq)) return []
    const hasAdvanced = range.to_seq > range.from_seq
    if (!hasAdvanced) return []
    return [{ label: record, text: `seq ${range.from_seq} → ${range.to_seq}` }]
  })
  if (rows.length === 0) return next()
  const title = `Received: ${rows.map((row) => row.label).join(", ")}`
  const card = factoryCard({ card: { v: 1, kind: "action", tone: "quiet", title, rows, text: textOf(message.content) } })
  return card ? <FactoryCard card={card} /> : next()
})
