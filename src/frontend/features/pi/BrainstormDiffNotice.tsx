// Renders the Pi custom message `brainstorm-diff` (the brainstorm logs the supervisor received at a turn) as a collapsed factory card.
// - One row per record whose seq range advanced, in DIFF_RECORDS order (lib/domain/brainstorm.ts); unknown records are ignored
// - The factory sends a range for every record: an unchanged one has to_seq equal to from_seq
// - Malformed details or no advanced range fall back to the next renderer, never throw
// Registers itself on import with ./renderers; draws through ./FactoryCard and ./factoryCard.
"use client"

import { BRAINSTORM_DIFF_TYPE, DIFF_RECORDS } from "@/lib/domain/brainstorm"
import { isRecord } from "@/lib/utils"
import { FactoryCard } from "./FactoryCard"
import { factoryCard } from "./factoryCard"
import { registerMessageRenderer, textOf } from "./renderers"

const isSeq = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value)

/** The brainstorm logs the supervisor received at a turn (`brainstorm-diff`), as a collapsed card of seq ranges per record. */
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
