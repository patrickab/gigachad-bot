"use client"

import { CHAIN_DIFF_TYPE, CHAIN_RECORDS, type ChainRecord } from "@/lib/domain/chain"
import { isRecord } from "@/lib/utils"
import { FactoryCard } from "./FactoryCard"
import { factoryCard } from "./factoryCard"
import { registerMessageRenderer } from "./renderers"
import { textOf } from "./transcript"

const isSeq = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value)

/** The chain logs the supervisor received at a turn (`chain-diff`), as a collapsed card of seq ranges per record. */
registerMessageRenderer(CHAIN_DIFF_TYPE, (message, next) => {
  const details = message.details
  if (!isRecord(details) || typeof details.repo !== "string" || !isRecord(details.logs)) return next()
  const logs = details.logs
  const rows = CHAIN_RECORDS.flatMap((record: ChainRecord) => {
    const range = logs[record]
    if (!isRecord(range) || !isSeq(range.from_seq) || !isSeq(range.to_seq)) return []
    return [{ label: record, text: `seq ${range.from_seq} → ${range.to_seq}` }]
  })
  if (rows.length === 0) return next()
  const title = `Received: ${rows.map((row) => row.label).join(", ")}`
  const card = factoryCard({ card: { v: 1, kind: "action", tone: "quiet", title, rows, text: textOf(message.content) } })
  return card ? <FactoryCard card={card} /> : next()
})
