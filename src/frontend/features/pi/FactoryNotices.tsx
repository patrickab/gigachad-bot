// Shows the factory's notices in older sessions (`factory-notice` messages): as their card, without one as text.
// Importing this module registers it.
"use client"

import { Disclosure } from "@/components/ui/Disclosure"
import { isRecord } from "@/lib/utils"
import { factoryCard } from "./factoryCard"
import { FactoryEvent } from "./factoryView"
import { registerMessageRenderer, textOf } from "./renderers"

registerMessageRenderer("factory-notice", (message, next) => {
  const card = factoryCard(message.details)
  if (card) {
    const key = isRecord(message.details) && typeof message.details.key === "string" ? message.details.key : undefined
    return <FactoryEvent card={card} text={textOf(message.content)} noticeKey={key} />
  }
  if (typeof message.content !== "string" || !message.content.trim()) return next()
  const [first, ...rest] = message.content.trim().split("\n")
  const title = first.replace(/^factory:\s*/, "")
  if (rest.length === 0) return <p className="my-1 truncate text-xs text-ink-muted">{title}</p>
  return <FoldedText title={title} text={rest.join("\n")} />
})

function FoldedText({ title, text }: { title: string; text: string }) {
  return (
    <Disclosure className="my-1" summary={<span className="truncate">{title}</span>}>
      <pre className="whitespace-pre-wrap break-words pl-5 font-sans text-xs text-ink-muted">{text}</pre>
    </Disclosure>
  )
}
