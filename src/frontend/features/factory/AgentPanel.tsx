// A factory task's agent beside its diff: its timeline and a message box to the coder.
"use client"

import { useState } from "react"
import { Composer, COMPOSER_ICON_BUTTON } from "@/components/ui/Composer"
import { ErrorText } from "@/components/ui/ErrorText"
import { FilePanel } from "@/features/editor/FilePanel"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { callFactory } from "@/lib/client"
import type { FactoryTask, FactoryTimelineEntry } from "@/lib/domain/factory"
import { AttachImageButton, ImageChips, useRequestImages } from "./requestImages"
import { TaskTimeline } from "./TaskTimeline"

const PANEL_WIDTH_PX = 420

/** A message starts new rounds of a resting task, reaches a running coder as a follow-up and answers the question it waits for. */
export function AgentPanel({ task, entries, timelineError, canMessage, onSent, onClose }: {
  task: FactoryTask
  entries: readonly FactoryTimelineEntry[]
  timelineError: string
  canMessage: boolean
  onSent: () => void
  onClose: () => void
}) {
  const [text, setText] = useState("")
  const pictures = useRequestImages()
  const { run: send, pending, error } = useAsyncAction(async (message: string) => {
    await callFactory("tasks.message", { id: task.id, text: await pictures.attach(message) })
    setText("")
    pictures.clear()
    onSent()
  }, "Could not send the message")

  return (
    <FilePanel label="Agent" bare onClose={onClose} width={PANEL_WIDTH_PX}>
      <div className="flex min-h-0 flex-1 flex-col">
        <TaskTimeline entries={entries} usage={task.usage} error={timelineError} />
        <div className="shrink-0 px-3 pb-3">
          <ErrorText className="px-1 pb-1 text-[11px]">{error}</ErrorText>
          <Composer
            label="Message to the coder"
            value={text}
            onValueChange={setText}
            onSubmit={() => void send(text.trim())}
            disabled={!canMessage}
            busy={pending}
            canSend={text.trim().length > 0 || pictures.images.length > 0}
            onPaste={pictures.onPaste}
            leading={<AttachImageButton onPick={pictures.add} disabled={!canMessage} className={COMPOSER_ICON_BUTTON} />}
          >
            <ImageChips images={pictures.images} onRemove={pictures.remove} />
          </Composer>
        </div>
      </div>
    </FilePanel>
  )
}
