// A factory task's agent beside its diff: its timeline and a message box to the coder. An unsent message outlives the panel.
"use client"

import { Composer, COMPOSER_ICON_BUTTON } from "@/components/ui/Composer"
import { ErrorText } from "@/components/ui/ErrorText"
import { FilePanel } from "@/features/editor/FilePanel"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { callFactory } from "@/lib/client"
import type { FactoryTask, FactoryTimelineEntry } from "@/lib/domain/factory"
import { createTextDraftStore, dropSentDraft, PHONE_DRAFT_PREFIX, useDraftValue } from "@/lib/draftStore"
import { AttachImageButton, ImageChips, useRequestImages } from "./requestImages"
import { TaskTimeline } from "./TaskTimeline"

const PANEL_WIDTH_PX = 420

// The phone's task screen shows the same draft, so prefix and key are the phone's
const messageDrafts = createTextDraftStore(PHONE_DRAFT_PREFIX)

/** A message starts new rounds of a resting task, reaches a running coder as a follow-up and answers the question it waits for. */
export function AgentPanel({ task, entries, timelineError, canMessage, onSent, onClose }: {
  task: FactoryTask
  entries: readonly FactoryTimelineEntry[]
  timelineError: string
  canMessage: boolean
  onSent: () => void
  onClose: () => void
}) {
  const { key: draftKey, value: text } = useDraftValue(messageDrafts, `task:${task.id}`)
  const pictures = useRequestImages(draftKey)
  const { run: send, pending, error } = useAsyncAction(async () => {
    await callFactory("tasks.message", { id: task.id, text: await pictures.attach(text.trim()) })
    dropSentDraft(messageDrafts, draftKey, text)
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
            onValueChange={(typed) => messageDrafts.write(draftKey, typed)}
            onSubmit={() => void send()}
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
