// The dialog that starts a lone factory task: title, request, images and a big model override. What is typed is kept until the factory accepted the task.
"use client"

import { useCallback, useId, useState } from "react"
import { COMMIT_TITLE_RE, commitTitleFaults } from "agent-factory/answers"
import { Factory } from "lucide-react"
import { handleListKey } from "@gigachad/chat-ui"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { StyledSelect } from "@/components/ui/StyledSelect"
import { ErrorText } from "@/components/ui/ErrorText"
import { cn, errorMessage } from "@/lib/utils"
import { useLoadWhile } from "@/hooks/useLoadWhile"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { useResetOnOpen } from "@/hooks/useResetOnChange"
import { Field } from "@/components/ui/Field"
import { AttachImageButton, ImageChips, useRequestImages } from "./requestImages"
import { launchTask } from "./useFactoryTasks"
import { agentModelOptions, loadFactoryModels, loadRepoSettings, NO_FACTORY_MODELS } from "./FactorySettingsDialog"
import { FIELD_CLASS, PRIMARY_BUTTON_CLASS, QUIET_BUTTON_CLASS } from "@/components/ui/controlClasses"
import type { FactoryResolvedSettings, FactoryTaskOverrides } from "@/lib/domain/factory"
import { dropSentDraft, textDrafts, useDraftValue } from "@/lib/draftStore"

const INHERIT = ""

/** Starts a task in the repo at path `repo`. Start closes the dialog at once; the board shows the start on its way or refused. */
export function NewTaskDialog({ repo, open, onClose }: {
  repo: string
  open: boolean
  onClose: () => void
}) {
  const [settings, setSettings] = useState<FactoryResolvedSettings | null>(null)
  const { key: titleKey, value: title } = useDraftValue(textDrafts, `new-task-title:${repo}`)
  const { key: requestKey, value: request } = useDraftValue(textDrafts, `new-task-request:${repo}`)
  const [bigModel, setBigModel] = useState(INHERIT)
  const [factoryModels, setFactoryModels] = useState<string[] | null>(null)
  const [error, setError] = useState("")
  const pictures = useRequestImages(requestKey)
  const titleHintId = useId()

  useResetOnOpen(open, () => {
    setSettings(null)
    setBigModel(INHERIT)
    setFactoryModels(null)
    setError("")
  })

  const loadSettings = useCallback(async () => (await loadRepoSettings(repo)).resolved, [repo])
  useLoadWhile(open, loadSettings, setSettings, (cause) => setError(errorMessage(cause, "Could not load the settings")))
  useLoadWhile(open, loadFactoryModels, setFactoryModels, (cause) => setError(errorMessage(cause, "Could not load the factory models")))

  const noFactoryModels = factoryModels?.length === 0
  const { run: start, pending: starting, error: startError } = useAsyncAction(async (overrides: FactoryTaskOverrides | undefined) => {
    const text = pictures.images.length > 0 ? await pictures.attach(request.trim()) : request.trim()
    void launchTask({ repo, title: title.trim(), request: text, overrides }, () => {
      dropSentDraft(textDrafts, titleKey, title)
      dropSentDraft(textDrafts, requestKey, request)
    })
    pictures.clear()
    onClose()
  }, "Could not store the images")
  const titleFaults = commitTitleFaults(title.trim())
  const isTitleAccepted = titleFaults.length === 0
  const isTitleRefused = title.trim() !== "" && !isTitleAccepted
  const canSubmit = !starting && settings !== null && !noFactoryModels && isTitleAccepted && request.trim() !== ""
  const submit = () => {
    if (!canSubmit || settings === null) return
    const isBigModelOverridden = bigModel !== INHERIT && bigModel !== settings.models.big
    void start(isBigModelOverridden ? { models: { big: bigModel } } : undefined)
  }

  return (
    <FloatingWindow open={open} variant="form" onClose={onClose} icon={Factory} title="New factory task">
      <form
        onSubmit={(event) => { event.preventDefault(); submit() }}
        className="flex flex-col gap-3"
      >
        <div className="flex flex-col gap-1">
          <input
            autoFocus
            type="text"
            aria-label="Title"
            aria-invalid={isTitleRefused}
            aria-describedby={isTitleRefused ? titleHintId : undefined}
            placeholder="Title, like feat: add dark mode"
            value={title}
            onChange={(event) => textDrafts.write(titleKey, event.target.value)}
            className={FIELD_CLASS}
            autoComplete="off"
            spellCheck={false}
          />
          {isTitleRefused && (
            <p id={titleHintId} className="text-[11px] text-ink-subtle">
              {COMMIT_TITLE_RE.test(title.trim())
                ? `To start, change the title: it ${titleFaults.join("; it ")}`
                : "To start, write the title as a commit subject: “feat: add dark mode” or “fix(chat): keep the draft”"}
            </p>
          )}
        </div>
        <textarea
          aria-label="Request"
          placeholder="Request"
          value={request}
          onChange={(event) => textDrafts.write(requestKey, event.target.value)}
          onKeyDown={handleListKey}
          onPaste={pictures.onPaste}
          rows={6}
          className={cn(FIELD_CLASS, "field-sizing-content max-h-[50vh] min-h-36 resize-none")}
        />
        <ImageChips images={pictures.images} onRemove={pictures.remove} />
        <div className="grid grid-cols-2 gap-3">
          <Field label="Big model">
            <StyledSelect
              quiet
              ariaLabel="Model of big"
              value={bigModel}
              disabled={settings === null}
              onChange={setBigModel}
              options={agentModelOptions(`Repo default${settings ? ` (${settings.models.big})` : ""}`, factoryModels ?? [])}
            />
          </Field>
        </div>
        <ErrorText>{error || startError || (noFactoryModels ? NO_FACTORY_MODELS : "")}</ErrorText>
        <div className="flex items-center justify-end gap-2 pt-1">
          <AttachImageButton onPick={pictures.add} disabled={starting} className={cn(QUIET_BUTTON_CLASS, "mr-auto")} />
          <button type="button" onClick={onClose} className={QUIET_BUTTON_CLASS}>Cancel</button>
          <button type="submit" disabled={!canSubmit} className={PRIMARY_BUTTON_CLASS}>Start</button>
        </div>
      </form>
    </FloatingWindow>
  )
}
