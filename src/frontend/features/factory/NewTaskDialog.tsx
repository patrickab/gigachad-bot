// The dialog that starts a lone factory task: title, request, images and a big model override.
"use client"

import { useCallback, useId, useState } from "react"
import { COMMIT_TITLE_RE } from "agent-factory/answers"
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
import type { FactoryResolvedSettings, FactoryTaskOverrides, FactoryTier, FactoryTierModels } from "@/lib/domain/factory"

const INHERIT = ""

/** The overrides of a new task: only the chosen models that differ from the repo's `settings`. */
export function changedOverrides(settings: FactoryResolvedSettings, choices: { models: Partial<FactoryTierModels> }): FactoryTaskOverrides {
  const models = Object.fromEntries(Object.entries(choices.models).filter(([tier, model]) => model !== settings.models[tier as FactoryTier]))
  return Object.keys(models).length > 0 ? { models } : {}
}

/** Starts a task in the repo at path `repo`. Start closes the dialog at once; the board shows the start on its way or refused. */
export function NewTaskDialog({ repo, open, onClose }: {
  repo: string
  open: boolean
  onClose: () => void
}) {
  const [settings, setSettings] = useState<FactoryResolvedSettings | null>(null)
  const [title, setTitle] = useState("")
  const [request, setRequest] = useState("")
  const [models, setModels] = useState<Partial<FactoryTierModels>>({})
  const [factoryModels, setFactoryModels] = useState<string[] | null>(null)
  const [error, setError] = useState("")
  const pictures = useRequestImages()
  const titleHintId = useId()

  useResetOnOpen(open, () => {
    setSettings(null)
    setTitle("")
    setRequest("")
    setModels({})
    setFactoryModels(null)
    setError("")
    pictures.clear()
  })

  const loadSettings = useCallback(async () => (await loadRepoSettings(repo)).resolved, [repo])
  useLoadWhile(open, loadSettings, setSettings, (cause) => setError(errorMessage(cause, "Could not load the settings")))
  useLoadWhile(open, loadFactoryModels, setFactoryModels, (cause) => setError(errorMessage(cause, "Could not load the factory models")))

  const noFactoryModels = factoryModels?.length === 0
  const { run: start, pending: starting, error: startError } = useAsyncAction(async (overrides: FactoryTaskOverrides) => {
    const text = pictures.images.length > 0 ? await pictures.attach(request.trim()) : request.trim()
    void launchTask({ repo, title: title.trim(), request: text, ...(Object.keys(overrides).length > 0 ? { overrides } : {}) })
    onClose()
  }, "Could not store the images")
  const isTitleConventional = COMMIT_TITLE_RE.test(title.trim())
  const isTitleRefused = title.trim() !== "" && !isTitleConventional
  const canSubmit = !starting && settings !== null && !noFactoryModels && isTitleConventional && request.trim() !== ""
  const submit = () => {
    if (!canSubmit || settings === null) return
    const overrides = changedOverrides(settings, { models })
    void start(overrides)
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
            onChange={(event) => setTitle(event.target.value)}
            className={FIELD_CLASS}
            autoComplete="off"
            spellCheck={false}
          />
          {isTitleRefused && (
            <p id={titleHintId} className="text-[11px] text-ink-subtle">
              To start, write the title as a commit subject: “feat: add dark mode” or “fix(chat): keep the draft”
            </p>
          )}
        </div>
        <textarea
          aria-label="Request"
          placeholder="Request"
          value={request}
          onChange={(event) => setRequest(event.target.value)}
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
              value={models.big ?? INHERIT}
              disabled={settings === null}
              onChange={(value) => setModels(value === INHERIT ? {} : { big: value })}
              options={agentModelOptions(`Repo default${settings ? ` (${settings.models.big})` : ""}`, factoryModels ?? [], models.big ?? INHERIT)}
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
