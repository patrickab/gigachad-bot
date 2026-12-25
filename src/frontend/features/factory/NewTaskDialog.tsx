// The dialog that starts a lone factory task: title, request, images and a big model override.
// - A lone task always runs in the fast lane (no reviewer, merges on its gates): the dialog offers no merge or review choice
// - Only a big model that differs from the repo's settings is sent as an override; Start stays off until the settings
//   and a non-empty factory models list are loaded
// - The factory refuses a title that is no conventional commit subject: Start stays off until `COMMIT_TITLE_RE` matches
// - Start closes at once: the start runs on as a launch on the board (`launchTask`)
"use client"

import { useCallback, useId, useRef, useState } from "react"
import { COMMIT_TITLE_RE } from "agent-factory/answers"
import { Factory } from "lucide-react"
import { handleListKey } from "@gigachad/chat-ui"
import { Dialog } from "@/components/ui/Dialog"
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
import { FIELD_CLASS, PRIMARY_BUTTON_CLASS, QUIET_BUTTON_CLASS } from "./styles"
import type { FactoryResolvedSettings, FactoryTaskOverrides, FactoryTier, FactoryTierModels } from "@/lib/domain/factory"

const INHERIT = ""

/** What the user picked in the dialog, null (or a missing tier model) where the repo's setting applies. */
interface TaskChoices {
  models: Partial<FactoryTierModels>
}

/** The overrides of a new task: only the choices that differ from the repo's `settings`. */
export function changedOverrides(settings: FactoryResolvedSettings, choices: TaskChoices): FactoryTaskOverrides {
  const models = Object.fromEntries(Object.entries(choices.models).filter(([tier, model]) => model !== settings.models[tier as FactoryTier]))
  return {
    ...(Object.keys(models).length > 0 ? { models } : {}),
  }
}

/**
 * Modal that starts a factory task in the repo at path `repo` from a title and a request, in its own worktree.
 *
 * - Images (picked or pasted into the request) are stored on the host when Start is pressed, their paths join the request
 * - Start closes the dialog at once: the start runs on as a launch on the board (`launchTask`), which shows a refusal
 * - Everything starts at the repo's settings. Only a choice that differs from them is sent as an override ("Repo
 *   default" names the setting)
 * - The big model select offers the factory models list; while it is empty the core refuses a start, so Start is off
 */
export function NewTaskDialog({ repo, open, onClose }: {
  repo: string
  open: boolean
  onClose: () => void
}) {
  /** The repo's settings over the defaults: what the task runs with where the dialog sends nothing. */
  const [settings, setSettings] = useState<FactoryResolvedSettings | null>(null)
  const [title, setTitle] = useState("")
  const [request, setRequest] = useState("")
  const [models, setModels] = useState<Partial<FactoryTierModels>>({})
  /** The factory models list, null until loaded. */
  const [factoryModels, setFactoryModels] = useState<string[] | null>(null)
  const [error, setError] = useState("")
  const pictures = useRequestImages()
  const titleRef = useRef<HTMLInputElement>(null)
  const titleHintId = useId()

  // Every opening starts from an empty form and the repo's saved settings.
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
    // Without images nothing waits, so the dialog closes at once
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
    <Dialog open={open} onClose={onClose} icon={Factory} title="New factory task" initialFocusRef={titleRef} widthClassName="max-w-lg">
      <form
        onSubmit={(event) => { event.preventDefault(); submit() }}
        className="flex flex-col gap-3 px-5 pb-5"
      >
        <div className="flex flex-col gap-1">
          <input
            ref={titleRef}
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
    </Dialog>
  )
}
