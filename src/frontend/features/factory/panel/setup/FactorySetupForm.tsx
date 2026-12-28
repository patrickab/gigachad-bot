// The form of a repository's `factory.yaml`: the main keys first, the others in collapsed groups; a field's error opens its group.
// Saving changes only the edited fields and commits the file on the default branch; without a file it commits the factory's draft.
"use client"

import { useState } from "react"
import { Disclosure } from "@/components/ui/Disclosure"
import { ErrorText } from "@/components/ui/ErrorText"
import { StyledSelect } from "@/components/ui/StyledSelect"
import { Switch } from "@/components/ui/Switch"
import { useLoaded } from "@/hooks/useLoaded"
import { ApiError, callFactory } from "@/lib/client"
import type { ConfigForm, FormChange, ShownField } from "@/lib/domain/factory"
import { cn, describeError } from "@/lib/utils"
import { FIELD_CLASS, PRIMARY_BUTTON_CLASS, QUIET_BUTTON_CLASS } from "@/components/ui/controlClasses"
import { changeOf, fieldKey, isTooComplex, shownInput, valueAt, type FieldInput } from "./setupValues"

interface FactorySetupFormProps {
  repo: string
  onSaved: () => void
  dismiss?: { label: string; run: () => void }
}

interface SaveFailure {
  field?: string
  message: string
}

const loadForm = (repo: string) => callFactory<ConfigForm>("config.form", { repo })

export function FactorySetupForm({ repo, onSaved, dismiss }: FactorySetupFormProps) {
  const { value: form, error } = useLoaded(repo, loadForm)
  if (form) return <LoadedForm form={form} onSaved={onSaved} dismiss={dismiss} />
  return (
    <div className="flex flex-col gap-3 px-5 pb-5">
      {error ? <ErrorText>{describeError(error)}</ErrorText> : <p className="text-xs text-ink-subtle">Reading the repository…</p>}
      {dismiss && <div className="flex justify-end"><button type="button" onClick={dismiss.run} className={QUIET_BUTTON_CLASS}>{dismiss.label}</button></div>}
    </div>
  )
}

function LoadedForm({ form, onSaved, dismiss }: { form: ConfigForm } & Omit<FactorySetupFormProps, "repo">) {
  const [inputs, setInputs] = useState<Record<string, FieldInput>>({})
  const [failure, setFailure] = useState<SaveFailure | null>(null)
  const [openGroups, setOpenGroups] = useState<Record<string, boolean>>({})
  const [isSaving, setSaving] = useState(false)
  const groups = [...new Set(form.fields.filter(({ isMain }) => !isMain).map(({ group }) => group))]
  const canSave = form.blocked === null && form.values !== null

  const setGroupOpen = (group: string, isOpen: boolean) => setOpenGroups((current) => ({ ...current, [group]: isOpen }))
  const showFailure = (shownFailure: SaveFailure) => {
    setFailure(shownFailure)
    const failedField = form.fields.find((field) => fieldKey(field) === shownFailure.field)
    if (failedField && !failedField.isMain) setGroupOpen(failedField.group, true)
  }

  const save = async () => {
    const changes: FormChange[] = []
    for (const field of form.fields) {
      const key = fieldKey(field)
      if (!(key in inputs)) continue
      try {
        changes.push(changeOf(field, inputs[key]))
      } catch (reason) {
        return showFailure({ field: key, message: describeError(reason) })
      }
    }
    setFailure(null)
    setSaving(true)
    try {
      await callFactory("config.save", { repo: form.repo, text: form.text, changes })
      onSaved()
    } catch (reason) {
      const detail = reason instanceof ApiError ? (reason.detail as { field?: string } | undefined) : undefined
      showFailure({ field: detail?.field, message: describeError(reason) })
    } finally {
      setSaving(false)
    }
  }

  const shown = (fields: ShownField[]) => fields.map((field) => {
    const key = fieldKey(field)
    return (
      <SetupField key={key} form={form} field={field} input={inputs[key] ?? shownInput(form, field)} error={failure?.field === key ? failure.message : null}
        onChange={(input) => setInputs((current) => ({ ...current, [key]: input }))} />
    )
  })

  return (
    <form noValidate onSubmit={(event) => { event.preventDefault(); if (canSave && !isSaving) void save() }} className="flex min-h-0 flex-1 flex-col">
      <div className="flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto px-5 pb-4 scrollbar-thin">
        {form.blocked && <p role="alert" className="text-xs text-danger">{form.blocked}</p>}
        {form.values === null && <p role="alert" className="text-xs text-danger">factory.yaml is no valid YAML. Repair it in the file first.</p>}
        {form.hasUncommitted && <p className="text-xs text-ink-muted">factory.yaml has changes that are not committed. Saving commits them too.</p>}
        {shown(form.fields.filter(({ isMain }) => isMain))}
        {groups.map((group) => (
          <Disclosure key={group} summary={group} open={openGroups[group] ?? false} onOpenChange={(isOpen) => setGroupOpen(group, isOpen)}>
            <div className="flex flex-col gap-5 py-3">{shown(form.fields.filter((field) => !field.isMain && field.group === group))}</div>
          </Disclosure>
        ))}
      </div>
      <div className="flex items-center gap-2 border-t border-divider px-5 py-3">
        <div className="min-w-0 flex-1">
          {failure && failure.field === undefined ? <ErrorText>{failure.message}</ErrorText>
            : form.branch && <p className="text-xs text-ink-subtle">Commits factory.yaml on {form.branch}</p>}
        </div>
        {dismiss && <button type="button" onClick={dismiss.run} className={QUIET_BUTTON_CLASS}>{dismiss.label}</button>}
        <button type="submit" disabled={!canSave || isSaving} className={PRIMARY_BUTTON_CLASS}>Save</button>
      </div>
    </form>
  )
}

interface SetupFieldProps {
  form: ConfigForm
  field: ShownField
  input: FieldInput
  error: string | null
  onChange: (input: FieldInput) => void
}

function SetupField({ form, field, input, error, onChange }: SetupFieldProps) {
  const id = `setup-${fieldKey(field)}`
  const isSwitch = field.control === "switch"
  const isPushWarned = fieldKey(field) === "push" && Boolean(form.unpushed)
  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex items-center justify-between gap-4">
        <label htmlFor={isSwitch ? undefined : id} className="text-sm text-ink">{field.title}</label>
        {isSwitch && <Switch label={field.title} checked={input === true} onToggle={() => onChange(input !== true)} />}
      </div>
      <p className="text-xs text-ink-subtle">{field.help}</p>
      {isPushWarned && <p className="text-xs text-ink-muted">{form.unpushed} local {form.unpushed === 1 ? "commit was" : "commits were"} never pushed. The first push takes {form.unpushed === 1 ? "it" : "them"} along.</p>}
      {isTooComplex(field, valueAt(form, field.path))
        ? <p className="text-xs text-ink-muted">The form cannot show these commands as lines. Change them in factory.yaml.</p>
        : !isSwitch && <FieldControl id={id} field={field} input={input} onChange={onChange} />}
      <ErrorText>{error}</ErrorText>
    </div>
  )
}

const PLACEHOLDERS: Partial<Record<ShownField["control"], string>> = { commands: "One command per line", words: "One per line", yaml: "YAML" }

function FieldControl({ id, field, input, onChange }: { id: string } & Pick<SetupFieldProps, "field" | "input" | "onChange">) {
  const fallback = field.default === null || typeof field.default === "object" ? null : String(field.default)
  if (field.control === "choice") {
    const options = [{ value: "", label: `Default${fallback ? ` (${fallback})` : ""}` }, ...(field.choices ?? []).map((value) => ({ value, label: value }))]
    return <StyledSelect options={options} value={String(input)} onChange={onChange} ariaLabel={field.title} />
  }
  if (field.control === "choices") {
    const picked = Array.isArray(input) ? input : []
    return (
      <div id={id} role="group" aria-label={field.title} className="flex flex-wrap items-center gap-1.5">
        {(field.choices ?? []).map((choice) => {
          const isPicked = picked.includes(choice)
          return (
            <button key={choice} type="button" aria-pressed={isPicked} onClick={() => onChange(isPicked ? picked.filter((other) => other !== choice) : [...picked, choice])}
              className={cn(QUIET_BUTTON_CLASS, "border border-divider", isPicked && "bg-surface-elevated text-ink")}>{choice}</button>
          )
        })}
        {picked.length === 0 && Array.isArray(field.default) && <span className="text-xs text-ink-subtle">Default: {field.default.join(", ")}</span>}
      </div>
    )
  }
  const text = String(input)
  if (field.control === "number" || field.control === "text") {
    return <input id={id} type={field.control} value={text} placeholder={fallback ?? undefined} onChange={(event) => onChange(event.target.value)} className={FIELD_CLASS} />
  }
  const rows = Math.min(12, Math.max(field.control === "yaml" ? 4 : 2, text.split("\n").length))
  const listed = Array.isArray(field.default) && field.default.length > 0 ? field.default.join("\n") : null
  return (
    <textarea id={id} rows={rows} spellCheck={false} value={text} placeholder={listed ?? PLACEHOLDERS[field.control]} onChange={(event) => onChange(event.target.value)}
      className={`${FIELD_CLASS} resize-y font-mono text-xs leading-relaxed`} />
  )
}
