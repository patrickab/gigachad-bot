/** Keeps the plain text of an open notebook in step with Neovim: hands out every change of the notebook and applies what Neovim saves. */
import { notebookOf, type SharedNotebookLike } from "./notebookSync"
import { applyNotebookText, cellAtLine, modelText } from "./notebookText"

/** Quiet time after a model change before followers get the new text. */
export const NOTEBOOK_TEXT_DELAY_MS = 150

/** The extensions the backend accepts (`_NOTEBOOK_TEXT` of routes/neovim.py, tests/support/notebook_text_cases.json). */
const EXTENSION = /^\.[A-Za-z0-9]{1,8}$/

export interface NotebookTextState {
  /** The extension of the notebook's language, ".py" when it names none the backend accepts. Fixed while bound. */
  readonly extension: string
  /** The text last handed to Neovim. */
  readonly text: string
}

export interface NotebookTextStore {
  subscribe(onChange: () => void): () => void
  /** Null while no model is bound. The same object until it changes. */
  state(): NotebookTextState | null
  /** Bind the notebook's model, returns the unbind. `persist` resolves false when writing the file failed, `isFileGone` then tells whether the file is gone, `run` runs the cell at an index. */
  bind(model: SharedNotebookLike, persist: () => Promise<boolean>, run: (index: number) => void, isFileGone?: () => boolean): () => void
  /** Hand every change of the notebook's text that Neovim did not make to `push`, returns the stop. */
  follow(push: (text: string) => void): () => void
  /** Apply Neovim's text to the notebook and store it, resolves with the stored text. Refused when the notebook changed since the text was handed out. */
  save(text: string): Promise<string>
  /** Whether the last `save` failed because the file is gone: the notebook then holds the text, which no save can store. */
  isHoldingTextOfGoneFile(): boolean
  /** Run the cell at the 1-based `line` of the text last saved. */
  runAt(line: number): void
}

interface Binding {
  model: SharedNotebookLike
  persist: () => Promise<boolean>
  run: (index: number) => void
  isFileGone?: () => boolean
  state: NotebookTextState
}

function extensionOf(model: SharedNotebookLike): string {
  const info = notebookOf(model).metadata.language_info
  const declared = typeof info === "object" && info && !Array.isArray(info) ? info.file_extension : undefined
  return typeof declared === "string" && EXTENSION.test(declared) ? declared : ".py"
}

export function createNotebookTextStore(): NotebookTextStore {
  const subscribers = new Set<() => void>()
  const followers = new Set<(text: string) => void>()
  let bound: Binding | null = null
  let saved: string | null = null
  let isHoldingGoneText = false
  let watched: SharedNotebookLike | null = null
  let timer: ReturnType<typeof setTimeout> | undefined

  const notify = () => {
    for (const onChange of [...subscribers]) onChange()
  }
  const setText = (binding: Binding, text: string) => {
    if (binding.state.text === text) return
    binding.state = { ...binding.state, text }
    notify()
  }
  const handOut = () => {
    clearTimeout(timer)
    if (!bound) return
    const text = modelText(bound.model)
    if (text === bound.state.text) return
    setText(bound, text)
    for (const push of [...followers]) push(text)
  }
  const onUpdate = () => {
    clearTimeout(timer)
    timer = setTimeout(handOut, NOTEBOOK_TEXT_DELAY_MS)
  }
  const watchWhileFollowed = () => {
    const target = bound && followers.size > 0 ? bound.model : null
    if (target === watched) return
    clearTimeout(timer)
    watched?.ydoc.off("update", onUpdate)
    target?.ydoc.on("update", onUpdate)
    watched = target
  }

  return {
    subscribe(onChange) {
      subscribers.add(onChange)
      return () => { subscribers.delete(onChange) }
    },
    state: () => bound?.state ?? null,
    bind(model, persist, run, isFileGone) {
      const binding = { model, persist, run, isFileGone, state: { extension: extensionOf(model), text: modelText(model) } }
      bound = binding
      saved = null
      isHoldingGoneText = false
      watchWhileFollowed()
      notify()
      return () => {
        if (bound !== binding) return
        bound = null
        saved = null
        clearTimeout(timer)
        watchWhileFollowed()
        notify()
      }
    },
    follow(push) {
      followers.add(push)
      watchWhileFollowed()
      handOut()
      return () => {
        followers.delete(push)
        watchWhileFollowed()
      }
    },
    async save(edited) {
      isHoldingGoneText = false
      const binding = bound
      if (!binding) throw new Error("The notebook is not loaded")
      // Applying the text would silently revert the newer change
      if (modelText(binding.model) !== binding.state.text) {
        handOut()
        throw new Error("The notebook changed, write again")
      }
      applyNotebookText(binding.model, edited)
      // Before the persist, so the change is not handed back to Neovim, which made it
      setText(binding, modelText(binding.model))
      if (!(await binding.persist())) {
        isHoldingGoneText = binding.isFileGone?.() ?? false
        throw new Error("Saving the notebook failed")
      }
      const stored = modelText(binding.model)
      if (bound === binding) {
        saved = stored
        setText(binding, stored)
      }
      return stored
    },
    isHoldingTextOfGoneFile: () => isHoldingGoneText,
    runAt(line) {
      if (saved === null) return
      const index = cellAtLine(saved, line)
      if (index !== null) bound?.run(index)
    },
  }
}
