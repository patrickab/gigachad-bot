// Joins keys that arrive faster than pictures, as a dictation program types them: each changes the editor's state and is
// reported at once, the editor draws them together in the next frame. Typing by hand is left to the browser.
import { Annotation, type EditorState, type Transaction } from "@codemirror/state"
import type { EditorView } from "@codemirror/view"
import { typingAid } from "./markdownEditing"

/** Keys closer than this come from a program: fingers are slower, and so is a held key. */
const BURST_GAP_MS = 20
/** Held to write a character, so they do not end a burst. */
const CHARACTER_MODIFIERS = new Set(["Shift", "AltGraph"])
/** The `keyCode` of a key an input method takes. */
const INPUT_METHOD_KEY_CODE = 229

/** Marks a change of the editor that `onTyped` has already reported. */
export const reportedTyping = Annotation.define<boolean>()

/** The keys of one editor that are typed but not drawn. Whoever reads or changes `view` itself calls `draw` first. */
export class TypingBurst {
  private undrawnText = ""
  private undrawn: Transaction[] = []
  private frame = 0
  private lastCharacterAt = -Infinity

  constructor(readonly view: EditorView, private readonly onTyped: (state: EditorState) => void) {}

  /** The editor's state with everything typed so far. */
  get state(): EditorState {
    return this.undrawn.at(-1)?.state ?? this.view.state
  }

  /** Types the key if it belongs to a burst; `false` leaves it to the editor, with the burst drawn. */
  takeKey(event: KeyboardEvent): boolean {
    if (CHARACTER_MODIFIERS.has(event.key)) return false
    const isCharacter = this.isCharacterKey(event)
    const isInBurst = this.undrawn.length > 0 || event.timeStamp - this.lastCharacterAt < BURST_GAP_MS
    this.lastCharacterAt = isCharacter ? event.timeStamp : -Infinity
    if (!isCharacter || !isInBurst) {
      this.draw()
      return false
    }
    this.type(event.key)
    if (this.undrawn.at(-1)?.docChanged) this.onTyped(this.state)
    this.frame ||= requestAnimationFrame(() => this.draw())
    return true
  }

  draw(): void {
    this.cancelFrame()
    if (this.undrawn.length === 0) return
    // The editor may have changed by itself meanwhile, e.g. once it has parsed a long text
    const isOutdated = this.undrawn[0].startState !== this.view.state
    if (isOutdated) this.retype()
    const transactions = this.undrawn
    this.undrawn = []
    this.undrawnText = ""
    this.view.update(transactions)
    if (isOutdated) this.onTyped(this.view.state)
  }

  cancelFrame(): void {
    cancelAnimationFrame(this.frame)
    this.frame = 0
  }

  private retype(): void {
    const characters = this.undrawnText
    this.undrawn = []
    this.undrawnText = ""
    for (const character of characters) this.type(character)
  }

  private type(character: string): void {
    const { state } = this
    const edit = typingAid(state, character) ?? { ...state.replaceSelection(character), scrollIntoView: true, userEvent: "input.type" }
    this.undrawn.push(state.update(edit, { annotations: reportedTyping.of(true) }))
    this.undrawnText += character
  }

  private isCharacterKey(event: KeyboardEvent): boolean {
    const isShortcut = event.ctrlKey || event.altKey || event.metaKey
    const isComposing = event.isComposing || this.view.composing || event.keyCode === INPUT_METHOD_KEY_CODE
    return event.key.length === 1 && !isShortcut && !isComposing && !this.view.state.readOnly
  }
}
