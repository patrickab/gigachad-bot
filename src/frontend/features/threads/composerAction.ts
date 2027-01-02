// What a message typed to an agent thread means (prompt, shell command, `/compact`), and why a view refuses a command.

/** `!cmd` runs in the session's shell, `!!cmd` keeps its output out of the model's context, `/compact [instructions]` compacts it, anything else is a prompt. */
export type ComposerAction =
  | { kind: "prompt"; text: string }
  | { kind: "bash"; command: string; excludeFromContext: boolean }
  | { kind: "compact"; instructions?: string }

export type CommandAction = Exclude<ComposerAction, { kind: "prompt" }>

export const SHELL_REFUSAL = "Shell commands (!) are not available in this chat"

/** The action of sending `message`, which is `typed` and the staged texts. Only typed text ever reaches the shell. */
export function composerAction(typed: string, message: string): ComposerAction {
  const bang = /^!(!?)([\s\S]*)$/.exec(typed)
  const command = bang?.[2].trim()
  if (bang && command) return { kind: "bash", command, excludeFromContext: bang[1] === "!" }
  const compact = /^\/compact(?:\s+([\s\S]*))?$/.exec(message)
  if (compact) {
    const instructions = compact[1]?.trim()
    return instructions ? { kind: "compact", instructions } : { kind: "compact" }
  }
  return { kind: "prompt", text: message }
}

/** Why a send with images was refused; `what` names the command that has no place for them. */
export function imageRefusal(what: string): string {
  return `${what} takes no images`
}

/** What a refusal calls `action`. */
export function actionName(action: CommandAction): string {
  return action.kind === "compact" ? "/compact" : "A shell command"
}
