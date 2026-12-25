/**
 * The agent's text beside the cards (`cards.ts`): what holds for every text an agent reads, and its errors. Pure: no
 * I/O. The full view (JSON, `callAction`'s answer) is for programs. The action list is `agentActions` (`actions/action.ts`).
 *
 * - `scrub`: never a path, a home or a full uuid in an agent's text. A home directory becomes `~`, any other absolute
 *   path `<path>` (`withoutPaths`, also the rule of a wave's stage details), a uuid its short id. A path the caller
 *   keeps stays whole, its uuids too: the agent opens it as written
 * - `agentError`: an error as one line with the way out (`factoryToolError`: a thrown one). An action no role is offered
 *   in its `factory` tool is named as a shell command: the tool answers it with unknown
 */
import { errorText, FactoryError, withoutPaths } from "../base/util.ts";

const UUID = /\b([0-9a-f]{8})-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b/gi;
/** A uuid with no `/` before it in its word, so not one inside a path. */
const UUID_OUTSIDE_PATH = new RegExp(`(?<!/[^\\s'"\`),;]*)${UUID.source}`, UUID.flags);
const HOME = /\/(?:home|Users)\/[^/\s"'`]+/g;

/**
 * A home directory as `~`, any other absolute path as `<path>`, a uuid (task, wave, session) as its short id. With
 * `keepPaths` (the `repos.*` answers, whose repository paths are the handles an agent passes back, and the file a notice
 * points to) only a path's home goes: a uuid inside it stays full.
 */
export function scrub(text: string, keepPaths = false): string {
  const homeless = text.replace(HOME, "~");
  if (keepPaths) return homeless.replace(UUID_OUTSIDE_PATH, "$1");
  return withoutPaths(homeless).replace(UUID, "$1");
}

// ---- errors ----

function wayOut(error: { code: string; message: string; detail?: { force?: boolean } }): string {
  const message = error.message.toLowerCase();
  switch (error.code) {
    case "invalid":
      return "fix the params (factory actions {name} lists them)";
    case "not_found":
      if (/registered|git repository|repositor/.test(message)) return "`factory repos.list` in a shell";
      if (/branch/.test(message)) return "`factory branches.list` in a shell";
      if (/model/.test(message)) return "`factory models.get` in a shell";
      if (/wave/.test(message)) return "waves.list";
      return "tasks.list";
    case "busy":
      return "try again once it rests (tasks.wait)";
    case "refused":
      if (error.detail?.force === true) return "the same call with force: true drops it";
      return /\bwave\b/.test(message) ? "waves.get shows the actions valid now" : "tasks.get shows the actions valid now";
    default:
      return "tell the user: the factory failed";
  }
}

/** An error as one line: `code: message · next: the way out`. */
export function agentError(error: { code: string; message: string; detail?: { force?: boolean } }): string {
  return scrub(`${error.code}: ${error.message.replace(/\s*\n\s*/g, " ")} · next: ${wayOut(error)}`);
}

/** A failed tool call as the agent's one line; an error that is not a `FactoryError` is `failed`. */
export function factoryToolError(error: unknown): string {
  if (error instanceof FactoryError) return agentError({ code: error.code, message: error.message, detail: error.detail });
  return agentError({ code: "failed", message: errorText(error) });
}
