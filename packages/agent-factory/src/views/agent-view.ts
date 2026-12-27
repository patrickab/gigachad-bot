/**
 * The agent's text beside the cards (`cards.ts`): what holds for every text an agent reads, and its errors. Pure: no
 * I/O. The full view (JSON, `callAction`'s answer) is for programs. The action list is `agentActions` (`actions/action.ts`).
 *
 * - `scrub`: never a path, a home or a full uuid in an agent's text. A home directory becomes `~`, any other absolute
 *   path `<path>` (`withoutPaths`, also the rule of a wave's stage details), a uuid its short id. A path the caller
 *   keeps stays whole, its uuids too: the agent opens it as written. `scrubAround` does so for single files of a text
 * - `agentError`: an error as one line with the way out (`factoryToolError`: a thrown one). Its actions are named as
 *   shell commands: the `factory` tool of some roles, or of all, answers them with unknown
 */
import { errorText, FactoryError, withoutPaths, type FactoryErrorDetail } from "../base/util.ts";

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

/** `scrub`, keeping the path of each of `files` (a path, maybe with words around it) as `keepPaths` does. */
export function scrubAround(text: string, files: readonly string[]): string {
  if (files.length === 0) return scrub(text);
  const [file, ...otherFiles] = files;
  return text
    .split(file)
    .map((between) => scrubAround(between, otherFiles))
    .join(scrub(file, true));
}

// ---- errors ----

function wayOut(error: { code: string; message: string; detail?: FactoryErrorDetail }): string {
  const message = error.message.toLowerCase();
  switch (error.code) {
    case "invalid":
      return "fix the params (factory actions {name} lists them)";
    case "not_found":
      if (/registered|git repository|repositor/.test(message)) return "`factory repos.list` in a shell";
      if (/branch/.test(message)) return "`factory branches.list` in a shell";
      if (/model/.test(message)) return "`factory models.get` in a shell";
      if (/wave/.test(message)) return "`factory waves.list` in a shell";
      return "`factory tasks.list` in a shell";
    case "busy":
      return "try again once it rests (`factory tasks.wait` in a shell)";
    case "refused":
      if (error.detail !== undefined && "force" in error.detail) return "the same call with force: true drops it";
      return `\`factory ${/\bwave\b/.test(message) ? "waves.get" : "tasks.get"}\` in a shell shows the actions valid now`;
    default:
      return "tell the user: the factory failed";
  }
}

/** An error as one line: `code: message · next: the way out`. */
export function agentError(error: { code: string; message: string; detail?: FactoryErrorDetail }): string {
  return scrub(`${error.code}: ${error.message.replace(/\s*\n\s*/g, " ")} · next: ${wayOut(error)}`);
}

/** A failed tool call as the agent's one line; an error that is not a `FactoryError` is `failed`. */
export function factoryToolError(error: unknown): string {
  if (error instanceof FactoryError) return agentError({ code: error.code, message: error.message, detail: error.detail });
  return agentError({ code: "failed", message: errorText(error) });
}
