// Expands a leading `~` in a path to the home directory.
import { homedir } from "node:os";

/** Any path but `~` and `~/...` stays as written, also `~name`. The result is not normalized. */
export function expandHome(path: string): string {
  const isHomeRelative = path === "~" || path.startsWith("~/");
  return isHomeRelative ? homedir() + path.slice(1) : path;
}
