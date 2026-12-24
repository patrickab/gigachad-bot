// The package's one expansion of a leading `~`, used for place and role files, extras identities, the Pi agent dir and
// the write paths of gated tool calls.
// - Internal: imported by relative path only, exported through no package entry
// - The rest of the path stays as written: `merge.ts` compares the results as text with absolute paths written out,
//   so a caller that needs a normalized path resolves the result itself
import { homedir } from "node:os";

/** `path` with a leading `~` or `~/` replaced by the home directory; any other path, `~name` included, as written. */
export function expandHome(path: string): string {
  const isHomeRelative = path === "~" || path.startsWith("~/");
  return isHomeRelative ? homedir() + path.slice(1) : path;
}
