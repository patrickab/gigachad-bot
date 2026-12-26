// What an agent reads after a browser command that failed on the page: the error and the page as it is now, so the next
// call names something that exists. Shared by every tool that runs agent-browser commands; it runs none itself.
// An entry of its own (`harness-bridge/failed-browser-command`): the factory loads it in every tool call's process, which
// must not load the tool server with it.
// - Only commands that look for or act on an element get the page: a failed navigation has none worth showing
// - The snapshot renews the element refs, so the ones shown are valid for the next command
// - A page too long for the answer loses its middle: dialogs and menus stand at its end
// - A page that cannot be read leaves the error as it was

/** The arguments of the snapshot to show: interactive elements, compact. */
export const FAILURE_SNAPSHOT_ARGS = ["snapshot", "-i", "-c"] as const;

const MAX_PAGE_CHARS = 4_000;
const ELEMENT_COMMANDS = new Set([
  "click", "dblclick", "fill", "type", "press", "hover", "focus", "check", "uncheck", "select", "scrollintoview", "drag", "upload", "find", "get", "is", "wait",
]);

/** `error` of the failed `commandName`, followed by the page `readPage` answers where that helps. */
export async function withPageAfterFailure(commandName: string, error: string, readPage: () => Promise<string>): Promise<string> {
  if (!ELEMENT_COMMANDS.has(commandName)) return error;
  const page = (await readPage().catch(() => "")).trim();
  if (page === "") return error;
  return `${error}\n\nThe page now (these refs are valid, older ones are not; some controls answer only after \`hover\` on their row):\n${withoutMiddle(page)}`;
}

function withoutMiddle(page: string): string {
  if (page.length <= MAX_PAGE_CHARS) return page;
  const half = MAX_PAGE_CHARS / 2;
  const start = page.slice(0, page.lastIndexOf("\n", half) + 1 || half);
  const endBreak = page.indexOf("\n", page.length - half);
  const end = page.slice(endBreak === -1 ? page.length - half : endBreak + 1);
  return `${start.trimEnd()}\n[... middle left out, take a snapshot for all of it ...]\n${end}`;
}
