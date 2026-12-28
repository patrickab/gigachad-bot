// Entry `harness-bridge/failed-browser-command`: what an agent reads after a browser command that failed on the page, the
// error and the page as it is now, so that the next call names something that exists. Loads no other module.

/** The arguments of the snapshot to show: interactive elements, compact. */
export const FAILURE_SNAPSHOT_ARGS = ["snapshot", "-i", "-c"] as const;

const MAX_PAGE_CHARS = 4_000;
const ELEMENT_COMMANDS = new Set([
  "click", "dblclick", "fill", "type", "press", "hover", "focus", "check", "uncheck", "select", "scrollintoview", "drag", "upload", "find", "get", "is", "wait",
]);

/** `error`, followed by the page `readPage` answers when `commandName` acts on an element and the page can be read. */
export async function withPageAfterFailure(commandName: string, error: string, readPage: () => Promise<string>): Promise<string> {
  if (!ELEMENT_COMMANDS.has(commandName)) return error;
  const page = (await readPage().catch(() => "")).trim();
  if (page === "") return error;
  return `${error}\n\nThe page now (these refs are valid, older ones are not; some controls answer only after \`hover\` on their row):\n${withoutMiddle(page)}`;
}

/** Leaves out the middle of a long page: dialogs and menus stand at its end. */
function withoutMiddle(page: string): string {
  if (page.length <= MAX_PAGE_CHARS) return page;
  const half = MAX_PAGE_CHARS / 2;
  const start = page.slice(0, page.lastIndexOf("\n", half) + 1 || half);
  const endBreak = page.indexOf("\n", page.length - half);
  const end = page.slice(endBreak === -1 ? page.length - half : endBreak + 1);
  return `${start.trimEnd()}\n[... middle left out, take a snapshot for all of it ...]\n${end}`;
}
