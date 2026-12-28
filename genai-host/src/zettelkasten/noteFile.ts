// Where the zettelkasten lies and how a note's file holds its header and its unread mark.
// Pi's Node process loads this too: nothing here may need Bun.
import { homedir } from "node:os";
import { join } from "node:path";

const HEADER = /^---(\r?\n)([\s\S]*?)\r?\n---(?:\r?\n|$)/;
const HEADER_ENTRY = /^[\p{L}\p{N}_-]+:(?:\s|$)/mu;
const UNREAD_ENTRY = /^unread:.*$/m;
const UNREAD_LINE = /^unread:[ \t]*true[ \t]*(?:#.*)?\r?\n/m;

/** "ZK" is short for zettelkasten, German for a box of linked notes. */
export const zettelkastenDir = (): string => process.env.ZK_ROOT || join(homedir(), "zettelkasten");

/** The YAML between the rules at the top of a note, and the text below them; undefined without such rules. */
export function splitHeader(source: string): { yaml: string; text: string } | undefined {
  const match = HEADER.exec(source);
  return match ? { yaml: match[2]!, text: source.slice(match[0].length) } : undefined;
}

/** `source` marked as unread, the rest of it unchanged; a header that holds no entries is left alone. */
export function withUnreadMark(source: string): string {
  const match = HEADER.exec(source);
  if (!match) return source.startsWith("---") ? source : `---\nunread: true\n---\n\n${source}`;
  const [, lineEnd, yaml] = match as unknown as [string, string, string];
  if (!HEADER_ENTRY.test(yaml)) return source;
  const marked = UNREAD_ENTRY.test(yaml) ? yaml.replace(UNREAD_ENTRY, "unread: true") : `${yaml}${lineEnd}unread: true`;
  const opening = `---${lineEnd}`;
  return `${opening}${marked}${source.slice(opening.length + yaml.length)}`;
}

/** `source` without the line that marks it as unread, the rest of it unchanged. */
export function withoutUnreadMark(source: string): string {
  const head = HEADER.exec(source)?.[0] ?? "";
  return head.replace(UNREAD_LINE, "") + source.slice(head.length);
}
