/**
 * The commit messages of tasks, goals and plans: builds them and refuses what a commit may not carry, without Pi, git or I/O.
 *
 * - A task title that is a conventional commit title is the message as it is. Else the coder is asked once the last
 *   round passed (`COMMIT_MESSAGE_QUESTION` outside its conversation, `COMMIT_MESSAGE_PROMPT` in a turn); without an
 *   accepted message the task title is used (`commitMessageFallback`)
 * - The committer role (`commit-writer.ts`) writes the message of a change no coder made; without a valid one the title
 *   its caller gives is used
 * - Both hand it over as the contract `commit_message`, held to the rules of `requireCommitMessage`; its body may be empty
 * - Its changelog entry goes to the changelog, never into the commit. A missing entry falls back to the body's bullets
 *   (`changelogText`)
 * - A message the user agreed to (`workspaces.commitMessage`) is only checked for what a commit takes
 *   (`agreedCommitMessage`), by the same limits and without the factory's own IDs: the format rules above are for messages a model writes unasked
 */

import { CHANGELOG_FORMAT, COMMIT_BODY_MAX_CHARS, COMMIT_BODY_MAX_LINES, COMMIT_MESSAGE, COMMIT_TITLE_MAX_CHARS, type CommitMessage, type LandingCommit } from "agent-definitions/contracts";
import { entryText } from "memory-store/changelog";
import { BRAINSTORM_RECORDS, COMMIT_TITLE_RE } from "../answers.ts";
import { FactoryError } from "../base/util.ts";

export { CHANGELOG_FORMAT, COMMIT_BODY_MAX_CHARS, COMMIT_BODY_MAX_LINES, COMMIT_TITLE_MAX_CHARS, type CommitMessage, type LandingCommit };

/** Control characters but the newline (tab included); a NUL cannot even pass as an argument. */
const CONTROL_CHAR_RE = /[\u0000-\u0009\u000b-\u001f\u007f]/;

const UUID = "[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}";
/** A shortened ID: it holds a digit, so no word reads as one. */
const ID_PREFIX = "(?=[a-f]*[0-9])[0-9a-f]{8}\\b";
/** `<name>/<name>`; a file or a deeper path is none. */
const TAG = "[\\w@+-]+/[\\w@+-]+(?![\\w@+/-]|\\.\\w)";
const FACTORY_ID_PATTERNS = [
  new RegExp(`\\b(?:${BRAINSTORM_RECORDS.join("|")})-\\d+\\b`, "i"),
  new RegExp(`\\b${UUID}\\b`, "i"),
  new RegExp(`\\b(?:wave|goal|plan|task|session)\\s+(?:${ID_PREFIX}|${TAG})`, "i"),
  /\breview round \d+/i,
];
const TRAILER_RE = /^(?:Wave|Plan|Commits):/m;
const BULLET_LINE_RE = /^\s*[-*+]\s/m;

export function isConventionalTitle(title: string): boolean {
  return COMMIT_TITLE_RE.test(title);
}

/** Refuses a wave or task title that is no conventional commit subject; `what` names it in the refusal. */
export function requireConventionalTitle(what: string, title: string): void {
  if (!isConventionalTitle(title)) throw new FactoryError("invalid", `${what} must be a conventional commit subject like "feat(scope): text" or "fix: text", not ${JSON.stringify(title)}`);
}

/** One fault per kind of factory ID or trailer `text` holds: a repository's history names none. */
function factoryIdFaults(text: string): string[] {
  const ids = FACTORY_ID_PATTERNS.flatMap((pattern) => pattern.exec(text)?.[0] ?? []);
  const faults = ids.map((id) => `holds ${JSON.stringify(id)}, an ID of the factory: say what changed in words a reader of the history knows`);
  const trailer = TRAILER_RE.exec(text)?.[0];
  if (trailer !== undefined) faults.push(`holds the trailer "${trailer}": leave the line out`);
  return faults;
}

const prefixed = (field: string, faults: string[]): string[] => faults.map((fault) => `${field}: ${fault}`);

function refuseFaults(faults: string[]): void {
  if (faults.length > 0) throw new FactoryError("invalid", faults.join("; "));
}

/** Every fault of a commit title, [] for none. */
export function commitTitleFaults(title: string): string[] {
  const faults = [...titleLimitFaults(title), ...factoryIdFaults(title)];
  if (!isConventionalTitle(title)) faults.unshift(`${JSON.stringify(title)} is no conventional commit title: write it like "feat(scope): summary"`);
  return faults;
}

export function isCommitTitle(title: string): boolean {
  return commitTitleFaults(title).length === 0;
}

/** Throws `invalid`; `what` names the field. */
export function requireCommitTitle(what: string, title: string): void {
  refuseFaults(prefixed(what, commitTitleFaults(title)));
}

function changeFaults(change: string): string[] {
  const faults = factoryIdFaults(change);
  if (change.trim() === "") faults.push("is blank: leave it out");
  if (change.includes("\n")) faults.push("holds a line break: give each change as one line");
  if (change.startsWith("- ")) faults.push('starts with "- ": give the text alone, the factory adds the bullet');
  return faults;
}

/** A task's message: its title and one `- ` line per change. Throws `invalid`, naming the faulty bullet. */
export function taskCommitMessage(title: string, changes: readonly string[], changelog?: string): CommitMessage {
  const body = changes.map((change) => `- ${change}`).join("\n");
  refuseFaults([
    ...prefixed("title", commitTitleFaults(title)),
    ...changes.flatMap((change, index) => prefixed(`changes[${index}]`, changeFaults(change))),
    ...prefixed("body", bodyLimitFaults(body)),
  ]);
  return handedOverMessage({ title, body, ...(changelog === undefined ? {} : { changelog }) });
}

/** Throws `invalid` for a goal's or plan's message a commit may not carry; `where` names the field, e.g. `commit`. */
export function requireLandingCommit(where: string, { title, body }: LandingCommit): void {
  const bodyFaults = [...bodyLimitFaults(body), ...factoryIdFaults(body)];
  if (body.trim() === "") bodyFaults.push("is blank: say in 2 to 5 sentences what changed and why");
  if (BULLET_LINE_RE.test(body)) bodyFaults.push("holds a bullet line: write sentences only");
  refuseFaults([...prefixed(`${where}.title`, commitTitleFaults(title)), ...prefixed(`${where}.body`, bodyFaults)]);
}

/** The message of a task whose title is used as it is: a conventional title, or the fallback without an accepted one. */
export function commitMessageFallback(taskTitle: string): CommitMessage {
  return { title: taskTitle, body: "" };
}

/** What the coder is asked outside its conversation once the last round of a task passed that lands by itself or whose title is no conventional commit title. */
export const COMMIT_MESSAGE_QUESTION = "The change passed every check. Write its commit message, with its changelog entry, and change no file.";

/** The same in a turn of the conversation. */
export const COMMIT_MESSAGE_PROMPT = `${COMMIT_MESSAGE_QUESTION} Hand it over by calling ${COMMIT_MESSAGE.name}.`;

/** A handed-over message as it is passed on: its changelog entry normalised like every entry, an empty one dropped. */
export function handedOverMessage({ changelog, ...message }: CommitMessage): CommitMessage {
  const entry = entryText(changelog ?? "");
  return entry === "" ? message : { ...message, changelog: entry };
}

/** The changelog entry of a change committed with `message`: the one written for it, else its body. */
export function changelogText(message: CommitMessage): string {
  return message.changelog ?? entryText(message.body);
}

const linesOf = (body: string): string[] => (body === "" ? [] : body.trimEnd().split("\n"));

const faultsFound = (checks: [boolean, string][]): string[] => checks.flatMap(([isFaulty, fault]) => (isFaulty ? [fault] : []));

function titleLimitFaults(title: string): string[] {
  return faultsFound([
    [title.length > COMMIT_TITLE_MAX_CHARS, `${title.length} characters, at most ${COMMIT_TITLE_MAX_CHARS} are taken: shorten it`],
    [title.includes("\n") || CONTROL_CHAR_RE.test(title), "holds a line break or another control character: write one plain line"],
  ]);
}

function bodyLimitFaults(body: string): string[] {
  const lineCount = linesOf(body).length;
  return faultsFound([
    [lineCount > COMMIT_BODY_MAX_LINES, `${lineCount} lines, at most ${COMMIT_BODY_MAX_LINES} are taken: shorten it`],
    [body.length > COMMIT_BODY_MAX_CHARS, `${body.length} characters, at most ${COMMIT_BODY_MAX_CHARS} are taken: shorten it`],
    [CONTROL_CHAR_RE.test(body), "holds a control character (a tab or carriage return counts): remove it"],
  ]);
}

/** The limits of every commit message, whoever wrote it, that `title` and `body` break: one text per fault. */
function limitFaults(title: string, body: string): string[] {
  return [...prefixed("title", titleLimitFaults(title)), ...prefixed("body", bodyLimitFaults(body))];
}

/** Refuses a handed-over message that a commit may not carry, naming every fault. */
export function requireCommitMessage({ title, body }: CommitMessage): void {
  const isBullet = (line: string) => line.startsWith("- ") && line.trimEnd().length > 2;
  const faults = limitFaults(title, body);
  if (!isConventionalTitle(title)) faults.unshift('title: no conventional commit title like "feat(scope): summary"');
  if (!linesOf(body).every(isBullet)) faults.push('body: every line must be a "- " bullet with text, or the body ""');
  refuseFaults(faults);
}

/**
 * The message a user agreed to: a title of any form, then optionally a blank line and a body of any form. Trailing
 * whitespace is dropped, the rest stays as given. Refused as `invalid` when a commit could not carry it as it is.
 */
export function agreedCommitMessage(text: string): CommitMessage {
  const [title = "", separator = "", ...bodyLines] = text.trimEnd().split("\n");
  const body = bodyLines.join("\n");
  const invalid = (reason: string) => new FactoryError("invalid", `the commit message ${reason}`);
  if (title.trim() === "") throw invalid("needs a title on its first line");
  if (separator.trim() !== "") throw invalid("needs a blank line between its title and its body");
  const faults = [...limitFaults(title, body), ...prefixed("title", factoryIdFaults(title)), ...prefixed("body", factoryIdFaults(body))];
  if (faults.length > 0) throw invalid(`cannot be committed as it is: ${faults.join("; ")}`);
  return { title, body };
}

/** The message as `git commit -m` takes it. */
export function commitText(message: CommitMessage): string {
  return message.body === "" ? message.title : `${message.title}\n\n${message.body}`;
}
