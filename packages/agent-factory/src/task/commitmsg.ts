/**
 * The commit message of a task's merge commit, without Pi, git or I/O.
 *
 * - A task title that is a conventional commit title is the message as it is. Else the coder is asked once the last
 *   round passed (`COMMIT_MESSAGE_PROMPT`); its answer is checked by `parseCommitMessage`, an invalid one falls back to
 *   the task title (`commitMessageFallback`)
 * - A message handed over as `commit_message` is held to the same rules by `requireCommitMessage`; its body may be empty
 * - The committer role (`commit-writer.ts`) writes the message of a change no coder made and hands it over as
 *   `commit_message`; without a valid one the title its caller gives is used
 * - Coder and committer also write the change's changelog entry below the message (`CHANGELOG_HEADING`): it goes to the changelog, never
 *   into the commit. A missing entry falls back to the body's bullets (`changelogText`)
 * - A message the user agreed to (`workspaces.commitMessage`) is only checked for what a commit takes
 *   (`agreedCommitMessage`): the format rules above are for messages a model writes unasked
 */

import { CHANGELOG_FORMAT, COMMIT_BODY_MAX_CHARS, COMMIT_BODY_MAX_LINES, COMMIT_TITLE_MAX_CHARS, type CommitMessage } from "agent-definitions/contracts";
import { entryText } from "memory-store/changelog";
import { COMMIT_TITLE_RE } from "../answers.ts";
import { FactoryError } from "../base/util.ts";

export { CHANGELOG_FORMAT, COMMIT_BODY_MAX_CHARS, COMMIT_BODY_MAX_LINES, COMMIT_TITLE_MAX_CHARS, type CommitMessage };

/** Control characters but the newline (tab included); a NUL cannot even pass as an argument. */
const CONTROL_CHAR_RE = /[\u0000-\u0009\u000b-\u001f\u007f]/;

export function isConventionalTitle(title: string): boolean {
  return COMMIT_TITLE_RE.test(title);
}

/** Refuses a wave or task title that is no conventional commit subject; `what` names it in the refusal. */
export function requireConventionalTitle(what: string, title: string): void {
  if (!isConventionalTitle(title)) throw new FactoryError("invalid", `${what} must be a conventional commit subject like "feat(scope): text" or "fix: text", not ${JSON.stringify(title)}`);
}

/** The message of a task whose title is used as it is: a conventional title, or the fallback of an invalid answer. */
export function commitMessageFallback(taskTitle: string): CommitMessage {
  return { title: taskTitle, body: "" };
}

/** The line that parts a model's commit message from its changelog entry. */
const CHANGELOG_HEADING = "## Changelog";

/** The message format `parseCommitMessage` reads, as the coder is asked for it. */
export const COMMIT_MESSAGE_FORMAT =
  `- first line: a conventional commit title (\`type(scope): summary\`, type one of feat, fix, refactor, perf, docs, test, chore, build, ci, style, revert), at most ${COMMIT_TITLE_MAX_CHARS} characters\n` +
  "- then one blank line\n" +
  "- then the body: one `- ` bullet per notable change\n" +
  `- then one blank line, the line \`${CHANGELOG_HEADING}\` and below it the changelog entry, which is not committed with the message:\n${CHANGELOG_FORMAT.replace(/^/gm, "  ")}`;

/** What the coder is asked for once the last round of a task passed that lands by itself or whose title is no conventional commit title. */
export const COMMIT_MESSAGE_PROMPT = `The change passed every check. Write its commit message as your whole answer, nothing else, and change no file:\n${COMMIT_MESSAGE_FORMAT}`;

/** A model's answer without a code fence around all of it, parted at `CHANGELOG_HEADING`. */
function answerParts(answer: string): { message: string; changelog?: string } {
  let text = answer.trim();
  // Only a fence around the whole answer: an entry may hold and end with one of its own.
  const fenced = /^```[^\n]*\n([\s\S]*)\n```$/.exec(text);
  if (fenced) text = fenced[1].trim();
  const lines = text.split("\n");
  const at = lines.findIndex((line) => line.trim() === CHANGELOG_HEADING);
  if (at === -1) return { message: text };
  const changelog = entryText(lines.slice(at + 1).join("\n"));
  return { message: lines.slice(0, at).join("\n").trim(), ...(changelog === "" ? {} : { changelog }) };
}

/** The answer's message; without a valid one `fallbackTitle`, with the answer's changelog entry when it has one. */
export function commitAnswerMessage(answer: string, fallbackTitle: string): CommitMessage {
  const { changelog } = answerParts(answer);
  return parseCommitMessage(answer) ?? { ...commitMessageFallback(fallbackTitle), ...(changelog === undefined ? {} : { changelog }) };
}

/** A handed-over message as it is passed on: its changelog entry normalised like every entry, an empty one dropped. */
export function handedOverMessage({ changelog, ...message }: CommitMessage): CommitMessage {
  const entry = entryText(changelog ?? "");
  return entry === "" ? message : { ...message, changelog: entry };
}

/** The changelog entry of a change committed with `message`: the one written for it, else its body. */
export function changelogText(message: CommitMessage): string {
  return message.changelog ?? entryText(message.body);
}

/** What keeps a commit from carrying a model's `title` and `body`, one text per fault. */
function commitMessageFaults(title: string, body: string): string[] {
  const bodyLines = body === "" ? [] : body.trimEnd().split("\n");
  const isBullet = (line: string) => line.startsWith("- ") && line.trimEnd().length > 2;
  const faults: [boolean, string][] = [
    [!isConventionalTitle(title), 'title: no conventional commit title like "feat(scope): summary"'],
    [title.length > COMMIT_TITLE_MAX_CHARS, `title: ${title.length} characters, at most ${COMMIT_TITLE_MAX_CHARS} are taken`],
    [title.includes("\n") || CONTROL_CHAR_RE.test(title), "title: holds a line break or another control character"],
    [bodyLines.length > COMMIT_BODY_MAX_LINES, `body: ${bodyLines.length} lines, at most ${COMMIT_BODY_MAX_LINES} are taken`],
    [body.length > COMMIT_BODY_MAX_CHARS, `body: ${body.length} characters, at most ${COMMIT_BODY_MAX_CHARS} are taken`],
    [CONTROL_CHAR_RE.test(body), "body: holds a control character (a tab or carriage return counts)"],
    [!bodyLines.every(isBullet), 'body: every line must be a "- " bullet with text, or the body ""'],
  ];
  return faults.flatMap(([isFaulty, fault]) => (isFaulty ? [fault] : []));
}

/** Refuses a handed-over message that a commit may not carry, naming every fault. */
export function requireCommitMessage({ title, body }: CommitMessage): void {
  const faults = commitMessageFaults(title, body);
  if (faults.length > 0) throw new FactoryError("invalid", faults.join("; "));
}

/**
 * The coder's answer as a commit message, or null when it is not one: a title matching `COMMIT_TITLE_RE` of at most
 * `COMMIT_TITLE_MAX_CHARS` characters, a blank line, and one or more lines each starting with `- `, at most
 * `COMMIT_BODY_MAX_LINES` lines and `COMMIT_BODY_MAX_CHARS` characters, no control character but the newline. A
 * surrounding code fence is dropped, the changelog entry below it split off.
 */
export function parseCommitMessage(answer: string): CommitMessage | null {
  const { message: text, changelog } = answerParts(answer);
  const lines = text.split("\n").map((line) => line.trimEnd());
  const [title, blank, ...body] = lines;
  if (title === undefined || blank !== "" || body.length === 0) return null;
  const message: CommitMessage = { title, body: body.join("\n"), ...(changelog === undefined ? {} : { changelog }) };
  return commitMessageFaults(message.title, message.body).length === 0 ? message : null;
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
  if (CONTROL_CHAR_RE.test(title) || CONTROL_CHAR_RE.test(body)) throw invalid("holds a control character (a tab or carriage return counts): only newlines are taken");
  if (title.length > COMMIT_TITLE_MAX_CHARS) throw invalid(`has a title of ${title.length} characters, at most ${COMMIT_TITLE_MAX_CHARS} are taken`);
  if (bodyLines.length > COMMIT_BODY_MAX_LINES) throw invalid(`has a body of ${bodyLines.length} lines, at most ${COMMIT_BODY_MAX_LINES} are taken`);
  if (body.length > COMMIT_BODY_MAX_CHARS) throw invalid(`has a body of ${body.length} characters, at most ${COMMIT_BODY_MAX_CHARS} are taken`);
  return { title, body };
}

/** The message as `git commit -m` takes it. */
export function commitText(message: CommitMessage): string {
  return message.body === "" ? message.title : `${message.title}\n\n${message.body}`;
}
