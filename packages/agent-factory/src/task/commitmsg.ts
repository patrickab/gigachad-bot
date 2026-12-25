/**
 * The commit message of a task's merge commit, without Pi, git or I/O.
 *
 * - A task title that is a conventional commit title is the message as it is. Else the coder is asked once the last
 *   round passed (`COMMIT_MESSAGE_PROMPT`); its answer is checked by `parseCommitMessage`, an invalid one falls back to
 *   the task title (`commitMessageFallback`)
 * - The committer role (`commit-writer.ts`) is asked for the same format (`COMMIT_MESSAGE_FORMAT`) for a change no
 *   coder made; an invalid answer of it falls back to the title its caller gives
 * - Both also write the change's changelog entry below the message (`CHANGELOG_HEADING`): it goes to the changelog, never
 *   into the commit. A missing entry falls back to the body's bullets (`changelogText`)
 * - A message the user agreed to (`workspaces.commitMessage`) is only checked for what a commit takes
 *   (`agreedCommitMessage`): the format rules above are for messages a model writes unasked
 */

import { entryText } from "memory-store/changelog";
import { FactoryError } from "../base/util.ts";

/** A conventional commit title. */
export const COMMIT_TITLE_RE = /^(feat|fix|refactor|perf|docs|test|chore|build|ci|style|revert)(\([^)]+\))?!?: .+/;
/** The longest commit title taken from a coder, the committer or an agreed message. */
export const COMMIT_TITLE_MAX_CHARS = 72;
/** The longest commit body taken from any of them: it goes to `git commit -m` as one argument. */
export const COMMIT_BODY_MAX_CHARS = 4096;
export const COMMIT_BODY_MAX_LINES = 50;
/** Control characters but the newline (tab included); a NUL cannot even pass as an argument. */
const CONTROL_CHAR_RE = /[\u0000-\u0009\u000b-\u001f\u007f]/;

export interface CommitMessage {
  title: string;
  /** Empty for a title-only message; `- ` bullet lines when a model wrote it, free text when the user agreed to it. */
  body: string;
  /** The change's changelog entry; absent when none was written. */
  changelog?: string;
}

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

/** What a changelog entry holds, for every writer of one: the coder, the committer, the wave's orchestrator and a workspace's agent. */
export const CHANGELOG_FORMAT =
  "- at most 5 short `- ` bullets on what the user can do or notice now, in plain words; one bullet for a small change\n" +
  "- technical changes only when a maintainer needs them: a few bullets inside `<details><summary>What changed</summary>` and `</details>`, a blank line after the one and before the other\n" +
  "- a table or a ```mermaid diagram only when it replaces text\n" +
  "- no headings, no commit title";

/** The message format `parseCommitMessage` reads, as a model is asked for it: the coder and the committer role. */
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

/** The changelog entry of a change committed with `message`: the one written for it, else its body. */
export function changelogText(message: CommitMessage): string {
  return message.changelog ?? entryText(message.body);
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
  if (title === undefined || title.length > COMMIT_TITLE_MAX_CHARS || !isConventionalTitle(title)) return null;
  if (blank !== "" || body.length === 0 || body.length > COMMIT_BODY_MAX_LINES || !body.every((line) => line.startsWith("- ") && line.length > 2)) return null;
  const message: CommitMessage = { title, body: body.join("\n"), ...(changelog === undefined ? {} : { changelog }) };
  if (message.body.length > COMMIT_BODY_MAX_CHARS || CONTROL_CHAR_RE.test(message.title) || CONTROL_CHAR_RE.test(message.body)) return null;
  return message;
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
