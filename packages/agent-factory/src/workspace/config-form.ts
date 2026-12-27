/**
 * The setup form of a repository's `factory.yaml`: what it shows (`readForm`) and what saving does (`saveForm`).
 * - Its fields come from `KEYS` and `SETTINGS`, so it holds every key there is
 * - A save changes only the given values in the file's text: comments, order and other keys stay
 * - It commits `factory.yaml` alone on the default branch, whose commit is what the factory reads. The commit is built beside the index,
 *   so staged and unstaged work of the user stays as it is, and the branch moves only from the commit that was read, under the lock
 *   landings move branches under. Nothing is pushed
 * - With the default branch in the primary checkout the form reads and writes the working copy, uncommitted edits of the file
 *   included (`hasUncommitted`); checked out in another worktree it cannot be moved (`blocked`)
 */
import { existsSync, readFileSync } from "node:fs";
import { readFile, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { defaultBranch, readCommittedFile } from "harness-bridge";
import { MERGE_ATTEMPTS, runUnderMergeLock } from "merge-queue";
import { type Document, isCollection, isMap, isNode, isPair, isScalar, isSeq, type Pair, parseDocument, visit } from "yaml";
import type { ConfigForm, FormChange, ShownField } from "../answers.ts";
import { KEYS, parseFactoryYaml } from "../base/config.ts";
import { initDraft } from "../base/draft.ts";
import { changedTree, CONFIG_PATH, git } from "../base/git.ts";
import { registeredRepos, registerRepo } from "../base/home.ts";
import { runCommand, type Exec } from "../base/run.ts";
import { loadDefaults, SETTINGS } from "../base/settings.ts";
import { errorText, FactoryError, ifMissing } from "../base/util.ts";
import { localBranchExists, worktreeOfBranch } from "../task/launch.ts";

function shownFields(): ShownField[] {
  const defaults = loadDefaults() as unknown as Record<string, Record<string, unknown>>;
  const rows = [
    ...Object.entries(KEYS).map(([key, row]) => ({ path: [key], row })),
    ...Object.entries(SETTINGS).filter(([, row]) => row.scopes.includes("repo")).map(([key, row]) => ({ path: ["settings", key], row })),
  ];
  return rows.flatMap(({ path, row }) =>
    Object.entries(row.form).map(([inner, field]) => {
      const fallback = inner === "" ? row.default : path[0] === "settings" ? defaults[path[1]!]?.[inner] : undefined;
      return { ...field, path: inner === "" ? path : [...path, inner], default: fallback ?? null };
    }),
  );
}

/** Each section edited as YAML, cut from the file's own text: printed alone, an alias of an anchor elsewhere in the file would not resolve. */
function sectionTexts(text: string, fields: readonly ShownField[]): Record<string, string> {
  const document = parseDocument(text);
  if (document.errors.length > 0) return {};
  const sections = fields.filter(({ control }) => control === "yaml").map(({ path }) => ({ key: path.join("."), pair: pairAt(document, path) }));
  return Object.fromEntries(sections.flatMap(({ key, pair }) => (pair && isNode(pair.value) ? [[key, sourceOf(text, pair)]] : [])));
}

function pairAt(document: Document.Parsed | Document, path: readonly string[]): Pair | undefined {
  const parent = path.length > 1 ? document.getIn(path.slice(0, -1)) : document.contents;
  return isMap(parent) ? parent.items.find(({ key }) => (isScalar(key) ? key.value : key) === path.at(-1)) : undefined;
}

/** The text of the pair's value; a block below its key from the line after the key on, comments included, without its indentation. */
function sourceOf(text: string, { key, value }: Pair): string {
  const [start, end, nodeEnd] = isNode(value) && value.range ? value.range : [0, 0, 0];
  const nextLine = text.indexOf("\n", isNode(key) && key.range ? key.range[1] : start) + 1;
  if (!isCollection(value) || value.flow || nextLine === 0 || nextLine > start) return `${text.slice(start, end).trimEnd()}\n`;
  const indent = start - (text.lastIndexOf("\n", start - 1) + 1);
  // A comment further left belongs to the next key
  const foreign = indent === 0 ? -1 : text.slice(end, nodeEnd).search(new RegExp(`^ {0,${indent - 1}}#`, "m"));
  return `${text.slice(nextLine, foreign < 0 ? nodeEnd : end + foreign).replace(new RegExp(`^ {1,${Math.max(indent, 1)}}`, "gm"), (spaces) => (indent === 0 ? spaces : "")).trimEnd()}\n`;
}

/** What the checkout shows of its package manager and its checks, for a repository without a `factory.yaml`. */
function detected(repo: string, hasGates: boolean): FormChange[] {
  const has = (path: string) => existsSync(join(repo, path));
  const installs: string[][] = [];
  if (has("uv.lock")) installs.push(["uv", "sync"]);
  if (has("bun.lock") || has("bun.lockb")) installs.push(["bun", "install"]);
  else if (has("package-lock.json")) installs.push(["npm", "ci"]);
  const changes: FormChange[] = installs.length > 0 ? [{ path: ["hooks", "after_create"], value: installs }] : [];
  if (hasGates) return changes;
  const scripts = packageScripts(repo);
  const runner = has("bun.lock") || has("bun.lockb") ? "bun" : "npm";
  const quick = ["lint", "typecheck", "types"].filter((name) => name in scripts).map((name) => [runner, "run", name]);
  const tests = "test" in scripts ? [[runner, "run", "test"]] : [];
  if (has("uv.lock") && /\bpytest\b/.test(readFileSync(join(repo, "uv.lock"), "utf8"))) tests.push(["uv", "run", "pytest"]);
  if (quick.length > 0) changes.push({ path: ["gates"], value: quick });
  if (tests.length > 0) changes.push({ path: ["merge_gates"], value: [...quick, ...tests] });
  return changes;
}

function packageScripts(repo: string): Record<string, unknown> {
  try {
    return (JSON.parse(readFileSync(join(repo, "package.json"), "utf8")) as { scripts?: Record<string, unknown> }).scripts ?? {};
  } catch {
    return {}; // none, or one no package manager reads either
  }
}

/** `text` with `changes` made to it, everything else kept. Throws `invalid` naming the field whose YAML does not parse or whose alias lost its anchor. */
export function changedText(text: string, changes: readonly FormChange[]): string {
  const document = parsedWithComments(text);
  if (document.errors.length > 0) throw new FactoryError("invalid", `${CONFIG_PATH}: ${document.errors[0]!.message}`);
  if (!isMap(document.contents)) document.contents = document.createNode({}) as never;
  const firstKey = isMap(document.contents) ? document.contents.items[0]?.key : undefined;
  for (const { path, value, yaml } of changes) {
    const parents = path.slice(0, -1);
    const node = yaml === undefined ? document.createNode(value ?? null) : sectionNode(path, yaml);
    if (yaml === undefined ? value === undefined || value === null : node === null) {
      if (parents.length > 0 && !isMap(document.getIn(parents))) continue;
      document.deleteIn(path);
      for (let depth = parents.length; depth > 0; depth--) {
        const parent = document.getIn(path.slice(0, depth));
        if (isMap(parent) && parent.items.length === 0) document.deleteIn(path.slice(0, depth));
      }
      continue;
    }
    // A command is read best on one line
    if (isSeq(node)) for (const item of node.items) if (isSeq(item)) item.flow = true;
    parents.forEach((_, index) => {
      const parent = path.slice(0, index + 1);
      if (!isMap(document.getIn(parent))) document.setIn(parent, document.createNode({}));
    });
    const existing = pairAt(document, path)?.value;
    if (isScalar(existing) && isScalar(node) && yaml === undefined) {
      existing.value = node.value; // keeps its anchor and comments
      continue;
    }
    if (isNode(existing) && isNode(node)) {
      if ((isCollection(existing) || isScalar(existing)) && existing.anchor && (isCollection(node) || isScalar(node))) node.anchor ??= existing.anchor;
      if (yaml === undefined) {
        node.commentBefore = existing.commentBefore;
        node.comment = existing.comment;
      }
    }
    document.setIn(path, node);
  }
  // The comment above the first key is the file's header
  if (isScalar(firstKey) && firstKey.commentBefore && isMap(document.contents) && !document.contents.items.some(({ key }) => key === firstKey)) {
    document.commentBefore = joinedComments(document.commentBefore, firstKey.commentBefore);
  }
  requireAnchors(document);
  // Without the minimum a long quoted string is folded over several lines
  return document.toString({ lineWidth: 0, flowCollectionPadding: false, doubleQuotedMinMultiLineLength: Number.MAX_SAFE_INTEGER });
}

const joinedComments = (...comments: (string | null | undefined)[]): string | null => comments.filter(Boolean).join("\n\n") || null;

/**
 * The parsed text, each comment held by what it stands above. The parser gives all comments behind a block to that block, those
 * above the next key included: printed, they would be indented into it, and removing or replacing the block would drop them.
 */
function parsedWithComments(text: string): Document.Parsed {
  const document = parseDocument(text);
  const columnOf = (offset: number) => offset - (text.lastIndexOf("\n", offset - 1) + 1);
  visit(document, {
    Collection(_, block, ancestors) {
      if (block.flow || !block.comment || !block.range) return;
      const owners = ancestors.flatMap((pair, index) => {
        const map = ancestors[index - 1];
        return isPair(pair) && isMap(map) && isNode(pair.key) && pair.key.range ? [{ pair, map, column: columnOf(pair.key.range[0]) }] : [];
      }).reverse();
      const lines = text.slice(block.range[1], block.range[2]).replace(/\n[^\S\n]*$/, "").split("\n");
      if (owners.length === 0 || lines.some((line) => !/^\s*(#|$)/.test(line))) return;
      const firstForeign = lines.findIndex((line) => line.trim() !== "" && line.search(/\S/) <= owners[0]!.column);
      if (firstForeign < 0) return;

      const commentOf = (some: string[]) => some.map((line) => line.trim().replace(/^#/, "")).join("\n");
      block.comment = commentOf(lines.slice(0, firstForeign)).trimEnd() || null;
      const column = lines[firstForeign]!.search(/\S/);
      const { pair, map } = owners.find((owner) => owner.column <= column) ?? owners.at(-1)!;
      const comment = commentOf(lines.slice(firstForeign));
      const next = map.items[map.items.indexOf(pair) + 1]?.key;
      if (isNode(next)) {
        next.commentBefore = next.commentBefore ? `${comment}\n${next.commentBefore}` : comment;
        if (lines[firstForeign - 1]?.trim() === "") next.spaceBefore = true;
      } else if (map === document.contents) document.comment = joinedComments(comment, document.comment);
      else map.comment = joinedComments(comment, map.comment);
    },
  });
  return document;
}

/** Refuses an alias without an anchor before it, which the document could not be printed with. */
function requireAnchors(document: Document): void {
  visit(document, {
    Alias(_, alias, ancestors) {
      if (alias.resolve(document) !== undefined) return;
      const path = ancestors.flatMap((node) => (isPair(node) ? [String(node.key)] : []));
      const field = shownFields().map((shown) => shown.path.join(".")).filter((key) => `${path.join(".")}.`.startsWith(`${key}.`)).sort((a, b) => b.length - a.length)[0];
      throw new FactoryError("invalid", `${path.join(".")} uses *${alias.source}, but nothing before it defines &${alias.source}`, field === undefined ? undefined : { field });
    },
  });
}

function sectionNode(path: string[], yaml: string) {
  const section = parseDocument(yaml);
  if (section.errors.length > 0) throw new FactoryError("invalid", section.errors[0]!.message, { field: path.join(".") });
  const { contents } = section;
  if (contents === null) return null;
  contents.commentBefore = joinedComments(section.commentBefore, contents.commentBefore);
  contents.comment = joinedComments(contents.comment, section.comment);
  return contents;
}

/** Refuses a text the factory would not read, naming the form's field it fails at where the message tells. */
function requireValid(text: string): void {
  try {
    parseFactoryYaml(text);
  } catch (error) {
    const message = errorText(error).replace(/^factory\.yaml: /, "").replace(/^settings: /, "settings.");
    const keys = shownFields().map(({ path }) => path.join("."));
    const field = keys.filter((key) => message === key || message.startsWith(`${key}.`) || message.startsWith(`${key} `) || message.startsWith(`${key}:`)).sort((a, b) => b.length - a.length)[0];
    throw new FactoryError("invalid", message, field === undefined ? undefined : { field });
  }
}

interface Place {
  branch: string | null;
  commit: string | null;
  committed: string | null;
  /** Whether the primary checkout is on the default branch. */
  isCheckedOut: boolean;
  /** The file there, null where it is missing or another branch is checked out. */
  working: string | null;
  /** What the form shows: `working`, else `committed`. */
  text: string | null;
  blocked: string | null;
}

async function placeOf(repo: string): Promise<Place> {
  const none = { branch: null, commit: null, committed: null, isCheckedOut: false, working: null, text: null };
  const tip = await defaultBranch(repo);
  if (tip === null) return { ...none, blocked: "The repository has no commit on a default branch (origin's, main or master) yet." };
  const committed = await readCommittedFile(repo, tip.commit, join(repo, CONFIG_PATH));
  if (!(await localBranchExists(repo, tip.branch))) return { ...none, committed, text: committed, blocked: `The default branch ${tip.branch} exists only on the remote: check it out once.` };
  const worktree = await worktreeOfBranch(repo, tip.branch);
  const isCheckedOut = worktree === repo;
  const blocked = worktree === undefined || isCheckedOut ? null : `The default branch ${tip.branch} is checked out in ${worktree}: change factory.yaml there.`;
  const working = isCheckedOut ? await ifMissing(readFile(join(repo, CONFIG_PATH), "utf8"), null) : null;
  return { ...tip, committed, isCheckedOut, working, text: working ?? committed, blocked };
}

async function unpushedCommits(repo: string, branch: string | null): Promise<number | null> {
  if (branch === null) return null;
  const upstream = await git(runCommand, repo, ["for-each-ref", "--format=%(upstream)", `refs/heads/${branch}`]);
  // Named but never fetched it holds nothing to compare with
  const isKnown = upstream !== "" && (await runCommand(["git", "show-ref", "--verify", "--quiet", upstream], { cwd: repo })).exitCode === 0;
  return isKnown ? Number(await git(runCommand, repo, ["rev-list", "--count", `${upstream}..refs/heads/${branch}`])) : null;
}

function valuesOf(text: string): Record<string, unknown> | null {
  try {
    const parsed: unknown = Bun.YAML.parse(text) ?? {};
    return typeof parsed === "object" && !Array.isArray(parsed) ? (parsed as Record<string, unknown>) : null;
  } catch {
    return null;
  }
}

/** The `factory.yaml` committed on `repo`'s default branch, null without one: a save with another branch checked out writes only there. */
export async function committedText(repo: string): Promise<string | null> {
  const tip = await defaultBranch(repo);
  return tip === null ? null : readCommittedFile(repo, tip.commit, join(repo, CONFIG_PATH));
}

/** The form of `repo`, a primary checkout. Reads only. */
export async function readForm(repo: string): Promise<ConfigForm> {
  const place = await placeOf(repo);
  const unpushed = await unpushedCommits(repo, place.branch);
  const exists = place.text !== null;
  const text = place.text ?? draftText(repo, unpushed);
  const fields = shownFields();
  return { repo, exists, branch: place.branch, text, values: valuesOf(text), fields, sections: sectionTexts(text, fields), hasUncommitted: place.isCheckedOut && place.text !== null && place.text !== place.committed, unpushed, blocked: place.blocked };
}

/** The template with what the checkout shows; push is off while it would take along commits the user never pushed. */
function draftText(repo: string, unpushed: number | null): string {
  const draft = initDraft(repo);
  const hasGates = draft.source !== "";
  const changes = detected(repo, hasGates);
  // Without the key a merge runs the quick checks, the template's empty list would run none. Cut from the text, as removing the key would take the comments above it along
  const hasMergeGates = hasGates || changes.some(({ path }) => path[0] === "merge_gates");
  const text = hasMergeGates ? draft.text : draft.text.replace(/^merge_gates: \[\]$/m, "# Left out here: a merge then runs gates.");
  return changedText(text, [...changes, ...(unpushed ? [{ path: ["push"], value: false }] : [])]);
}

/** `git update-ref` found the branch at another commit than the one that was read. */
const BRANCH_MOVED_EXIT = 4;
/**
 * Moves branch $1 from $3 to $2 (the same commit: only checks it), then brings the primary checkout in line: blob $4 of file $5 into
 * the index and the written file $6 into its place, each left out when empty.
 * The index follows also with nothing to commit: an earlier save may have failed there, and its index would revert the file.
 */
const SAVE_SCRIPT = `
git update-ref -m "factory: setup form" "refs/heads/$1" "$2" "$3" || exit ${BRANCH_MOVED_EXIT}
test -z "$4" || git update-index --add --cacheinfo "100644,$4,$5" || exit 1
test -z "$6" || mv -f "$6" "$5"`;

/** Commits `changes` to the file `text`, the one the form showed, and registers the repository. */
export async function saveForm(repo: string, text: string, changes: readonly FormChange[]): Promise<{ repo: string; branch: string; commit: string }> {
  for (let attempt = 1; ; attempt++) {
    const saved = await trySave(repo, text, changes);
    if (saved !== null) {
      if (!(await registeredRepos()).includes(repo)) await registerRepo(repo);
      return { repo, ...saved };
    }
    if (attempt === MERGE_ATTEMPTS) throw new FactoryError("refused", "the default branch moved while saving: save again");
  }
}

/** Null when the branch moved since it was read, e.g. by a landing: nothing changed then. */
async function trySave(repo: string, text: string, changes: readonly FormChange[]): Promise<{ branch: string; commit: string } | null> {
  const { branch, commit: tip, committed, isCheckedOut, working, text: current, blocked } = await placeOf(repo);
  if (blocked !== null || branch === null || tip === null) throw new FactoryError("refused", blocked ?? "nothing to commit to");
  if (current !== null && current !== text) throw new FactoryError("refused", "factory.yaml changed since the form was opened: open it again");
  const next = changedText(text, changes);
  requireValid(next);
  let commit = tip;
  const withInput: Exec = (argv, options) => runCommand(argv, { ...options, input: next });
  const blob = await git(withInput, repo, ["hash-object", "-w", "--stdin"]);
  if (next !== committed) {
    const tree = await changedTree(runCommand, repo, tip, (env) => git(runCommand, repo, ["update-index", "--add", "--cacheinfo", `100644,${blob},${CONFIG_PATH}`], env));
    const message = committed === null ? "chore: set up the agent factory" : "chore: change the agent factory's settings";
    commit = await git(runCommand, repo, ["commit-tree", "--no-gpg-sign", tree, "-p", tip, "-m", message]);
  }
  const written = isCheckedOut && next !== working ? join(repo, `.${CONFIG_PATH}.${process.pid}.tmp`) : "";
  try {
    if (written !== "") await writeFile(written, next, "utf8");
    const argv = ["sh", "-c", SAVE_SCRIPT, "sh", branch, commit, tip, isCheckedOut ? blob : "", CONFIG_PATH, written];
    const result = await runUnderMergeLock({ exec: runCommand, cleanup: runCommand, cwd: repo }, argv);
    if (result.exitCode === BRANCH_MOVED_EXIT) return null;
    if (result.exitCode !== 0 || result.killed) throw new Error(`Saving ${CONFIG_PATH} in ${repo} failed: ${result.output.trim()}`);
  } finally {
    if (written !== "") await rm(written, { force: true });
  }
  return { branch, commit };
}
