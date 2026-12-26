/**
 * The repo's side of a factory task: `factory.yaml` and the role prompts `.factory/agents/<role>.md`, as the task's
 * base commit holds them. The working tree is the coder's to edit, so it is never the source of the rules the coder
 * is held to.
 * - `preview` belongs to the backend and is not read here; `review_preview` is the factory's own (contract review-preview)
 * - `settings` is checked strictly against the repo settings (`settings.ts`), so a wrong key fails the branch's launch
 *   and gates; the settings that apply are read from the default branch (`committedSettings`), not from the base commit
 * - A repo's stored settings are the `settings` section of its `factory.yaml` committed at its default branch's tip
 *   (`committedSettings`), read through harness-bridge's default-branch rule (the one its place resolver uses): the
 *   working tree and other branches never count
 * - A merge's tree with conflict markers never holds them in `factory.yaml` (`mergedTreeWithConfigOf`): its readers would
 *   refuse the file, and one side's settings have to hold for whoever resolves the conflict
 * - Rendered map files (repo-map's `isRenderedPath`) are always protected: a render lands only as its own commit after a
 *   landing (`land-hook.ts`), never on a task branch
 */
import { join } from "node:path";
import { defaultBranch, readCommittedFile } from "harness-bridge";
import { isRenderedPath } from "memory-store/repo-map";
import type { SettingsSource, StoredSettings } from "../answers.ts";
import { git, treeWithFileOf } from "./git.ts";
import { timedOut, type Exec } from "./run.ts";
import { checkSettings } from "./settings.ts";
import { errorText, FactoryError, isRecord, outputTail } from "./util.ts";

export interface FactoryConfig {
  /**
   * `after_create`: once, in a new task worktree (`launch.ts`). `after_land`: detached, in the main checkout once
   * per fast-forward of a target: a plan's landing (`plans.finish`), a wave's or workspace's on the default branch and
   * a lone task's merge (`land-hook.ts`).
   */
  hooks: { after_create: string[][]; after_merge: string[][]; after_land: string[][] };
  /**
   * After every coder turn: cheap checks (lint, types). On a workspace's uncommitted central worktree before it
   * lands: what they repair there lands with the change, a failure refuses nothing.
   */
  gates: string[][];
  /**
   * In the merge queue, on the branch rebased onto the target, before the fast-forward: the tests. `gates` when unset.
   * A wave runs them once on its rebased central branch after its review approved, a task outside a wave at its merge.
   */
  merge_gates: string[][];
  /**
   * A task or workspace, in the merge queue into its target, after `gates`: the tests its change reaches. Its
   * steps, like those of `gates` in a round and at the merge, get env `FACTORY_BASE` (the commit the change is measured
   * against) and `FACTORY_CHANGED` (a file of the changed paths), contract task-gate-env; a wave task's merge also `FACTORY_OWN_TESTS`. Empty when unset: `gates` only.
   */
  task_gates: string[][];
  protected: string[];
  /** Whether a landing pushes its target to the branch's upstream (`land-hook.ts`); `push: false` opts out. */
  push: boolean;
  /** Whether a landing on the target renders the module map into `.docs` of its commit (`landing-commit.ts`); `render_map: false` opts out. */
  render_map: boolean;
  /** Whether a landing on the target adds its entry to the committed `CHANGELOG.md` (`landing-commit.ts`) and an agent turn may be spent on writing it; the changelog's log gets an entry either way. */
  changelog: boolean;
  /**
   * Whether a wave's task merges into the wave's central branch with `gates` + `task_gates`; `false`: `task_gates` only, since
   * its rounds ran `gates` and the wave runs `merge_gates` before it lands. A task outside a wave keeps both.
   * A workspace's landing is refused by `task_gates` only with `false`, by `gates` too with `true` or without `task_gates`.
   */
  gates_at_task_merge: boolean;
  /** How many waiting merges into one target share a gate run at most (package `merge-queue`); 1: each runs its own. */
  merge_batch: number;
  /** How a reviewer's browser preview starts and stops, for tasks whose changed paths match `user_visible`; absent when undeclared. */
  review_preview?: ReviewPreview;
  /** The apps agents may claim (`pool/app-claims.ts`): present when `app_slots` names the command and `preview.apps` an app. */
  app_slots?: AppSlots;
}

/** `command`: the pool's argv, its action and options appended; `apps`: each app's name and description. */
export interface AppSlots {
  command: string[];
  apps: Record<string, string>;
}

export interface ReviewPreview {
  start: string[];
  stop: string[];
  user_visible: string[];
  ready_timeout_s: number;
}

const DEFAULT_PREVIEW_READY_TIMEOUT_S = 300;
const REVIEW_PREVIEW_KEYS = ["start", "stop", "user_visible", "ready_timeout_s"];

export const DEFAULT_PROTECTED = [".factory/**"];

/** The limit of one hook run (`after_create`, `after_merge`): 10 min, `FACTORY_HOOK_TIMEOUT_MS` in tests. */
export function hookTimeoutMs(): number {
  return Number(process.env.FACTORY_HOOK_TIMEOUT_MS) || 10 * 60_000;
}

/** Runs `hooks` (default: `hooks.after_create` of the worktree's `factory.yaml`) in `worktree`; throws on the first that fails. */
export async function runAfterCreate(exec: Exec, worktree: string, hooks?: string[][]): Promise<void> {
  for (const argv of hooks ?? (await afterCreateHooks(worktree))) {
    const limit = hookTimeoutMs();
    const result = await exec(argv, { cwd: worktree, timeoutMs: limit });
    const hook = `hooks.after_create ${argv.join(" ")}`;
    if (result.timedOut) throw new Error(`${timedOut(hook, limit)}: ${outputTail(result.output)}`);
    if (result.exitCode !== 0 || result.killed) throw new Error(`${hook} (exit ${result.exitCode}): ${outputTail(result.output)}`);
  }
}

/** `hooks.after_create` of the worktree's `factory.yaml` (the target branch's), none without the file. */
async function afterCreateHooks(worktree: string): Promise<string[][]> {
  const file = Bun.file(join(worktree, "factory.yaml"));
  if (!(await file.exists())) return [];
  return parseFactoryYaml(await file.text()).hooks.after_create;
}

/** The keys under `hooks`; any other is an error. */
const KNOWN_HOOKS = ["after_create", "after_merge", "after_land"];

/** The top-level keys of `factory.yaml`; any other is an error (a misspelt `task_gates` must not pass unnoticed). `preview` belongs to the backend. */
const KNOWN_KEYS = ["hooks", "gates", "merge_gates", "task_gates", "protected", "push", "render_map", "changelog", "gates_at_task_merge", "merge_batch", "preview", "review_preview", "app_slots", "settings"];

function isArgv(value: unknown): value is string[] {
  return Array.isArray(value) && value.length > 0 && value.every((part) => typeof part === "string" && part !== "");
}

function parseReviewPreview(value: unknown): ReviewPreview {
  if (!isRecord(value)) throw new Error("factory.yaml: review_preview must be a mapping");
  const unknownKeys = Object.keys(value).filter((key) => !REVIEW_PREVIEW_KEYS.includes(key));
  if (unknownKeys.length > 0) {
    throw new Error(`factory.yaml: review_preview unknown key ${unknownKeys.join(", ")} (known: ${REVIEW_PREVIEW_KEYS.join(", ")})`);
  }
  const { start, stop, user_visible: userVisible } = value;
  if (!isArgv(start)) throw new Error("factory.yaml: review_preview.start must be a non-empty argv list of strings");
  if (!isArgv(stop)) throw new Error("factory.yaml: review_preview.stop must be a non-empty argv list of strings");
  if (!isArgv(userVisible)) throw new Error("factory.yaml: review_preview.user_visible must be a non-empty list of globs");
  const timeout = value.ready_timeout_s ?? DEFAULT_PREVIEW_READY_TIMEOUT_S;
  if (typeof timeout !== "number" || !Number.isInteger(timeout) || timeout <= 0) {
    throw new Error("factory.yaml: review_preview.ready_timeout_s must be a positive integer");
  }
  return { start, stop, user_visible: userVisible, ready_timeout_s: timeout };
}

/** `command` is the factory's; of the backend's `preview.apps` only what agents see is read here. */
function parseAppSlots(command: unknown, preview: unknown): AppSlots {
  if (!isArgv(command)) throw new Error("factory.yaml: app_slots must be a non-empty argv list of strings");
  const declared = isRecord(preview) ? preview.apps : undefined;
  if (!isRecord(declared) || Object.keys(declared).length === 0) throw new Error("factory.yaml: app_slots needs an app under preview.apps");
  const apps = Object.entries(declared).map(([name, app]) => {
    if (!isRecord(app) || typeof app.description !== "string" || app.description === "") throw new Error(`factory.yaml: preview.apps.${name} needs a description`);
    return [name, app.description];
  });
  return { command, apps: Object.fromEntries(apps) as Record<string, string> };
}

function argvList(value: unknown, key: string): string[][] {
  if (value === undefined || value === null) return [];
  const valid =
    Array.isArray(value) &&
    value.every((argv) => Array.isArray(argv) && argv.length > 0 && argv.every((part) => typeof part === "string" || typeof part === "number"));
  if (!valid) throw new Error(`factory.yaml: ${key} must be a list of argv lists`);
  return (value as (string | number)[][]).map((argv) => argv.map(String));
}

/** `raw` is the parsed YAML document. A missing or empty file (`undefined`, `null`) means no hooks and no gates. */
export function parseFactoryConfig(raw: unknown): FactoryConfig {
  if (raw === undefined || raw === null) {
    return { hooks: { after_create: [], after_merge: [], after_land: [] }, gates: [], merge_gates: [], task_gates: [], protected: DEFAULT_PROTECTED, push: true, render_map: true, changelog: false, gates_at_task_merge: true, merge_batch: 1 };
  }
  if (!isRecord(raw)) throw new Error("factory.yaml: the document must be a mapping");
  const unknown = Object.keys(raw).filter((key) => !KNOWN_KEYS.includes(key));
  if (unknown.length > 0) throw new Error(`factory.yaml: unknown key ${unknown.join(", ")} (known: ${KNOWN_KEYS.join(", ")})`);
  const hooks = raw.hooks ?? {};
  if (!isRecord(hooks)) throw new Error("factory.yaml: hooks must be a mapping");
  const unknownHooks = Object.keys(hooks).filter((key) => !KNOWN_HOOKS.includes(key));
  if (unknownHooks.length > 0) {
    throw new Error(`factory.yaml: unknown key ${unknownHooks.map((key) => `hooks.${key}`).join(", ")} (known: ${KNOWN_HOOKS.join(", ")})`);
  }
  const globs = raw.protected ?? DEFAULT_PROTECTED;
  if (!Array.isArray(globs) || !globs.every((glob) => typeof glob === "string" && glob !== "")) {
    throw new Error("factory.yaml: protected must be a list of globs");
  }
  const push = raw.push ?? true;
  if (typeof push !== "boolean") throw new Error("factory.yaml: push must be true or false");
  const renderMap = raw.render_map ?? true;
  if (typeof renderMap !== "boolean") throw new Error("factory.yaml: render_map must be true or false");
  const changelog = raw.changelog ?? false;
  if (typeof changelog !== "boolean") throw new Error("factory.yaml: changelog must be true or false");
  const gatesAtTaskMerge = raw.gates_at_task_merge ?? true;
  if (typeof gatesAtTaskMerge !== "boolean") throw new Error("factory.yaml: gates_at_task_merge must be true or false");
  const mergeBatch = raw.merge_batch ?? 1;
  if (typeof mergeBatch !== "number" || !Number.isInteger(mergeBatch) || mergeBatch < 1) throw new Error("factory.yaml: merge_batch must be a whole number from 1");
  checkSettings(raw.settings, "factory.yaml: settings");
  return {
    hooks: {
      after_create: argvList(hooks.after_create, "hooks.after_create"),
      after_merge: argvList(hooks.after_merge, "hooks.after_merge"),
      after_land: argvList(hooks.after_land, "hooks.after_land"),
    },
    gates: argvList(raw.gates, "gates"),
    merge_gates: raw.merge_gates === undefined ? argvList(raw.gates, "gates") : argvList(raw.merge_gates, "merge_gates"),
    task_gates: argvList(raw.task_gates, "task_gates"),
    protected: globs,
    push,
    render_map: renderMap,
    changelog,
    gates_at_task_merge: gatesAtTaskMerge,
    merge_batch: mergeBatch,
    ...(raw.review_preview === undefined ? {} : { review_preview: parseReviewPreview(raw.review_preview) }),
    ...(raw.app_slots === undefined ? {} : { app_slots: parseAppSlots(raw.app_slots, raw.preview) }),
  };
}

/** `factory.yaml` text as `parseFactoryConfig` reads it. Throws an `Error` starting `factory.yaml:`. */
export function parseFactoryYaml(text: string): FactoryConfig {
  let raw: unknown;
  try {
    raw = Bun.YAML.parse(text);
  } catch (error) {
    throw new Error(`factory.yaml: ${errorText(error)}`);
  }
  return parseFactoryConfig(raw);
}

/** The paths of `paths` that one of `globs` matches. */
export function pathsMatching(paths: string[], globs: string[]): string[] {
  const patterns = globs.map((glob) => new Bun.Glob(glob));
  return paths.filter((path) => patterns.some((pattern) => pattern.match(path)));
}

/** The paths of `paths` that a protected glob matches, and every rendered map file whatever the globs. */
export function protectedPaths(paths: string[], globs: string[]): string[] {
  const matching = new Set(pathsMatching(paths, globs));
  return paths.filter((path) => isRenderedPath(path) || matching.has(path));
}

/** A role file's prompt: its text without a leading YAML frontmatter block. */
export function rolePromptText(content: string): string {
  return content.replace(/^---\n[\s\S]*?\n---\n/, "").trim();
}

export interface TaskFiles {
  config: FactoryConfig;
  /** Role prompts, undefined for a role the repo has no file for. */
  prompts: { coder: string | undefined; reviewer: string | undefined };
}

export const CONFIG_PATH = "factory.yaml";
const ROLE_PATHS = { coder: ".factory/agents/coder.md", reviewer: ".factory/agents/reviewer.md" };

/**
 * The tree to commit of a merge with conflicts (`mergeTrees`): `factory.yaml`, when it conflicts, whole as `side` (a commit)
 * holds it, absent when `side` has none; every other file keeps its markers.
 */
export async function mergedTreeWithConfigOf(exec: Exec, repo: string, merged: { tree: string; conflicts: string[] }, side: string): Promise<string> {
  if (!merged.conflicts.includes(CONFIG_PATH)) return merged.tree;
  return treeWithFileOf(exec, repo, merged.tree, side, CONFIG_PATH);
}

/** `factory.yaml` and the role prompts of commit `base` in the repository of `root`. Throws on a `factory.yaml` that does not parse. */
export async function loadTaskFiles(exec: Exec, root: string, base: string): Promise<TaskFiles> {
  const paths = [CONFIG_PATH, ROLE_PATHS.coder, ROLE_PATHS.reviewer];
  const present = new Set((await git(exec, root, ["ls-tree", "-r", "--name-only", base, "--", ...paths])).split("\n"));
  const show = (path: string) => (present.has(path) ? git(exec, root, ["show", `${base}:${path}`]) : undefined);
  const yaml = await show(CONFIG_PATH);
  const prompt = async (path: string) => {
    const content = await show(path);
    return content === undefined ? undefined : rolePromptText(content) || undefined;
  };
  return { config: yaml === undefined ? parseFactoryConfig(undefined) : parseFactoryYaml(yaml), prompts: { coder: await prompt(ROLE_PATHS.coder), reviewer: await prompt(ROLE_PATHS.reviewer) } };
}

/** A repo's stored settings and where they come from; `source` null: no `factory.yaml` on a default branch. */
export type CommittedSettings = { stored: StoredSettings; source: SettingsSource | null };

/**
 * The `settings` section of `factory.yaml` at the tip of `repo`'s default branch; `{}` without a default branch, the
 * file or the section. Throws `invalid` naming the key when the committed file is wrong.
 */
export async function committedSettings(repo: string): Promise<CommittedSettings> {
  const tip = await defaultBranch(repo);
  if (tip === null) return { stored: {}, source: null };
  const text = await readCommittedFile(repo, tip.commit, join(repo, CONFIG_PATH));
  if (text === null) return { stored: {}, source: null };
  const where = `${CONFIG_PATH} on ${tip.branch} (${tip.commit.slice(0, 7)})`;
  let parsed: unknown;
  try {
    parsed = Bun.YAML.parse(text);
    parseFactoryConfig(parsed);
  } catch (error) {
    throw new FactoryError("invalid", `${where}: ${errorText(error)}`);
  }
  const stored = checkSettings(isRecord(parsed) ? parsed.settings : undefined, `${where}: settings`);
  return { stored, source: { path: CONFIG_PATH, ...tip } };
}

/** `committedSettings` without its source: what every reader of a repo's settings resolves over. */
export async function loadSettings(repo: string): Promise<StoredSettings> {
  return (await committedSettings(repo)).stored;
}
