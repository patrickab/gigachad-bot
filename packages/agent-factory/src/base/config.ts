/**
 * The repo's side of a factory task: `factory.yaml` and the role prompts `.factory/agents/<role>.md`, as the task's
 * base commit holds them. The working tree is the coder's to edit, so it is never the source of the rules the coder
 * is held to.
 * - `KEYS` is the one table of the top-level keys: schema, default and how the setup form shows it (`config-form.ts`); rules between
 *   keys are code
 * - `preview` belongs to the backend and is accepted unchecked, `app_slots` alone reads its `apps`; `review_preview` is
 *   the factory's own (contract review-preview)
 * - `settings` is checked strictly against the repo settings (`settings.ts`), so a wrong key fails the branch's launch
 *   and gates; the settings that apply are read from the default branch (`committedSettings`), not from the base commit
 * - A process of a release that is not the current one sets aside the keys it does not know in a committed file
 *   (`readFactoryConfig`) only where it has somebody to tell (`reportIgnoredKeysTo`): an ignored key may stand for a gate
 * - `categories_findings` replaces the default finding categories of the repo's agents; like the settings it applies as
 *   committed on the default branch (`committedFindingCategories`)
 * - A repo's stored settings are the `settings` section of its `factory.yaml` committed at its default branch's tip
 *   (`committedSettings`), read through harness-bridge's default-branch rule (the one its place resolver uses): the
 *   working tree and other branches never count
 * - A merge's tree with conflict markers never holds them in `factory.yaml` (`mergedTreeWithConfigOf` of `git.ts`): its readers would
 *   refuse the file, and one side's settings have to hold for whoever resolves the conflict
 * - Rendered map files (repo-map's `isRenderedPath`) are always protected: a render lands only as its own commit after a
 *   landing (`land-hook.ts`), never on a task branch
 */
import { join } from "node:path";
import { defaultBranch, readCommittedFile } from "harness-bridge";
import { arr, bool, compile, int, nullable, obj, opt, type Schema, str, unknown, unsafe, type Validator } from "harness-bridge/schema";
import { checkedCategories, type FindingCategories } from "memory-store/report-finding";
import { isRenderedPath } from "memory-store/repo-map";
import type { FormFields, SettingsSource, StoredSettings } from "../answers.ts";
import { CONFIG_PATH, git } from "./git.ts";
import { isOtherReleaseCurrent } from "./release-roots.ts";
import { timedOut, type Exec } from "./run.ts";
import { checkSettings, unknownSettingPaths } from "./settings.ts";
import { checked, errorText, FactoryError, isRecord, outputTail, unknownKeyPaths } from "./util.ts";

export interface FactoryConfig {
  /** Whether a chat session of the repository gets a worktree of its own; `worktree: false` leaves it in the main checkout. Read from the target branch. */
  worktree: boolean;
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
   * A wave runs them once on its central branch, the target merged in, after its review approved, a task outside a wave at its merge.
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
   * A landing's push, once merged with another host's landing, passes the same gates as the landing.
   * Every push also passes the gates of the earlier landings in it whose push was refused by their checks.
   */
  gates_at_task_merge: boolean;
  /** How many waiting merges into one target share a gate run at most (package `merge-queue`); 1: each runs its own. */
  merge_batch: number;
  /** How a reviewer's browser preview starts and stops, for tasks whose changed paths match `user_visible`; absent when undeclared. */
  review_preview?: ReviewPreview;
  /** The apps agents may claim (`pool/app-claims.ts`): present when `app_slots` names the command and `preview.apps` an app. */
  app_slots?: AppSlots;
  /** The finding categories of the repo's agents, in place of the defaults (`memory-store/report-finding`); absent when not set. */
  categories_findings?: FindingCategories;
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
  return readFactoryYaml(await file.text()).hooks.after_create;
}

/** An argv part: a string or any YAML number, `.nan` and `.inf` included, which `num()` refuses. */
const ARGV_PART = unsafe<string | number>({ not: { type: ["array", "boolean", "null", "object"] } });
const ARGV_LISTS = nullable(arr(arr(ARGV_PART, { minItems: 1 })));
const NAME = str({ minLength: 1 });
const ARGV = arr(NAME, { minItems: 1 });

/**
 * Every top-level key of `factory.yaml`, once: its schema and its default, which also stands for `null`. Any other key
 * is an error (a misspelt `task_gates` must not pass unnoticed), but for `readFactoryConfig` in a reporting process of an older release.
 */
export const KEYS: Record<string, { schema: Schema; default?: unknown; form: FormFields }> = {
  worktree: {
    schema: bool(),
    default: true,
    form: { "": { title: "Own worktree per session", help: "Each coding session works in its own copy of the repository and lands its work by a merge. Off: sessions edit the main checkout.", group: "Sessions", control: "switch", isMain: true } },
  },
  hooks: {
    schema: obj({ after_create: opt(ARGV_LISTS), after_merge: opt(ARGV_LISTS), after_land: opt(ARGV_LISTS) }),
    default: {},
    form: {
      after_create: { title: "Prepare a new worktree", help: "Run once in every new worktree, e.g. to install packages.", group: "Sessions", control: "commands", isMain: true },
      after_merge: { title: "After a merge", help: "Run after each merge, within 10 minutes.", group: "Landing", control: "commands" },
      after_land: { title: "After landing", help: "Run in the main checkout once work landed on its target, e.g. to redeploy.", group: "Landing", control: "commands" },
    },
  },
  gates: {
    schema: ARGV_LISTS,
    default: [],
    form: { "": { title: "Quick checks", help: "Run after every coder turn and before a merge: lint, types.", group: "Checks", control: "commands", isMain: true } },
  },
  // No default: only an absent `merge_gates` falls back to `gates`, `null` means none.
  merge_gates: {
    schema: ARGV_LISTS,
    form: { "": { title: "Full tests before a merge", help: "Run on the work as it will land. Not set: the quick checks are used.", group: "Checks", control: "commands", isMain: true } },
  },
  task_gates: {
    schema: ARGV_LISTS,
    default: [],
    form: { "": { title: "Tests of the change", help: "Run before a task or session merges, for the tests its change reaches (FACTORY_BASE, FACTORY_CHANGED).", group: "Checks", control: "commands", isMain: true } },
  },
  protected: {
    schema: arr(NAME),
    default: DEFAULT_PROTECTED,
    form: { "": { title: "Protected files", help: "Path patterns no task may change.", group: "Checks", control: "words" } },
  },
  push: {
    schema: bool(),
    default: true,
    form: { "": { title: "Push after a merge", help: "Work that landed is pushed to the branch's upstream, with every local commit before it.", group: "Landing", control: "switch", isMain: true } },
  },
  render_map: {
    schema: bool(),
    default: true,
    form: { "": { title: "Keep the module map", help: "Each landing renders the repository's map into .docs.", group: "Landing", control: "switch" } },
  },
  changelog: {
    schema: bool(),
    default: false,
    form: { "": { title: "Keep CHANGELOG.md", help: "Each landing adds its entry to the committed CHANGELOG.md.", group: "Landing", control: "switch" } },
  },
  gates_at_task_merge: {
    schema: bool(),
    default: true,
    form: { "": { title: "Quick checks at a task's merge", help: "Off: a task that has tests of its change runs only those when it merges into its wave.", group: "Checks", control: "switch" } },
  },
  merge_batch: {
    schema: int({ minimum: 1 }),
    default: 1,
    form: { "": { title: "Merges per check run", help: "How many waiting merges may share one run of the checks.", group: "Landing", control: "number" } },
  },
  // The backend's section.
  preview: {
    schema: unknown(),
    form: { "": { title: "App preview", help: "How the app of a worktree is started for its preview: processes, ports, environment.", group: "Preview", control: "yaml" } },
  },
  review_preview: {
    schema: obj({ start: ARGV, stop: ARGV, user_visible: ARGV, ready_timeout_s: opt(nullable(int({ minimum: 1 }))) }),
    form: { "": { title: "Preview for reviewers", help: "Commands that start and stop a preview for a reviewer, and the paths that make a change visible to users.", group: "Preview", control: "yaml" } },
  },
  app_slots: {
    schema: ARGV,
    form: { "": { title: "Apps agents may claim", help: "The command that hands out running apps; needs apps in the preview section.", group: "Preview", control: "words" } },
  },
  // Checked by `checkedCategories`.
  categories_findings: {
    schema: unknown(),
    form: { "": { title: "Finding categories", help: "The categories agents report findings under, in place of the defaults.", group: "More", control: "yaml" } },
  },
  // Checked by `checkSettings`; its fields are those of `SETTINGS`.
  settings: { schema: unknown(), form: {} },
};

type ArgvLists = (string | number)[][] | null;

/** A document that passed the schemas of `KEYS`, its defaults filled in. */
type Declared = Pick<FactoryConfig, "worktree" | "protected" | "push" | "render_map" | "changelog" | "gates_at_task_merge" | "merge_batch"> & {
  hooks: Partial<Record<keyof FactoryConfig["hooks"], ArgvLists>>;
  gates: ArgvLists;
  merge_gates?: ArgvLists;
  task_gates: ArgvLists;
  preview?: unknown;
  review_preview?: Omit<ReviewPreview, "ready_timeout_s"> & { ready_timeout_s?: number | null };
  app_slots?: string[];
  categories_findings?: unknown;
  settings?: unknown;
};

const documentValidator = compile(obj(Object.fromEntries(Object.entries(KEYS).map(([key, { schema }]) => [key, opt(schema)])))) as Validator<Declared>;

function declaredDocument(raw: unknown): Declared {
  const document = raw ?? {};
  if (!isRecord(document)) throw new Error("factory.yaml: the document must be a mapping");
  const defaults = Object.entries(KEYS)
    .filter(([, row]) => "default" in row)
    .map(([key, row]) => [key, document[key] ?? row.default]);
  return checked(documentValidator, { ...document, ...Object.fromEntries(defaults) }, "factory.yaml");
}

/** Of the backend's `preview.apps` only what agents see is read here. */
function parseAppSlots(command: string[], preview: unknown): AppSlots {
  const declared = isRecord(preview) ? preview.apps : undefined;
  if (!isRecord(declared) || Object.keys(declared).length === 0) throw new Error("factory.yaml: app_slots needs an app under preview.apps");
  const apps = Object.entries(declared).map(([name, app]) => {
    if (!isRecord(app) || typeof app.description !== "string" || app.description === "") throw new Error(`factory.yaml: preview.apps.${name} needs a description`);
    return [name, app.description];
  });
  return { command, apps: Object.fromEntries(apps) as Record<string, string> };
}

function argvStrings(lists: ArgvLists | undefined): string[][] {
  return (lists ?? []).map((argv) => argv.map(String));
}

/** `raw` is the parsed YAML document. A missing or empty file (`undefined`, `null`) means no hooks and no gates. */
export function parseFactoryConfig(raw: unknown): FactoryConfig {
  const { hooks, gates, merge_gates, task_gates, preview, review_preview, app_slots, categories_findings, settings, ...flags } = declaredDocument(raw);
  checkSettings(settings, "factory.yaml: settings");
  return {
    ...flags,
    hooks: { after_create: argvStrings(hooks.after_create), after_merge: argvStrings(hooks.after_merge), after_land: argvStrings(hooks.after_land) },
    gates: argvStrings(gates),
    merge_gates: argvStrings(merge_gates === undefined ? gates : merge_gates),
    task_gates: argvStrings(task_gates),
    ...(review_preview === undefined ? {} : { review_preview: { ...review_preview, ready_timeout_s: review_preview.ready_timeout_s ?? DEFAULT_PREVIEW_READY_TIMEOUT_S } }),
    ...(app_slots === undefined ? {} : { app_slots: parseAppSlots(app_slots, preview) }),
    ...(categories_findings === undefined ? {} : { categories_findings: checkedCategories(categories_findings, "factory.yaml: categories_findings") }),
  };
}

function yamlDocument(text: string): unknown {
  try {
    return Bun.YAML.parse(text);
  } catch (error) {
    throw new Error(`factory.yaml: ${errorText(error)}`);
  }
}

/** `factory.yaml` text as `parseFactoryConfig` reads it. Throws an `Error` starting `factory.yaml:`. */
export function parseFactoryYaml(text: string): FactoryConfig {
  return parseFactoryConfig(yamlDocument(text));
}

type IgnoredKeysReport = (text: string) => Promise<void>;

let reportIgnoredKeys: IgnoredKeysReport | null = null;
const reportedTexts = new Set<string>();

/** Where this process tells which keys of `factory.yaml` it ignores, once per set of keys; null, as at its start: it ignores none and refuses the file. */
export function reportIgnoredKeysTo(report: IgnoredKeysReport | null): void {
  reportIgnoredKeys = report;
  reportedTexts.clear();
}

/** Not awaited: a config may be read under the log lock the report waits for. */
function announceIgnoredKeys(paths: string[][], report: IgnoredKeysReport): void {
  const names = paths.map((path) => path.join(".")).sort();
  const text = `factory.yaml holds keys this older release of the factory does not know: ${names.join(", ")}. It ignores them and does not run what they ask for, also where they stand for a gate; what the current release starts follows them`;
  if (reportedTexts.has(text)) return;
  reportedTexts.add(text);
  report(text).catch((error: unknown) => {
    reportedTexts.delete(text);
    console.error(`${text} (telling the supervisor failed: ${errorText(error)})`);
  });
}

function withoutKeys(document: unknown, paths: string[][]): unknown {
  const known: unknown = structuredClone(document);
  for (const path of paths) {
    const parent = path.slice(0, -1).reduce<unknown>((value, key) => (isRecord(value) ? value[key] : undefined), known);
    if (isRecord(parent)) delete parent[path.at(-1)!];
  }
  return known;
}

/**
 * A committed `factory.yaml` as this process acts on it: checked as by `parseFactoryConfig`, except that a process which
 * reports ignored keys and whose release is not the current one sets aside those it does not know. `document`: `raw` without them.
 */
export function readFactoryConfig(raw: unknown): { document: unknown; config: FactoryConfig } {
  const settingPaths = isRecord(raw) ? unknownSettingPaths(raw.settings).map((path) => ["settings", ...path]) : [];
  const unknownPaths = [...unknownKeyPaths(documentValidator, raw), ...settingPaths];
  const report = reportIgnoredKeys;
  if (unknownPaths.length === 0 || report === null || !isOtherReleaseCurrent()) return { document: raw, config: parseFactoryConfig(raw) };
  const document = withoutKeys(raw, unknownPaths);
  const config = parseFactoryConfig(document);
  announceIgnoredKeys(unknownPaths, report);
  return { document, config };
}

/** Committed `factory.yaml` text as `readFactoryConfig` reads it. Throws an `Error` starting `factory.yaml:`. */
export function readFactoryYaml(text: string): FactoryConfig {
  return readFactoryConfig(yamlDocument(text)).config;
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

const ROLE_PATHS = { coder: ".factory/agents/coder.md", reviewer: ".factory/agents/reviewer.md" };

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
  return { config: yaml === undefined ? parseFactoryConfig(undefined) : readFactoryYaml(yaml), prompts: { coder: await prompt(ROLE_PATHS.coder), reviewer: await prompt(ROLE_PATHS.reviewer) } };
}

/** A repo's stored settings and where they come from; `source` null: no `factory.yaml` on a default branch. */
export type CommittedSettings = { stored: StoredSettings; source: SettingsSource | null };

/**
 * `factory.yaml` at the tip of `repo`'s default branch; null without a default branch or the file. Throws `invalid`
 * naming the key when the committed file is wrong.
 */
async function committedConfig(repo: string) {
  const tip = await defaultBranch(repo);
  if (tip === null) return null;
  const text = await readCommittedFile(repo, tip.commit, join(repo, CONFIG_PATH));
  if (text === null) return null;
  const where = `${CONFIG_PATH} on ${tip.branch} (${tip.commit.slice(0, 7)})`;
  try {
    return { tip, where, ...readFactoryConfig(Bun.YAML.parse(text)) };
  } catch (error) {
    throw new FactoryError("invalid", `${where}: ${errorText(error)}`);
  }
}

/** The `settings` section of the committed `factory.yaml` (`committedConfig`); `{}` without the file or the section. */
export async function committedSettings(repo: string): Promise<CommittedSettings> {
  const committed = await committedConfig(repo);
  if (committed === null) return { stored: {}, source: null };
  const { tip, where, document } = committed;
  const stored = checkSettings(isRecord(document) ? document.settings : undefined, `${where}: settings`);
  return { stored, source: { path: CONFIG_PATH, ...tip } };
}

/** The `categories_findings` of the committed `factory.yaml` (`committedConfig`); undefined when not set. */
export async function committedFindingCategories(repo: string): Promise<FindingCategories | undefined> {
  return (await committedConfig(repo))?.config.categories_findings;
}

/** `committedSettings` without its source: what every reader of a repo's settings resolves over. */
export async function loadSettings(repo: string): Promise<StoredSettings> {
  return (await committedSettings(repo)).stored;
}
