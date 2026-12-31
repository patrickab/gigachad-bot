/**
 * The settings namespace: what a repository is set up with: models, repositories, branches, settings, `factory.yaml`.
 * - A repo's settings live in the `settings` section of its `factory.yaml` on its default branch (`config.ts`):
 *   `settings.get` reads them there
 * - `config.write` checks the text before it writes it, and never commits; `config.form` and `config.save` are the setup form,
 *   whose save commits (`config-form.ts`)
 */
import { existsSync } from "node:fs";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { arr, bool, obj, opt, str, type Static, unknown } from "harness-bridge/schema";
import { renderChangelog } from "memory-store/changelog";
import { repoStoreName } from "memory-store/repo-map";
import { action, namespace, primaryOf, primaryWithCheckout, REPO } from "./action.ts";
import type { registeredRepositoriesSchema } from "../answer-schemas.ts";
import type { FormChange, SettingsSource, StoredSettings } from "../answers.ts";
import { fenced } from "../views/cards.ts";
import { sessionLandings } from "../views/session-landings.ts";
import { card, type CardRow } from "../base/card.ts";
import { parseFactoryYaml, committedSettings } from "../base/config.ts";
import { initDraft } from "../base/draft.ts";
import { localBranches } from "../base/git.ts";
import { loadModels, saveModels } from "../base/models.ts";
import { runCommand } from "../base/run.ts";
import { registeredRepos, registerRepo } from "../base/home.ts";
import { findBrainstorm } from "../plan/brainstorm.ts";
import { resolveSettings } from "../base/settings.ts";
import type { ResolvedSettings } from "../answers.ts";
import { committedText, readForm, saveForm } from "../workspace/config-form.ts";
import { errorText, FactoryError, ifMissing, plural } from "../base/util.ts";

type SettingsAnswer = { stored: StoredSettings; resolved: ResolvedSettings; defaults: ResolvedSettings; source: SettingsSource | null };

/** Where the values come from, then `key: value`, `models.big: x`; `(default)` after a value not committed. */
function settingsRows(answer: SettingsAnswer): CardRow[] {
  const { source } = answer;
  const from = source === null ? "defaults: no factory.yaml on the default branch" : `${source.path} on ${source.branch} (${source.commit.slice(0, 7)})`;
  const rows: CardRow[] = [{ label: "from", text: from }];
  const add = (label: string, value: unknown, stored: boolean) => rows.push({ label, text: `${String(value)}${stored ? "" : " (default)"}` });
  for (const [key, value] of Object.entries(answer.resolved)) {
    if (value === null || typeof value !== "object") {
      add(key, value, key in answer.stored);
      continue;
    }
    const stored = (answer.stored[key as keyof StoredSettings] ?? {}) as Record<string, unknown>;
    const entries = Object.entries(value as Record<string, unknown>);
    if (entries.length === 0) add(key, "none", key in answer.stored);
    for (const [inner, innerValue] of entries) add(`${key}.${inner}`, innerValue, inner in stored);
  }
  return rows;
}

/** How many merges `repos.changelog` answers. */
const CHANGELOG_SHOWN = 200;
const modelRows = (models: string[]): CardRow[] => models.map((model) => ({ label: "model", text: model }));

export const SETTINGS = namespace({
  name: "settings",
  actions: {
    "models.get": action({
      summary: "The factory models: the provider/model ids tasks and settings may use",
      help: "- Answers `{models: string[]}`",
      params: {},
      mutates: false,
      run: async () => ({ models: await loadModels() }),
      view: (result) => card("action", "quiet", result.models.length === 0 ? "no models set" : "models", { rows: modelRows(result.models) }),
    }),
    "models.set": action({
      summary: "Replace the factory models",
      help: ["- `models` replaces the whole list", "- Answers `{models: string[]}`, the list now stored"].join("\n"),
      params: { models: arr(str(), { description: "Every provider/model id the factory may use" }) },
      mutates: true,
      run: async (params) => {
        await saveModels(params.models);
        return { models: await loadModels() };
      },
      view: (result) => card("action", "quiet", `${plural(result.models.length, "model")} set`, { rows: modelRows(result.models) }),
    }),
    "repos.list": action({
      summary: "The registered repositories",
      help: "- Answers `{repos: string[], with_brainstorm: string[]}`: primary checkout paths, and those of them that have a brainstorm",
      params: {},
      mutates: false,
      run: async () => {
        const repos = await registeredRepos();
        const with_brainstorm = repos.filter((repo) => findBrainstorm(repo) !== null);
        return { repos, with_brainstorm } satisfies Static<typeof registeredRepositoriesSchema>;
      },
      view: (result) =>
        card("action", "quiet", result.repos.length === 0 ? "no repositories registered" : result.repos.length === 1 ? "1 repository" : `${result.repos.length} repositories`, {
          rows: result.repos.map((repo) => ({ label: "repository", text: repo })),
        }),
    }),
    "repos.changelog": action({
      summary: "What each merge on the repository's default branch changed, newest first",
      help: `- Answers \`{repo, markdown}\`: a heading per day, below it one per merge; the newest ${CHANGELOG_SHOWN} merges, "" when none is recorded\n- Holds the merges the factory made on this machine, whether or not \`changelog\` commits them to CHANGELOG.md`,
      params: { repo: REPO },
      mutates: false,
      run: async (params, { cwd }) => {
        const repo = await primaryOf(params.repo, cwd);
        return { repo, markdown: await renderChangelog(await repoStoreName(repo), CHANGELOG_SHOWN) };
      },
      view: (result) => card("action", "quiet", result.markdown === "" ? "no merge recorded yet" : `changelog of ${result.repo}`, { text: result.markdown }),
    }),
    "repos.landings": action({
      summary: "What a session landed, newest first: the merged waves it declared and its own landed workspaces",
      help: [
        "- `origins`: the ids the session is known by, its thread's and its harness's own; of every repository",
        "- Answers `{landings: {at, repo, title, text, commit, wave}[]}`: `text` the changelog entry in Markdown, `wave` `{id, tag}`, null for work the session did itself",
        "- A wave of a plan counts once it merged into the plan's branch",
      ].join("\n"),
      params: { origins: arr(str({ minLength: 1 }), { description: "The session's ids" }) },
      mutates: false,
      run: async ({ origins }) => ({ landings: await sessionLandings(origins) }),
      view: ({ landings }) =>
        card("action", "quiet", landings.length === 0 ? "nothing landed yet" : plural(landings.length, "landing"), {
          rows: landings.map(({ at, title }) => ({ label: at.slice(0, 10), text: title })),
        }),
    }),
    "repos.add": action({
      summary: "Register a repository",
      help: [
        "- `repo`: a path inside the repository; its primary checkout is registered",
        "- Already registered: nothing changes",
        "- Answers `{repo, repos}`: the primary checkout and every registered repository",
        "- Refused (not_found) when `repo` is not inside a git repository",
      ].join("\n"),
      params: { repo: { ...REPO, description: "A path inside the repository to register" } },
      mutates: true,
      run: async (params, { cwd }) => {
        const repo = await primaryOf(params.repo, cwd);
        if (!(await registeredRepos()).includes(repo)) await registerRepo(repo);
        return { repo, repos: await registeredRepos() };
      },
      view: (result) => card("action", "quiet", `registered ${result.repo}`),
    }),
    "branches.list": action({
      summary: "The repository's local branches",
      help: ["- Answers `{branches: {name}[]}`", "- Refused (not_found) when `repo` is not inside a git repository"].join("\n"),
      params: { repo: REPO },
      mutates: false,
      run: async (params, { cwd }) => {
        const repo = await primaryOf(params.repo, cwd);
        return { branches: (await localBranches(runCommand, repo)).map((name) => ({ name })) };
      },
      view: (result) =>
        card("action", "quiet", result.branches.length === 0 ? "no branches" : result.branches.length === 1 ? "1 branch" : `${result.branches.length} branches`, {
          rows: result.branches.map((branch) => ({ label: "branch", text: branch.name })),
        }),
    }),
    "settings.get": action({
      summary: "The repository's settings: committed in factory.yaml on its default branch, resolved over the defaults, and the defaults",
      help: [
        "- Answers `{stored, resolved, defaults, source}`: `stored` is the `settings` section of `factory.yaml` at the default branch's tip, `resolved` it over the defaults; `source` `{path, branch, commit}`, null without a factory.yaml there",
        "- Refused (not_found) when `repo` is not inside a git repository; invalid when the committed `settings` section is wrong",
      ].join("\n"),
      params: { repo: REPO },
      mutates: false,
      run: async (params, { cwd }) => {
        const { stored, source } = await committedSettings(await primaryOf(params.repo, cwd));
        return { stored, resolved: resolveSettings([stored]), defaults: resolveSettings([]), source };
      },
      view: (result) => card("action", "quiet", "settings", { rows: settingsRows(result) }),
    }),
    "config.get": action({
      summary: "The repository's factory.yaml, or a draft when it has none",
      help: [
        "- Reads `factory.yaml` of the primary checkout's working copy, or where that has none the one committed on the default branch",
        "- Answers `{exists, text, draft, source}`: with a file `text` holds it; without one `draft` holds a drafted factory.yaml and `source` what it was drafted from",
      ].join("\n"),
      params: { repo: REPO },
      mutates: false,
      run: async (params, { cwd }) => {
        const repo = await primaryOf(params.repo, cwd);
        const text = await ifMissing(readFile(join(repo, "factory.yaml"), "utf8"), null) ?? (await committedText(repo));
        if (text !== null) return { exists: true, text, draft: null, source: [] };
        const draft = initDraft(repo);
        return { exists: false, text: null, draft: draft.text, source: draft.source === "" ? [] : [draft.source] };
      },
      view: (result) =>
        result.exists
          ? card("action", "quiet", "factory.yaml", { text: fenced(result.text, "yaml") })
          : card("action", "quiet", "no factory.yaml: a draft", { rows: result.source.length > 0 ? [{ label: "from", text: result.source.join(", ") }] : [], text: fenced(result.draft, "yaml") }),
    }),
    "config.form": action({
      summary: "The setup form of the repository's factory.yaml: every key with its value, default and explanation",
      help: [
        "- `repo` need not be registered",
        "- Answers `{repo, exists, branch, text, values, fields, sections, hasUncommitted, unpushed, blocked}`: `text` the file or a draft of one, `fields` `{path, title, help, group, control, choices?, isMain?, default}[]`, `unpushed` the commits a push would take along, `blocked` why config.save would refuse",
      ].join("\n"),
      params: { repo: REPO },
      mutates: false,
      run: async (params, { cwd }) => readForm(await primaryWithCheckout(params.repo, cwd)),
      view: (result) => card("action", "quiet", result.exists ? "factory.yaml" : "no factory.yaml: a draft", { text: fenced(result.text, "yaml") }),
    }),
    "config.save": action({
      summary: "Change values of the repository's factory.yaml and commit that file alone on the default branch",
      help: [
        "- `text`: the text config.form answered; `changes`: `{path, value}` or, for a whole section, `{path, yaml}`; a null `value` takes the key out. Comments and other keys stay",
        "- Registers the repository; pushes nothing; other changes in the checkout, staged ones included, stay as they are",
        "- Answers `{repo, branch, commit}`",
        "- Refused: invalid with detail `{field}` for a wrong value; refused when the file changed since config.form or the default branch cannot be committed to",
      ].join("\n"),
      params: {
        repo: REPO,
        text: str({ description: "The text config.form answered" }),
        changes: arr(obj({ path: arr(str(), { minItems: 1 }), value: opt(unknown()), yaml: opt(str()) }), { description: "The changed values, each by its path in the file" }),
      },
      mutates: true,
      run: async (params, { cwd }) => saveForm(await primaryWithCheckout(params.repo, cwd), params.text, params.changes as FormChange[]),
      view: (result) => card("action", "quiet", `factory.yaml committed on ${result.branch} (${result.commit.slice(0, 7)})`),
    }),
    "config.write": action({
      summary: "Check factory.yaml text and write it into a registered repository's checkout",
      help: [
        "- Writes `factory.yaml` into the primary checkout's working copy; nothing is committed",
        "- Answers `{path}`: the file written",
        "- Refused: not_found when the repository is not registered (repos.add first); invalid when `text` is not a valid factory.yaml; refused when the file exists and `overwrite` is not true",
      ].join("\n"),
      params: {
        repo: REPO,
        text: str({ description: "The factory.yaml text to write" }),
        overwrite: opt(bool({ description: "true: replace an existing factory.yaml" })),
      },
      mutates: true,
      run: async (params, { cwd }) => {
        const repo = await primaryOf(params.repo, cwd);
        if (!(await registeredRepos()).includes(repo)) throw new FactoryError("not_found", `${repo} is not registered, add it with repos.add first`);
        try {
          parseFactoryYaml(params.text);
        } catch (error) {
          throw new FactoryError("invalid", errorText(error));
        }
        const path = join(repo, "factory.yaml");
        if (params.overwrite !== true && existsSync(path)) throw new FactoryError("refused", `${path} exists, give overwrite: true to replace it`);
        await writeFile(path, params.text, "utf8");
        return { path };
      },
      view: () => card("action", "quiet", "wrote factory.yaml (not committed)"),
    }),
  },
});
