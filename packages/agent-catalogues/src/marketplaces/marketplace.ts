// Reads `.claude-plugin/marketplace.json` of one repository copy: which plugins and skills it offers, and where each lies.
// - The file is untrusted: a folder must stay in its repository, an address must be a GitHub repository over https. What
//   breaks this, or can never work here, is no offer but a refusal with its reason
// - A version is the hash of exactly what a download delivers: the folder's git tree (for another repository its commit)
//   and the manifest fields the marketplace adds. So a commit elsewhere in the repository changes no version
// - A plugin's manifest is its plugin.json with the marketplace entry's fields on top. The entry wins, so its change always
//   changes the download as well as the version; only lists of agents, skills, commands and MCP servers are joined
// - A plugin in another repository is described by its entry alone: reading more would download it
// Used by `../marketplaces.ts`; `download.ts` fetches an offer. Works with `git.ts`.
import { createHash } from "node:crypto";
import { basename, dirname, join, normalize } from "node:path";
import { EngineError } from "harness-bridge";
import type { CatalogueEntry } from "../types";
import { FOLDER_MODE, listTree, readTexts, type TreeEntry } from "./git";
import type { Snapshot } from "./repositoryCache";

export const PLUGIN_MANIFEST = ".claude-plugin/plugin.json";
const MARKETPLACE_FILE = ".claude-plugin/marketplace.json";
const SKILL_FILE = "SKILL.md";
const FRONTMATTER = /^---[ \t]*\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)/;
const GITHUB_REPOSITORY = /^https:\/\/github\.com\/([A-Za-z0-9][\w-]*)\/([\w.-]+?)(?:\.git)?\/?$/;
const COMMIT = /^[0-9a-f]{40}$/;

/** The kinds of content the library reads from a bundle: the manifest field that names places, and the default place. */
const CONTENT_KINDS = {
  agents: /^agents\/.*\.md$/,
  commands: /^commands\/.*\.md$/,
  skills: /^(skills\/(.*\/)?)?SKILL\.md$/,
  mcpServers: /^\.mcp\.json$/,
};
const CONTENT_FIELDS = Object.keys(CONTENT_KINDS);
/** Fields of a marketplace entry that say how it is listed or who made it, and nothing about what the plugin does. */
const LISTING_FIELDS = [
  "source",
  "strict",
  "category",
  "tags",
  "keywords",
  "displayName",
  "version",
  "author",
  "homepage",
  "repository",
  "license",
];

export type Manifest = Record<string, unknown>;

/**
 * A folder of `repository` at `commit`; `""` is the repository itself. `tree`: its git tree in the marketplace's own copy,
 * null when it lies in another repository, which is not downloaded yet.
 */
export type Place = { repository: string; commit: string; folder: string; tree: string | null };

/** `manifest`: the fields the marketplace adds to a plugin's own; null for a skill. */
export type Offer = { entry: CatalogueEntry; place: Place; manifest: Manifest | null };

/** Both by entry; a refusal is a sentence for the owner. */
export type Offers = { offers: Map<string, Offer>; refusals: Map<string, string> };

export type MarketplaceReading = { agents: Offers; skills: Offers };

/** `repository`: owner and name on GitHub; `id`: of the catalogues made from it. */
export type MarketplaceSource = { id: string; repository: string };

type Files = {
  /** Every path in the repository, itself as `""`. */
  entries: Map<string, TreeEntry>;
  /** Paths of files below `folder`, relative to it. */
  filesBelow(folder: string): string[];
  texts(paths: string[]): Promise<Map<string, string>>;
};
type Plugin = { name: string; fields: Manifest; place: Place };

/** Why a plugin cannot be offered; becomes a refusal, never leaves this module. */
class UnusablePlugin extends Error {}

export async function readMarketplace(source: MarketplaceSource, snapshot: Snapshot): Promise<MarketplaceReading> {
  const files = await repositoryFiles(snapshot);
  const refusals = new Map<string, string>();
  const plugins: Plugin[] = [];
  for (const fields of await pluginEntries(source, files)) {
    const name = String(fields.name);
    try {
      plugins.push({ name, fields, place: placeOf(fields.source, source, snapshot.commit, files) });
    } catch (error) {
      if (!(error instanceof UnusablePlugin)) throw error;
      refusals.set(name, `The plugin "${name}" cannot be used here: ${error.message}`);
    }
  }
  return {
    agents: await agentOffers(source, plugins, files, refusals),
    skills: await skillOffers(source, snapshot.commit, plugins, files),
  };
}

export function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** The plugin.json to deliver. `own`: the one in the plugin's folder, empty without one. */
export function mergedManifest(own: Manifest, added: Manifest): Manifest {
  const joined = CONTENT_FIELDS.filter((field) => field in own && field in added).map((field) => {
    return [field, [...listOf(added[field]), ...listOf(own[field])]];
  });
  return { ...own, ...added, ...Object.fromEntries(joined) };
}

// The marketplace file

async function pluginEntries({ repository }: MarketplaceSource, files: Files): Promise<Manifest[]> {
  const text = (await files.texts([MARKETPLACE_FILE])).get(MARKETPLACE_FILE);
  const marketplace = parsedJson(text);
  if (!isPlainObject(marketplace) || !Array.isArray(marketplace.plugins)) {
    throw new EngineError("unavailable", `${repository} holds no readable ${MARKETPLACE_FILE}`);
  }
  return marketplace.plugins.filter((plugin) => isPlainObject(plugin) && isFilledString(plugin.name));
}

function placeOf(written: unknown, source: MarketplaceSource, commit: string, files: Files): Place {
  if (typeof written === "string") {
    const folder = folderInside(written);
    const entry = files.entries.get(folder);
    if (entry?.mode !== FOLDER_MODE) throw new UnusablePlugin(`its repository has no folder "${written}"`);
    return { repository: githubAddress(source.repository), commit, folder, tree: entry.hash };
  }

  const { source: kind, url, sha, path = "" } = isPlainObject(written) ? written : {};
  if (kind === "command") throw new UnusablePlugin("it comes from a program on the owner's computer");
  if (kind !== "url" && kind !== "git-subdir") throw new UnusablePlugin("it names no source that can be read here");
  const [, owner, name] = (typeof url === "string" && GITHUB_REPOSITORY.exec(url)) || [];
  if (!owner || !name) throw new UnusablePlugin(`its address is no GitHub repository over https: ${url}`);
  if (typeof sha !== "string" || !COMMIT.test(sha)) throw new UnusablePlugin("its address names no fixed commit");
  return { repository: githubAddress(`${owner}/${name}`), commit: sha, folder: folderInside(path), tree: null };
}

/** `path` without `./` and closing slashes; `""` is the repository itself. */
function folderInside(path: unknown): string {
  const folder = typeof path === "string" ? normalize(path).replace(/\/+$/, "").replace(/^\.$/, "") : null;
  const isInside = folder !== null && !folder.startsWith("/") && folder.split("/")[0] !== "..";
  if (!isInside || /[\0\n]/.test(folder)) throw new UnusablePlugin(`its folder "${path}" is not in its repository`);
  return folder;
}

export function githubAddress(repository: string): string {
  return `https://github.com/${repository}`;
}

// Plugins

async function agentOffers(
  source: MarketplaceSource,
  plugins: Plugin[],
  files: Files,
  refusals: Map<string, string>,
): Promise<Offers> {
  const manifestPath = ({ place }: Plugin) => join(place.folder, PLUGIN_MANIFEST);
  const manifests = await files.texts(plugins.filter(isInMarketplaceRepository).map(manifestPath));

  const offers = new Map<string, Offer>();
  for (const plugin of plugins) {
    const { name, fields, place } = plugin;
    const isOwn = isInMarketplaceRepository(plugin);
    const parsedManifest = isOwn ? parsedJson(manifests.get(manifestPath(plugin))) : null;
    const ownManifest = isPlainObject(parsedManifest) ? parsedManifest : {};
    const addedFields = Object.entries(fields).filter(([field]) => !LISTING_FIELDS.includes(field));
    const added = Object.fromEntries(addedFields);
    const manifest = mergedManifest(ownManifest, added);
    if (isOwn && !hasUsableContent(manifest, files.filesBelow(place.folder))) {
      const reason = "it holds no agent, skill, command or MCP server";
      refusals.set(name, `The plugin "${name}" cannot be used here: ${reason}`);
      continue;
    }

    const content = place.tree ?? [place.commit, place.folder];
    const version = createHash("sha256").update(JSON.stringify([content, added])).digest("hex");
    const entry: CatalogueEntry = {
      kind: "agent",
      name: [fields.displayName, ownManifest.displayName].find(isFilledString) ?? name,
      description: isFilledString(manifest.description) ? manifest.description : "",
      origin: originOf(source, name, version, place),
      group: null,
      location: locationOf(place),
    };
    if (!offers.has(name)) offers.set(name, { entry, place, manifest: added });
  }
  return { offers, refusals };
}

function hasUsableContent(manifest: Manifest, files: string[]): boolean {
  const isNamed = CONTENT_FIELDS.some((field) => field in manifest);
  return isNamed || files.some((file) => Object.values(CONTENT_KINDS).some((place) => place.test(file)));
}

// Skills

/** The skills of the plugins that lie in the repository itself; one that several plugins name belongs to the first. */
async function skillOffers(
  source: MarketplaceSource,
  commit: string,
  plugins: Plugin[],
  files: Files,
): Promise<Offers> {
  const groups = new Map<string, string>();
  for (const { name, fields, place } of plugins.filter(isInMarketplaceRepository)) {
    for (const folder of skillFolders(fields.skills, place.folder, files)) {
      if (!groups.has(folder)) groups.set(folder, name);
    }
  }

  const texts = await files.texts([...groups.keys()].map((folder) => join(folder, SKILL_FILE)));
  const offers = new Map<string, Offer>();
  for (const [folder, group] of groups) {
    const tree = files.entries.get(folder)!.hash;
    const place = { repository: githubAddress(source.repository), commit, folder, tree };
    const { name, description } = frontmatterOf(texts.get(join(folder, SKILL_FILE)) ?? "");
    const entry: CatalogueEntry = {
      kind: "skill",
      name: isFilledString(name) ? name : basename(folder || source.repository),
      description: isFilledString(description) ? description : "",
      origin: originOf(source, folder || ".", tree, place),
      group,
      location: locationOf(place),
    };
    offers.set(folder || ".", { entry, place, manifest: null });
  }
  return { offers, refusals: new Map() };
}

/** Folders holding a SKILL.md: below those the entry names, else anywhere in the plugin. */
function skillFolders(named: unknown, pluginFolder: string, files: Files): string[] {
  const written = named === undefined ? ["."] : listOf(named).filter((path) => typeof path === "string");
  const searched = written.map((path) => join(pluginFolder, path)).map((path) => (path === "." ? "" : path));
  return searched.flatMap((folder) => {
    const skillFiles = files.filesBelow(folder).filter((file) => basename(file) === SKILL_FILE);
    return skillFiles.map((file) => join(folder, dirname(file))).map((path) => (path === "." ? "" : path));
  });
}

/** Unreadable frontmatter counts as none: the skill is then called like its folder, as in the library. */
function frontmatterOf(text: string): Record<string, unknown> {
  try {
    const fields: unknown = Bun.YAML.parse(FRONTMATTER.exec(text)?.[1] ?? "");
    return isPlainObject(fields) ? fields : {};
  } catch {
    return {};
  }
}

// What an entry says about its place

function isInMarketplaceRepository({ place }: Plugin): boolean {
  return place.tree !== null;
}

function originOf(source: MarketplaceSource, entry: string, version: string, place: Place): CatalogueEntry["origin"] {
  const { repository, commit, folder } = place;
  const page = `${repository}/tree/${commit}/${folder.split("/").map(encodeURIComponent).join("/")}`;
  return { catalogue: source.id, entry, version, label: source.repository, url: page };
}

/** GitHub does not tell upper from lower case in a repository's address. */
function locationOf({ repository, folder }: Place): string {
  return join(repository.toLowerCase().replace("https://", ""), folder);
}

// The repository's files

async function repositoryFiles({ gitDirectory, commit }: Snapshot): Promise<Files> {
  const listed = await listTree(gitDirectory, commit);
  const entries = new Map(listed.map((entry) => [entry.path, entry]));
  const filePaths = listed.filter(({ mode }) => mode !== FOLDER_MODE).map(({ path }) => path);
  return {
    entries,
    filesBelow(folder) {
      const start = folder === "" ? "" : `${folder}/`;
      return filePaths.filter((path) => path.startsWith(start)).map((path) => path.slice(start.length));
    },
    async texts(paths) {
      const existing = paths.filter((path) => entries.has(path));
      const texts = await readTexts(gitDirectory, existing.map((path) => entries.get(path)!.hash));
      return new Map(existing.map((path, position) => [path, texts[position]!]));
    },
  };
}

// Values

function listOf(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [value];
}

function isFilledString(value: unknown): value is string {
  return typeof value === "string" && value.trim() !== "";
}

/** undefined for a text that is absent or no JSON. */
function parsedJson(text: string | undefined): unknown {
  try {
    return text === undefined ? undefined : JSON.parse(text);
  } catch {
    return undefined;
  }
}
