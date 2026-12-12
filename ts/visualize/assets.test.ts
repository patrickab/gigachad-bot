/** Tests of loadViewerAssets: the client is one classic script, vendor/ is complete, and the pages name only local files. */
import { describe, expect, test } from "bun:test";
import { loadViewerAssets } from "./assets.ts";
import { CONTENT_SECURITY_POLICY } from "./page.ts";

const assets = await loadViewerAssets();

const LIBRARIES = ["force-graph.min.js", "marked.min.js", "purify.min.js"];
const LICENCE_PREFIXES = ["LICENSE.force-graph", "LICENSE.marked", "LICENSE.dompurify", "LICENSE.openwiki"];
const REMOTE_URL = /https?:|(["'(=\s])\/\//i;

/** Every src and href value of `page`. */
function pageUrls(page: string): string[] {
  return [...page.matchAll(/\b(?:src|href)="([^"]*)"/g)].map((match) => match[1]!);
}

function localUrls(isStaticCopy: boolean): Set<string> {
  const vendorUrls = Object.keys(assets.vendor).map((name) => `./vendor/${name}`);
  const staticOnlyUrls = isStaticCopy ? ["./graph.js"] : [];
  return new Set(["./client.js", "./styles.css", ...vendorUrls, ...staticOnlyUrls]);
}

test("the client is one classic script: it parses as a script, so it holds no import or export statement", () => {
  expect(() => new Function(assets.clientJs)).not.toThrow();
  expect(assets.clientJs).toContain("REPO_MAP_STATIC");
});

test("vendor holds the three libraries and a licence text per library plus OpenWiki's", () => {
  const vendorNames = Object.keys(assets.vendor);
  expect(vendorNames).toEqual(expect.arrayContaining(LIBRARIES));
  for (const prefix of LICENCE_PREFIXES) expect(vendorNames.some((name) => name.startsWith(prefix))).toBe(true);
  for (const library of LIBRARIES) expect(assets.vendor[library]!.length).toBeGreaterThan(0);
});

describe.each([
  { name: "served page", page: assets.page, isStaticCopy: false },
  { name: "static page", page: assets.staticPage, isStaticCopy: true },
])("the $name", ({ page, isStaticCopy }) => {
  test("names only files of the fixed layout", () => {
    const urls = pageUrls(page);
    expect(urls.length).toBeGreaterThan(0);
    const allowed = localUrls(isStaticCopy);
    for (const url of urls) expect(allowed.has(url)).toBe(true);
    expect(urls.includes("./graph.js")).toBe(isStaticCopy);
  });

  test("holds no http(s) or protocol-relative URL", () => {
    expect(page).not.toMatch(REMOTE_URL);
  });
});

test("the stylesheet holds no http(s) or protocol-relative URL", () => {
  expect(assets.stylesCss).not.toMatch(REMOTE_URL);
});

test("the policy names no remote origin", () => {
  const sources = CONTENT_SECURITY_POLICY.split(";").flatMap((directive) => directive.trim().split(/\s+/).slice(1));
  const localSources = new Set(["'none'", "'self'", "'unsafe-inline'", "file:", "data:"]);
  for (const source of sources) expect(localSources.has(source)).toBe(true);
});
