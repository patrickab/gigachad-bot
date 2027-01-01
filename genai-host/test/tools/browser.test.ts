// The `browser` tool over a fake agent-browser: screenshots, the thread's own browser, its sessions and Chrome settings.
import { Glob } from "bun";
import { beforeEach, describe, expect, test } from "bun:test";
import type { Json, SessionId } from "harness-bridge";
import type { Tool, ToolContext, ToolResult } from "harness-bridge/tools";
import { existsSync } from "node:fs";
import { mkdir, readdir, symlink, writeFile } from "node:fs/promises";
import { hostname } from "node:os";
import { basename, dirname, join } from "node:path";
import { BackendError } from "../../src/tools/backend";
import { createBrowserTools } from "../../src/tools/browser";
import { temporaryFolder } from "../support/fixtures";
import { type AgentBrowser, type BrowserCommandOutput, createBrowserSessions, chromeSettings } from "../../src/tools/browserSessions";

const TEST_SESSION = "browser-test-session" as SessionId;

const SESSION_FLAG_COUNT = 6; // --session <name> --profile <directory> --screenshot-dir <directory>
const BUDGETS = { low: 150_000, medium: 400_000, high: 1_000_000 };
// `Bun.Image` takes encoded images only: captures are this one stretched to the wanted size.
const ONE_PIXEL_PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNoaGj4DwAFhAKAjM1mJgAAAABJRU5ErkJggg==",
  "base64",
);

/** Answers agent-browser's CLI; `restart()` acts as an idle shutdown: next start launches anew on another port. */
class FakeAgentBrowser {
  commands: string[][] = [];
  streamPort = 4001;
  isRunning = false;
  captureSize = { width: 1440, height: 900 };
  page = { viewportHeight: 900, scrollHeight: 900 };
  plainStdout = "ok";
  /** Commands that fail, by name. */
  failing = new Set<string>();
  /** The `--profile` directory of the last session command. */
  profileDirectory = "";
  private screenshotDirectory: string;
  private captureCount = 0;

  constructor(private readonly sharedDirectory: string) {
    this.screenshotDirectory = sharedDirectory;
  }

  restart(): void {
    this.isRunning = false;
    this.streamPort += 1;
  }

  run = async (args: string[]): Promise<BrowserCommandOutput> => {
    if (args[0] === "--version") return { stdout: "agent-browser 0.45.1\n", stderr: "", exitCode: 0 };
    if (args.join(" ") === "--json session list") return this.runningSessions();
    const command = args.slice(SESSION_FLAG_COUNT);
    const flagValue = (flag: string) => (args.includes(flag) ? args[args.indexOf(flag) + 1] : undefined);
    this.profileDirectory = flagValue("--profile")!;
    this.screenshotDirectory = flagValue("--screenshot-dir") ?? this.sharedDirectory;
    this.commands.push(command);
    if (this.failing.has(command[0])) return { stdout: "", stderr: `${command[0]} went wrong`, exitCode: 1 };
    if (command[0] === "close") return this.close();
    if (command[0] !== "--json") return { stdout: this.plainStdout, stderr: "", exitCode: 0 };
    return { stdout: JSON.stringify({ success: true, data: await this.jsonData(command.slice(1)), error: null }), stderr: "", exitCode: 0 };
  };

  private close(): BrowserCommandOutput {
    const stdout = this.isRunning ? "✓ Browser closed" : "No session running";
    this.isRunning = false;
    return { stdout, stderr: "", exitCode: 0 };
  }

  private runningSessions(): BrowserCommandOutput {
    const names = this.isRunning ? [basename(this.profileDirectory)] : [];
    return { stdout: JSON.stringify({ success: true, data: { sessions: names } }), stderr: "", exitCode: 0 };
  }

  private async jsonData([name, ...rest]: string[]): Promise<object> {
    if (name === "get") {
      const launched = !this.isRunning;
      this.isRunning = true;
      return { lifecycle: { launched }, url: "about:blank" };
    }
    if (name === "stream") return { enabled: true, port: this.streamPort };
    if (name === "eval") return { result: JSON.stringify([this.page.viewportHeight, this.page.scrollHeight]) };
    if (name === "screenshot") return { path: await this.writeCapture() };
    return { rest };
  }

  private async writeCapture(): Promise<string> {
    const { width, height } = this.captureSize;
    this.captureCount += 1;
    const path = join(this.screenshotDirectory, `capture-${this.captureCount}.png`);
    await new Bun.Image(ONE_PIXEL_PNG).resize(width, height).png().write(path);
    return path;
  }
}

const IDLE_RELEASE_MS = 10 * 60_000;
const SCARCE_RELEASE_MS = 5 * 60_000;

let directory: string;
let agentBrowser: FakeAgentBrowser;
let sessions: AgentBrowser;
let browserTool: Tool;
let nowMs: number;
let isScarce: boolean;
let openedPreviews: string[];
let previewError: string | null;
let previewNotice: string | null;
/** The bodies of the requests to open the preview; the backend that answers them is faked. */
let previewRequests: Json[];

/** The browsers as a freshly started genai-host has them. */
function startSessions(profileRoot: string): AgentBrowser {
  return createBrowserSessions({
    runner: agentBrowser.run,
    profileRoot: join(directory, profileRoot),
    idleReleaseMs: IDLE_RELEASE_MS,
    scarceReleaseMs: SCARCE_RELEASE_MS,
    isScarce: () => isScarce,
    now: () => nowMs,
  });
}

beforeEach(async () => {
  directory = temporaryFolder();
  agentBrowser = new FakeAgentBrowser(directory);
  nowMs = 0;
  sessions = startSessions("profiles");
  isScarce = false;
  openedPreviews = [];
  previewError = null;
  previewNotice = null;
  previewRequests = [];
  [browserTool] = createBrowserTools(sessions, async (_session, url, freshData) => {
    openedPreviews.push(url);
    previewRequests.push({ url, fresh_data: freshData });
    return { error: previewError, notice: previewNotice };
  });
});

async function callBrowser(input: { [key: string]: Json }): Promise<ToolResult> {
  const context: ToolContext = { session: TEST_SESSION, role: "coding", signal: new AbortController().signal };
  return browserTool.call(input, context);
}

/** The size of the one JPEG the result carries. */
async function deliveredSize(result: ToolResult): Promise<{ width: number; height: number }> {
  expect(result.images?.map((image) => image.mimeType)).toEqual(["image/jpeg"]);
  const { width, height } = await new Bun.Image(Buffer.from(result.images![0].data, "base64")).metadata();
  return { width, height };
}

const ranCommandNames = () => agentBrowser.commands.map((command) => command.filter((arg) => arg !== "--json")[0]);

describe("screenshot pixel budget", () => {
  test.each([
    ["viewport", "low", "screenshot", { width: 720, height: 450 }],
    ["viewport", "medium", "screenshot", { width: 960, height: 600 }],
    ["viewport", "high", "screenshot", { width: 1440, height: 900 }],
    ["element crop", "medium", "screenshot #chart", { width: 400, height: 1200 }],
  ] as const)("%s at %s: within the level's budget, aspect kept", async (_kind, level, command, captureSize) => {
    agentBrowser.captureSize = captureSize;
    const result = await callBrowser({ command, level });
    const size = await deliveredSize(result);

    const pixels = size.width * size.height;
    expect(result.isError).toBe(false);
    expect(result.text).toContain(`${size.width}x${size.height}`);
    expect(pixels).toBeLessThanOrEqual(BUDGETS[level]);
    expect(pixels).toBeGreaterThan(BUDGETS[level] * 0.99);
    expect(size.width / size.height).toBeCloseTo(captureSize.width / captureSize.height, 2);
  });

  test("a capture below the budget is never upscaled", async () => {
    agentBrowser.captureSize = { width: 300, height: 200 };
    const result = await callBrowser({ command: "screenshot", level: "high" });
    expect(await deliveredSize(result)).toEqual({ width: 300, height: 200 });
  });
});

describe("full-page screenshots", () => {
  test("taller than 2 viewports: refused above low without capturing", async () => {
    agentBrowser.page = { viewportHeight: 900, scrollHeight: 2_000 };
    const result = await callBrowser({ command: "screenshot --full", level: "medium" });
    expect(result.isError).toBe(true);
    expect(ranCommandNames()).not.toContain("screenshot");
  });

  test("taller than 2 viewports: captured at low", async () => {
    agentBrowser.page = { viewportHeight: 900, scrollHeight: 2_000 };
    agentBrowser.captureSize = { width: 144, height: 200 };
    const result = await callBrowser({ command: "screenshot --full", level: "low" });
    expect(result.isError).toBe(false);
    expect(ranCommandNames()).toContain("screenshot");
  });
});

describe("a command that would leave the thread's browser", () => {
  test.each([
    "open example.com --session other",
    "open example.com --session=other",
    "open example.com '--session' other",
    "open example.com --session-name other",
    "open example.com --namespace other",
    "open example.com --profile Default",
    "open example.com --profile=/home/user/chrome",
    "open example.com --state auth.json",
    "open example.com --restore other",
    "open example.com --config other.json",
    "open example.com --cdp 9222",
    "open example.com --auto-connect",
    "open example.com --provider browserbase",
    "open example.com -p browserbase",
    "agent-browser --session other open example.com",
    "screenshot --session other",
    "close --all",
    "connect 9222",
    "--debug connect 9222",
    "--color-scheme dark connect 9222",
  ])("is refused before agent-browser starts: %s", async (command) => {
    const result = await callBrowser({ command });
    expect(result.isError).toBe(true);
    expect(agentBrowser.commands).toEqual([]);
  });

  test("text after `--` that looks like a flag is passed on", async () => {
    const result = await callBrowser({ command: "fill @e1 -- --session" });
    expect(result.isError).toBe(false);
    expect(agentBrowser.commands).toContainEqual(["fill", "@e1", "--", "--session"]);
  });
});

describe("how a command reaches agent-browser", () => {
  test.each<[string, string[]]>([
    [`click [aria-label='Open memory']`, ["click", "[aria-label='Open memory']"]],
    [`click button[title="a b"] --new-tab`, ["click", 'button[title="a b"]', "--new-tab"]],
    [`click xpath=//a[contains(text(),'it]')]`, ["click", "xpath=//a[contains(text(),'it]')]"]],
    [`click "div[data-x='1'] > span"`, ["click", "div[data-x='1'] > span"]],
    [`fill @e1 "say \\"hi\\" in C:\\new"`, ["fill", "@e1", 'say "hi" in C:\\new']],
    [`type @e1 [open 'quote' inside`, ["type", "@e1", "[open", "quote", "inside"]],
    [`eval document.querySelector("a").href`, ["eval", 'document.querySelector("a").href']],
    [`eval "'a1'.match(/\\d/)"`, ["eval", "'a1'.match(/\\d/)"]],
    [`eval "a" + "b"`, ["eval", '"a" + "b"']],
    [`eval 'x.replace(/"/g, "")'`, ["eval", 'x.replace(/"/g, "")']],
    ["eval (() => { // first\n  return 1 })()", ["eval", "(() => { // first\n  return 1 })()"]],
    [`eval -b "ZG9jdW1lbnQ="`, ["eval", "-b", "ZG9jdW1lbnQ="]],
    [`eval  -b "ZG9jdW1lbnQ="`, ["eval", "-b", "ZG9jdW1lbnQ="]],
  ])("%s", async (command, argv) => {
    const result = await callBrowser({ command });
    expect(result.isError).toBe(false);
    expect(agentBrowser.commands).toContainEqual(argv);
  });

  test("a refused flag after a selector is still refused", async () => {
    const result = await callBrowser({ command: "click [data-x='1'] --session other" });
    expect(result.isError).toBe(true);
    expect(agentBrowser.commands).toEqual([]);
  });
});

describe("while a human holds control", () => {
  beforeEach(() => sessions.takeControl(TEST_SESSION, "panel-socket"));

  test("an action command is refused and never reaches agent-browser", async () => {
    const result = await callBrowser({ command: "click @e1" });
    expect(result.isError).toBe(true);
    expect(ranCommandNames()).not.toContain("click");
  });

  test.each([
    ["snapshot", ["snapshot", "-i", "-c"]],
    ["get text @e1", ["get", "text", "@e1"]],
  ])("read-only %s runs", async (command, expectedArgs) => {
    const result = await callBrowser({ command });
    expect(result.isError).toBe(false);
    expect(agentBrowser.commands).toContainEqual(expectedArgs);
  });

  test("releasing gives action commands back to the agent", async () => {
    sessions.releaseControl(TEST_SESSION, "panel-socket");
    const result = await callBrowser({ command: "click @e1" });
    expect(result.isError).toBe(false);
    expect(sessions.control(TEST_SESSION)).toEqual({ holder: "agent", isAgentActing: false, lastAgentActionAt: expect.any(String) });
  });
});

test("screenshots lie in the session's profile and are gone once the session is closed", async () => {
  const captures = () => Array.from(new Glob("**/*.png").scanSync({ cwd: directory, absolute: true, dot: true }));
  await callBrowser({ command: "screenshot" });
  expect(captures().map(dirname)).toEqual([join(agentBrowser.profileDirectory, "screenshots")]);

  await sessions.close(TEST_SESSION);
  expect(captures()).toEqual([]);
});

describe("a deleted thread", () => {
  const profileRootEntries = () => readdir(join(directory, "profiles"));

  async function startBrowser(): Promise<void> {
    await callBrowser({ command: "open example.com" });
    await mkdir(agentBrowser.profileDirectory, { recursive: true });
  }

  test.each([
    ["the same genai-host", () => sessions],
    ["a restarted genai-host", () => startSessions("profiles")],
  ])("whose browser fails to close keeps its profile until an idle pass of %s removes both", async (_name, laterSessions) => {
    await startBrowser();
    agentBrowser.failing.add("close");
    await expect(sessions.close(TEST_SESSION)).rejects.toThrow("close went wrong");
    const later = laterSessions();
    await expect(later.releaseIdle()).rejects.toThrow("close went wrong");
    expect(existsSync(agentBrowser.profileDirectory)).toBe(true);

    agentBrowser.failing.clear();
    expect(await later.releaseIdle()).toEqual([basename(agentBrowser.profileDirectory)]);
    expect(agentBrowser.isRunning).toBe(false);
    expect(await profileRootEntries()).toEqual([]);
    expect(await later.releaseIdle()).toEqual([]);
  });

  test("without a running browser is removed at once", async () => {
    await startBrowser();
    agentBrowser.restart();
    await sessions.close(TEST_SESSION);
    expect(await profileRootEntries()).toEqual([]);
  });

  test("whose Chrome outlived agent-browser is removed once that Chrome ended", async () => {
    await startBrowser();
    agentBrowser.restart();
    const profile = agentBrowser.profileDirectory;
    const chrome = Bun.spawn([process.execPath, "-e", "setInterval(() => {}, 1000)", `--user-data-dir=${profile}`]);
    try {
      await symlink(`${hostname()}-${chrome.pid}`, join(profile, "SingletonLock"));
      await expect(sessions.close(TEST_SESSION)).rejects.toThrow();
      expect(existsSync(profile)).toBe(true);

      await chrome.exited;
      await sessions.releaseIdle();
      expect(await profileRootEntries()).toEqual([]);
    } finally {
      chrome.kill("SIGKILL");
    }
  });
});

test("the stream port is read anew after agent-browser restarted", async () => {
  expect(await sessions.streamPort(TEST_SESSION)).toBe(4001);
  agentBrowser.restart();
  expect(await sessions.streamPort(TEST_SESSION)).toBe(4002);
});

test("watching starts no browser: neither its stream port nor its viewport", async () => {
  expect(await sessions.runningStreamPort(TEST_SESSION)).toBeUndefined();
  await sessions.setViewport(TEST_SESSION, 960, 1704);
  expect(agentBrowser.isRunning).toBe(false);

  await callBrowser({ command: "open example.com" });
  expect(agentBrowser.commands).toContainEqual(["--json", "set", "viewport", "960", "1704"]);
  expect(await sessions.runningStreamPort(TEST_SESSION)).toBe(4001);
});

describe("opening an address", () => {
  test.each([
    ["open http://127.0.0.1:8150/app", ["http://127.0.0.1:8150/app"]],
    ["goto localhost:8150", ["http://localhost:8150"]],
    ["tab new http://127.0.0.1:8150", ["http://127.0.0.1:8150"]],
    ["open https://example.com/?next=http://127.0.0.1:8150", []],
    ["fill @e1 http://127.0.0.1:8150", []],
  ])("%s starts the preview at %p", async (command, urls) => {
    expect((await callBrowser({ command })).isError).toBe(false);
    expect(openedPreviews).toEqual(urls);
  });

  test("a preview that does not start fails the command with the reason", async () => {
    previewError = "npm ERR! missing script";
    const result = await callBrowser({ command: "open http://127.0.0.1:8150" });
    expect(result).toMatchObject({ isError: true, text: expect.stringContaining("npm ERR! missing script") });
    expect(ranCommandNames()).not.toContain("open");
  });
});

describe("--fresh-data", () => {
  const PREVIEW_URL = "http://127.0.0.1:8150";

  test.each([`open ${PREVIEW_URL} --fresh-data`, `goto --fresh-data ${PREVIEW_URL}`])(
    "is sent to the backend as fresh_data and kept from agent-browser: %s",
    async (command) => {
      expect((await callBrowser({ command })).isError).toBe(false);
      expect(previewRequests).toEqual([{ url: PREVIEW_URL, fresh_data: true }]);
      expect(agentBrowser.commands).toContainEqual([command.split(" ")[0], PREVIEW_URL]);
    },
  );

  test.each(["open https://example.com --fresh-data", "click @e1 --fresh-data", "screenshot --fresh-data"])(
    "fails a command that opens no local address: %s",
    async (command) => {
      const result = await callBrowser({ command });
      expect(result).toMatchObject({ isError: true, text: expect.stringContaining("session's app preview") });
      expect(previewRequests).toEqual([]);
      expect(agentBrowser.commands).toEqual([]);
    },
  );

  test("fails where the backend refuses the request, which a plain open ignores", async () => {
    [browserTool] = createBrowserTools(sessions, async () => {
      throw new BackendError(404, "no workspace");
    });
    expect((await callBrowser({ command: `open ${PREVIEW_URL}` })).isError).toBe(false);
    const result = await callBrowser({ command: `open ${PREVIEW_URL} --fresh-data` });
    expect(result).toMatchObject({ isError: true, text: expect.stringContaining("session's app preview") });
    expect(ranCommandNames().filter((name) => name === "open")).toHaveLength(1);
  });

  test("replaces no data while the user holds control", async () => {
    sessions.takeControl(TEST_SESSION, "panel-socket");
    expect((await callBrowser({ command: `open ${PREVIEW_URL} --fresh-data` })).isError).toBe(true);
    expect(previewRequests).toEqual([]);
  });
});

test("a preview's notice appears in the output once per session and text, a changed one again", async () => {
  const open = async (session = TEST_SESSION) => {
    const context: ToolContext = { session, role: "coding", signal: new AbortController().signal };
    return (await browserTool.call({ command: "open localhost:8150" }, context)).text;
  };
  previewNotice = "data replaced on Monday";
  expect(await open()).toContain(previewNotice);
  expect(await open()).not.toContain(previewNotice);
  expect(await open("other-session" as SessionId)).toContain(previewNotice);

  previewNotice = "data replaced on Tuesday";
  expect(await open()).toContain(previewNotice);
});

test("a viewport asked for while the browser starts survives the start", async () => {
  await Promise.all([sessions.streamPort(TEST_SESSION), sessions.setViewport(TEST_SESSION, 960, 1704)]);
  const viewportCommands = agentBrowser.commands.filter((command) => command.includes("viewport"));
  expect(viewportCommands.at(-1)).toEqual(["--json", "set", "viewport", "960", "1704"]);
  expect(viewportCommands).not.toContainEqual(["--json", "set", "viewport", "1440", "900"]);
});

test("truncated output is retrievable in full by its id", async () => {
  agentBrowser.plainStdout = "x".repeat(20_000);
  const truncated = await callBrowser({ command: "eval document.body.innerHTML" });
  const id = /output="([^"]+)"/.exec(truncated.text)?.[1];
  expect(truncated.text.length).toBeLessThan(20_000);
  expect(id).toBeDefined();

  const full = await callBrowser({ output: id! });
  expect(full.text).toBe(agentBrowser.plainStdout);
});

describe("idle release", () => {
  test("a browser nobody used or watched for the idle window is closed, its profile kept", async () => {
    await callBrowser({ command: "open example.com" });
    await mkdir(agentBrowser.profileDirectory, { recursive: true });
    nowMs = IDLE_RELEASE_MS - 1;
    expect(await sessions.releaseIdle()).toEqual([]);

    nowMs = IDLE_RELEASE_MS;
    expect(await sessions.releaseIdle()).toEqual([basename(agentBrowser.profileDirectory)]);
    expect(agentBrowser.isRunning).toBe(false);
    expect(existsSync(agentBrowser.profileDirectory)).toBe(true);
    expect(agentBrowser.commands.at(-1)).toEqual(["close"]);
    expect(await sessions.releaseIdle()).toEqual([]);
  });

  test("an open Browser panel keeps the browser until it closes and the idle window passed", async () => {
    await sessions.streamPort(TEST_SESSION);
    sessions.viewerOpened(TEST_SESSION);
    nowMs = 2 * IDLE_RELEASE_MS;
    expect(await sessions.releaseIdle()).toEqual([]);

    sessions.viewerClosed(TEST_SESSION);
    expect(await sessions.releaseIdle()).toEqual([]);
    nowMs = 3 * IDLE_RELEASE_MS;
    expect(await sessions.releaseIdle()).toEqual([basename(agentBrowser.profileDirectory)]);
  });

  test("a browser kept open for a pending call stays, also while the machine is scarce", async () => {
    await callBrowser({ command: "open example.com" });
    await mkdir(agentBrowser.profileDirectory, { recursive: true });
    const letGo = sessions.keepOpen(TEST_SESSION);
    isScarce = true;
    nowMs = 2 * IDLE_RELEASE_MS;
    expect(await sessions.releaseIdle()).toEqual([]);

    letGo();
    expect(await sessions.releaseIdle()).toEqual([]);
    nowMs += SCARCE_RELEASE_MS;
    expect(await sessions.releaseIdle()).toEqual([basename(agentBrowser.profileDirectory)]);
  });

  test("while the machine is scarce 5 unused minutes are enough, watched or not", async () => {
    await callBrowser({ command: "open example.com" });
    sessions.viewerOpened(TEST_SESSION);
    isScarce = true;
    nowMs = SCARCE_RELEASE_MS - 1;
    expect(await sessions.releaseIdle()).toEqual([]);

    nowMs = SCARCE_RELEASE_MS;
    sessions.takeControl(TEST_SESSION, "panel-socket");
    expect(await sessions.releaseIdle()).toEqual([]);
    sessions.releaseControl(TEST_SESSION, "panel-socket");
    expect(await sessions.releaseIdle()).toEqual([basename(agentBrowser.profileDirectory)]);
  });

  test("an idle browser that failed to close is closed by the next pass", async () => {
    await callBrowser({ command: "open example.com" });
    nowMs = IDLE_RELEASE_MS;
    agentBrowser.failing.add("close");
    await expect(sessions.releaseIdle()).rejects.toThrow("close went wrong");

    agentBrowser.failing.clear();
    await sessions.releaseIdle();
    expect(agentBrowser.isRunning).toBe(false);
  });

  test("the next command after a release starts the browser again", async () => {
    await callBrowser({ command: "open example.com" });
    nowMs = IDLE_RELEASE_MS;
    await sessions.releaseIdle();

    await callBrowser({ command: "open example.com" });
    expect(agentBrowser.isRunning).toBe(true);
  });

  test("a browser left running by an earlier genai-host is closed after the idle window", async () => {
    await callBrowser({ command: "open example.com" });
    await mkdir(agentBrowser.profileDirectory, { recursive: true });
    const restarted = startSessions("profiles");
    await restarted.releaseIdle();
    expect(agentBrowser.isRunning).toBe(true);

    nowMs = IDLE_RELEASE_MS;
    await restarted.releaseIdle();
    expect(agentBrowser.isRunning).toBe(false);
  });

  test("a browser of another genai-host, its profile elsewhere, is left alone", async () => {
    await callBrowser({ command: "open example.com" });
    await mkdir(agentBrowser.profileDirectory, { recursive: true });
    const otherHost = startSessions("other-profiles");
    await otherHost.releaseIdle();
    nowMs = IDLE_RELEASE_MS;
    await otherHost.releaseIdle();
    expect(agentBrowser.isRunning).toBe(true);
  });

  test("releaseAll closes a watched browser and one of an earlier genai-host, never one of another genai-host", async () => {
    await callBrowser({ command: "open example.com" });
    await mkdir(agentBrowser.profileDirectory, { recursive: true });
    await startSessions("other-profiles").releaseAll();
    expect(agentBrowser.isRunning).toBe(true);

    sessions.viewerOpened(TEST_SESSION);
    await sessions.releaseAll();
    expect(agentBrowser.isRunning).toBe(false);

    await callBrowser({ command: "open example.com" });
    await startSessions("profiles").releaseAll();
    expect(agentBrowser.isRunning).toBe(false);
    expect(existsSync(agentBrowser.profileDirectory)).toBe(true);
  });
});

describe("Chrome settings", () => {
  let devices: string;
  beforeEach(() => {
    devices = temporaryFolder();
  });

  test("Chrome always asks pages for reduced motion", async () => {
    expect(chromeSettings(devices).AGENT_BROWSER_ARGS).toContain("--force-prefers-reduced-motion");
    expect(chromeSettings(join(devices, "missing")).AGENT_BROWSER_ARGS).toContain("--force-prefers-reduced-motion");
  });

  test("Chrome gets GPU arguments where a render device can be opened", async () => {
    await writeFile(join(devices, "renderD128"), "");
    expect(chromeSettings(devices).AGENT_BROWSER_ARGS).toContain("--use-angle=gl-egl");
  });

  test("Chrome keeps its CPU defaults without a render device", async () => {
    await writeFile(join(devices, "card0"), "");
    expect(chromeSettings(devices).AGENT_BROWSER_ARGS).not.toContain("--use-angle=gl-egl");
    expect(chromeSettings(join(devices, "missing")).AGENT_BROWSER_ARGS).not.toContain("--use-angle=gl-egl");
  });
});

describe("a command that failed", () => {
  test("on an element answers with the page as it is now", async () => {
    agentBrowser.failing.add("click");
    agentBrowser.plainStdout = '- button "Save" [ref=e1]';
    const result = await callBrowser({ command: "click text=Store" });
    expect(result.isError).toBe(true);
    expect(result.text).toContain("click went wrong");
    expect(result.text).toContain('- button "Save" [ref=e1]');
  });

  test("on an unreadable page keeps its own error", async () => {
    agentBrowser.failing = new Set(["click", "snapshot"]);
    const result = await callBrowser({ command: "click text=Store" });
    expect(result.text).toBe("click text=Store failed (exit 1): click went wrong");
  });

  test("without an element shows no page", async () => {
    agentBrowser.failing.add("eval");
    await callBrowser({ command: "eval nope()" });
    expect(ranCommandNames()).not.toContain("snapshot");
  });
});
