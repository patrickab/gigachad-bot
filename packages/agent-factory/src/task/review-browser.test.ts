import { afterAll, beforeEach, describe, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { CommandOptions, CommandResult } from "../base/run.ts";
import { BROWSER_COMMANDS, runReviewBrowser, type BrowserCall, type BrowserInput } from "./review-browser.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";

const PREVIEW_URL = "http://127.0.0.1:5173/app/";
const SESSION = "review-task1-2";
const screenshots = mkdtempSync(join(tmpdir(), "review-screenshots-"));
const host = mkdtempSync(join(tmpdir(), "review-host-"));
const { PATH: savedPath, XDG_RUNTIME_DIR: savedRuntimeDirectory } = process.env;
// Without a user manager: no test reaches the one of the machine it runs on.
beforeEach(() => {
  delete process.env.XDG_RUNTIME_DIR;
});
afterAll(() => {
  process.env.PATH = savedPath;
  if (savedRuntimeDirectory !== undefined) process.env.XDG_RUNTIME_DIR = savedRuntimeDirectory;
  for (const dir of [screenshots, host]) rmSync(dir, { recursive: true, force: true });
});

const commandResult = (exitCode: number, output: string): CommandResult => ({ exitCode, killed: false, timedOut: false, durationMs: 1, stdout: "", stdoutTruncated: false, output });

/**
 * A faked agent-browser: records each argv with its added environment, writes the file of a screenshot (holding its
 * path) and answers success, or a failure for the commands `isFailing` names.
 */
function fakeAgentBrowser(isFailing: (argv: string[]) => boolean = () => false) {
  const runs: string[][] = [];
  const environments: CommandOptions["env"][] = [];
  const exec = async (argv: string[], options: CommandOptions): Promise<CommandResult> => {
    runs.push(argv);
    environments.push(options.env);
    if (isFailing(argv)) return commandResult(1, "Element not found");
    const path = argv.at(-1)!;
    if (path.endsWith(".jpg")) writeFileSync(path, path);
    return commandResult(0, "ok");
  };
  return { runs, environments, exec };
}

const imagePaths = (images: { data: string }[] = []) => images.map(({ data }) => Buffer.from(data, "base64").toString());

function reviewValues(previewUrl: string | undefined) {
  const values: Record<string, string | undefined> = {
    [AGENT_VALUE.reviewPreviewUrl]: previewUrl,
    [AGENT_VALUE.reviewBrowserSession]: SESSION,
    [AGENT_VALUE.reviewScreenshots]: screenshots,
  };
  return (name: string) => values[name];
}

const flagValue = (argv: string[], flag: string) => argv[argv.indexOf(flag) + 1];

/** What the commands that refuse a call without arguments are called with. */
const REQUIRED_ARGS: Partial<Record<BrowserCall["command"], string[]>> = {
  drag: ["@e1", "@e2"],
  viewport: ["390", "844"],
  keyboard: ["hello"],
};

describe("runReviewBrowser", () => {
  test.each<[string, BrowserCall]>([
    ["another origin", { command: "open", args: ["https://example.com/"] }],
    ["another port of the preview host", { command: "open", args: ["http://127.0.0.1:9999/"] }],
    ["a protocol-relative URL", { command: "open", args: ["//example.com/x"] }],
    ["a global flag", { command: "snapshot", args: ["--session", "other"] }],
  ])("refuses %s before agent-browser runs", async (_case, call) => {
    const { runs, exec } = fakeAgentBrowser();
    await expect(runReviewBrowser(call, reviewValues(PREVIEW_URL), exec, process.cwd())).rejects.toThrow();
    expect(runs).toEqual([]);
  });

  // `constructor` and `toString` are found on every object: a lookup by plain property access would let them pass.
  test.each(["eval", "cookies", "close", "", "constructor", "toString", "__proto__"])("refuses the command %p outside its list before agent-browser runs", async (command) => {
    const { runs, exec } = fakeAgentBrowser();
    const call = { command } as unknown as BrowserCall;
    await expect(runReviewBrowser(call, reviewValues(PREVIEW_URL), exec, process.cwd())).rejects.toMatchObject({ code: "refused" });
    expect(runs).toEqual([]);
  });

  test("refuses every call without a preview URL value", async () => {
    const { runs, exec } = fakeAgentBrowser();
    await expect(runReviewBrowser({ command: "snapshot" }, reviewValues(undefined), exec, process.cwd())).rejects.toThrow();
    expect(runs).toEqual([]);
  });

  test("a click that finds nothing answers with the page as it is now", async () => {
    const exec = async (argv: string[], _options: CommandOptions): Promise<CommandResult> => {
      const isSnapshot = argv.includes("snapshot");
      return { exitCode: isSnapshot ? 0 : 1, killed: false, timedOut: false, durationMs: 1, stdout: "", stdoutTruncated: false, output: isSnapshot ? '- button "Save" [ref=e1]' : "Element not found" };
    };
    const { text, isError } = await runReviewBrowser({ command: "click", args: ["text=Store"] }, reviewValues(PREVIEW_URL), exec, process.cwd());
    expect(isError).toBe(true);
    expect(text).toContain("Element not found");
    expect(text).toContain('- button "Save" [ref=e1]');
  });

  test("resolves an opened path against the preview URL", async () => {
    const { runs, exec } = fakeAgentBrowser();
    await runReviewBrowser({ command: "open", args: ["settings?tab=2"] }, reviewValues(PREVIEW_URL), exec, process.cwd());
    expect(runs[0]).toContain("http://127.0.0.1:5173/app/settings?tab=2");
  });

  test.each<[BrowserCall, string[]]>([
    [{ command: "drag", args: ["@e1", "#done"] }, ["drag", "@e1", "#done"]],
    [{ command: "viewport", args: ["390", "844"] }, ["set", "viewport", "390", "844"]],
    [{ command: "keyboard", args: ["ihello world"] }, ["keyboard", "type", "ihello world"]],
  ])("$command reaches agent-browser in its own form", async (call, expected) => {
    const { runs, exec } = fakeAgentBrowser();
    await runReviewBrowser(call, reviewValues(PREVIEW_URL), exec, process.cwd());
    expect(runs[0].slice(-expected.length)).toEqual(expected);
  });

  test.each<[string, BrowserCall]>([
    ["a drag without a target", { command: "drag", args: ["@e1"] }],
    ["a viewport without a height", { command: "viewport", args: ["390"] }],
    ["a fractional viewport width", { command: "viewport", args: ["390.5", "844"] }],
    ["a viewport width of zero", { command: "viewport", args: ["0", "844"] }],
    ["a viewport size with a unit", { command: "viewport", args: ["390px", "844"] }],
    ["keyboard without a text", { command: "keyboard" }],
    ["keyboard with a second argument", { command: "keyboard", args: ["hello", "world"] }],
    ["an option of drag", { command: "drag", args: ["@e1", "--session"] }],
    ["an option of viewport", { command: "viewport", args: ["390", "-1"] }],
    ["an option of keyboard", { command: "keyboard", args: ["--cdp=9222"] }],
  ])("refuses %s before agent-browser runs", async (_case, call) => {
    const { runs, exec } = fakeAgentBrowser();
    await expect(runReviewBrowser(call, reviewValues(PREVIEW_URL), exec, process.cwd())).rejects.toMatchObject({ code: "refused" });
    expect(runs).toEqual([]);
  });

  test("several commands run in order and stop at the first failure", async () => {
    const { runs, exec } = fakeAgentBrowser((argv) => argv.includes("click"));
    const commands: BrowserCall[] = [{ command: "open" }, { command: "console" }, { command: "click", args: ["@e9"] }, { command: "errors" }];
    const { text, isError } = await runReviewBrowser({ commands }, reviewValues(PREVIEW_URL), exec, process.cwd());
    expect(isError).toBe(true);
    // The last run reads the page after the failure.
    expect(runs.map((argv) => argv.find((arg) => ["open", "console", "click", "errors", "snapshot"].includes(arg)))).toEqual(["open", "console", "click", "snapshot"]);
    for (const expected of ["$ open\nok", "$ console\nok", "$ click @e9\nElement not found", "command 3 of 4", "did not run"]) expect(text).toContain(expected);
  });

  test.each<[string, BrowserCall]>([
    ["another origin", { command: "open", args: ["https://example.com/"] }],
    ["a global flag", { command: "snapshot", args: ["--session", "other"] }],
    ["a command outside the list", { command: "eval" } as unknown as BrowserCall],
  ])("a list with %s runs nothing and names that command", async (_case, refusedCall) => {
    const { runs, exec } = fakeAgentBrowser();
    const commands: BrowserCall[] = [{ command: "open" }, refusedCall];
    await expect(runReviewBrowser({ commands }, reviewValues(PREVIEW_URL), exec, process.cwd())).rejects.toThrow("command 2 of 2");
    expect(runs).toEqual([]);
  });

  test.each<[string, BrowserInput]>([
    ["neither a command nor a list", {}],
    ["both a command and a list", { command: "errors", commands: [{ command: "errors" }] }],
    ["an empty list", { commands: [] }],
  ])("refuses %s", async (_case, input) => {
    const { runs, exec } = fakeAgentBrowser();
    await expect(runReviewBrowser(input, reviewValues(PREVIEW_URL), exec, process.cwd())).rejects.toMatchObject({ code: "refused" });
    expect(runs).toEqual([]);
  });

  test.each([false, true])("two screenshots come back as two images with their paths (a later command fails: %p)", async (isLaterFailing) => {
    const { exec } = fakeAgentBrowser((argv) => isLaterFailing && argv.includes("click"));
    const commands: BrowserCall[] = [{ command: "screenshot" }, { command: "screenshot", args: ["--full"] }, { command: "click", args: ["@e1"] }];
    const { text, isError, images } = await runReviewBrowser({ commands }, reviewValues(PREVIEW_URL), exec, process.cwd());
    expect(isError).toBe(isLaterFailing);
    const paths = imagePaths(images);
    expect(new Set(paths).size).toBe(2);
    for (const path of paths) expect(text).toContain(`Screenshot: ${path}`);
  });

  test("an unreadable screenshot fails its own command and keeps the earlier results", async () => {
    const { exec } = fakeAgentBrowser();
    // Exits 0 without writing the file
    const losingExec = async (argv: string[], options: CommandOptions) => (argv.at(-1)!.endsWith(".jpg") && argv.includes("--full") ? commandResult(0, "ok") : exec(argv, options));
    const commands: BrowserCall[] = [{ command: "screenshot" }, { command: "screenshot", args: ["--full"] }];
    const { text, isError, images } = await runReviewBrowser({ commands }, reviewValues(PREVIEW_URL), losingExec, process.cwd());
    expect(isError).toBe(true);
    expect(images).toHaveLength(1);
    expect(text).toContain("Failed: command 2 of 2");
  });

  test("an abort during a command starts no further one", async () => {
    const abort = new AbortController();
    const { runs, exec } = fakeAgentBrowser();
    const abortingExec = (argv: string[], options: CommandOptions) => {
      abort.abort();
      return exec(argv, options);
    };
    const commands: BrowserCall[] = [{ command: "open" }, { command: "errors" }];
    await runReviewBrowser({ commands }, reviewValues(PREVIEW_URL), abortingExec, process.cwd(), abort.signal);
    expect(runs).toHaveLength(1);
  });

  test("a call reaches agent-browser through the browser scope", async () => {
    const systemdRun = join(host, "systemd-run");
    writeFileSync(systemdRun, "#!/bin/sh\n", { mode: 0o755 });
    mkdirSync(join(host, "systemd"));
    writeFileSync(join(host, "systemd", "private"), "");
    process.env.PATH = host;
    process.env.XDG_RUNTIME_DIR = host;
    const { runs, exec } = fakeAgentBrowser();
    await runReviewBrowser({ command: "snapshot" }, reviewValues(PREVIEW_URL), exec, process.cwd());
    process.env.PATH = savedPath;
    const [argv] = runs;
    expect(argv[0]).toBe(systemdRun);
    expect(argv).toContain("--slice=factory-browsers.slice");
    expect(argv.indexOf("agent-browser")).toBeGreaterThan(argv.indexOf("--"));
  });

  test("Every browser command is launched with the restriction to the app's host and without WebGL", async () => {
    const { runs, environments, exec } = fakeAgentBrowser();
    const value = reviewValues(PREVIEW_URL);
    const calls = BROWSER_COMMANDS.map((command): BrowserCall => ({ command, args: REQUIRED_ARGS[command] }));
    for (const call of calls) await runReviewBrowser(call, value, exec, process.cwd());
    expect(runs).toHaveLength(calls.length);
    for (const argv of runs) {
      expect(flagValue(argv, "--session")).toBe(SESSION);
      expect(flagValue(argv, "--proxy")).toBe("http://127.0.0.1:1");
      expect(flagValue(argv, "--proxy-bypass")).toBe("<-loopback>;127.0.0.1");
      expect(flagValue(argv, "--engine")).toBe("chrome");
      expect(argv).toContain("--no-auto-connect");
      const chromeArgs = flagValue(argv, "--args").split("\n");
      expect(chromeArgs).toContain("--webrtc-ip-handling-policy=disable_non_proxied_udp");
      expect(chromeArgs).toContain("--disable-webgl2");
    }
    for (const env of environments) expect(env).toEqual({ AGENT_BROWSER_CDP: "", AGENT_BROWSER_PROVIDER: "" });
  });
});
