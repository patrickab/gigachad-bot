// The `bash` tool with a `description` as the engine's extension registers it, on a stand-in of Pi's extension API.
import { expect, test } from "bun:test";
import { chmod, mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join, relative } from "node:path";

import shellDescriptionExtension from "../../src/pi/shellDescriptionExtension";

type ToolResult = { content: { text: string }[] };
type RegisteredTool = {
  name: string;
  defaultActive?: boolean;
  parameters: { properties: object; required: string[] };
  execute(callId: string, input: object, signal: undefined, onUpdate: undefined, context: object): Promise<ToolResult>;
};

/** The tools registered while the extension loads, and those once the session started with `bash` from `source`. */
function registeredWith(source: string, settings: object = {}): { atLoad: RegisteredTool[]; atStart: RegisteredTool[] } {
  const registered: RegisteredTool[] = [];
  let start = () => {};
  shellDescriptionExtension({
    on: (_event: "session_start", handler: () => void) => (start = handler),
    getAllTools: () => [{ name: "bash", sourceInfo: { source } }],
    getSettings: () => settings,
    registerTool: (tool: RegisteredTool) => registered.push(tool),
  } as unknown as Parameters<typeof shellDescriptionExtension>[0]);
  const atLoad = [...registered];
  start();
  return { atLoad, atStart: registered };
}

test("Pi's bash gains an optional description, asked for first, and is not switched on by it", () => {
  const [bash] = registeredWith("builtin").atStart;
  expect(bash).toMatchObject({ name: "bash", defaultActive: false, parameters: { required: ["command"] } });
  expect(Object.keys(bash!.parameters.properties)).toEqual(["description", "command", "timeout"]);
});

test("nothing is registered at load, nor over another extension's bash: Pi would exit at startup", () => {
  expect(registeredWith("builtin").atLoad).toEqual([]);
  expect(registeredWith("local").atStart).toEqual([]);
});

test("a call runs in its folder with the session's shell and command prefix, asked for anew each time", async () => {
  const folder = await realpath(await mkdtemp(join(tmpdir(), "pi-shell-description-")));
  try {
    const shell = join(folder, "shell");
    await writeFile(shell, '#!/bin/bash\necho "own shell"\nexec /bin/bash "$@"\n');
    await chmod(shell, 0o755);
    const settings: { shellPath?: string; shellCommandPrefix?: string } = {};
    const [bash] = registeredWith("builtin", settings).atStart;
    const sessionManager = { getSessionId: () => "s", getSessionFile: () => undefined };
    const run = async () => {
      const input = { description: "Print the marker", command: "echo $MARK; pwd" };
      const result = await bash!.execute("c", input, undefined, undefined, { cwd: folder, sessionManager });
      return result.content[0]!.text.trim().split("\n");
    };
    expect(await run()).toEqual([folder]);

    settings.shellPath = `~/${relative(homedir(), shell)}`;
    settings.shellCommandPrefix = "MARK=prefix";
    expect(await run()).toEqual(["own shell", "prefix", folder]);
  } finally {
    await rm(folder, { recursive: true, force: true });
  }
});
