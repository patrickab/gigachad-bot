import { expect, test } from "bun:test";
import { join } from "node:path";
import { agentActions, offeredActions } from "./factory-tool.ts";

const CLI_PATH = join(import.meta.dirname, "..", "cli.ts");
const WORKSPACE_ACTIONS = ["workspaces.open", "workspaces.get", "workspaces.list", "workspaces.sync", "workspaces.land", "workspaces.review", "workspaces.rename", "workspaces.release", "workspaces.commitMessage"];

test("help over the CLI names workspaces.open with its params", async () => {
  const child = Bun.spawn(["bun", CLI_PATH, "help", JSON.stringify({ about: "workspaces.open" }), "--call"], { stdout: "pipe", stderr: "pipe" });
  const [stdout, exitCode] = await Promise.all([new Response(child.stdout).text(), child.exited]);

  expect(exitCode).toBe(0);
  const answer = JSON.parse(stdout) as { result: { text: string } };
  expect(answer.result.text.split("\n")[0]).toStartWith("workspaces.open {repo, title, owner?, target?, from?}");
});

test("the supervisor may call every workspaces action, its factory tool lists only what reads them", () => {
  expect(agentActions("supervisor")).toEqual(expect.arrayContaining(WORKSPACE_ACTIONS));
  expect(offeredActions("supervisor").filter((name) => name.startsWith("workspaces."))).toEqual(["workspaces.get", "workspaces.list"]);
});
