/** Waves whose landing conflicts with the target, end to end (`scenario-kit.ts`): real git, runners and `pi`; the model scripted. Outcome only. */
import { expect } from "bun:test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { bash, scenario, verdict, write, type Case, type Script } from "./scenario-kit.ts";

/**
 * Task x writes `a.txt` and `b.txt`; the target gets a conflicting `a.txt` once x merged into the wave's central branch, while
 * task y, which changes nothing, holds the wave from landing (`startConflicting`). The sync of the target into the
 * wave's central branch then conflicts and is skipped, so the landing conflicts. The conflict task's coder resolves the markers
 * (`resolve`) or asks and waits (so the test can cancel it).
 */
function conflicting(resolve: boolean): { script: Script; targetChanged: PromiseWithResolvers<void> } {
  const targetChanged = Promise.withResolvers<void>();
  const script: Script = async ({ role, prompt }) => {
    if (role === "reviewer") return verdict();
    if (prompt.includes("WRITE a.txt")) return [write("a.txt", "x\n"), write("b.txt", "b\n")];
    if (prompt.includes("HOLD")) {
      await targetChanged.promise;
      return undefined;
    }
    if (prompt.includes("ANSWER")) return undefined;
    return resolve ? [bash("grep -q '^<<<<<<<' a.txt && printf 'resolved\\n' > a.txt")] : [{ name: "factory_ask_supervisor", args: { question: "which side?" } }];
  };
  return { script, targetChanged };
}

async function startConflicting(c: Case, targetChanged: PromiseWithResolvers<void>): Promise<{ id: string }> {
  await c.act("repos.add");
  const tasks = [
    { key: "x", title: "feat: a is x", request: "WRITE a.txt" },
    { key: "y", title: "feat: nothing", request: "HOLD" },
  ];
  const { wave } = await c.act("waves.start", { tag: "s6", title: "feat: wave", request: "review", tasks });
  const stateOf = async (key: string) => (await c.act("waves.get", { id: wave.id })).wave.tasks.find((task: { key: string }) => task.key === key)?.state;
  await c.until(async () => (await stateOf("x")) === "done");
  writeFileSync(join(c.repo, "a.txt"), "main\n");
  c.git("commit", "--quiet", "-am", "main's a");
  targetChanged.resolve();
  return wave;
}

const resolvingConflict = conflicting(true);
scenario("S6 a conflict with the target becomes a conflict task, whose resolution merges", resolvingConflict.script, async (c) => {
  const wave = await startConflicting(c, resolvingConflict.targetChanged);
  await c.wait({ wave: wave.id });
  const merged = (await c.act("waves.get", { id: wave.id })).wave;
  expect(merged.stage).toBe("merged");
  expect(merged.tasks.map((task: { key: string }) => task.key)).toEqual(["x", "y", "conflict-1"]);
  expect(c.git("show", "main:a.txt")).toBe("resolved");
  expect(c.git("show", "main~1:a.txt")).toBe("main");
  expect(c.git("show", "main:b.txt")).toBe("b");
});

const askingConflict = conflicting(false);
scenario("S6 a cancelled conflict task restores the wave's central branch, the wave blocks, the target stays", askingConflict.script, async (c) => {
  const wave = await startConflicting(c, askingConflict.targetChanged);
  await c.wait({ wave: wave.id });
  const asking = (await c.act("waves.get", { id: wave.id })).wave.tasks.find((task: { key: string }) => task.key === "conflict-1");
  expect(asking.state).toBe("waiting_answer");
  const main = c.git("rev-parse", "main");
  await c.act("tasks.cancel", { id: asking.taskId });
  await c.wait({ wave: wave.id });
  const blocked = (await c.act("waves.get", { id: wave.id })).wave;
  expect(blocked.stage).toBe("blocked");
  expect(c.git("rev-parse", "main")).toBe(main);
  expect(c.git("show", `${blocked.branch}:a.txt`)).toBe("x");
  expect(c.git("rev-list", "--count", `main..${blocked.branch}`)).toBe("1");
});
