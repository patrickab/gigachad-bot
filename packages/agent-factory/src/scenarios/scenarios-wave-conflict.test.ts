/** Waves that conflict with a target which moves while they build, end to end (`scenario-kit.ts`): real git, runners and `pi`; the model scripted. Outcome only. */
import { expect } from "bun:test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { bash, scenario, verdict, write, type Case, type Script } from "./scenario-kit.ts";

/**
 * Task x writes `a.txt` and `b.txt`; the target gets a conflicting `a.txt` once x merged into the wave's central branch, while
 * task y, which changes nothing, keeps the wave building until the sync of the target gave it the conflict task
 * (`startConflicting`). That task's coder resolves the markers (`resolve`) or asks and waits (so the test can cancel it).
 */
function conflicting(resolve: boolean): { script: Script; conflictMet: PromiseWithResolvers<void> } {
  const conflictMet = Promise.withResolvers<void>();
  const script: Script = async ({ role, prompt }) => {
    if (role === "reviewer") return verdict();
    if (prompt.includes("WRITE a.txt")) return [write("a.txt", "x\n"), write("b.txt", "b\n")];
    if (prompt.includes("HOLD")) {
      await conflictMet.promise;
      return undefined;
    }
    if (prompt.includes("ANSWER")) return undefined;
    return resolve ? [bash("grep -q '^<<<<<<<' a.txt && printf 'resolved\\n' > a.txt")] : [{ name: "factory_ask_supervisor", args: { question: "which side?" } }];
  };
  return { script, conflictMet };
}

async function startConflicting(c: Case, conflictMet: PromiseWithResolvers<void>): Promise<{ id: string }> {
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
  await c.until(async () => (await stateOf("conflict-1")) !== undefined);
  expect((await c.act("waves.get", { id: wave.id })).wave.stage).toBe("building");
  expect(await stateOf("y")).toBe("running");
  conflictMet.resolve();
  return wave;
}

const resolvingConflict = conflicting(true);
scenario("S6 a target that moves with a conflict while the wave builds gives it one conflict task, whose resolution merges", resolvingConflict.script, async (c) => {
  const wave = await startConflicting(c, resolvingConflict.conflictMet);
  await c.wait({ wave: wave.id });
  const merged = (await c.act("waves.get", { id: wave.id })).wave;
  expect(merged.stage).toBe("merged");
  expect(merged.tasks.map((task: { key: string }) => task.key)).toEqual(["x", "y", "conflict-1"]);
  expect(c.git("show", "main:a.txt")).toBe("resolved");
  expect(c.git("show", "main~1:a.txt")).toBe("main");
  // The former tip of the target is a parent of the conflict task's commit.
  expect(c.git("log", "--format=%P", "main").split("\n").filter((parents: string) => parents.split(" ").includes(c.git("rev-parse", "main~1"))).length).toBe(2);
  expect(c.git("show", "main:b.txt")).toBe("b");
});

const askingConflict = conflicting(false);
scenario("S6 a cancelled conflict task blocks the wave, its central branch and the target stay", askingConflict.script, async (c) => {
  const wave = await startConflicting(c, askingConflict.conflictMet);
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
