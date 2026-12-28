/** Waves whose fit review rejects and tasks reviewed again or not, end to end (`scenario-kit.ts`): real git, runners and `pi`; the model scripted. Outcome only. */
import { expect } from "bun:test";
import { bash, events, scenario, verdict, write, writesNamed } from "./scenario-kit.ts";

/** The fit pass's prompt; a task review's may name the fit too (a fix task's title). */
const FIT = "Review the wave";

scenario(
  "S5 a rejecting fit review adds a fix task, the wave builds again and merges",
  (() => {
    let fits = 0;
    return (call) => {
      if (call.role === "reviewer") return call.prompt.includes(FIT) && ++fits === 1 ? verdict({ file: "b.txt", severity: "major", claim: "FIT-MAJOR WRITE e.txt" }) : verdict();
      return writesNamed(call);
    };
  })(),
  async (c) => {
    await c.act("repos.add");
    const { wave } = await c.act("waves.start", { tag: "s5", title: "feat: wave", request: "review", tasks: [{ key: "x", title: "feat: add b", request: "WRITE b.txt" }, { key: "y", title: "feat: add c", request: "WRITE c.txt" }] });
    const waited = await c.wait({ wave: wave.id });
    expect([waited.timedOut, waited.attention]).toEqual([false, []]);
    const merged = (await c.act("waves.get", { id: wave.id })).wave;
    expect([merged.stage, merged.tasks.length]).toEqual(["merged", 3]);
    for (const file of ["b.txt", "c.txt", "e.txt"]) expect(c.git("show", `main:${file}`)).toBe(file);
    await c.until(() => events(c.notices).includes(`wave:${wave.id}:merged`));
    expect(events(c.notices)).toEqual([`wave:${wave.id}:fix`, `wave:${wave.id}:merged`]);
  },
);

scenario(
  "S5 with its fix tasks used up a rejecting fit review blocks the wave to the supervisor, once",
  (call) => {
    if (call.role === "coder") return writesNamed(call);
    return call.prompt.includes(FIT) ? verdict({ file: "b.txt", severity: "major", claim: "FIT-MAJOR WRITE e.txt" }) : verdict();
  },
  async (c) => {
    await c.act("repos.add");
    const { wave } = await c.act("waves.start", { tag: "s5", title: "feat: wave", request: "review", tasks: [{ key: "x", title: "feat: add b", request: "WRITE b.txt" }, { key: "y", title: "feat: add c", request: "WRITE c.txt" }] });
    const waited = await c.wait({ wave: wave.id });
    expect([waited.timedOut, waited.attention]).toEqual([false, [wave.id]]);
    const rejected = (await c.act("waves.get", { id: wave.id })).wave;
    expect([rejected.stage, rejected.reason, rejected.tasks.length]).toEqual(["blocked", "rejected", 5]);
    expect(c.git("rev-list", "--count", "main")).toBe("1");
    await c.until(() => events(c.notices).includes(`wave:${wave.id}:blocked`));
    expect(events(c.notices).sort()).toEqual([`wave:${wave.id}:blocked`, ...Array(3).fill(`wave:${wave.id}:fix`)]);
  },
);

const taskReviewCalls = (c: { calls: { role: string; prompt: string }[] }) => c.calls.filter((call) => call.role === "reviewer" && /^Review task/m.test(call.prompt)).length;
/** Fails the first two runs in each worktree (a run and its rerun): every task's first merge gets a `gates` round. */
const TASK_GATE_FAILS_ONCE = `task_gates:\n  - [sh, -c, 'f="$HOME/gate-$(basename "$PWD")"; n=$(cat "$f" 2>/dev/null || echo 0); echo $((n+1)) > "$f"; test "$n" -ge 2']\n`;

scenario(
  "S6 an approved task whose round changed nothing (gates failed, rebased onto the moved wave's central branch) merges unreviewed",
  writesNamed,
  async (c) => {
    await c.act("repos.add");
    const { wave } = await c.act("waves.start", {
      tag: "s6",
      title: "feat: wave",
      request: "review",
      tasks: [
        { key: "x", title: "feat: add b", request: "WRITE b.txt", review: true },
        { key: "y", title: "feat: add c", request: "WRITE c.txt", review: true },
      ],
    });
    const waited = await c.wait({ wave: wave.id });
    expect([waited.timedOut, waited.attention]).toEqual([false, []]);
    expect((await c.act("waves.get", { id: wave.id })).wave.stage).toBe("merged");
    for (const file of ["b.txt", "c.txt"]) expect(c.git("show", `main:${file}`)).toBe(file);
    expect(taskReviewCalls(c)).toBe(2);
  },
  { factory: TASK_GATE_FAILS_ONCE },
);

scenario(
  "S6 a task whose conflict resolution changed its diff is reviewed again",
  ({ role, prompt }) => {
    if (role === "reviewer") return verdict();
    const branch = prompt.match(/git rebase (refs\/heads\/\S+)`/)?.[1];
    if (branch !== undefined) return [bash(`git rebase ${branch}; printf 'x\\ny\\n' > b.txt; git add b.txt; GIT_EDITOR=true git rebase --continue`)];
    const [, path, content] = prompt.match(/PUT (\S+) (\S+)/) ?? [];
    return path === undefined ? undefined : [write(path, `${content}\n`)];
  },
  async (c) => {
    await c.act("repos.add");
    const { wave } = await c.act("waves.start", {
      tag: "s6",
      title: "feat: wave",
      request: "review",
      tasks: [
        { key: "x", title: "feat: b is x", request: "PUT b.txt x", review: true },
        { key: "y", title: "feat: b is y", request: "PUT b.txt y", review: true },
      ],
    });
    const waited = await c.wait({ wave: wave.id });
    expect([waited.timedOut, waited.attention]).toEqual([false, []]);
    expect(c.git("show", "main:b.txt")).toBe("x\ny");
    expect(taskReviewCalls(c)).toBe(3);
  },
);
