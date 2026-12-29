/** Pi-slots, the work folders of thread agents, end to end (`scenario-kit.ts`): a full pool evicts its least recently used free slot. */
import { expect } from "bun:test";
import { existsSync } from "node:fs";
import { lookPiSlots, type PiSlot } from "../pool/pi-slots.ts";
import { setMachine } from "../task/core-test-kit.ts";
import { scenario, write, type Script } from "./scenario-kit.ts";

/** A coder held at its first model call until its gate opens: `HOLD <name>` in the request names the gate. */
function heldCoders(): { script: Script; open(name: string): void } {
  const gates = new Map<string, { promise: Promise<void>; resolve: () => void }>();
  const gate = (name: string) => {
    if (!gates.has(name)) {
      const { promise, resolve } = Promise.withResolvers<void>();
      gates.set(name, { promise, resolve });
    }
    return gates.get(name)!;
  };
  const script: Script = async ({ prompt }) => {
    const name = prompt.match(/HOLD (\S+)/)?.[1];
    if (name === undefined) return undefined;
    await gate(name).promise;
    return [write(`${name}.txt`, `${name}\n`)];
  };
  return { script, open: (name) => gate(name).resolve() };
}

async function slotOf(taskId: string): Promise<PiSlot | undefined> {
  const look = await lookPiSlots();
  return look.slots.find(({ owner }) => owner?.kind === "task" && owner.id === taskId)?.slot;
}

const eviction = heldCoders();
scenario(
  "S15 a full pool evicts the least recently used free slot for another repository",
  eviction.script,
  async (c) => {
    setMachine({ agentSlots: 2 }, c.dir);
    const repoB = await c.addRepo("repo-b");
    let mostSlots = 0;
    const countSlots = async () => {
      const count = (await lookPiSlots()).slots.length;
      mostSlots = Math.max(mostSlots, count);
      return count;
    };

    const older = await c.act("tasks.start", { title: "feat: add one", request: "HOLD one" });
    const newer = await c.act("tasks.start", { title: "feat: add two", request: "HOLD two" });
    await c.until(async () => (await slotOf(older.id)) !== undefined && (await slotOf(newer.id)) !== undefined);
    const olderSlot = (await slotOf(older.id))!;
    const newerSlot = (await slotOf(newer.id))!;
    eviction.open("one");
    await c.wait({ ids: [older.id] });
    eviction.open("two");
    await c.wait({ ids: [newer.id] });
    expect(await countSlots()).toBe(2);

    const other = await c.act("tasks.start", { title: "feat: add three", request: "HOLD three" }, repoB);
    await c.until(async () => {
      await countSlots();
      return (await slotOf(other.id)) !== undefined;
    });
    const otherSlot = (await slotOf(other.id))!;
    expect(otherSlot.repo).toBe(repoB);
    expect(existsSync(olderSlot.dir)).toBe(false);
    expect(c.git("worktree", "list", "--porcelain")).not.toContain(olderSlot.dir);
    expect(existsSync(newerSlot.dir)).toBe(true);
    expect((await lookPiSlots()).slots.map(({ slot }) => slot.id).sort()).toEqual([newerSlot.id, otherSlot.id].sort());

    eviction.open("three");
    await c.wait({ ids: [other.id] });
    await countSlots();
    expect(mostSlots).toBeLessThanOrEqual(2);
  },
);
