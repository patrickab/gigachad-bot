import { readStore, writeStore as storeWriter } from "./store";
import { missing } from "./absent";
import { join } from "node:path";

/** Joins a path. */
export function run(path: string): string {
  return join(path, readStore());
}

@sealed
export class Runner {
  run(): void {}
}

export const LIMIT: number = 3;

function hidden(): void {
  storeWriter(missing);
}
