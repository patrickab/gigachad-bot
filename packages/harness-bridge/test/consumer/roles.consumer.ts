// Consumer type-check fixture, checked by `bun run types` only (never run).
// Imports from the package name `harness-bridge` alone and proves the chain load a role, run it, await its handoff:
// `H` is inferred from the role, and both error classes narrow by `instanceof` with exhaustive `code` unions.
import {
  loadRole,
  runRole,
  RoleError,
  RoleRunError,
  type Engine,
  type Role,
  type RoleRun,
  type RoleRunInput,
} from "harness-bridge";

type CoderHandoff = { summary: string };

function assertNever(value: never): never {
  throw new Error(`unhandled variant ${JSON.stringify(value)}`);
}

function describeFailure(error: unknown): string {
  if (error instanceof RoleError) {
    switch (error.code) {
      case "not_found":
      case "invalid":
        return `${error.path}: ${error.issues.join(", ")}`;
      default:
        return assertNever(error.code);
    }
  }
  if (error instanceof RoleRunError) {
    switch (error.code) {
      case "interrupted":
      case "failed":
      case "handoff_invalid":
        return `${error.session}: ${error.message}`;
      default:
        return assertNever(error.code);
    }
  }
  return String(error);
}

export async function runCoder(engine: Engine, input: RoleRunInput): Promise<string> {
  const role: Role<CoderHandoff> = await loadRole<CoderHandoff>("/roles/coder.role.md");
  const run = await runRole(engine, role, input);
  const inferred: Promise<CoderHandoff> = run.handoff;
  const untyped: Role = await loadRole("/roles/scout.role.md");
  const untypedRun: RoleRun<unknown> = await runRole(engine, untyped, input);
  void untypedRun;
  try {
    return (await inferred).summary;
  } catch (error) {
    return describeFailure(error);
  }
}
