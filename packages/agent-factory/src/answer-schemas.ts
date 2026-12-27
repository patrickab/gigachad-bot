/**
 * The factory's answers as schemas, one per answer shape: the factory's own code uses their `Static` type.
 * `scripts/sync-factory-answers.sh` generates the backend's Python models and the published types in
 * `generated-answers.ts` from the two lists at the end (contract generated-models); rerun it after a change.
 */
import { arr, nullable, obj, oneOf, opt, type Schema, str } from "harness-bridge/schema";

export const workspaceTargetsSchema = obj(
  {
    current: nullable(str()),
    branches: arr(str()),
    noWorktree: opt(
      nullable(oneOf(["unconfigured", "off"]), {
        description:
          'Why a session gets no worktree here: no committed `factory.yaml`, or one with `worktree: false` ("off", then `branches` is empty); null when it gets one, absent in an answer of an older release.',
      }),
    ),
  },
  { description: "The branches a workspace can fork from and land on; `current` is the one it takes when none is named." },
);

const workspaceConflictSchema = obj({
  files: arr(str()),
  target: str(),
  since: opt(str({ description: "The proven target commit it was found with, the same until it is resolved or grows; absent for markers alone." })),
  toldFiles: opt(arr(str(), { description: "The files the factory told a running agent itself, resolved ones included; absent when none." })),
});

/** What Python code reads, by class name. */
export const PYTHON_MODELS: { readonly [className: string]: Schema } = {
  WorkspaceTargets: workspaceTargetsSchema,
};

/** The published answer types that have a schema, by type name. */
export const PUBLISHED_TYPES: { readonly [typeName: string]: Schema } = {
  WorkspaceConflict: workspaceConflictSchema,
};
