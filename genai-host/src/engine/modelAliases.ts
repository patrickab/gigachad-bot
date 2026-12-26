/**
 * The model an agent written elsewhere names: a family (`sonnet`) or a full name (`claude-sonnet-4-5`), looked up in
 * the models the engine's harnesses list for the owner.
 *
 * - Consumes: `Engine.harnesses`
 * - Provides: `createModelOf`, the `modelOf` of the agent registry (`agents.ts`); `modelOfAlias`, its pure rule
 *
 * Invariants:
 * - The vendor's own login goes before resellers' copies, even before a newer one of a reseller
 * - A lookup never rejects and ends after `MODEL_LOOKUP_TIMEOUT_MS`: listing agents runs it for each agent, also while
 *   the engine is unreachable
 */
import type { Engine, ModelId } from "harness-bridge";

const VENDOR_PROVIDER = "anthropic";
const MODEL_LOOKUP_TIMEOUT_MS = 3000;
/** `claude-sonnet-4-5` and `claude-3-5-sonnet`, either with or without a release date; other variants do not match. */
const MODEL_NAME = /^claude-(?:(?<earlyVersion>\d(?:-\d)?)-)?(?<family>[a-z]+)(?:-(?<version>\d{1,2}(?:-\d{1,2})?))?(?<date>-\d{8})?$/;

type ListedModel = {
  id: ModelId;
  isVendors: boolean;
  /** The id without provider and vendor path, as `withDashedVersion` writes it. */
  name: string;
};

type FamilyModel = ListedModel & { version: number[]; isDated: boolean };

export function createModelOf(engine: () => Promise<Engine>): (alias: string) => Promise<ModelId | undefined> {
  async function listedModelIds(): Promise<ModelId[]> {
    const harnesses = await (await engine()).harnesses();
    return harnesses.flatMap((harness) => harness.models.map((model) => model.id));
  }

  return async (alias) => {
    try {
      return modelOfAlias(await withinDeadline(listedModelIds()), alias);
    } catch (error) {
      console.error(`genai-host: looking up the model "${alias}" failed: ${String(error)}`);
      return undefined;
    }
  };
}

/** The model of `modelIds` that `alias` names: of a family its newest, else the one of exactly that name. */
export function modelOfAlias(modelIds: readonly ModelId[], alias: string): ModelId | undefined {
  const models = modelIds.map(listedModel);
  const familyModels = models.flatMap((model) => familyModel(model, alias));
  if (familyModels.length > 0) return familyModels.sort(byPreference)[0]!.id;
  const aliasName = withDashedVersion(alias);
  const namesakes = models.filter((model) => model.name === aliasName);
  return (namesakes.find((model) => model.isVendors) ?? namesakes[0])?.id;
}

function listedModel(id: ModelId): ListedModel {
  const name = withDashedVersion(id.slice(id.lastIndexOf("/") + 1));
  return { id, isVendors: id.startsWith(`${VENDOR_PROVIDER}/`), name };
}

/** `gpt-5.5` as `gpt-5-5`: listed and written names are compared in one spelling. */
function withDashedVersion(name: string): string {
  return name.replace(/(\d)\.(\d)/g, "$1-$2");
}

/** `model` with its version when it belongs to `family`, else nothing. */
function familyModel(model: ListedModel, family: string): FamilyModel[] {
  const parts = MODEL_NAME.exec(model.name)?.groups;
  if (parts?.family !== family) return [];
  const version = (parts.version ?? parts.earlyVersion ?? "0").split("-").map(Number);
  return [{ ...model, version, isDated: parts.date !== undefined }];
}

/** The vendor's before resellers', then the newer version, then the name without a release date. */
function byPreference(left: FamilyModel, right: FamilyModel): number {
  const [leftMajor = 0, leftMinor = 0] = left.version;
  const [rightMajor = 0, rightMinor = 0] = right.version;
  return (
    Number(right.isVendors) - Number(left.isVendors) ||
    rightMajor - leftMajor ||
    rightMinor - leftMinor ||
    Number(left.isDated) - Number(right.isDated)
  );
}

async function withinDeadline<Result>(work: Promise<Result>): Promise<Result> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const deadline = new Promise<never>((_resolve, reject) => {
    const reason = new Error(`the engine did not answer within ${MODEL_LOOKUP_TIMEOUT_MS} ms`);
    timer = setTimeout(() => reject(reason), MODEL_LOOKUP_TIMEOUT_MS);
  });
  try {
    return await Promise.race([work, deadline]);
  } finally {
    clearTimeout(timer);
  }
}
