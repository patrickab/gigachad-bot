# `src/lib/model_access/generated_models.py`

Generated Python types of what genai-host answers, such as memory, sign-in, store, notes and findings.

Consumes:
- The schemas in `genai-host/src/answer-schemas.ts`, from which `scripts/sync-factory-answers.sh` generates this file

Provides:
- Models the backend checks genai-host's answers against

Invariants:
- Never edited by hand: change the TypeScript schema and rerun the script (header of this file)
- The file matches the schemas, or the `openapi` gate step fails (AGENTS.md)

## Directory

- [`src/lib/model_access/`](../model_access.md)

## Imports

- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)

## Imported by

- [`src/backend/routes/library.py`](../../backend/routes/library.py.md)
- [`src/backend/routes/logins.py`](../../backend/routes/logins.py.md)
- [`src/lib/model_access/genai_host.py`](genai_host.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Login`](#interface-Login) | class | ×2 | ×3 |  | `src/lib/model_access/generated_models.py:78-84` |
| [`LoginMethod`](#interface-LoginMethod) | constant | ×2 | ×2 |  | `src/lib/model_access/generated_models.py:70` |
| [`SignInFlow`](#interface-SignInFlow) | class | ×2 | ×9 |  | `src/lib/model_access/generated_models.py:118-126` |
| [`StoreItemDetail`](#interface-StoreItemDetail) | class | ×2 | ×9 |  | `src/lib/model_access/generated_models.py:155-169` |
| [`StoreItemPage`](#interface-StoreItemPage) | class | ×2 | ×3 |  | `src/lib/model_access/generated_models.py:172-175` |
| [`Acknowledged`](#interface-Acknowledged) | class | ×1 | ×6 | genai-host's `{}` answer to a write. | `src/lib/model_access/generated_models.py:354-355` |
| [`CheapAnswer`](#interface-CheapAnswer) | class | ×1 | ×2 |  | `src/lib/model_access/generated_models.py:178-184` |
| [`EditResults`](#interface-EditResults) | class | ×1 | ×2 |  | `src/lib/model_access/generated_models.py:48-49` |
| [`FindingDetailsList`](#interface-FindingDetailsList) | class | ×1 | ×2 |  | `src/lib/model_access/generated_models.py:323-324` |
| [`FindingRef`](#interface-FindingRef) | class | ×1 | ×4 | One finding: its id is only unique within its exploration (`&lt;repository>/explorations/&lt;name>`). | `src/lib/model_access/generated_models.py:252-256` |
| [`FindingsPanel`](#interface-FindingsPanel) | class | ×1 | ×2 |  | `src/lib/model_access/generated_models.py:342-351` |
| [`PanelSection`](#interface-PanelSection) | constant | ×1 | ×1 |  | `src/lib/model_access/generated_models.py:249` |
| [`PreviewModels`](#interface-PreviewModels) | class | ×1 | ×4 | What a preview's model calls run on, as gateway ids: `model`, and the `picked` ones where they are asked for. | `src/lib/model_access/generated_models.py:63-67` |
| [`RunningTerminal`](#interface-RunningTerminal) | class | ×1 | ×1 | The tmux server (its socket) and session that hold a thread's running processes. | `src/lib/model_access/generated_models.py:52-56` |
| [`RunningTerminalAnswer`](#interface-RunningTerminalAnswer) | class | ×1 | ×1 |  | `src/lib/model_access/generated_models.py:59-60` |
| [`Topic`](#interface-Topic) | class | ×1 | ×2 |  | `src/lib/model_access/generated_models.py:30-34` |
| [`TopicNode`](#interface-TopicNode) | class | ×1 | ×2 |  | `src/lib/model_access/generated_models.py:14-19` |
| [`ZettelkastenDone`](#interface-ZettelkastenDone) | class | ×1 | ×14 |  | `src/lib/model_access/generated_models.py:225-226` |
| [`ZettelkastenEntry`](#interface-ZettelkastenEntry) | class | ×1 | ×2 | A note as the list shows it: `name` is its file name without `.md`, `folder` "" while it is unsorted. | `src/lib/model_access/generated_models.py:187-202` |
| [`ZettelkastenImage`](#interface-ZettelkastenImage) | class | ×1 | ×2 | An image stored for the notes; `reference` is the Markdown that shows it in any of them. | `src/lib/model_access/generated_models.py:229-232` |
| [`ZettelkastenImageData`](#interface-ZettelkastenImageData) | class | ×1 | ×2 |  | `src/lib/model_access/generated_models.py:235-237` |
| [`ZettelkastenNote`](#interface-ZettelkastenNote) | class | ×1 | ×2 | A note with its text; `source` is the whole file, YAML header included. | `src/lib/model_access/generated_models.py:205-222` |
| [`CategoryNumbers`](#interface-CategoryNumbers) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:334-339` |
| [`CommandEvidence`](#interface-CommandEvidence) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:295-298` |
| [`DeviceCode`](#interface-DeviceCode) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:112-115` |
| [`EditApplied`](#interface-EditApplied) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:37-39` |
| [`EditFailed`](#interface-EditFailed) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:42-45` |
| [`Explanation`](#interface-Explanation) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:265-270` |
| [`ExplanationState`](#interface-ExplanationState) | constant | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:246` |
| [`FileEvidence`](#interface-FileEvidence) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:290-292` |
| [`FindingDetails`](#interface-FindingDetails) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:301-320` |
| [`FindingHead`](#interface-FindingHead) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:273-287` |
| [`FindingImpact`](#interface-FindingImpact) | constant | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:243` |
| [`FindingSection`](#interface-FindingSection) | class | ×0 | ×0 | `refs` holds every finding of the section in order; `findings` is null for a collapsed one nobody asked for. | `src/lib/model_access/generated_models.py:327-331` |
| [`Level`](#interface-Level) | constant | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:240` |
| [`LoginMethodChoice`](#interface-LoginMethodChoice) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:73-75` |
| [`QuestionOption`](#interface-QuestionOption) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:94-97` |
| [`SelectQuestion`](#interface-SelectQuestion) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:100-104` |
| [`SignInPage`](#interface-SignInPage) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:107-109` |
| [`Solution`](#interface-Solution) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:259-262` |
| [`StoreBundleContents`](#interface-StoreBundleContents) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:145-147` |
| [`StoreItem`](#interface-StoreItem) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:132-142` |
| [`StoreKind`](#interface-StoreKind) | constant | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:129` |
| [`TopicFact`](#interface-TopicFact) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:22-27` |
| [`TypedQuestion`](#interface-TypedQuestion) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:87-91` |
| [`UnappliedField`](#interface-UnappliedField) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:150-152` |

<a id="interface-Login"></a>

**`Login`** · `src/lib/model_access/generated_models.py:78-84` · class · ×2 files · ×3 uses

```python
class Login(ContractModel)
```

<a id="interface-LoginMethod"></a>

**`LoginMethod`** · `src/lib/model_access/generated_models.py:70` · constant · ×2 files · ×2 uses

```python
LoginMethod
```

<a id="interface-SignInFlow"></a>

**`SignInFlow`** · `src/lib/model_access/generated_models.py:118-126` · class · ×2 files · ×9 uses

```python
class SignInFlow(ContractModel)
```

<a id="interface-StoreItemDetail"></a>

**`StoreItemDetail`** · `src/lib/model_access/generated_models.py:155-169` · class · ×2 files · ×9 uses

```python
class StoreItemDetail(ContractModel)
```

<a id="interface-StoreItemPage"></a>

**`StoreItemPage`** · `src/lib/model_access/generated_models.py:172-175` · class · ×2 files · ×3 uses

```python
class StoreItemPage(ContractModel)
```

<a id="interface-Acknowledged"></a>

**`Acknowledged`** · `src/lib/model_access/generated_models.py:354-355` · class · ×1 files · ×6 uses

```python
class Acknowledged(ContractModel)
```

genai-host's `{}` answer to a write.

<a id="interface-CheapAnswer"></a>

**`CheapAnswer`** · `src/lib/model_access/generated_models.py:178-184` · class · ×1 files · ×2 uses

```python
class CheapAnswer(ContractModel)
```

<a id="interface-EditResults"></a>

**`EditResults`** · `src/lib/model_access/generated_models.py:48-49` · class · ×1 files · ×2 uses

```python
class EditResults(ContractModel)
```

<a id="interface-FindingDetailsList"></a>

**`FindingDetailsList`** · `src/lib/model_access/generated_models.py:323-324` · class · ×1 files · ×2 uses

```python
class FindingDetailsList(ContractModel)
```

<a id="interface-FindingRef"></a>

**`FindingRef`** · `src/lib/model_access/generated_models.py:252-256` · class · ×1 files · ×4 uses

```python
class FindingRef(ContractModel)
```

One finding: its id is only unique within its exploration (`<repository>/explorations/<name>`).

<a id="interface-FindingsPanel"></a>

**`FindingsPanel`** · `src/lib/model_access/generated_models.py:342-351` · class · ×1 files · ×2 uses

```python
class FindingsPanel(ContractModel)
```

<a id="interface-PanelSection"></a>

**`PanelSection`** · `src/lib/model_access/generated_models.py:249` · constant · ×1 files · ×1 uses

```python
PanelSection
```

<a id="interface-PreviewModels"></a>

**`PreviewModels`** · `src/lib/model_access/generated_models.py:63-67` · class · ×1 files · ×4 uses

```python
class PreviewModels(ContractModel)
```

What a preview's model calls run on, as gateway ids: `model`, and the `picked` ones where they are asked for.

<a id="interface-RunningTerminal"></a>

**`RunningTerminal`** · `src/lib/model_access/generated_models.py:52-56` · class · ×1 files · ×1 uses

```python
class RunningTerminal(ContractModel)
```

The tmux server (its socket) and session that hold a thread's running processes.

<a id="interface-RunningTerminalAnswer"></a>

**`RunningTerminalAnswer`** · `src/lib/model_access/generated_models.py:59-60` · class · ×1 files · ×1 uses

```python
class RunningTerminalAnswer(ContractModel)
```

<a id="interface-Topic"></a>

**`Topic`** · `src/lib/model_access/generated_models.py:30-34` · class · ×1 files · ×2 uses

```python
class Topic(ContractModel)
```

<a id="interface-TopicNode"></a>

**`TopicNode`** · `src/lib/model_access/generated_models.py:14-19` · class · ×1 files · ×2 uses

```python
class TopicNode(ContractModel)
```

<a id="interface-ZettelkastenDone"></a>

**`ZettelkastenDone`** · `src/lib/model_access/generated_models.py:225-226` · class · ×1 files · ×14 uses

```python
class ZettelkastenDone(ContractModel)
```

<a id="interface-ZettelkastenEntry"></a>

**`ZettelkastenEntry`** · `src/lib/model_access/generated_models.py:187-202` · class · ×1 files · ×2 uses

```python
class ZettelkastenEntry(ContractModel)
```

A note as the list shows it: `name` is its file name without `.md`, `folder` "" while it is unsorted.

<a id="interface-ZettelkastenImage"></a>

**`ZettelkastenImage`** · `src/lib/model_access/generated_models.py:229-232` · class · ×1 files · ×2 uses

```python
class ZettelkastenImage(ContractModel)
```

An image stored for the notes; `reference` is the Markdown that shows it in any of them.

<a id="interface-ZettelkastenImageData"></a>

**`ZettelkastenImageData`** · `src/lib/model_access/generated_models.py:235-237` · class · ×1 files · ×2 uses

```python
class ZettelkastenImageData(ContractModel)
```

<a id="interface-ZettelkastenNote"></a>

**`ZettelkastenNote`** · `src/lib/model_access/generated_models.py:205-222` · class · ×1 files · ×2 uses

```python
class ZettelkastenNote(ContractModel)
```

A note with its text; `source` is the whole file, YAML header included.

<a id="interface-CategoryNumbers"></a>

**`CategoryNumbers`** · `src/lib/model_access/generated_models.py:334-339` · class · ×0 files · ×0 uses

```python
class CategoryNumbers(ContractModel)
```

<a id="interface-CommandEvidence"></a>

**`CommandEvidence`** · `src/lib/model_access/generated_models.py:295-298` · class · ×0 files · ×0 uses

```python
class CommandEvidence(ContractModel)
```

<a id="interface-DeviceCode"></a>

**`DeviceCode`** · `src/lib/model_access/generated_models.py:112-115` · class · ×0 files · ×0 uses

```python
class DeviceCode(ContractModel)
```

<a id="interface-EditApplied"></a>

**`EditApplied`** · `src/lib/model_access/generated_models.py:37-39` · class · ×0 files · ×0 uses

```python
class EditApplied(ContractModel)
```

<a id="interface-EditFailed"></a>

**`EditFailed`** · `src/lib/model_access/generated_models.py:42-45` · class · ×0 files · ×0 uses

```python
class EditFailed(ContractModel)
```

<a id="interface-Explanation"></a>

**`Explanation`** · `src/lib/model_access/generated_models.py:265-270` · class · ×0 files · ×0 uses

```python
class Explanation(ContractModel)
```

<a id="interface-ExplanationState"></a>

**`ExplanationState`** · `src/lib/model_access/generated_models.py:246` · constant · ×0 files · ×0 uses

```python
ExplanationState
```

<a id="interface-FileEvidence"></a>

**`FileEvidence`** · `src/lib/model_access/generated_models.py:290-292` · class · ×0 files · ×0 uses

```python
class FileEvidence(ContractModel)
```

<a id="interface-FindingDetails"></a>

**`FindingDetails`** · `src/lib/model_access/generated_models.py:301-320` · class · ×0 files · ×0 uses

```python
class FindingDetails(ContractModel)
```

<a id="interface-FindingHead"></a>

**`FindingHead`** · `src/lib/model_access/generated_models.py:273-287` · class · ×0 files · ×0 uses

```python
class FindingHead(ContractModel)
```

<a id="interface-FindingImpact"></a>

**`FindingImpact`** · `src/lib/model_access/generated_models.py:243` · constant · ×0 files · ×0 uses

```python
FindingImpact
```

<a id="interface-FindingSection"></a>

**`FindingSection`** · `src/lib/model_access/generated_models.py:327-331` · class · ×0 files · ×0 uses

```python
class FindingSection(ContractModel)
```

`refs` holds every finding of the section in order; `findings` is null for a collapsed one nobody asked for.

<a id="interface-Level"></a>

**`Level`** · `src/lib/model_access/generated_models.py:240` · constant · ×0 files · ×0 uses

```python
Level
```

<a id="interface-LoginMethodChoice"></a>

**`LoginMethodChoice`** · `src/lib/model_access/generated_models.py:73-75` · class · ×0 files · ×0 uses

```python
class LoginMethodChoice(ContractModel)
```

<a id="interface-QuestionOption"></a>

**`QuestionOption`** · `src/lib/model_access/generated_models.py:94-97` · class · ×0 files · ×0 uses

```python
class QuestionOption(ContractModel)
```

<a id="interface-SelectQuestion"></a>

**`SelectQuestion`** · `src/lib/model_access/generated_models.py:100-104` · class · ×0 files · ×0 uses

```python
class SelectQuestion(ContractModel)
```

<a id="interface-SignInPage"></a>

**`SignInPage`** · `src/lib/model_access/generated_models.py:107-109` · class · ×0 files · ×0 uses

```python
class SignInPage(ContractModel)
```

<a id="interface-Solution"></a>

**`Solution`** · `src/lib/model_access/generated_models.py:259-262` · class · ×0 files · ×0 uses

```python
class Solution(ContractModel)
```

<a id="interface-StoreBundleContents"></a>

**`StoreBundleContents`** · `src/lib/model_access/generated_models.py:145-147` · class · ×0 files · ×0 uses

```python
class StoreBundleContents(ContractModel)
```

<a id="interface-StoreItem"></a>

**`StoreItem`** · `src/lib/model_access/generated_models.py:132-142` · class · ×0 files · ×0 uses

```python
class StoreItem(ContractModel)
```

<a id="interface-StoreKind"></a>

**`StoreKind`** · `src/lib/model_access/generated_models.py:129` · constant · ×0 files · ×0 uses

```python
StoreKind
```

<a id="interface-TopicFact"></a>

**`TopicFact`** · `src/lib/model_access/generated_models.py:22-27` · class · ×0 files · ×0 uses

```python
class TopicFact(ContractModel)
```

<a id="interface-TypedQuestion"></a>

**`TypedQuestion`** · `src/lib/model_access/generated_models.py:87-91` · class · ×0 files · ×0 uses

```python
class TypedQuestion(ContractModel)
```

<a id="interface-UnappliedField"></a>

**`UnappliedField`** · `src/lib/model_access/generated_models.py:150-152` · class · ×0 files · ×0 uses

```python
class UnappliedField(ContractModel)
```
