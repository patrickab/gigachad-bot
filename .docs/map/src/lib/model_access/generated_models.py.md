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
- [`src/backend/routes/pi.py`](../../backend/routes/pi.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/lib/model_access/genai_host.py`](genai_host.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Login`](#interface-Login) | class | ×2 | ×3 |  | `src/lib/model_access/generated_models.py:94-100` |
| [`LoginMethod`](#interface-LoginMethod) | constant | ×2 | ×2 |  | `src/lib/model_access/generated_models.py:86` |
| [`SignInFlow`](#interface-SignInFlow) | class | ×2 | ×9 |  | `src/lib/model_access/generated_models.py:134-142` |
| [`StoreItemDetail`](#interface-StoreItemDetail) | class | ×2 | ×9 |  | `src/lib/model_access/generated_models.py:171-185` |
| [`StoreItemPage`](#interface-StoreItemPage) | class | ×2 | ×3 |  | `src/lib/model_access/generated_models.py:188-191` |
| [`SubagentReport`](#interface-SubagentReport) | class | ×2 | ×3 |  | `src/lib/model_access/generated_models.py:75-76` |
| [`SubagentRow`](#interface-SubagentRow) | class | ×2 | ×3 | A subagent a thread started; a completed one has a report. | `src/lib/model_access/generated_models.py:63-72` |
| [`Acknowledged`](#interface-Acknowledged) | class | ×1 | ×6 | genai-host's `{}` answer to a write. | `src/lib/model_access/generated_models.py:370-371` |
| [`CheapAnswer`](#interface-CheapAnswer) | class | ×1 | ×2 |  | `src/lib/model_access/generated_models.py:194-200` |
| [`EditResults`](#interface-EditResults) | class | ×1 | ×2 |  | `src/lib/model_access/generated_models.py:48-49` |
| [`FindingDetailsList`](#interface-FindingDetailsList) | class | ×1 | ×2 |  | `src/lib/model_access/generated_models.py:339-340` |
| [`FindingRef`](#interface-FindingRef) | class | ×1 | ×4 | One finding: its id is only unique within its exploration (`&lt;repository>/explorations/&lt;name>`). | `src/lib/model_access/generated_models.py:268-272` |
| [`FindingsPanel`](#interface-FindingsPanel) | class | ×1 | ×2 |  | `src/lib/model_access/generated_models.py:358-367` |
| [`PanelSection`](#interface-PanelSection) | constant | ×1 | ×1 |  | `src/lib/model_access/generated_models.py:265` |
| [`PreviewModels`](#interface-PreviewModels) | class | ×1 | ×4 | What a preview's model calls run on, as gateway ids: `model`, and the `picked` ones where they are asked for. | `src/lib/model_access/generated_models.py:79-83` |
| [`RunningTerminal`](#interface-RunningTerminal) | class | ×1 | ×1 | The tmux server (its socket) and session that hold a thread's running processes. | `src/lib/model_access/generated_models.py:52-56` |
| [`RunningTerminalAnswer`](#interface-RunningTerminalAnswer) | class | ×1 | ×1 |  | `src/lib/model_access/generated_models.py:59-60` |
| [`Topic`](#interface-Topic) | class | ×1 | ×2 |  | `src/lib/model_access/generated_models.py:30-34` |
| [`TopicNode`](#interface-TopicNode) | class | ×1 | ×2 |  | `src/lib/model_access/generated_models.py:14-19` |
| [`ZettelkastenDone`](#interface-ZettelkastenDone) | class | ×1 | ×21 |  | `src/lib/model_access/generated_models.py:241-242` |
| [`ZettelkastenEntry`](#interface-ZettelkastenEntry) | class | ×1 | ×3 | A note as the list shows it: `name` is its file name without `.md`, `folder` "" while it is unsorted. | `src/lib/model_access/generated_models.py:203-218` |
| [`ZettelkastenImage`](#interface-ZettelkastenImage) | class | ×1 | ×2 | An image stored for the notes; `reference` is the Markdown that shows it in any of them. | `src/lib/model_access/generated_models.py:245-248` |
| [`ZettelkastenImageData`](#interface-ZettelkastenImageData) | class | ×1 | ×2 |  | `src/lib/model_access/generated_models.py:251-253` |
| [`ZettelkastenNote`](#interface-ZettelkastenNote) | class | ×1 | ×3 | A note with its text; `source` is the whole file, YAML header included. | `src/lib/model_access/generated_models.py:221-238` |
| [`CategoryNumbers`](#interface-CategoryNumbers) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:350-355` |
| [`CommandEvidence`](#interface-CommandEvidence) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:311-314` |
| [`DeviceCode`](#interface-DeviceCode) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:128-131` |
| [`EditApplied`](#interface-EditApplied) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:37-39` |
| [`EditFailed`](#interface-EditFailed) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:42-45` |
| [`Explanation`](#interface-Explanation) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:281-286` |
| [`ExplanationState`](#interface-ExplanationState) | constant | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:262` |
| [`FileEvidence`](#interface-FileEvidence) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:306-308` |
| [`FindingDetails`](#interface-FindingDetails) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:317-336` |
| [`FindingHead`](#interface-FindingHead) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:289-303` |
| [`FindingImpact`](#interface-FindingImpact) | constant | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:259` |
| [`FindingSection`](#interface-FindingSection) | class | ×0 | ×0 | `refs` holds every finding of the section in order; `findings` is null for a collapsed one nobody asked for. | `src/lib/model_access/generated_models.py:343-347` |
| [`Level`](#interface-Level) | constant | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:256` |
| [`LoginMethodChoice`](#interface-LoginMethodChoice) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:89-91` |
| [`QuestionOption`](#interface-QuestionOption) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:110-113` |
| [`SelectQuestion`](#interface-SelectQuestion) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:116-120` |
| [`SignInPage`](#interface-SignInPage) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:123-125` |
| [`Solution`](#interface-Solution) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:275-278` |
| [`StoreBundleContents`](#interface-StoreBundleContents) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:161-163` |
| [`StoreItem`](#interface-StoreItem) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:148-158` |
| [`StoreKind`](#interface-StoreKind) | constant | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:145` |
| [`TopicFact`](#interface-TopicFact) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:22-27` |
| [`TypedQuestion`](#interface-TypedQuestion) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:103-107` |
| [`UnappliedField`](#interface-UnappliedField) | class | ×0 | ×0 |  | `src/lib/model_access/generated_models.py:166-168` |

<a id="interface-Login"></a>

**`Login`** · `src/lib/model_access/generated_models.py:94-100` · class · ×2 files · ×3 uses

```python
class Login(ContractModel)
```

<a id="interface-LoginMethod"></a>

**`LoginMethod`** · `src/lib/model_access/generated_models.py:86` · constant · ×2 files · ×2 uses

```python
LoginMethod
```

<a id="interface-SignInFlow"></a>

**`SignInFlow`** · `src/lib/model_access/generated_models.py:134-142` · class · ×2 files · ×9 uses

```python
class SignInFlow(ContractModel)
```

<a id="interface-StoreItemDetail"></a>

**`StoreItemDetail`** · `src/lib/model_access/generated_models.py:171-185` · class · ×2 files · ×9 uses

```python
class StoreItemDetail(ContractModel)
```

<a id="interface-StoreItemPage"></a>

**`StoreItemPage`** · `src/lib/model_access/generated_models.py:188-191` · class · ×2 files · ×3 uses

```python
class StoreItemPage(ContractModel)
```

<a id="interface-SubagentReport"></a>

**`SubagentReport`** · `src/lib/model_access/generated_models.py:75-76` · class · ×2 files · ×3 uses

```python
class SubagentReport(ContractModel)
```

<a id="interface-SubagentRow"></a>

**`SubagentRow`** · `src/lib/model_access/generated_models.py:63-72` · class · ×2 files · ×3 uses

```python
class SubagentRow(ContractModel)
```

A subagent a thread started; a completed one has a report.

<a id="interface-Acknowledged"></a>

**`Acknowledged`** · `src/lib/model_access/generated_models.py:370-371` · class · ×1 files · ×6 uses

```python
class Acknowledged(ContractModel)
```

genai-host's `{}` answer to a write.

<a id="interface-CheapAnswer"></a>

**`CheapAnswer`** · `src/lib/model_access/generated_models.py:194-200` · class · ×1 files · ×2 uses

```python
class CheapAnswer(ContractModel)
```

<a id="interface-EditResults"></a>

**`EditResults`** · `src/lib/model_access/generated_models.py:48-49` · class · ×1 files · ×2 uses

```python
class EditResults(ContractModel)
```

<a id="interface-FindingDetailsList"></a>

**`FindingDetailsList`** · `src/lib/model_access/generated_models.py:339-340` · class · ×1 files · ×2 uses

```python
class FindingDetailsList(ContractModel)
```

<a id="interface-FindingRef"></a>

**`FindingRef`** · `src/lib/model_access/generated_models.py:268-272` · class · ×1 files · ×4 uses

```python
class FindingRef(ContractModel)
```

One finding: its id is only unique within its exploration (`<repository>/explorations/<name>`).

<a id="interface-FindingsPanel"></a>

**`FindingsPanel`** · `src/lib/model_access/generated_models.py:358-367` · class · ×1 files · ×2 uses

```python
class FindingsPanel(ContractModel)
```

<a id="interface-PanelSection"></a>

**`PanelSection`** · `src/lib/model_access/generated_models.py:265` · constant · ×1 files · ×1 uses

```python
PanelSection
```

<a id="interface-PreviewModels"></a>

**`PreviewModels`** · `src/lib/model_access/generated_models.py:79-83` · class · ×1 files · ×4 uses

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

**`ZettelkastenDone`** · `src/lib/model_access/generated_models.py:241-242` · class · ×1 files · ×21 uses

```python
class ZettelkastenDone(ContractModel)
```

<a id="interface-ZettelkastenEntry"></a>

**`ZettelkastenEntry`** · `src/lib/model_access/generated_models.py:203-218` · class · ×1 files · ×3 uses

```python
class ZettelkastenEntry(ContractModel)
```

A note as the list shows it: `name` is its file name without `.md`, `folder` "" while it is unsorted.

<a id="interface-ZettelkastenImage"></a>

**`ZettelkastenImage`** · `src/lib/model_access/generated_models.py:245-248` · class · ×1 files · ×2 uses

```python
class ZettelkastenImage(ContractModel)
```

An image stored for the notes; `reference` is the Markdown that shows it in any of them.

<a id="interface-ZettelkastenImageData"></a>

**`ZettelkastenImageData`** · `src/lib/model_access/generated_models.py:251-253` · class · ×1 files · ×2 uses

```python
class ZettelkastenImageData(ContractModel)
```

<a id="interface-ZettelkastenNote"></a>

**`ZettelkastenNote`** · `src/lib/model_access/generated_models.py:221-238` · class · ×1 files · ×3 uses

```python
class ZettelkastenNote(ContractModel)
```

A note with its text; `source` is the whole file, YAML header included.

<a id="interface-CategoryNumbers"></a>

**`CategoryNumbers`** · `src/lib/model_access/generated_models.py:350-355` · class · ×0 files · ×0 uses

```python
class CategoryNumbers(ContractModel)
```

<a id="interface-CommandEvidence"></a>

**`CommandEvidence`** · `src/lib/model_access/generated_models.py:311-314` · class · ×0 files · ×0 uses

```python
class CommandEvidence(ContractModel)
```

<a id="interface-DeviceCode"></a>

**`DeviceCode`** · `src/lib/model_access/generated_models.py:128-131` · class · ×0 files · ×0 uses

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

**`Explanation`** · `src/lib/model_access/generated_models.py:281-286` · class · ×0 files · ×0 uses

```python
class Explanation(ContractModel)
```

<a id="interface-ExplanationState"></a>

**`ExplanationState`** · `src/lib/model_access/generated_models.py:262` · constant · ×0 files · ×0 uses

```python
ExplanationState
```

<a id="interface-FileEvidence"></a>

**`FileEvidence`** · `src/lib/model_access/generated_models.py:306-308` · class · ×0 files · ×0 uses

```python
class FileEvidence(ContractModel)
```

<a id="interface-FindingDetails"></a>

**`FindingDetails`** · `src/lib/model_access/generated_models.py:317-336` · class · ×0 files · ×0 uses

```python
class FindingDetails(ContractModel)
```

<a id="interface-FindingHead"></a>

**`FindingHead`** · `src/lib/model_access/generated_models.py:289-303` · class · ×0 files · ×0 uses

```python
class FindingHead(ContractModel)
```

<a id="interface-FindingImpact"></a>

**`FindingImpact`** · `src/lib/model_access/generated_models.py:259` · constant · ×0 files · ×0 uses

```python
FindingImpact
```

<a id="interface-FindingSection"></a>

**`FindingSection`** · `src/lib/model_access/generated_models.py:343-347` · class · ×0 files · ×0 uses

```python
class FindingSection(ContractModel)
```

`refs` holds every finding of the section in order; `findings` is null for a collapsed one nobody asked for.

<a id="interface-Level"></a>

**`Level`** · `src/lib/model_access/generated_models.py:256` · constant · ×0 files · ×0 uses

```python
Level
```

<a id="interface-LoginMethodChoice"></a>

**`LoginMethodChoice`** · `src/lib/model_access/generated_models.py:89-91` · class · ×0 files · ×0 uses

```python
class LoginMethodChoice(ContractModel)
```

<a id="interface-QuestionOption"></a>

**`QuestionOption`** · `src/lib/model_access/generated_models.py:110-113` · class · ×0 files · ×0 uses

```python
class QuestionOption(ContractModel)
```

<a id="interface-SelectQuestion"></a>

**`SelectQuestion`** · `src/lib/model_access/generated_models.py:116-120` · class · ×0 files · ×0 uses

```python
class SelectQuestion(ContractModel)
```

<a id="interface-SignInPage"></a>

**`SignInPage`** · `src/lib/model_access/generated_models.py:123-125` · class · ×0 files · ×0 uses

```python
class SignInPage(ContractModel)
```

<a id="interface-Solution"></a>

**`Solution`** · `src/lib/model_access/generated_models.py:275-278` · class · ×0 files · ×0 uses

```python
class Solution(ContractModel)
```

<a id="interface-StoreBundleContents"></a>

**`StoreBundleContents`** · `src/lib/model_access/generated_models.py:161-163` · class · ×0 files · ×0 uses

```python
class StoreBundleContents(ContractModel)
```

<a id="interface-StoreItem"></a>

**`StoreItem`** · `src/lib/model_access/generated_models.py:148-158` · class · ×0 files · ×0 uses

```python
class StoreItem(ContractModel)
```

<a id="interface-StoreKind"></a>

**`StoreKind`** · `src/lib/model_access/generated_models.py:145` · constant · ×0 files · ×0 uses

```python
StoreKind
```

<a id="interface-TopicFact"></a>

**`TopicFact`** · `src/lib/model_access/generated_models.py:22-27` · class · ×0 files · ×0 uses

```python
class TopicFact(ContractModel)
```

<a id="interface-TypedQuestion"></a>

**`TypedQuestion`** · `src/lib/model_access/generated_models.py:103-107` · class · ×0 files · ×0 uses

```python
class TypedQuestion(ContractModel)
```

<a id="interface-UnappliedField"></a>

**`UnappliedField`** · `src/lib/model_access/generated_models.py:166-168` · class · ×0 files · ×0 uses

```python
class UnappliedField(ContractModel)
```
