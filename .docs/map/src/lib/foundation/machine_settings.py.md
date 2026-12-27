# `src/lib/foundation/machine_settings.py`

This machine's settings for Python code: the values of `packages/machine-settings`, asked through its shell reader.

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imported by

- [`perf/compact.py`](../../../perf/compact.py.md)
- [`src/backend/websocket_origin.py`](../../backend/websocket_origin.py.md)
- [`src/lib/previews/app_slots.py`](../previews/app_slots.py.md)
- [`src/lib/previews/preview_runtime.py`](../previews/preview_runtime.py.md)
- [`src/lib/previews/workspace_preview.py`](../previews/workspace_preview.py.md)
- [`src/lib/threads/spare_threads.py`](../threads/spare_threads.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`machine_settings`](#interface-machine_settings) | function | ×6 | ×6 | Read the settings; `MachineFileError` for a refused file, `MachineSettingsUnavailable` when the reader fails. | `src/lib/foundation/machine_settings.py:46-55` |
| [`MachineFileError`](#interface-MachineFileError) | class | ×4 | ×4 | The machine file is refused; the message names the file and, if one is at fault, the entry. | `src/lib/foundation/machine_settings.py:19-20` |
| [`MachineSettingsUnavailable`](#interface-MachineSettingsUnavailable) | class | ×4 | ×4 | The reader itself failed, e.g. without `bun` on PATH: nothing is known about the machine file. | `src/lib/foundation/machine_settings.py:23-24` |
| [`MachineSettings`](#interface-MachineSettings) | class | ×1 | ×3 | The effective value of every entry; `packages/machine-settings/README.md` says what each means. | `src/lib/foundation/machine_settings.py:28-43` |
| [`READER`](#interface-READER) | constant | ×0 | ×0 |  | `src/lib/foundation/machine_settings.py:15` |
| [`REFUSED_EXIT_CODE`](#interface-REFUSED_EXIT_CODE) | constant | ×0 | ×0 |  | `src/lib/foundation/machine_settings.py:16` |

<a id="interface-machine_settings"></a>

**`machine_settings`** · `src/lib/foundation/machine_settings.py:46-55` · function · ×6 files · ×6 uses

```python
def machine_settings() -> MachineSettings
```

Read the settings; `MachineFileError` for a refused file, `MachineSettingsUnavailable` when the reader fails.

<a id="interface-MachineFileError"></a>

**`MachineFileError`** · `src/lib/foundation/machine_settings.py:19-20` · class · ×4 files · ×4 uses

```python
class MachineFileError(ValueError)
```

The machine file is refused; the message names the file and, if one is at fault, the entry.

<a id="interface-MachineSettingsUnavailable"></a>

**`MachineSettingsUnavailable`** · `src/lib/foundation/machine_settings.py:23-24` · class · ×4 files · ×4 uses

```python
class MachineSettingsUnavailable(RuntimeError)
```

The reader itself failed, e.g. without `bun` on PATH: nothing is known about the machine file.

<a id="interface-MachineSettings"></a>

**`MachineSettings`** · `src/lib/foundation/machine_settings.py:28-43` · class · ×1 files · ×3 uses

```python
class MachineSettings
```

The effective value of every entry; `packages/machine-settings/README.md` says what each means.

<a id="interface-READER"></a>

**`READER`** · `src/lib/foundation/machine_settings.py:15` · constant · ×0 files · ×0 uses

```python
READER
```

<a id="interface-REFUSED_EXIT_CODE"></a>

**`REFUSED_EXIT_CODE`** · `src/lib/foundation/machine_settings.py:16` · constant · ×0 files · ×0 uses

```python
REFUSED_EXIT_CODE
```
