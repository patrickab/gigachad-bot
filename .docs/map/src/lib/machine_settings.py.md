# `src/lib/machine_settings.py`

This machine's settings for Python code: the values of `packages/machine-settings`, asked through its shell reader.

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/websocket_origin.py`](../backend/websocket_origin.py.md)
- [`src/lib/app_slots.py`](app_slots.py.md)
- [`src/lib/factory_preview.py`](factory_preview.py.md)
- [`src/lib/workspace_preview.py`](workspace_preview.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MachineFileError`](#interface-MachineFileError) | class | ×4 | ×4 | The machine file is refused; the message names the file and, if one is at fault, the entry. | `src/lib/machine_settings.py:19-20` |
| [`MachineSettingsUnavailable`](#interface-MachineSettingsUnavailable) | class | ×4 | ×4 | The reader itself failed, e.g. without `bun` on PATH: nothing is known about the machine file. | `src/lib/machine_settings.py:23-24` |
| [`machine_settings`](#interface-machine_settings) | function | ×4 | ×4 | Read the settings; `MachineFileError` for a refused file, `MachineSettingsUnavailable` when the reader fails. | `src/lib/machine_settings.py:45-54` |
| [`MachineSettings`](#interface-MachineSettings) | class | ×1 | ×3 | The effective value of every entry; `packages/machine-settings/README.md` says what each means. | `src/lib/machine_settings.py:28-42` |
| [`READER`](#interface-READER) | constant | ×0 | ×0 |  | `src/lib/machine_settings.py:15` |
| [`REFUSED_EXIT_CODE`](#interface-REFUSED_EXIT_CODE) | constant | ×0 | ×0 |  | `src/lib/machine_settings.py:16` |

<a id="interface-MachineFileError"></a>

**`MachineFileError`** · `src/lib/machine_settings.py:19-20` · class · ×4 files · ×4 uses

```python
class MachineFileError(ValueError)
```

The machine file is refused; the message names the file and, if one is at fault, the entry.

<a id="interface-MachineSettingsUnavailable"></a>

**`MachineSettingsUnavailable`** · `src/lib/machine_settings.py:23-24` · class · ×4 files · ×4 uses

```python
class MachineSettingsUnavailable(RuntimeError)
```

The reader itself failed, e.g. without `bun` on PATH: nothing is known about the machine file.

<a id="interface-machine_settings"></a>

**`machine_settings`** · `src/lib/machine_settings.py:45-54` · function · ×4 files · ×4 uses

```python
def machine_settings() -> MachineSettings
```

Read the settings; `MachineFileError` for a refused file, `MachineSettingsUnavailable` when the reader fails.

<a id="interface-MachineSettings"></a>

**`MachineSettings`** · `src/lib/machine_settings.py:28-42` · class · ×1 files · ×3 uses

```python
class MachineSettings
```

The effective value of every entry; `packages/machine-settings/README.md` says what each means.

<a id="interface-READER"></a>

**`READER`** · `src/lib/machine_settings.py:15` · constant · ×0 files · ×0 uses

```python
READER
```

<a id="interface-REFUSED_EXIT_CODE"></a>

**`REFUSED_EXIT_CODE`** · `src/lib/machine_settings.py:16` · constant · ×0 files · ×0 uses

```python
REFUSED_EXIT_CODE
```
