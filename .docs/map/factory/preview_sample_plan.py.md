# `factory/preview_sample_plan.py`

Gives a claimed app a made-up factory plan of its sample repository, so that its factory views have content.

Called by factory/preview_seed.py. It installs the preview's stand-in for the factory command and has preview_sample_plan.ts write the plan's records.

Consumes:
- The stand-in and folder layout of src/lib/previews/preview_plans.py
- `bun` on PATH

Provides:
- `add_sample_plan`, refusing a repository or memory store outside the app's data folder

Facts:
- Plan approval is switched off in the stand-in, as the sample repository has a factory.yaml and an approval would start the plan

## Directory

- [`factory/`](../factory.md)

## Imports

- [`src/lib/previews/preview_plans.py`](../src/lib/previews/preview_plans.py.md)

## Imported by

- [`factory/preview_seed.py`](preview_seed.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`add_sample_plan`](#interface-add_sample_plan) | function | ×1 | ×1 | Show a sample plan of the git repository *repository* in the app with the data folder *data_folder*. | `factory/preview_sample_plan.py:35-54` |
| [`PLAN_NAME`](#interface-PLAN_NAME) | constant | ×0 | ×0 |  | `factory/preview_sample_plan.py:30` |
| [`RECORDS_SCRIPT`](#interface-RECORDS_SCRIPT) | constant | ×0 | ×0 |  | `factory/preview_sample_plan.py:31` |
| [`WHOLE_MACHINE`](#interface-WHOLE_MACHINE) | constant | ×0 | ×0 |  | `factory/preview_sample_plan.py:32` |

<a id="interface-add_sample_plan"></a>

**`add_sample_plan`** · `factory/preview_sample_plan.py:35-54` · function · ×1 files · ×1 uses

```python
def add_sample_plan(repository: Path, data_folder: Path, stores: Path) -> None
```

Show a sample plan of the git repository *repository* in the app with the data folder *data_folder*.

<a id="interface-PLAN_NAME"></a>

**`PLAN_NAME`** · `factory/preview_sample_plan.py:30` · constant · ×0 files · ×0 uses

```python
PLAN_NAME
```

<a id="interface-RECORDS_SCRIPT"></a>

**`RECORDS_SCRIPT`** · `factory/preview_sample_plan.py:31` · constant · ×0 files · ×0 uses

```python
RECORDS_SCRIPT
```

<a id="interface-WHOLE_MACHINE"></a>

**`WHOLE_MACHINE`** · `factory/preview_sample_plan.py:32` · constant · ×0 files · ×0 uses

```python
WHOLE_MACHINE
```
