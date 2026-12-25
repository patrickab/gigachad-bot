"""The repository's own `factory.yaml` keeps the files that judge a factory task out of that task's reach.

`protected` replaces the factory's built-in list, so an entry missing here is not protected at all.
"""

from pathlib import Path

import yaml

FACTORY_YAML = Path(__file__).resolve().parents[1] / "factory.yaml"


def test_factory_yaml_protects_itself_and_the_factory_folder() -> None:
    config = yaml.safe_load(FACTORY_YAML.read_text())

    assert {"factory.yaml", ".factory/**"} <= set(config.get("protected", []))
