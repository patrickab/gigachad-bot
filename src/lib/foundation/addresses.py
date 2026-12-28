"""The app's ports and loopback addresses, as `deploy/addresses.json` of this checkout defines them.

No environment variable changes them here: a caller whose address can be overridden applies that itself.
"""

from dataclasses import dataclass
import json
from pathlib import Path

ADDRESSES_FILE = Path(__file__).resolve().parents[3] / "deploy" / "addresses.json"
ADDRESS_SECTIONS = ("development", "production", "shared")


@dataclass(frozen=True)
class Address:
    host: str
    port: int

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


_content = json.loads(ADDRESSES_FILE.read_text(encoding="utf-8"))
_addresses = {
    section: {entry: Address(**fields) for entry, fields in _content[section].items()} for section in ADDRESS_SECTIONS
}
_tailnet_ports: dict[str, int] = _content["tailnetPorts"]

PREVIEW_PORTS = range(_content["previewPorts"]["first"], _content["previewPorts"]["last"] + 1)


def address(section: str, entry: str) -> Address:
    """The address of *entry* in one of `ADDRESS_SECTIONS`; an unknown name raises `KeyError`."""
    return _addresses[section][entry]


def tailnet_port(entry: str) -> int:
    """The HTTPS port under which Tailscale Serve offers *entry*; an unknown name raises `KeyError`."""
    return _tailnet_ports[entry]
