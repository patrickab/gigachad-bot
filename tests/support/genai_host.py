"""A token file and a fake transport that stand in for genai-host, which a test serves with fixed answers per request."""

from pathlib import Path

import httpx
import pytest

from lib.model_access import genai_host

TOKEN = "secret-token"
AUTHORIZED = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture(name="genai_host_token")
def genai_host_token_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "genai-host.token"
    path.write_text(f"{TOKEN}\n")
    monkeypatch.setenv("GENAI_HOST_TOKEN_FILE", str(path))
    return path


class FakeGenaiHost:
    """Answers requests once `handle` is genai-host's transport, and keeps them in order.

    answers : dict[str, tuple[int, object]] | tuple[int, object]
        dict -> `(status, body)` per `"METHOD /path"`, any other request fails as a refused connection
        tuple -> `(status, body)` for every request
        A body is sent as JSON, None is an empty body.
    """

    def __init__(self, answers: dict[str, tuple[int, object]] | tuple[int, object]) -> None:
        self.answers = answers
        self.requests: list[httpx.Request] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.answers
        if isinstance(answer, dict):
            key = f"{request.method} {request.url.path}"
            if key not in answer:
                raise httpx.ConnectError("refused", request=request)
            answer = answer[key]
        status, body = answer
        return httpx.Response(status) if body is None else httpx.Response(status, json=body)


def serve_genai_host(
    monkeypatch: pytest.MonkeyPatch, answers: dict[str, tuple[int, object]] | tuple[int, object]
) -> FakeGenaiHost:
    fake = FakeGenaiHost(answers)
    monkeypatch.setattr(genai_host, "_transport", httpx.MockTransport(fake.handle))
    return fake
