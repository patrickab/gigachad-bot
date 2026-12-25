"""The proxy to the repo-map explorer: access, paths, queries, content types and failures."""

import unittest
from unittest.mock import patch

import httpx

from backend.identity import get_request_identity
from backend.routes import repo_map
from tests.support.routes import request_identity, route_client


class RepoMapExplorerTests(unittest.TestCase):
    def get(
        self,
        path: str,
        answer: httpx.Response | Exception,
        has_host_access: bool = True,
        headers: dict[str, str] | None = None,
    ) -> tuple[httpx.Response, list[httpx.Request]]:
        requests: list[httpx.Request] = []

        def handle(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if isinstance(answer, Exception):
                raise answer
            return answer

        overrides = {get_request_identity: request_identity(has_host_access)}
        client = route_client(repo_map.router, overrides=overrides)
        with patch.object(repo_map.explorer, "transport", httpx.MockTransport(handle)), client:
            return client.get(path, headers=headers), requests

    def test_the_page_keeps_its_content_type(self) -> None:
        page = httpx.Response(200, text="<html></html>", headers={"content-type": "text/html; charset=utf-8"})
        response, requests = self.get("/api/repo-map/explorer/", page)
        self.assertEqual((response.status_code, response.text), (200, "<html></html>"))
        self.assertEqual(response.headers["content-type"], "text/html; charset=utf-8")
        self.assertEqual(requests[0].url.path, "/")

    def test_a_held_revision_is_revalidated_by_the_explorer(self) -> None:
        unchanged = httpx.Response(304, headers={"etag": '"r1"'})
        response, requests = self.get("/api/repo-map/explorer/api/graph", unchanged, headers={"if-none-match": 'W/"r1"'})
        self.assertEqual(requests[0].headers["if-none-match"], '"r1"')
        self.assertEqual((response.status_code, response.headers["etag"]), (304, 'W/"r1"'))

    def test_a_document_request_keeps_its_path_and_query(self) -> None:
        response, requests = self.get("/api/repo-map/explorer/api/page?repository=a%20b&node=src%2Flib", httpx.Response(200, json={}))
        self.assertEqual(response.headers["content-type"], "application/json")
        self.assertEqual(requests[0].url.path, "/api/page")
        self.assertEqual(dict(requests[0].url.params), {"repository": "a b", "node": "src/lib"})

    def test_a_refusal_keeps_its_status_and_an_unreachable_explorer_is_503(self) -> None:
        refusal = self.get("/api/repo-map/explorer/nope", httpx.Response(404, text="Not found"))[0]
        self.assertEqual((refusal.status_code, refusal.text), (404, "Not found"))
        self.assertEqual(self.get("/api/repo-map/explorer/", httpx.ConnectError("refused"))[0].status_code, 503)

    def test_a_login_without_host_access_is_refused_before_the_explorer_is_asked(self) -> None:
        for path in ("", "api/repositories"):
            response, requests = self.get(f"/api/repo-map/explorer/{path}", httpx.Response(200, json=[]), has_host_access=False)
            self.assertEqual((response.status_code, requests), (403, []))
