"""HTTP checks through the published port of the web container (AFT-026).

Includes the regression tests for DNS rebinding: a request that names any other
host than localhost or 127.0.0.1 must be refused before it reaches the API.
Every problem is collected, so one run shows all of them.
"""

from __future__ import annotations

import http.client
import json
import sys

PORT = int(sys.argv[1])
QUESTION = json.dumps({"question": "How does the turn and lunge start?"}).encode()
JSON = {"Content-Type": "application/json"}
ASK = "/api/v1/ask"
HEALTH = "/api/v1/health"

ACCEPTED = [
    "localhost",
    f"localhost:{PORT}",
    "127.0.0.1",
    f"127.0.0.1:{PORT}",
    f"LOCALHOST:{PORT}",
    "localhost:8080",
]
REFUSED = [
    "evil.example",
    f"evil.example:{PORT}",
    f"localhost.evil.example:{PORT}",
    f"127.0.0.1.evil.example:{PORT}",
    f"evil-localhost:{PORT}",
    "127.0.0.2",
    "0.0.0.0",
    f"[::1]:{PORT}",
    "192.168.1.10",
    "web:8080",
    "api:8000",
]

problems: list[str] = []


def request(
    method: str,
    path: str,
    host: str | None = f"localhost:{PORT}",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", PORT, timeout=70)
    try:
        connection.putrequest(method, path, skip_host=True)
        if host is not None:
            connection.putheader("Host", host)
        for name, value in (headers or {}).items():
            connection.putheader(name, value)
        if body is not None:
            connection.putheader("Content-Length", str(len(body)))
        connection.endheaders(body)
        response = connection.getresponse()
        found = {name.lower(): value for name, value in response.getheaders()}
        return response.status, found, response.read()
    finally:
        connection.close()


def check(name: str, actual: object, expected: object) -> None:
    if actual == expected:
        print(f"ok  {name}")
    else:
        problems.append(name)
        print(f"FAIL {name}: got {actual!r}, expected {expected!r}")


def pages() -> None:
    status, headers, body = request("GET", "/")
    check("the page is served", (status, b'id="root"' in body), (200, True))
    check("content security policy", "content-security-policy" in headers, True)
    check("license notices", request("GET", "/THIRD-PARTY-LICENSES.txt")[0], 200)
    for path in ("/docs", "/openapi.json", "/unknown"):
        check(f"{path} is not served", request("GET", path)[0], 404)


def questions() -> int:
    accepted = 0
    for host in ACCEPTED:
        check(f"Host {host!r}: page", request("GET", "/", host)[0], 200)
        check(f"Host {host!r}: health", request("GET", HEALTH, host)[0], 200)
        status, _, body = request("POST", ASK, host, QUESTION, JSON)
        accepted += 1
        answer = json.loads(body) if status == 200 else {}
        check(
            f"Host {host!r}: question",
            (status, answer.get("provider"), answer.get("rag_status")),
            (200, "mock", "generated"),
        )
    check("citations are resolved", answer.get("citation_status"), "resolved")
    cited = [c["publication_number"] for c in answer.get("citations", [])]
    check("citations name the synthetic publication", set(cited), {"ATP 99-0-0-1"})

    for host in REFUSED:
        check(f"Host {host!r}: page refused", request("GET", "/", host)[0], 421)
        check(f"Host {host!r}: health refused", request("GET", HEALTH, host)[0], 421)
        status, _, body = request("POST", ASK, host, QUESTION, JSON)
        check(
            f"Host {host!r}: question refused",
            (status, b"citations" in body),
            (421, False),
        )
    # Invalid HTTP: Nginx refuses it before it chooses a server.
    check("an empty Host is refused", request("GET", HEALTH, "")[0], 400)
    check("a missing Host is refused", request("GET", HEALTH, None)[0], 400)

    status, _, body = request("POST", ASK, body=b'{"question": " "}', headers=JSON)
    accepted += 1
    check("an empty question is refused by the API", status, 422)
    status, _, _ = request("POST", ASK, body=b"x" * 40_000, headers=JSON)
    check("a large body is refused by Nginx", status, 413)
    return accepted


def main() -> None:
    if "--api-stopped" in sys.argv:
        check("a stopped API is a 502", request("GET", HEALTH)[0], 502)
    else:
        pages()
        print(f"questions accepted: {questions()}")
    if problems:
        sys.exit(f"{len(problems)} checks failed")


if __name__ == "__main__":
    main()
