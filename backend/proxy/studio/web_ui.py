"""Landing page and browser UI-grant cookie helpers for the native proxy.

Extracted from the budgeted ``dataplane.py``; behavior is unchanged.  The
browser UI grant only ever authorizes GET/HEAD passthrough so an engine UI can
load its assets without putting an inference key in every URL.
"""

from __future__ import annotations

from http.cookies import SimpleCookie
from typing import Any, Callable
from urllib.parse import parse_qs, quote

from backend.proxy.studio.cors import cors_headers
from backend.proxy.studio.request_query import strip_credential_pairs
from backend.proxy.studio.request_shaping import model_route

# Cookie holding the inference key for browser navigation of engine UIs,
# which cannot attach Authorization headers to page navigation or asset GETs.
# HttpOnly (page scripts cannot read it), SameSite=Lax (no cross-site POST),
# and it only ever grants GET/HEAD passthrough — never admin or inference.
UI_COOKIE = "studio_ui_grant"

_LANDING = """<!doctype html>
<html><head><meta charset="utf-8"><title>Studio inference proxy</title>
<meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="font-family: system-ui, sans-serif; margin: 2rem; max-width: 46rem">
<h1>Studio inference proxy</h1>
<p>This port is served by Studio's native proxy. Engine interfaces appear here
once their model is running.</p>
<p id="auth" hidden>Access keys are enabled. Paste an inference key (stored in
this browser only): <input id="key" type="password" size="40"
autocomplete="off"><button id="save">Save</button></p>
<ul id="models"></ul>
<script>
async function load() {
  const list = document.getElementById('models');
  const auth = document.getElementById('auth');
  const key = localStorage.getItem('studio-proxy-key') || '';
  const url = '/running' + (key ? '?key=' + encodeURIComponent(key) : '');
  let data;
  try {
    const r = await fetch(url);
    if (r.status === 401 || r.status === 403) { auth.hidden = false; return; }
    data = await r.json();
  } catch (e) { return; }
  auth.hidden = true;
  for (const item of data.running || []) {
    const li = document.createElement('li');
    const a = document.createElement('a');
    a.href = '/ui/' + encodeURIComponent(item.model) + '/' +
      (key ? '?key=' + encodeURIComponent(key) : '');
    a.textContent = item.model + ' (' + item.state + ')';
    li.appendChild(a);
    list.appendChild(li);
  }
}
document.getElementById('save').addEventListener('click', () => {
  localStorage.setItem('studio-proxy-key', document.getElementById('key').value.trim());
  document.getElementById('models').innerHTML = '';
  load();
});
load();
</script></body></html>
"""


async def landing_page(send: Callable, *, origin: str = "") -> None:
    body = _LANDING.encode()
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [
                (b"content-type", b"text/html; charset=utf-8"),
                (b"content-length", str(len(body)).encode()),
                *cors_headers(origin),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


def query_key(scope: dict[str, Any]) -> str:
    for key, values in parse_qs(scope.get("query_string", b"").decode("latin-1")).items():
        if key.lower() in ("key", "api_key") and values:
            return values[0].strip()
    return ""


def ui_cookie_value(request_headers: dict[str, str]) -> str:
    cookie = SimpleCookie()
    try:
        cookie.load(request_headers.get("cookie", ""))
    except ValueError:
        return ""
    morsel = cookie.get(UI_COOKIE)
    return morsel.value if morsel else ""


def ui_cookie_grants(request_headers: dict[str, str], verify_token: Callable[[str], bool]) -> bool:
    """True when the UI grant cookie carries a valid inference key.

    Grants browser navigation (GET/HEAD) only: callers must check the method
    before consulting this, and admin routes never see it.
    """
    value = ui_cookie_value(request_headers)
    return bool(value and verify_token(value))


async def redirect_with_ui_cookie(
    send: Callable, scope: dict[str, Any], key: str, origin: str
) -> None:
    """Set the UI grant cookie and re-enter the path with ?key= stripped."""
    query = strip_credential_pairs(scope.get("query_string", b"").decode("latin-1"))
    location = scope.get("path", "/")
    if query:
        location += "?" + query
    await send(
        {
            "type": "http.response.start",
            "status": 302,
            "headers": [
                (b"location", location.encode("latin-1")),
                (
                    b"set-cookie",
                    (
                        f"{UI_COOKIE}={quote(key, safe='')}; Path=/ui/{quote(model_route(scope.get('path', '/'))[0], safe='')}/; HttpOnly; SameSite=Lax"
                    ).encode("latin-1"),
                ),
                (b"content-length", b"0"),
                *cors_headers(origin),
            ],
        }
    )
    await send({"type": "http.response.body", "body": b""})


__all__ = [
    "UI_COOKIE",
    "landing_page",
    "query_key",
    "redirect_with_ui_cookie",
    "ui_cookie_grants",
    "ui_cookie_value",
]
