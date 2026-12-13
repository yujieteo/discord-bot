"""In-process AF_UNIX loopback transport fallback for unit tests.

Some hardened CI runners (such as NixOS self-hosted runners with strict packet
filtering) drop TCP SYN packets to ``127.0.0.1:<ephemeral_port>`` with
``ETIMEDOUT`` even for same-process mock servers.

When a fast 0.25s loopback TCP probe succeeds, this module is a complete no-op
and all tests exercise native ``127.0.0.1`` TCP sockets. When loopback TCP is
unavailable (or when ``CAPY_FORCE_UNIX_LOOPBACK=1`` is set to test the fallback
directly), same-process ``aiohttp.web.TCPSite(..., "127.0.0.1", 0)`` servers
listen on a process-private ``AF_UNIX`` socket and ``aiohttp.TCPConnector``
routes requests for those exact registered synthetic loopback ports to the
matching Unix socket — preserving 100% real HTTP/1.1, chunked streaming,
headers, and WebSocket framing without touching production code.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import itertools
import os
import shutil
import socket
import tempfile
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web

_LOCKED_PROBE: bool | None = None
_INSTALLED = False
_SOCK_DIR: Path | None = None
_PORT_COUNTER = itertools.count(45000)
_UNIX_PORTS: dict[int, str] = {}
_SITE_INFO: dict[int, tuple[int, str]] = {}


def loopback_tcp_available(timeout: float = 0.25) -> bool:
    """Return True if a same-process TCP connection to 127.0.0.1 succeeds."""
    global _LOCKED_PROBE
    if os.environ.get("CAPY_FORCE_UNIX_LOOPBACK", "").strip() in {"1", "true", "yes"}:
        return False
    if _LOCKED_PROBE is not None:
        return _LOCKED_PROBE

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        cli.settimeout(timeout)
        cli.connect(("127.0.0.1", port))
        conn, _ = srv.accept()
        conn.close()
        _LOCKED_PROBE = True
    except OSError:
        _LOCKED_PROBE = False
    finally:
        with contextlib.suppress(OSError):
            cli.close()
        with contextlib.suppress(OSError):
            srv.close()
    return _LOCKED_PROBE


class _FakeLoopbackSocket:
    def __init__(self, port: int) -> None:
        self._port = port

    def getsockname(self) -> tuple[str, int]:
        return ("127.0.0.1", self._port)


class _UnixServerProxy:
    """Wrap an asyncio Unix server so ``sockets[0].getsockname()`` works."""

    def __init__(self, inner: asyncio.AbstractServer, port: int) -> None:
        self._inner = inner
        self.sockets = (_FakeLoopbackSocket(port),)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _ensure_sock_dir() -> Path:
    global _SOCK_DIR
    if _SOCK_DIR is None:
        _SOCK_DIR = Path(tempfile.mkdtemp(prefix="capy-loopback-"))
        atexit.register(lambda p=_SOCK_DIR: shutil.rmtree(p, ignore_errors=True))
    return _SOCK_DIR


def install_if_needed() -> bool:
    """Install the AF_UNIX loopback fallback if TCP 127.0.0.1 is unavailable.

    Returns True if the fallback was installed (or already installed), False if
    native TCP loopback is available and untouched.
    """
    global _INSTALLED
    if _INSTALLED:
        return True
    if loopback_tcp_available():
        return False

    orig_site_start = web.TCPSite.start
    orig_site_stop = web.TCPSite.stop
    orig_create_direct = aiohttp.TCPConnector._create_direct_connection

    async def _patched_site_start(self: web.TCPSite) -> None:
        host = getattr(self, "_host", None)
        if host not in ("127.0.0.1", "localhost"):
            await orig_site_start(self)
            return
        await web.BaseSite.start(self)
        loop = asyncio.get_running_loop()
        server = self._runner.server
        assert server is not None
        req_port = int(getattr(self, "_port", 0) or 0)
        port = req_port if req_port > 0 else next(_PORT_COUNTER)
        sock_path = str(_ensure_sock_dir() / f"s-{os.getpid()}-{port}.sock")
        with contextlib.suppress(OSError):
            os.unlink(sock_path)
        unix_srv = await loop.create_unix_server(
            server,
            path=sock_path,
            ssl=self._ssl_context,
            backlog=self._backlog,
        )
        _UNIX_PORTS[port] = sock_path
        _SITE_INFO[id(self)] = (port, sock_path)
        self._server = _UnixServerProxy(unix_srv, port)  # type: ignore[assignment]
        self._bound_port = port  # type: ignore[attr-defined]

    async def _patched_site_stop(self: web.TCPSite) -> None:
        info = _SITE_INFO.pop(id(self), None)
        try:
            await orig_site_stop(self)
        finally:
            if info is not None:
                port, sock_path = info
                _UNIX_PORTS.pop(port, None)
                with contextlib.suppress(OSError):
                    os.unlink(sock_path)

    async def _patched_create_direct(
        self: aiohttp.TCPConnector,
        req: Any,
        traces: Any,
        timeout: Any,
        *,
        client_error: type[Exception] = aiohttp.ClientConnectorError,
    ) -> Any:
        host = req.url.raw_host
        port = req.port
        if host in ("127.0.0.1", "localhost") and isinstance(port, int):
            sock_path = _UNIX_PORTS.get(port)
            if sock_path is not None:
                try:
                    transp, proto = await self._loop.create_unix_connection(
                        self._factory, sock_path
                    )
                    return transp, proto
                except OSError as exc:
                    raise client_error(req.connection_key, exc) from exc
        return await orig_create_direct(
            self, req, traces, timeout, client_error=client_error
        )

    web.TCPSite.start = _patched_site_start  # type: ignore[method-assign]
    web.TCPSite.stop = _patched_site_stop  # type: ignore[method-assign]
    aiohttp.TCPConnector._create_direct_connection = _patched_create_direct  # type: ignore[method-assign]
    _INSTALLED = True
    return True
