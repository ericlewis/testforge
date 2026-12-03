"""Pure-stdlib async RFC 6455 WebSocket client (`ws://` and `wss://`) for Hub <-> DO streaming."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import ssl
import struct
from typing import Any
from urllib.parse import urlparse

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class WebSocketError(RuntimeError):
    """Raised on RFC 6455 handshake or transport failure."""


class AsyncWebSocketClient:
    """Minimal asyncio RFC 6455 WebSocket client with text JSON helpers and ping/pong."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._reader = reader
        self._writer = writer
        self._closed = False
        self._write_lock = asyncio.Lock()

    @classmethod
    async def connect(
        cls,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout: float = 15.0,
    ) -> "AsyncWebSocketClient":
        parsed = urlparse(url)
        if parsed.scheme not in ("ws", "wss"):
            raise ValueError(f"Unsupported WebSocket URL scheme: {url!r}")
        host = parsed.hostname
        if not host:
            raise ValueError(f"Missing hostname in WebSocket URL: {url!r}")
        use_tls = parsed.scheme == "wss"
        port = parsed.port or (443 if use_tls else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        ssl_ctx = ssl.create_default_context() if use_tls else None
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, ssl=ssl_ctx, server_hostname=host if use_tls else None),
            timeout=timeout,
        )

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        expected_accept = base64.b64encode(hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()).decode("ascii")

        req_headers = {
            "Host": f"{host}:{port}" if parsed.port else host,
            "Upgrade": "websocket",
            "Connection": "Upgrade",
            "Sec-WebSocket-Key": key,
            "Sec-WebSocket-Version": "13",
            "User-Agent": "testforge-linear-agent/0.1",
        }
        for k, v in (headers or {}).items():
            req_headers[k] = v

        raw_req = (
            f"GET {path} HTTP/1.1\r\n"
            + "".join(f"{k}: {v}\r\n" for k, v in req_headers.items())
            + "\r\n"
        ).encode("utf-8")
        writer.write(raw_req)
        await asyncio.wait_for(writer.drain(), timeout=timeout)

        status_line = (await asyncio.wait_for(reader.readline(), timeout=timeout)).decode("latin1").strip()
        if "101" not in status_line:
            writer.close()
            raise WebSocketError(f"WebSocket upgrade rejected: {status_line}")

        resp_headers: dict[str, str] = {}
        while True:
            line = await asyncio.wait_for(reader.readline(), timeout=timeout)
            if not line or line in (b"\r\n", b"\n"):
                break
            decoded = line.decode("latin1").strip()
            if ":" in decoded:
                hk, hv = decoded.split(":", 1)
                resp_headers[hk.strip().lower()] = hv.strip()

        if resp_headers.get("sec-websocket-accept") != expected_accept:
            writer.close()
            raise WebSocketError("WebSocket handshake failed Sec-WebSocket-Accept verification")

        return cls(reader, writer)

    @property
    def closed(self) -> bool:
        return self._closed

    async def _send_frame(self, opcode: int, payload: bytes) -> None:
        if self._closed:
            raise WebSocketError("Cannot write to closed WebSocket")
        mask_key = os.urandom(4)
        length = len(payload)
        header = bytearray([0x80 | (opcode & 0x0F)])
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
        async with self._write_lock:
            self._writer.write(bytes(header) + masked)
            await self._writer.drain()

    async def send_text(self, text: str) -> None:
        await self._send_frame(0x1, text.encode("utf-8"))

    async def send_json(self, obj: Any) -> None:
        await self.send_text(json.dumps(obj))

    async def send_ping(self, data: bytes = b"hb") -> None:
        await self._send_frame(0x9, data)

    async def recv_text(self, *, timeout: float | None = None) -> str | None:
        fragments: list[bytes] = []
        current_opcode: int | None = None
        while True:
            fut = self._read_frame()
            frame = await (asyncio.wait_for(fut, timeout=timeout) if timeout is not None else fut)
            if frame is None:
                self._closed = True
                return None
            fin, opcode, payload = frame
            if opcode == 0x8:
                self._closed = True
                try:
                    await self._send_frame(0x8, b"")
                except Exception:
                    pass
                return None
            if opcode == 0x9:
                await self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:
                continue
            if opcode in (0x1, 0x2):
                fragments = [payload]
                current_opcode = opcode
            elif opcode == 0x0:
                if current_opcode is None:
                    continue
                fragments.append(payload)
            else:
                continue
            if fin:
                full = b"".join(fragments)
                if current_opcode == 0x1:
                    return full.decode("utf-8", errors="replace")
                return full.decode("utf-8", errors="replace")

    async def _read_frame(self) -> tuple[bool, int, bytes] | None:
        try:
            head = await self._reader.readexactly(2)
        except asyncio.IncompleteReadError:
            return None
        b1, b2 = head[0], head[1]
        fin = bool(b1 & 0x80)
        opcode = b1 & 0x0F
        masked = bool(b2 & 0x80)
        length = b2 & 0x7F
        if length == 126:
            length = struct.unpack("!H", await self._reader.readexactly(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", await self._reader.readexactly(8))[0]
        mask_key = await self._reader.readexactly(4) if masked else b""
        payload = await self._reader.readexactly(length) if length else b""
        if masked:
            payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
        return fin, opcode, payload

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                await self._send_frame(0x8, b"")
            except Exception:
                pass
        try:
            self._writer.close()
            await self._writer.wait_closed()
        except Exception:
            pass
