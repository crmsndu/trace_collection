from __future__ import annotations

import json
import os
import select
import socket
import socketserver
import sys
import time
from http.server import BaseHTTPRequestHandler
from urllib.parse import urlsplit


DEFAULT_ALLOWED_HOSTS = ("api.anthropic.com",)


def _allowed_hosts() -> set[str]:
    raw = os.environ.get("ALLOWED_HOSTS", ",".join(DEFAULT_ALLOWED_HOSTS))
    return {item.strip().lower() for item in raw.split(",") if item.strip()}


ALLOWED_HOSTS = _allowed_hosts()
BUFFER_SIZE = 64 * 1024


def log_event(**event: object) -> None:
    event.setdefault("ts", time.time())
    sys.stdout.write(json.dumps(event, sort_keys=True) + "\n")
    sys.stdout.flush()


def is_allowed(host: str) -> bool:
    host = host.strip("[]").lower().rstrip(".")
    return host in ALLOWED_HOSTS


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: object) -> None:
        log_event(
            event="http_server_log",
            client=self.client_address[0],
            message=fmt % args,
        )

    def do_CONNECT(self) -> None:
        host, _, port_text = self.path.partition(":")
        port = int(port_text or "443")
        if not is_allowed(host) or port != 443:
            log_event(
                event="blocked_connect",
                client=self.client_address[0],
                host=host,
                port=port,
            )
            self.send_error(403, "CONNECT target not allowed")
            return

        log_event(
            event="allowed_connect",
            client=self.client_address[0],
            host=host,
            port=port,
        )
        try:
            upstream = socket.create_connection((host, port), timeout=30)
        except OSError as exc:
            log_event(event="connect_error", host=host, port=port, error=str(exc))
            self.send_error(502, "Unable to connect upstream")
            return

        self.send_response(200, "Connection Established")
        self.end_headers()
        self._tunnel(upstream)
        self.close_connection = True

    def do_GET(self) -> None:
        self._handle_plain_http()

    def do_POST(self) -> None:
        self._handle_plain_http()

    def do_PUT(self) -> None:
        self._handle_plain_http()

    def do_PATCH(self) -> None:
        self._handle_plain_http()

    def do_DELETE(self) -> None:
        self._handle_plain_http()

    def _handle_plain_http(self) -> None:
        parsed = urlsplit(self.path)
        host = parsed.hostname or self.headers.get("Host", "").split(":", 1)[0]
        port = parsed.port or 80
        if not host or not is_allowed(host) or port != 80:
            log_event(
                event="blocked_http",
                client=self.client_address[0],
                method=self.command,
                host=host,
                port=port,
                target=self.path,
            )
            self.send_error(403, "HTTP target not allowed")
            return

        log_event(
            event="allowed_http",
            client=self.client_address[0],
            method=self.command,
            host=host,
            port=port,
            target=self.path,
        )
        try:
            upstream = socket.create_connection((host, port), timeout=30)
        except OSError as exc:
            log_event(event="http_connect_error", host=host, port=port, error=str(exc))
            self.send_error(502, "Unable to connect upstream")
            return

        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        request_line = f"{self.command} {path} HTTP/1.1\r\n"
        upstream.sendall(request_line.encode("ascii"))
        for key, value in self.headers.items():
            if key.lower() in {"proxy-connection", "connection"}:
                continue
            upstream.sendall(f"{key}: {value}\r\n".encode("latin-1"))
        upstream.sendall(b"Connection: close\r\n\r\n")

        length = int(self.headers.get("Content-Length", "0") or "0")
        if length:
            upstream.sendall(self.rfile.read(length))

        try:
            while True:
                data = upstream.recv(BUFFER_SIZE)
                if not data:
                    break
                self.connection.sendall(data)
        finally:
            upstream.close()
            self.close_connection = True

    def _tunnel(self, upstream: socket.socket) -> None:
        sockets = [self.connection, upstream]
        try:
            while True:
                readable, _, errored = select.select(sockets, [], sockets, 300)
                if errored or not readable:
                    return
                for sock in readable:
                    other = upstream if sock is self.connection else self.connection
                    data = sock.recv(BUFFER_SIZE)
                    if not data:
                        return
                    other.sendall(data)
        finally:
            upstream.close()


class ThreadingTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    host = os.environ.get("PROXY_HOST", "0.0.0.0")
    port = int(os.environ.get("PROXY_PORT", "8080"))
    log_event(event="proxy_start", host=host, port=port, allowed_hosts=sorted(ALLOWED_HOSTS))
    with ThreadingTCPServer((host, port), ProxyHandler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
