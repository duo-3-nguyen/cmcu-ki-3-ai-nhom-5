"""Minimal zero-dependency Jupyter Server client (REST + RFC 6455 WebSocket) for Kaggle Jupyter Proxy."""
import base64
import json
import os
import socket
import ssl
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_URL_FILE = BASE_DIR / "Kaggle's Jupyter Server - VSCode Compatible URL.txt"
FALLBACK_URL_FILE = BASE_DIR / "kaggle_url.txt"
KERNEL_FILE = BASE_DIR / ".kaggle_kernel_id.txt"


def get_base_url() -> str:
    url_file = DEFAULT_URL_FILE if DEFAULT_URL_FILE.exists() else FALLBACK_URL_FILE
    return url_file.read_text(encoding="utf-8").strip().rstrip("/")


def api_request(method: str, path: str, data: dict | None = None) -> tuple[int, dict | list | str]:
    url = f"{get_base_url()}{path}"
    body = json.dumps(data).encode("utf-8") if data is not None else None
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            return resp.status, json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            return resp.status, raw


def get_or_create_kernel() -> str:
    _, kernels = api_request("GET", "/api/kernels")
    if isinstance(kernels, list) and kernels:
        kid = kernels[0]["id"]
        KERNEL_FILE.write_text(kid, encoding="utf-8")
        return kid
    _, created = api_request("POST", "/api/kernels", {"name": "python3"})
    kid = created["id"]
    KERNEL_FILE.write_text(kid, encoding="utf-8")
    return kid


class SimpleWebSocket:
    def __init__(self, ws_url: str, timeout: float = 300.0):
        parsed = urllib.parse.urlparse(ws_url)
        use_tls = parsed.scheme == "wss"
        host = parsed.hostname
        port = parsed.port or (443 if use_tls else 80)
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query

        raw_sock = socket.create_connection((host, port), timeout=30)
        if use_tls:
            ctx = ssl.create_default_context()
            self.sock = ctx.wrap_socket(raw_sock, server_hostname=host)
        else:
            self.sock = raw_sock
        self.sock.settimeout(timeout)

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n"
            f"\r\n"
        )
        self.sock.sendall(req.encode("ascii"))

        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("WebSocket handshake closed unexpectedly")
            resp += chunk
        header_part, self._buf = resp.split(b"\r\n\r\n", 1)
        status_line = header_part.split(b"\r\n", 1)[0].decode("latin1")
        if "101" not in status_line:
            raise ConnectionError(f"WebSocket handshake failed: {status_line}\n{header_part.decode('latin1', 'replace')}")

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise ConnectionError("WebSocket closed while reading")
            self._buf += chunk
        out = self._buf[:n]
        self._buf = self._buf[n:]
        return out

    def send_text(self, text: str):
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def _send_pong(self, payload: bytes):
        mask = os.urandom(4)
        header = bytearray([0x8A, 0x80 | len(payload)]) + bytearray(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def recv_message(self) -> str | None:
        fragments = []
        while True:
            b1, b2 = self._recv_exact(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else None
            payload = self._recv_exact(length)
            if mask:
                payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
            if opcode == 0x8:
                return None
            if opcode == 0x9:
                self._send_pong(payload)
                continue
            if opcode == 0xA:
                continue
            fragments.append(payload)
            if fin:
                return b"".join(fragments).decode("utf-8", errors="replace")

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


def execute_code(code: str, kernel_id: str | None = None, timeout: float = 600.0) -> tuple[list[dict], int | None]:
    kid = kernel_id or get_or_create_kernel()
    base = get_base_url()
    ws_base = base.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
    session_id = uuid.uuid4().hex
    ws = SimpleWebSocket(f"{ws_base}/api/kernels/{kid}/channels?session_id={session_id}", timeout=timeout)

    msg_id = uuid.uuid4().hex
    req = {
        "header": {
            "msg_id": msg_id,
            "username": "agent",
            "session": session_id,
            "msg_type": "execute_request",
            "version": "5.3",
        },
        "parent_header": {},
        "metadata": {},
        "content": {
            "code": code,
            "silent": False,
            "store_history": True,
            "user_expressions": {},
            "allow_stdin": False,
            "stop_on_error": True,
        },
        "buffers": [],
        "channel": "shell",
    }

    outputs: list[dict] = []
    exec_count = None
    got_reply = False
    got_idle = False

    try:
        ws.send_text(json.dumps(req))
        while not (got_reply and got_idle):
            raw = ws.recv_message()
            if raw is None:
                break
            msg = json.loads(raw)
            if msg.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            mtype = msg.get("msg_type")
            content = msg.get("content", {})
            if mtype == "stream":
                text = content.get("text", "")
                print(text, end="", flush=True)
                outputs.append({"output_type": "stream", "name": content.get("name", "stdout"), "text": text.splitlines(keepends=True)})
            elif mtype in ("display_data", "execute_result"):
                out = {
                    "output_type": mtype,
                    "data": content.get("data", {}),
                    "metadata": content.get("metadata", {}),
                }
                if mtype == "execute_result":
                    out["execution_count"] = content.get("execution_count")
                    exec_count = content.get("execution_count")
                outputs.append(out)
                if "text/plain" in out["data"]:
                    print(out["data"]["text/plain"], flush=True)
            elif mtype == "error":
                outputs.append({
                    "output_type": "error",
                    "ename": content.get("ename", "Error"),
                    "evalue": content.get("evalue", ""),
                    "traceback": content.get("traceback", []),
                })
                print(f"\n[ERROR] {content.get('ename')}: {content.get('evalue')}", flush=True)
                for tb in content.get("traceback", []):
                    print(tb, flush=True)
            elif mtype == "execute_reply":
                exec_count = content.get("execution_count", exec_count)
                got_reply = True
            elif mtype == "status" and content.get("execution_state") == "idle":
                got_idle = True
    finally:
        ws.close()

    return outputs, exec_count


def run_notebook(nb_path: str, img_dir: str | None = None, cell_indices: list[int] | None = None):
    p = Path(nb_path)
    nb = json.loads(p.read_text(encoding="utf-8"))
    kid = get_or_create_kernel()
    img_out = Path(img_dir) if img_dir else BASE_DIR / "outputs" / p.stem
    img_out.mkdir(parents=True, exist_ok=True)
    img_counter = 0

    for idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        if cell_indices is not None and idx not in cell_indices:
            continue
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        print(f"\n=== Running cell {idx} ===", flush=True)
        outputs, exec_count = execute_code(src, kernel_id=kid)
        cell["execution_count"] = exec_count
        cell["outputs"] = outputs
        for out in outputs:
            data = out.get("data", {})
            if "image/png" in data:
                img_counter += 1
                img_path = img_out / f"cell_{idx}_img_{img_counter}.png"
                b64 = data["image/png"]
                if isinstance(b64, list):
                    b64 = "".join(b64)
                img_path.write_bytes(base64.b64decode(b64))
                print(f"[Saved image: {img_path}]", flush=True)
            if out.get("output_type") == "error":
                p.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
                sys.exit(1)

    p.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== Finished {p.name} ===", flush=True)


def run_py(py_path: str, img_dir: str | None = None):
    p = Path(py_path)
    src = p.read_text(encoding="utf-8")
    kid = get_or_create_kernel()
    img_out = Path(img_dir) if img_dir else BASE_DIR / "outputs" / p.stem
    img_out.mkdir(parents=True, exist_ok=True)
    outputs, _ = execute_code(src, kernel_id=kid)
    img_counter = 0
    for out in outputs:
        data = out.get("data", {})
        if "image/png" in data:
            img_counter += 1
            img_path = img_out / f"{p.stem}_{img_counter}.png"
            b64 = data["image/png"]
            if isinstance(b64, list):
                b64 = "".join(b64)
            img_path.write_bytes(base64.b64decode(b64))
            print(f"[Saved image: {img_path}]", flush=True)
        if out.get("output_type") == "error":
            sys.exit(1)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "status":
        code, st = api_request("GET", "/api/status")
        print("STATUS:", code, json.dumps(st, indent=2))
        _, kernels = api_request("GET", "/api/kernels")
        print("KERNELS:", json.dumps(kernels, indent=2))
    elif cmd == "exec":
        code_str = sys.argv[2]
        execute_code(code_str)
    elif cmd == "run_nb":
        nb_path = sys.argv[2]
        cells = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
        run_notebook(nb_path, cell_indices=cells)
    elif cmd == "run_py":
        py_path = sys.argv[2]
        img_dir = sys.argv[3] if len(sys.argv) > 3 else None
        run_py(py_path, img_dir)
    else:
        print("Unknown command:", cmd)
        sys.exit(1)


if __name__ == "__main__":
    main()
