#!/usr/bin/env python3
"""One OpenAI endpoint in front of several Strata serves, with a memory-bandwidth gate.

On a unified-memory box (DGX Spark, Jetson AGX Thor) two engines decoding at the same time share one
LPDDR bus and the CPU cores: measured on a Thor, Qwen IQ3_S alone 10.0 tok/s and Hy4 SQ-64 alone
7.7 tok/s, both together 4.1 + 4.1.  A gate that lets one engine generate at a time gives every
request its single-serve speed back and only costs queueing - which is what a robot usually wants
(the two models answer different tasks, and neither wants to be at half speed).

    GATE=global   one request in flight across ALL upstreams   (each request at full speed)
    GATE=model    one request in flight per upstream           (default; no cross-engine slowdown
                  only if the engines do not fight for the bus - measure it, see tools/thor/README.md)
    GATE=none     plain proxy

    UPSTREAMS='qwen3.8-flash-next-iq3_s=http://127.0.0.1:8081;hy4-flash-sq-64=http://127.0.0.1:8084' \
    API_KEYS='qwen3.8-flash-next-iq3_s=<key>;hy4-flash-sq-64=<key>' \
    PORT=8080 GATE=global QUEUE_MAX=8 python3 tools/thor/gate_proxy.py

Routes on the model name in the request ("auto" goes to the first upstream), merges /v1/models,
proxies /health, streams SSE through.  Standard library only.
"""
import http.client
import http.server
import json
import os
import queue
import socketserver
import sys
import threading
import urllib.parse

UPSTREAMS = []      # [(name, base_url, api_key)]
GATE = os.environ.get("GATE", "model")           # global | model | none
QUEUE_MAX = int(os.environ.get("QUEUE_MAX", "8"))
TIMEOUT = float(os.environ.get("UP_TIMEOUT", "1800"))


def parse_env(spec, keys=""):
    out = []
    keymap = {}
    for part in [p for p in (keys or "").split(";") if p.strip()]:
        k, _, v = part.partition("=")
        keymap[k.strip()] = v.strip()
    for part in [p for p in (spec or "").split(";") if p.strip()]:
        name, _, url = part.partition("=")
        out.append((name.strip(), url.strip().rstrip("/"), keymap.get(name.strip(), "")))
    return out


class Gate:
    """FIFO admission. `slots` is a semaphore; global mode shares one, model mode one per name."""

    def __init__(self):
        self.lock = threading.Lock()
        self.sems = {}

    def _sem(self, name):
        with self.lock:
            if GATE == "global":
                name = "*"
            if name not in self.sems:
                self.sems[name] = threading.Semaphore(1)
            return self.sems[name]

    def acquire(self, name, block=True):
        sem = self._sem(name)
        if not sem.acquire(blocking=block):
            return None
        return sem

    @staticmethod
    def release(sem):
        if sem is not None:
            sem.release()


G = Gate()


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    # ------------------------------------------------------------- helpers
    def _body(self):
        n = int(self.headers.get("content-length") or 0)
        return self.rfile.read(n) if n else b""

    def _upstream_for(self, model):
        if not UPSTREAMS:
            return None
        if model and model != "auto":
            for u in UPSTREAMS:
                if u[0] == model or model.startswith(u[0]):
                    return u
        return UPSTREAMS[0]

    def _fetch(self, url, timeout=10):
        p = urllib.parse.urlparse(url)
        conn = http.client.HTTPConnection(p.hostname, p.port or 80, timeout=timeout)
        conn.request("GET", p.path or "/", headers={"Accept": "application/json"})
        r = conn.getresponse()
        data = r.read()
        conn.close()
        return r.status, data

    def _send_json(self, code, obj):
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    # ------------------------------------------------------------- routes
    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/health":
            states = {}
            for name, base, _ in UPSTREAMS:
                try:
                    code, data = self._fetch(base + "/health")
                    states[name] = json.loads(data.decode()) if code == 200 else {"status": code}
                except Exception as e:
                    states[name] = {"status": "down", "error": str(e)}
            up = any(v.get("status") == "ok" for v in states.values())
            return self._send_json(200 if up else 503,
                                   {"status": "ok" if up else "degraded", "gate": GATE, "upstreams": states})
        if path == "/v1/models":
            models, seen = [], set()
            for name, base, key in UPSTREAMS:
                try:
                    code, data = self._fetch(base + "/v1/models")
                    for m in json.loads(data.decode()).get("data", []):
                        if m.get("id") not in seen:
                            seen.add(m.get("id"))
                            models.append(m)
                except Exception as e:
                    self.log_message("models fetch failed for %s: %s", name, e)
            return self._send_json(200, {"object": "list", "data": models})
        return self._send_json(404, {"error": "not found"})

    def do_POST(self):
        body = self._body()
        try:
            req = json.loads(body.decode()) if body else {}
        except Exception:
            return self._send_json(400, {"error": "body is not JSON"})
        up = self._upstream_for(str(req.get("model", "auto")))
        if up is None:
            return self._send_json(503, {"error": "no upstream configured"})
        name, base, key = up
        p = urllib.parse.urlparse(base)
        sem = G.acquire(name, block=False)
        if sem is None:
            # someone else is using the bus: queue briefly, then say so instead of letting both crawl
            sem = G.acquire(name, block=True)
        if sem is None:
            return self._send_json(503, {"error": "upstream busy", "model": name})
        try:
            conn = http.client.HTTPConnection(p.hostname, p.port or 80, timeout=TIMEOUT)
            headers = {"content-type": "application/json", "accept": "application/json",
                       "connection": "close"}
            if key:
                headers["authorization"] = "Bearer " + key
            conn.request(self.command, self.path, body=body, headers=headers)
            resp = conn.getresponse()
            self.send_response(resp.status, resp.reason or "")
            chunked = False
            for h, v in resp.getheaders():
                if h.lower() in ("transfer-encoding",):
                    chunked = (v.lower() == "chunked")
                    continue
                if h.lower() in ("connection", "content-length", "keep-alive"):
                    continue
                self.send_header(h, v)
            if chunked or resp.getheader("content-length") is None:
                self.send_header("transfer-encoding", "chunked")
                self.end_headers()
                while True:
                    part = resp.read1(65536) if hasattr(resp, "read1") else resp.read(4096)
                    if not part:
                        break
                    self.wfile.write(b"%x\r\n" % len(part) + part + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            else:
                self.send_header("content-length", resp.getheader("content-length"))
                self.end_headers()
                self.wfile.write(resp.read())
            conn.close()
        except Exception as e:
            self.log_message("upstream %s failed: %s", name, e)
            try:
                self._send_json(502, {"error": "upstream failed", "model": name, "detail": str(e)})
            except Exception:
                pass
        finally:
            Gate.release(sem)


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    global UPSTREAMS
    UPSTREAMS = parse_env(os.environ.get("UPSTREAMS", ""), os.environ.get("API_KEYS", ""))
    if not UPSTREAMS:
        sys.exit("UPSTREAMS='name=http://127.0.0.1:8081;name2=http://127.0.0.1:8084' is required")
    port = int(os.environ.get("PORT", "8080"))
    print("gate=%s queue_max=%d upstreams=%s" % (GATE, QUEUE_MAX, ", ".join(u[0] for u in UPSTREAMS)))
    for name, base, key in UPSTREAMS:
        print("  %-28s %s %s" % (name, base, "key" if key else "no key"))
    Server(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
