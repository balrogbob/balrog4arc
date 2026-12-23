"""Connects this server to a relay (relay.py), so that it can be used through the relay's address without an open port here.

All connections go out from here. One reports how this computer is doing; a few wait for requests, which are then asked of the server on this computer,
with a secret made at each start that tells it where they come from. What may be asked is limited here too, whatever the relay sends.

Run by itself, it connects another OpenAI-compatible server on this computer, such as Balrog4CPU or llama.cpp's llama-server (Python 3.9 or newer):

    BALROG_RELAY_KEY=... python3 link.py --relay https://relay.example.com --server http://127.0.0.1:8080"""
import argparse, asyncio, http.client, ipaddress, json, os, secrets, ssl, sys, threading, time
from urllib.parse import urlsplit
from relay import BEAT, BODY_LIMIT, HEAD_LIMIT, LINE, PASSED, PING, PONG, SILENT, UPGRADE, VERSION, Refused, pieces, read_head, shut

WAITING, MOST = 4, 64  # connections that wait for requests, and all of them together
MARK = "X-Balrog-Relay"


class LinkError(Exception): pass


def check(url, key, ca):
    """Takes the relay's address apart, and refuses what would send the key and conversations in the open."""
    u = urlsplit(url if "://" in url else "https://" + url)
    if u.scheme not in ("http", "https") or not u.hostname or u.path not in ("", "/") or u.query or u.username: raise LinkError("--relay is an address such as https://relay.example.com")
    if not key: raise LinkError("--relay needs this computer's key in BALROG_RELAY_KEY. On the relay: python3 relay.py --add-machine NAME")
    try: near = ipaddress.ip_address(u.hostname).is_private
    except ValueError: near = u.hostname == "localhost"
    if u.scheme == "http" and not near: raise LinkError("--relay with http:// sends the key and all conversations unencrypted: use https://, or a private address in your own network")
    context = None
    if u.scheme == "https":
        try: context = ssl.create_default_context(cafile=ca)
        except (OSError, ssl.SSLError) as x: raise LinkError(f"--relay-ca cannot be read: {x}")
    return u.hostname, u.port or (443 if context else 80), context


class Link:
    def __init__(self, target, key, address, report, head=None):
        """target: from check(). address: this server's own (host, port). report(): what to tell the relay; its "waiting" counts all
        requests here, and those that came from the relay are taken off again, because the relay knows them. head: a header line for
        the server, instead of the mark that this program's own server knows."""
        (self.host, self.port, self.context), self.key, self.address, self.report = target, key, address, report
        self.secret, self.id, self.state, self.error = secrets.token_urlsafe(32), secrets.token_hex(8), "connecting", ""
        self.head = f"{MARK}: {self.secret}\r\n" if head is None else head
        self.waiting, self.all, self.up, self.loop, self.done, self.busy = 0, set(), None, None, 0, 0
        threading.Thread(target=lambda: asyncio.run(self.run()), daemon=True).start()

    def about(self): return {"host": self.host, "state": self.state, "error": self.error, "done": self.done}

    def close(self):
        if self.loop:
            try: self.loop.call_soon_threadsafe(self.end.set)
            except RuntimeError: pass

    async def open(self, kind):
        r, w = await asyncio.wait_for(asyncio.open_connection(self.host, self.port, limit=LINE, ssl=self.context), 20)
        try:
            w.write(f"GET /relay/link HTTP/1.1\r\nHost: {self.host}\r\nConnection: Upgrade\r\nUpgrade: {UPGRADE}\r\nAuthorization: Bearer {self.key}\r\nX-Version: {VERSION}\r\nX-Kind: {kind}\r\nX-Instance: {self.id}\r\n\r\n".encode())
            head = await asyncio.wait_for(read_head(r), 20)
            if not head: raise ConnectionError("the relay closed the connection")
            status = head[0].split(" ")[1]
            if status != "101":
                raw = b"".join([d async for d in pieces(r, head[1])])
                try: why = json.loads(raw)["error"]["message"]
                except (ValueError, KeyError, TypeError): why = "is this the relay's address?"
                raise LinkError(f"the relay refused (HTTP {status}): {why}")
            return r, w
        except BaseException:
            shut(w)
            raise

    async def run(self):
        self.loop, self.end, self.up, self.need = asyncio.get_running_loop(), asyncio.Event(), asyncio.Event(), asyncio.Event()
        jobs = [asyncio.ensure_future(self.reports()), asyncio.ensure_future(self.keep())]
        await self.end.wait()
        for t in (*jobs, *self.all): t.cancel()
        await asyncio.gather(*jobs, *self.all, return_exceptions=True)

    async def reports(self):
        wait = 1
        while True:
            w, t = None, time.time()
            try:
                r, w = await self.open("control")
                last, sent = None, 0
                while True:
                    told = self.report()
                    now = json.dumps(told if "others" in told else {**told, "others": max(0, told["waiting"] - self.busy)})
                    if now != last or time.time() - sent > BEAT:
                        w.write(now.encode() + b"\n")
                        await w.drain()
                        if await asyncio.wait_for(r.readline(), SILENT) != b"ok\n": raise ConnectionError("the relay closed the connection")
                        last, sent = now, time.time()
                        if self.state != "ready":
                            self.state, self.error, wait = "ready", "", 1
                            print(f"connected to the relay {self.host}", flush=True)
                            self.up.set()
                    await asyncio.sleep(0.5)
            except (OSError, EOFError, ValueError, LinkError, Refused, asyncio.TimeoutError) as x:
                why = str(x) or type(x).__name__
                if self.state == "ready" or why != self.error: print(f"no connection to the relay {self.host}, trying again: {why[:300]}", file=sys.stderr, flush=True)
                self.state, self.error = "connecting", why[:300]
                self.up.clear()
            finally:
                if w: shut(w)
            await asyncio.sleep(wait + secrets.randbelow(1000) / 1000)
            wait = min(wait * 2, 30)

    async def keep(self):
        """Keeps enough connections waiting."""
        while True:
            await self.up.wait()
            while self.waiting < WAITING and len(self.all) < MOST:
                self.waiting += 1
                t = asyncio.ensure_future(self.wait())
                self.all.add(t)
                t.add_done_callback(self.all.discard)
            self.need.clear()
            try: await asyncio.wait_for(self.need.wait(), 2)
            except asyncio.TimeoutError: pass

    async def wait(self):
        """One connection: waits for a request, has it answered, and ends."""
        w, waits = None, True
        try:
            r, w = await self.open("work")
            line = b"\n"
            while line == b"\n":
                line = await asyncio.wait_for(r.readline(), PING + PONG + 20)
                if line == b"\n":
                    w.write(b"\n")
                    await w.drain()
            if not line: return
            self.waiting, waits = self.waiting - 1, False
            self.need.set()
            head = json.loads(line)
            if not 0 <= head["length"] <= BODY_LIMIT: return
            raw = await r.readexactly(head["length"])
            job = asyncio.ensure_future(self.ask(head, raw, w))
            left = asyncio.ensure_future(r.read(1))  # the relay sends nothing more: this ends when it hangs up, and then nobody waits for the reply
            await asyncio.wait({job, left}, return_when=asyncio.FIRST_COMPLETED)
            for t in (job, left): t.cancel()
            await asyncio.gather(job, left, return_exceptions=True)
            self.done += 1
        except (OSError, EOFError, ValueError, KeyError, TypeError, LinkError, Refused, asyncio.TimeoutError):
            if waits: await asyncio.sleep(1)
        finally:
            if waits: self.waiting -= 1
            self.need.set()
            if w:
                try:
                    w.close()
                    await asyncio.wait_for(w.wait_closed(), 5)
                except (OSError, asyncio.TimeoutError): pass

    async def ask(self, head, raw, out):
        """Has the server on this computer answer a request, and sends the answer back as it comes."""
        path, kind = head["path"], str(head.get("type") or "application/json")
        if path not in PASSED or any(c in kind for c in "\r\n"): return
        self.busy += 1
        w = None
        try:
            r, w = await asyncio.open_connection(*self.address, limit=HEAD_LIMIT)
            w.write(f"POST {path} HTTP/1.1\r\nHost: {self.address[0]}:{self.address[1]}\r\nConnection: close\r\nContent-Type: {kind}\r\nContent-Length: {len(raw)}\r\n{self.head}\r\n".encode("latin1") + raw)
            await w.drain()
            got = await read_head(r)
            if not got: return
            out.write(json.dumps({"status": int(got[0].split(" ")[1]), "type": got[1].get("content-type", "application/json")}).encode() + b"\n")
            async for d in pieces(r, got[1]):
                out.write(len(d).to_bytes(4, "big") + d)
                await out.drain()
            out.write(bytes(4))
            await out.drain()
        finally:
            self.busy -= 1
            if w: shut(w)


class Other:
    """What to tell the relay about a server that is not balrog4arc's."""
    def __init__(self, address, key):
        self.address, self.key, self.link, self.last = address, key, None, {"model": None, "state": "stopped", "waiting": 0, "others": 0, "omni": False, "resumes": False, "models": []}
        threading.Thread(target=self.watch, daemon=True).start()

    def get(self, path):
        c = http.client.HTTPConnection(*self.address, timeout=10)
        try:
            c.request("GET", path, headers={"Authorization": "Bearer " + self.key} if self.key else {})
            r = c.getresponse()
            v = json.loads(r.read() or b"{}")
            return r.status, v if isinstance(v, dict) else {}
        finally: c.close()

    def watch(self):
        rows, props = [], {}
        while True:
            try:
                before = self.link.busy if self.link else 0
                status, health = self.get("/health")
                busy, before = health.get("slots_processing") or 0, max(before, self.link.busy if self.link else 0)
                up = status in (200, 404)  # 503: it is loading its model. 404: it has no such page, but it is there
                if up:
                    rows = [m for m in self.get("/v1/models")[1].get("data") or [] if isinstance(m, dict) and m.get("id")]
                    try: props = self.get("/props")[1]
                    except (OSError, ValueError, http.client.HTTPException): pass
                context = props.get("n_ctx") or (props.get("default_generation_settings") or {}).get("n_ctx") or 0
                sees = bool((props.get("modalities") or {}).get("vision"))
                self.last = {"model": rows[0]["id"] if rows else None, "state": "ready" if up else "loading", "waiting": busy, "others": max(0, busy - before), "omni": False, "resumes": False,
                             "models": [{"id": m["id"], "state": "ready" if up else "loading", "context": (m.get("meta") or {}).get("n_ctx") or context, "vision": sees, "usable": up} for m in rows]}
            except TimeoutError: pass  # llama-server can be too busy with a prompt to say how it is
            except (OSError, ValueError, TypeError, AttributeError, http.client.HTTPException):
                self.last = self.last | {"state": "stopped", "models": [m | {"state": "stopped", "usable": False} for m in self.last["models"]]}
            time.sleep(3)


def main():
    p = argparse.ArgumentParser(description="Connects an OpenAI-compatible server on this computer to a relay. balrog4arc needs only its option --relay.")
    p.add_argument("--relay", required=True, metavar="URL", help="the relay's address. This computer's key is read from BALROG_RELAY_KEY")
    p.add_argument("--relay-ca", metavar="FILE", help="the certificate to trust (PEM), if the relay has made its own")
    p.add_argument("--server", default="http://127.0.0.1:8080", help="the server to connect (default http://127.0.0.1:8080). Its own API key, if it has one, is read from BALROG_SERVER_KEY")
    a = p.parse_args()
    u, own = urlsplit(a.server), os.environ.get("BALROG_SERVER_KEY", "").strip()
    if u.scheme != "http" or not u.hostname: sys.exit("--server is an address such as http://127.0.0.1:8080")
    try: target = check(a.relay, os.environ.get("BALROG_RELAY_KEY", "").strip(), a.relay_ca)
    except LinkError as x: sys.exit(str(x))
    address = u.hostname, u.port or 80
    other = Other(address, own)
    other.link = Link(target, os.environ["BALROG_RELAY_KEY"].strip(), address, lambda: other.last, f"Authorization: Bearer {own}\r\n" if own else "")
    try:
        while True: time.sleep(3600)
    except KeyboardInterrupt: pass


if __name__ == "__main__": main()
