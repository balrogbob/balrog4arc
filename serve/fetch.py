"""Fetches files from Hugging Face for the server (downloads.py), in a process of its own, so that stopping it is a pause.

It reads one line of JSON from its input: the list of files, each with repo, version, path, size, maybe sha256, and "to", where it goes. When its input ends it stops: the
server is gone or wants a pause. What was fetched stays in <to>.part, and the next start goes on there. The Hugging Face package can no longer do that by itself: its
hf_hub_download begins a stopped file again. So its transfer function is used, in pieces of 1 GiB, which also gets around its limit of 50 GB for one file."""
import hashlib, json, os, pathlib, sys, threading

os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_XET="1")
PIECE = 1 << 30


def say(**what): print(json.dumps(what), flush=True)


def fetch(job):
    from huggingface_hub import hf_hub_url
    from huggingface_hub.file_download import http_get
    from huggingface_hub.utils import build_hf_headers
    to, size, part = pathlib.Path(job["to"]), job["size"], pathlib.Path(job["to"] + ".part")
    if to.is_file() and to.stat().st_size == size: return
    to.parent.mkdir(parents=True, exist_ok=True)
    url, headers = hf_hub_url(job["repo"], job["path"], revision=job["version"]), build_hf_headers(token=False, library_name="balrog4arc")  # public files: no account is used
    with open(part, "ab") as f:
        if f.tell() > size or size < 1 << 24: f.truncate(0)  # small files come packed and in one go
        f.seek(0, 2)
        while (at := f.tell()) < size:
            n = min(PIECE, size - at)
            http_get(url, f, headers=headers | ({} if at == 0 and n == size else {"Range": f"bytes={at}-{at + n - 1}"}), expected_size=n)
            f.flush()
            if f.tell() != at + n: raise OSError(f"{to.name}: the server sent {f.tell() - at:,} bytes instead of {n:,}")
    say(event="checking", file=to.name)
    if want := job.get("sha256"):
        with open(part, "rb") as f: got = hashlib.file_digest(f, "sha256").hexdigest()
        if got != want:
            part.unlink()
            raise OSError(f"{to.name} arrived damaged and was removed: download it again")
    os.replace(part, to)
    say(event="file", file=to.name)


def join(parts, to):
    """One file from its parts, which are removed one by one, so that it needs room for one more part only."""
    first = pathlib.Path(parts[0]["to"])
    with open(first, "r+b") as f:
        at = parts[0]["size"]
        for p in parts[1:]:
            f.seek(at)
            f.truncate()
            with open(p["to"], "rb") as g:
                while b := g.read(1 << 24): f.write(b)
            at += p["size"]
        f.flush()
    os.replace(first, to)
    for p in parts[1:]: os.remove(p["to"])


def main():
    work = json.loads(sys.stdin.readline())
    threading.Thread(target=lambda: (sys.stdin.read(), os._exit(3)), daemon=True).start()
    try:
        for job in work["files"]: fetch(job)
        for j in work.get("join", []):
            if not os.path.isfile(j["to"]):
                say(event="checking", file=os.path.basename(j["to"]))
                join(j["parts"], j["to"])
    except ImportError: say(event="error", text="the package huggingface_hub is missing: python -m pip install -r requirements.txt")
    except Exception as x: say(event="error", text=(str(x).splitlines() or [type(x).__name__])[0][:300])
    else: say(event="done")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
