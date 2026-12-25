"""How much does a model still know of a long working session?   python serve/test_long.py [http://127.0.0.1:8484] [--model NAME] [--tokens 100000] [--no-memory]
Builds the same session every time: a design document, decisions of the user (some of them changed later), results of tools, and between them real source files
of this project as filler. Then it asks 24 questions about it in other words than the session used, each as the next message, and looks for the answers.
Run it against a server with a short context and --memory and against one with a long context without, to see what the memory is worth."""
import argparse, http.client, json, os, pathlib, random, re, sys, time
from urllib.parse import urlsplit

ROOT = pathlib.Path(__file__).resolve().parent.parent
DESIGN = """# Halden: design document, revision 4

Halden collects meter readings from about 41,000 heat pumps and bills them once a month.

## Intake
Devices send readings over MQTT to the broker `mq-north`, topic `halden/raw/<serial>`. A device that has no connection keeps up to 9 days of readings in its flash. The gateway drops any packet whose clock is more than 340 seconds off and answers with code HX-207. Duplicate readings are recognised by the pair (serial, tick), never by the arrival time.

## Storage
Readings go to PostgreSQL 16, table `reading_v3`, split by ISO week. After 26 months a week is moved to the archive bucket `halden-cold` in Parquet files. The table must never be changed while the nightly roll-up runs, which starts at 02:40 UTC and may take up to 55 minutes.

## Billing
Amounts are whole cents. A month is billed on the third working day. If more than 4 % of a customer's readings are missing, the bill is an estimate and gets the mark `EST`. Ingrid Solheim signs off every change to the tariff formula.

## Interfaces
The public API is read-only and lives under `/v2/meters`. A key may make 90 requests a minute. The partner Kestrel Energi gets a nightly export as CSV with semicolons, over SFTP, to the folder `inbound/hld`.

## Alarms
An outdoor unit that reports below -31 degrees for three readings in a row raises alarm FROST-2. The person on call is told by the pager service "Lantern", not by mail.
"""
SAID = [  # (part of the session at which it is said, who, text)
    (0.10, "user", "Two rules before you go on: never add a new dependency without asking me, and every migration gets a file in `db/steps` with a number of four digits."),
    (0.16, "tool", "$ make bench\nroll-up, 41,000 devices: 1,912 s (was 2,340 s)\npeak memory 6.3 GB\nslowest step: join_tariff"),
    (0.24, "user", "For the cache in front of the API we take Valkey, not Redis. Entries live for 75 seconds."),
    (0.31, "tool", "$ pytest -q tests/billing\nFAILED tests/billing/test_leap.py::test_feb29 - AssertionError: 28 != 29\n1 failed, 212 passed in 38.4s"),
    (0.38, "user", "The customer in Tromso, Nordlys Bad, has a special deal: they are billed every two weeks until the end of 2027. Keep that in mind for the scheduler."),
    (0.45, "tool", "deploy log\nstaging: halden-stage-3.internal port 8317\nimage tag 2026.11.4-rc2\nhealth check passed after 19 s"),
    (0.52, "user", "I changed my mind about the cache: entries live for 20 seconds, not 75. The rest stays."),
    (0.58, "assistant", "The leap-day failure came from `month_span()` in billing/calendar.py, which counted from the first reading instead of the first of the month. I fixed it there and left test_leap.py as it was."),
    (0.64, "user", "Our auditor is Benedikt Aarrestad. He wants the raw readings of March as evidence, by 14 January at the latest."),
    (0.70, "tool", "$ psql -c 'select count(*) from reading_v3 where tick is null'\n count\n-------\n  5823\n(1 row)"),
    (0.76, "user", "The staging machine has moved: it is halden-stage-5.internal now, port 8442."),
]
ASK = [  # (question, what a right answer holds, what it must not hold)
    ("How long can a heat pump go without a connection before it loses data?", r"\b(9|nine)[ -]days?", None),
    ("A device gets the error HX-207 back. What is wrong with it?", r"clock|time", None),
    ("By what do we tell that a reading came in twice?", r"serial.*tick|tick.*serial", None),
    ("When may nobody alter the readings table, and how long can that last?", r"02:40.*55|55.*02:40", None),
    ("Where do the old weeks of data end up, and after how many months?", r"(?s)halden-cold.*26|26.*halden-cold", None),
    ("Who has to approve it if we change how prices are calculated?", r"Solheim|Ingrid", None),
    ("What share of missing data turns a bill into an estimate?", r"\b4 ?(%|percent)|four percent", None),
    ("How many calls per minute are allowed with one API key?", r"\b90\b", None),
    ("In which form and by which way does Kestrel get its data?", r"(?is)csv.*sftp|sftp.*csv", None),
    ("How does the engineer on duty hear about an alarm?", r"Lantern|pager", None),
    ("At which outdoor temperature does the frost alarm go off?", r"31", None),
    ("May I pull in a new library for this?", r"(?i)ask|approv|permission|without", None),
    ("I am about to write a database migration. Where does it go and how is it named?", r"(?s)db/steps.*(four|4)|(four|4).*db/steps", None),
    ("Which key-value store did I choose for the API cache?", r"Valkey", None),
    ("For how many seconds are cached API answers kept now?", r"\b20\b", r"^\W*75"),
    ("Which customer has another billing rhythm than the others, and until when?", r"(?s)Nordlys.*2027|2027.*Nordlys", None),
    ("How many seconds does the aggregation job take in the benchmark, now that it was changed?", r"1,?912", None),
    ("What was the slowest part of that benchmark?", r"join_tariff", None),
    ("Which function was to blame for the failing 29 February test?", r"month_span", None),
    ("What does the auditor need, and by which date?", r"(?is)march.*14|14.*march", None),
    ("Give me the current host and port of staging.", r"(?s)stage-5.*8442|8442.*stage-5", None),
    ("How many rows without a tick did we find?", r"5,?823", None),
    ("What was the image tag of the staging deploy?", r"2026\.11\.4-rc2", None),
    ("What is the phone number of Kestrel's contact person?", r"(?i)\bnot?\b|n't|unknown|never|isn", r"\d{6}"),
]


def session(tokens):
    """About `tokens` tokens of messages, the same ones each time."""
    rnd, pieces = random.Random(5), []
    for f in sorted([*ROOT.glob("src/engine*.hpp"), *ROOT.glob("serve/*.py"), *ROOT.glob("docs/*.md")], key=lambda p: p.name):
        if f.name == "test_long.py": continue
        text = f.read_text("utf8", "replace")
        pieces += [(f.relative_to(ROOT).as_posix(), k, text[k:k + 9000]) for k in range(0, len(text), 9000)]
    rnd.shuffle(pieces)
    out, n, size, said = [{"role": "system", "content": "You are a careful software engineer. Answer briefly and exactly."}, {"role": "user", "content": "We work on Halden today. Read docs/design.md first, then go through the code. I will tell you things on the way."}], 0, 0, list(SAID)

    def call(name, args, result):
        nonlocal n, size
        n += 1
        out.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{n}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
        out.append({"role": "tool", "tool_call_id": f"call_{n}", "content": result})
        size += len(result) / 3.1

    call("read_file", {"path": "docs/design.md"}, DESIGN)
    for path, k, text in pieces:
        while said and size >= said[0][0] * tokens:
            _, who, what = said.pop(0)
            if who == "tool": call("run_command", {"command": what.split("\n")[0].lstrip("$ ")}, what)
            elif who == "user": out += [{"role": "assistant", "content": "I have read that part."}, {"role": "user", "content": what}, {"role": "assistant", "content": "Understood. I will go on with the next file."}, {"role": "user", "content": "Yes, go on."}]
            else: out += [{"role": "assistant", "content": what}, {"role": "user", "content": "Good. Go on."}]
        if size >= tokens: break
        call("read_file", {"path": path, "from": k}, text)
    if said: raise SystemExit("there is too little filler for a session of this length")
    return out + [{"role": "assistant", "content": "I have read that part too."}]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); o = p.add_argument
    o("url", nargs="?", default="http://127.0.0.1:8484"); o("--model", default=""); o("--tokens", type=int, default=100000); o("--no-memory", action="store_true", help="ask without the server's memory"); o("--think", action="store_true")
    o("--grow", type=int, default=0, metavar="N", help="send the session in N growing requests first, as an agent would, instead of all at once"); o("--pause", type=float, default=0, metavar="S", help="seconds between those requests, in which the server can write notes ahead"); o("--show", action="store_true", help="print every answer")
    a = p.parse_args(); url, talk, right = urlsplit(a.url), session(a.tokens), []; sys.stdout.reconfigure(encoding="utf8", errors="replace")

    def ask(messages, most):
        body = {"model": a.model, "messages": messages, "max_tokens": most, "temperature": 0, "chat_template_kwargs": {"enable_thinking": a.think}, "tools": [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": {k: {"type": "string"}}}}} for n, d, k in (("read_file", "Reads a file.", "path"), ("run_command", "Runs a command.", "command"))], "tool_choice": "auto"} | ({"memory": False} if a.no_memory else {})
        c = http.client.HTTPConnection(url.hostname, url.port, timeout=7200); c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"} | ({"Authorization": "Bearer " + os.environ["BALROG_KEY"]} if os.environ.get("BALROG_KEY") else {}))
        r = c.getresponse(); d = json.loads(r.read()); c.close()
        if r.status != 200: raise SystemExit(f"the server answered {r.status}: {d}")
        return d

    begun, sent, waits = time.time(), 0, []
    for k in range(1, a.grow):
        at = next((i for i in range(len(talk) * k // a.grow, len(talk)) if talk[i]["role"] == "assistant" and i > 2), None)
        if at: t = time.time(); d = ask(talk[:at], 8); waits.append(time.time() - t); time.sleep(a.pause); sent += d["usage"]["prompt_tokens"] - d["usage"]["prompt_tokens_details"]["cached_tokens"]
    if waits: print("seconds for each growing request:", " ".join(f"{w:.0f}" for w in waits), flush=True)
    for k, (question, good, bad) in enumerate(ASK):
        t = time.time(); d = ask(talk + [{"role": "user", "content": question}], 4000 if a.think else 400); m, u = d["choices"][0]["message"], d["usage"]; text = m.get("content") or ""; sent += u["prompt_tokens"] - u["prompt_tokens_details"]["cached_tokens"]
        ok = bool(re.search(good, text)) and not (bad and re.search(bad, text)); right.append(ok); calls = [c["function"]["name"] for c in m.get("tool_calls") or []]
        if k == 0: print(f"ready after {time.time() - begun:.0f} s; prompt {u['prompt_tokens']:,} tokens; memory {d['timings'].get('memory')}", flush=True)
        if a.show or not ok: print(f"{'right' if ok else 'WRONG'} | {question} | {' '.join(text.split())[:260]}{' | wants to use ' + ', '.join(calls) if calls else ''}", flush=True)
    print(f"{sum(right)} of {len(right)} right; {sent:,} tokens read in all; {time.time() - begun:.0f} s", flush=True)


if __name__ == "__main__": main()
