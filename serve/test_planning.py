"""Does a model get stuck when it has to plan? Gives a running server long planning tasks with many moving parts, as an agent that hands out work gets them,
and counts the replies that go in circles.   python serve/test_planning.py [http://127.0.0.1:8484] [--model NAME] [--seeds 2] [--tasks 3] [--max 8000]
The model plays an orchestrator with four workers. Its calls are answered by a small simulation, for up to --turns replies. Sampling is the model's own
unless --temperature is given. A reply counts as "in circles" when the server's loop guard steps in (so do not start the server with --allow-repeats)."""
import argparse, http.client, json, os, sys, time
from urllib.parse import urlsplit

GUARD = "I am going in circles, so I stop thinking here"
SYSTEM = """You are the orchestrator of a software team of four workers: ada, bo, cy and di. You never write code yourself. You split the work into tasks, hand them out with the assign tool, collect results with the collect tool, and call finish once everything is done.
Rules: a worker does one task at a time. Two tasks that touch the same file must never run at the same time. A task may only start when all tasks it depends on are done. Only cy may touch the database schema. di has no network access. Every change must be reviewed by a worker who did not write it."""
TASKS = ["""We move our billing service from one large module to three. Today billing.py (4,100 lines) holds invoices, tax rules, currency conversion, PDF output and the nightly job; web.py, cron.py, reports.py and admin.py import from it in 61 places. Wanted: invoices.py, tax.py and money.py, no behaviour change, no downtime, and at no point may a deploy be impossible for longer than an hour.
Known problems: tax.py and invoices.py need each other (a rounding rule asks the invoice for its currency). Prices are floats in the database and must become whole cents, for 2.3 million rows, while the nightly job keeps running at 02:00 and takes 95 minutes. The PDF library may only be updated together with the font files, which are in another repository. Two customers rely on a bug: negative lines are rounded towards zero for them. Tests cover 38 % and take 40 minutes; reports.py has none.
Plan the whole work, then hand out the first round of tasks. Consider which tasks block others, what can go wrong at each deploy, and how to go back.""",
"""A warehouse app must work offline from 1 March; today is 6 January. Scanners (Android 9, 1.5 GB RAM) lose the network for up to 3 hours. Up to 40 people scan the same shelves. Stock may never go below zero in the books, yet offline scanners cannot know what the others took. The server API is used by two partner companies as well and may not change for them before their own release on 15 February. The app's local database has 14 tables, of which 5 are needed offline. A scan must be confirmed within 300 ms. Auditors want every correction explained. The team lead wants conflict handling "without asking the user", the warehouse manager wants to be asked every time.
Decide how conflicts are resolved, in which order the pieces are built and tested, what is cut if time runs short, and who does what. Then hand out the first round of tasks.""",
"""Seven services (auth, users, orders, stock, pay, mail, search) must leave a data centre that closes in 9 weeks. orders calls stock and pay; pay calls users and mail; stock calls search; search reads the databases of orders and stock directly; auth is called by all; mail has an IP address that customers have put on allow lists. The line between the old and the new site carries 200 Mbit/s and adds 28 ms. orders makes 45 calls to stock for one page and has a limit of 2 seconds. The databases are 3.1 TB (orders), 800 GB (stock), 60 GB (users) and 2 TB (search index, which can be rebuilt in 5 days). At most 20 minutes of downtime per service, never on Fridays, and never two services in the same week that call each other. pay needs an inspection of the new site that takes 3 weeks and can only start when auth has moved.
Find an order that keeps all these rules, or show which rule must give, and work out the copying times. Then hand out the first round of tasks."""]
def tool(name, what, **p): return {"type": "function", "function": {"name": name, "description": what, "parameters": {"type": "object", "properties": p, "required": list(p)}}}
TOOLS = [tool("assign", "Gives a task to a worker.", id={"type": "string"}, worker={"type": "string", "enum": ["ada", "bo", "cy", "di"]}, files={"type": "array", "items": {"type": "string"}}, depends_on={"type": "array", "items": {"type": "string"}}, instructions={"type": "string"}),
         tool("collect", "Waits for a task and returns its result.", id={"type": "string"}), tool("finish", "Ends the work.", summary={"type": "string"})]


def ask(url, body, timeout):
    c = http.client.HTTPConnection(url.hostname, url.port, timeout=timeout)
    head = {"Content-Type": "application/json"}
    if os.environ.get("BALROG_KEY"): head["Authorization"] = "Bearer " + os.environ["BALROG_KEY"]
    c.request("POST", "/v1/chat/completions", json.dumps(body), head)
    r = c.getresponse(); d = json.loads(r.read()); c.close()
    if r.status != 200: raise SystemExit(f"the server answered {r.status}: {d}")
    return d


def answer(name, args, jobs, n):
    """What the simulated team says. The second result of every run is a setback, so that the plan has to change once."""
    if name == "assign":
        if args.get("worker") not in ("ada", "bo", "cy", "di") or not args.get("id"): return "error: unknown worker or no id"
        jobs[args["id"]] = args; return f"{args['worker']} has started {args['id']}" if all(d in jobs for d in args.get("depends_on") or []) else f"queued: {args['id']} waits for its dependencies"
    if name == "collect":
        if args.get("id") not in jobs: return "error: there is no such task"
        return "blocked: one of the assumptions was wrong, the file has 3 more users than expected. Nothing was changed. Assign it anew, with other instructions, or drop it." if n == 2 else "done, reviewed by nobody yet"
    return "ok"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); o = p.add_argument
    o("url", nargs="?", default="http://127.0.0.1:8484"); o("--model", default=""); o("--seeds", type=int, default=2); o("--first-seed", type=int, default=1); o("--tasks", type=int, default=len(TASKS)); o("--max", type=int, default=8000, help="most tokens of one reply"); o("--turns", type=int, default=3); o("--temperature", type=float); o("--save", help="write the whole conversations to this file")
    a = p.parse_args(); url, total, kept = urlsplit(a.url), dict(replies=0, circles=0, limit=0, calls=0, tokens=0), []; sys.stdout.reconfigure(encoding="utf8", errors="replace")
    for k, task in enumerate(TASKS[:a.tasks]):
        for seed in range(a.first_seed, a.first_seed + a.seeds):
            talk, jobs, n = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}], {}, 0
            for turn in range(a.turns):
                t = time.time(); body = {"model": a.model, "messages": talk, "tools": TOOLS, "max_tokens": a.max, "seed": seed} | ({"temperature": a.temperature} if a.temperature is not None else {})
                d = ask(url, body, 7200); m, why, made = d["choices"][0]["message"], d["choices"][0]["finish_reason"], d["usage"]["completion_tokens"]; calls = m.get("tool_calls") or []
                thought = m.get("reasoning_content") or m.get("reasoning") or ""; circles = GUARD in thought or why == "length" and made < a.max - 8; limit = why == "length" and not circles
                total["replies"] += 1; total["circles"] += circles; total["limit"] += limit; total["calls"] += len(calls); total["tokens"] += made
                print(f"task {k + 1} seed {seed} reply {turn + 1}: {made} tokens in {time.time() - t:.0f} s, {len(calls)} calls, " + ("WENT IN CIRCLES" if circles else "reached the limit" + (" while thinking" if not m.get("content") and not calls else "") if limit else "finished"), flush=True)
                talk.append({k: v for k, v in m.items() if v}); kept.append({"task": k + 1, "seed": seed, "turn": turn + 1, "message": m, "finish": why})
                if limit or not calls: break
                over = False
                for c in calls:
                    name = c["function"]["name"]; args = json.loads(c["function"]["arguments"]); n += name == "collect"; over |= name == "finish"; talk.append({"role": "tool", "tool_call_id": c["id"], "content": answer(name, args, jobs, n)})
                if over: break
    if a.save: open(a.save, "w", encoding="utf8").write(json.dumps(kept, ensure_ascii=False, indent=1))
    print(f"{total['replies']} replies, {total['tokens']} tokens, {total['calls']} calls: {total['circles']} went in circles, {total['limit']} reached the limit of {a.max} tokens")


if __name__ == "__main__": main()
