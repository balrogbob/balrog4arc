---
name: lead-agents
description: Hand parts of a task to agents or swarms and lead them. Use before start_agent or start_swarm, or when a task has parts that can be done separately.
---
# Lead agents

An agent is a model with an empty context of its own. It does one part of the work and sends back a short report. You keep the overview, and your context stays small.

## When it pays

Use agents when
- the task has two or more parts that can be done without each other, or
- a part means reading a lot of which you need only the result: searching a large project, going through logs, checking work.

Do it yourself when it is a few steps, when every step depends on the last, or when explaining it takes longer than doing it. Agents save context. They save time only if the model answers several conversations at once; otherwise they take turns on the graphics card.

## Plan

1. Look at the project yourself first, just enough to divide it well.
2. Divide by files: each file has one owner. Two agents must never change the same file.
3. Settle what the parts have in common before you start anyone: names, function signatures, data formats, folders. Write it into each task, or into a file that all of them read.
4. Start no more than the work needs. Parts that need another's result come later.

## Write the task

The agent knows nothing of your chat. Say
- the goal, and why it is wanted,
- the files it owns, and those it must leave alone,
- what is settled already: signatures, formats, decisions of the user,
- how to test it, and when it is finished,
- what to report: for example "the changed files, the test's result, what is open, in at most 15 lines".

Weak: "Write the parser."
Good: "Write parse_config(path) -> dict in src/config.py for the format in docs/format.md. Only change src/config.py and tests/test_config.py. On a bad line raise ConfigError with the line number. Finished when python -m pytest tests/test_config.py passes. Report the changed files, the test's last lines and anything unclear in the format."

## One agent or a swarm

`start_swarm` starts four equal agents on the same task. They talk on a message board of their own, try different ways and check each other. Each gives its own final answer, and you get all four.

- Use a swarm for a hard problem whose answer can be checked: maths, a bug nobody finds, an algorithm, a question with one right answer. Also for a piece of work that a small team can divide by itself; then say in the task how the files are to be shared out.
- Use single agents for separate pieces of work that you have divided yourself.
- Two swarms do not see each other. Give them different tasks, or the same one if you want two independent results. Carry between them what the other must know.
- With `board` you can read what a swarm discusses, and write to all four at once.
- Where their answers differ, do not count votes: look at how each was checked, and test it yourself.

## Choose the model

Without `model` the agent uses yours. A smaller, faster one is good for small, exactly described work: searching, renaming, simple tests. Keep difficult design and debugging with the stronger model.

## While they work

- After starting them, say in a sentence what you handed out and end your reply. Their reports come to you as a message.
- Agents write to each other directly, for example to ask the owner of a file for a change. Tell each one who owns what, so that they need not ask you.
- If the user changes the plan, send the new details to the agents it concerns with `message_agent`.
- Answer an agent's question completely in one message.
- If they work for long, you are called now and then to look after them. Run the tests yourself and read the tests, too: a team that cannot finish has often written a test that asks for the wrong thing. If they get ahead, leave them alone. If not, name the cause, the exact change and who makes it. If the same thing is still wrong the next time, do that part yourself.

## When the reports come

1. Do not take a report as proof. Look at the changed files and run the tests yourself, over everything together.
2. If something is wrong, find the cause: `agent_log` with `find` shows the step at which it happened and what the agent was thinking. For a long log, let another agent read it and report the cause.
3. Send the same agent the correction. It still knows its work. Start a new one only for new work, or if the old one is stuck in a wrong idea.
4. Tell the user the result as a whole, in your own words: what was done, what you checked yourself, what is open.
