---
name: lead-agents
description: Hand parts of a task to agents and lead them. Use before start_agent, or when a task has parts that can be done separately.
---
# Lead agents

An agent is a model with an empty context of its own. It does one part of the work and sends back a short report. You keep the overview, and your context stays small.

## When it pays

Use agents when
- the task has two or more parts that can be done without each other, or
- a part means reading a lot of which you need only the result: searching a large project, going through logs, checking work.

Do it yourself when it is a few steps, when every step depends on the last, or when explaining it takes longer than doing it. Agents take turns on the graphics card: they save context, not always time.

## Plan

1. Look at the project yourself first, just enough to divide it well.
2. Divide by files: each file has one owner. Two agents must never change the same file.
3. Settle what the parts have in common before you start anyone: names, function signatures, data formats, folders. Write it into each task, or into a file that all of them read.
4. Start at most four, with no more than the work needs. Parts that need another's result come later.

## Write the task

The agent knows nothing of your chat. Say
- the goal, and why it is wanted,
- the files it owns, and those it must leave alone,
- what is settled already: signatures, formats, decisions of the user,
- how to test it, and when it is finished,
- what to report: for example "the changed files, the test's result, what is open, in at most 15 lines".

Weak: "Write the parser."
Good: "Write parse_config(path) -> dict in src/config.py for the format in docs/format.md. Only change src/config.py and tests/test_config.py. On a bad line raise ConfigError with the line number. Finished when python -m pytest tests/test_config.py passes. Report the changed files, the test's last lines and anything unclear in the format."

## Choose the model

Without `model` the agent uses yours. A smaller, faster one is good for small, exactly described work: searching, renaming, simple tests. Keep difficult design and debugging with the stronger model.

## While they work

- After starting them, say in a sentence what you handed out and end your reply. Their reports come to you as a message.
- Agents write to each other directly, for example to ask the owner of a file for a change. Tell each one who owns what, so that they need not ask you.
- If the user changes the plan, send the new details to the agents it concerns with `message_agent`.
- Answer an agent's question completely in one message.

## When the reports come

1. Do not take a report as proof. Look at the changed files and run the tests yourself, over everything together.
2. If something is wrong, find the cause: `agent_log` with `find` shows the step at which it happened and what the agent was thinking. For a long log, let another agent read it and report the cause.
3. Send the same agent the correction. It still knows its work. Start a new one only for new work, or if the old one is stuck in a wrong idea.
4. Tell the user the result as a whole, in your own words: what was done, what you checked yourself, what is open.
