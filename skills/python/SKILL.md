---
name: python
description: Write, review or speed up Python code that is correct, typed and easy to read.
---
1. Look at which Python version and which tools the project uses (pyproject.toml, requirements, tests, linter) and follow them.
2. Pick the data structure first: dict or set for lookup, deque for queues, dataclass for records. Look in the standard library before adding a package.
3. Give functions type hints. Validate what comes from outside at the edge, and trust it inside.
4. Avoid the classic traps: a list or dict as default argument, a bare except, changing a list while looping over it, late binding of loop variables in lambdas, == for floats, files opened without with or without encoding="utf-8".
5. Catch only the errors you can handle, as narrowly as possible, and keep the cause (raise ... from e).
6. Use pathlib for paths, f-strings for text, subprocess.run with a list and never shell=True with input from outside.
7. Comprehensions and generators where they stay readable. Measure with cProfile or timeit before making anything faster.
8. Docstrings say what a function promises, comments say why. Run the tests and the linter before you report.
