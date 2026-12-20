# A coding task for a local model

`ledger/` is a small Python project with three planted bugs. `task.txt` asks a coding tool to fix them, add two options, test everything and update the README. `test_hidden.py` grades the result.

1. Copy `ledger/` to a folder outside this repository and run `git init` there.
2. Copy `opencode.example.json` into it as `opencode.json`. It lets the model edit that folder, run the project and run its tests, and nothing else.
3. Start the server, then run in that folder: `opencode run "$(cat task.txt)"`, with the path to `task.txt`.
4. Grade it, from the same folder: `PYTHONPATH=. python path/to/test_hidden.py`. All 7 tests fail or pass on their own; 5 of them fail before the task.
