---
name: refactor
description: Make code simpler without changing what it does, in small tested steps.
---
1. Say what is hard about the code now and what will be easier afterwards. Without an answer, leave it.
2. Make sure tests cover what you will touch. If not, first write some that record what it does today, oddities included.
3. One kind of change at a time: rename, extract, move, join, delete. Run the tests after each.
4. Search for all users, also in config, templates, docs and names built from strings, before you rename or remove anything.
5. Good targets: the same logic in several places, functions that do several things, deep nesting (return early), long parameter lists, flags that switch behavior, dead code.
6. Two similar places are not yet a pattern. Do not add layers, options or interfaces for needs nobody has.
7. Do not mix in fixes or new features. Note bugs you find and report them.
8. At the end, read the whole diff: it should be smaller or clearer. Report what changed and what you ran.
