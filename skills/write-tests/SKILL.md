---
name: write-tests
description: Write tests for existing code in the style and framework the project already uses.
---
1. Find the existing tests and how they are run (package.json, pyproject.toml, Makefile, README). Copy their framework, names and layout.
2. Read the code under test. List its promises: normal results, edges (empty, zero, one, many, very long), and errors.
3. Write one test per promise, with a name that says what is promised. Test what callers can see, not how it is done inside.
4. Run them. For a failing test, decide whether the test or the code is wrong. Never bend a test to make it pass: report the bug.
5. Break the code on purpose in one place to see that a test fails, then undo it.
6. Report what is covered and what is not.
