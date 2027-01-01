---
name: explore-codebase
description: Get to know an unfamiliar project and explain or document how it is built.
---
1. Start from the outside: README, the list of folders, build and package files, the tests' names, the last commits.
2. Find the entry points: main, server start, routes, command line, exported functions.
3. Follow one real request or command from start to end and note each file it passes. That teaches more than reading folder by folder.
4. Use grep for names and read only the parts you need. Write down findings with file and line as you go.
5. Find out how data is stored, how settings get in, how errors are handled, and what talks to the outside.
6. Look for the project's own rules: naming, layers, what may import what, how tests are written.
7. Tell what you saw from what you suspect. Run the build and the tests if that is cheap, to see that they work.
8. Report: what it does in two sentences, the main parts and how they connect, where to change what, how to build, run and test, and pitfalls. A newcomer should be able to start from it.
