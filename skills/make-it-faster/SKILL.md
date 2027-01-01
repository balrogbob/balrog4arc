---
name: make-it-faster
description: Find out why a program is slow and fix that, with measurements before and after.
---
1. Agree on what should be faster, for which input, and how fast is fast enough.
2. Measure first: one command that can be repeated, several runs, the middle value and the spread. Same data, same machine, nothing else running.
3. Use a profiler (cProfile, perf, the browser's performance tab, EXPLAIN) instead of guessing. Work on the largest part: speeding up 5% of the time gains at most 5%.
4. Find out what it waits for: processor, memory, disk, network, locks or another program.
5. In this order: do not do it at all, do it once (cache), do it less often (batches), a better algorithm or data structure, side by side, and only then small tricks.
6. Usual suspects: a query or request in a loop, searching lists over and over, copying large data, reading whole files, no index, logging inside hot loops.
7. Change one thing at a time, measure again, and take back what does not help.
8. A cache needs a rule for when it is out of date. Check that the results are still the same, and run the tests.
9. Report the numbers before and after, how you measured, and what the next limit is.
