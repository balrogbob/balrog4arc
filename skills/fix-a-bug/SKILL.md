---
name: fix-a-bug
description: Find and fix a bug: reproduce it first, find the cause, make the smallest fix, and prove it.
---
1. Write down what should happen and what happens instead. If the report does not say, look in the tests and the docs.
2. Reproduce it with the smallest command or test you can. If you cannot reproduce it, say so and stop before changing code.
3. Read the code on the path from the input to the wrong result. Search for other users of the function before you change it.
4. Test one guess at a time: print or log the values along the way, halve the input or the code, or use git bisect if it worked before. Read the whole error text, also its first line.
5. Name the cause in one sentence. If the fix you have in mind does not follow from that sentence, keep looking.
6. Fix the cause, not the symptom. Change as little as possible and keep the style of the file.
7. Run the reproduction again, then the other tests. Add a test that fails without the fix.
8. Report the cause, the fix, and what you ran.
