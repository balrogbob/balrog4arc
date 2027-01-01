---
name: review-changes
description: Review uncommitted changes or a commit for real bugs, before it is merged.
---
1. Read the change with git diff (or git show). Then read the whole functions around it, because bugs hide in what the diff does not show.
2. For each changed function, find its callers with grep and check that they still get what they expect.
3. Look for: wrong conditions, missing error handling, edge cases, things opened and not closed, secrets in the code, input used without a check, queries or requests in a loop, data shared by threads without a lock, behavior that no test covers.
4. For each finding, give the file and line, an input or situation that goes wrong, and a fix. Put them in order: must be fixed, should be fixed, could be better. Leave out matters of taste.
5. Check each finding against the code once more and drop those you cannot back up. Say so if nothing is wrong.
6. Do not change files during a review unless asked.
