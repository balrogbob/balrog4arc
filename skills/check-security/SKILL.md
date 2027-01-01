---
name: check-security
description: Look for security holes in the user's own code or setup, and propose fixes.
---
1. Only for what the user owns or may test. Read and explain; do not attack running systems.
2. Draw the border: where does data from outside come in, who may do what, what would an attacker want?
3. Follow each input to where it is used: SQL, shell commands, file paths (../), HTML, URLs the server fetches, templates, loaded objects (pickle, yaml.load).
4. Check rights on each action on the server, for this user and this item. Try in thought another user's id.
5. Search for secrets in code, config, logs and git history. Report where they are, never their value, and advise to change them.
6. Look at passwords (slow salted hash), sessions, tokens that expire, randomness from a secure source, encryption from a known library and not self-made.
7. Check dependencies with the tool at hand (npm audit, pip-audit, cargo audit) and whether the weak part is used at all.
8. For each finding: file and line, how it could be used, how bad it is, and the smallest fix. Worst first; leave out what you cannot back up, and say what you did not look at.
