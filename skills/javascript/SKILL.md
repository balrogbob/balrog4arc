---
name: javascript
description: Write or fix JavaScript and TypeScript for the browser or Node.
---
1. Look at package.json, tsconfig and the code around: module system, framework, versions, formatter. Follow them, and add no package for what a few lines or the platform can do.
2. const by default, === always, ?? and ?. for what may be missing (|| also replaces 0 and "").
3. Await every promise or handle its error. Promise.all for work that can run side by side; await in a loop only if the order matters.
4. In the browser: stop listeners, timers and requests when they are no longer needed. An answer that comes late must not overwrite a newer one.
5. Do not change arrays and objects that others hold; sort() and reverse() change in place.
6. TypeScript: strict, no any. unknown for data from outside, checked before use. Unions with a kind field instead of many optional fields.
7. Text from outside goes in with textContent. No eval. Check origins of messages.
8. Run the type check, linter and tests. In the browser, look at the console while using what you changed.
