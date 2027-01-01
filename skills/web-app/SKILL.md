---
name: web-app
description: Build a website or web app from front to back: pages, server, data, login.
---
1. Look at what is there: framework, versions, folders, scripts in package.json. Add to it in its own style. For something new and small, plain HTML, CSS and JavaScript are often enough.
2. Design the data and the calls between page and server first: names, fields, errors.
3. Check every input on the server, also if the page checks it. Parameterized queries only. Passwords hashed with a slow hash, sessions in HttpOnly and Secure cookies, secrets in the environment and never in the page.
4. Check on the server for each call that this user may do this to this item, not only that they are logged in.
5. Every view has four states: loading, empty, failed, filled. Buttons show that something is happening and cannot be pressed twice.
6. Use real buttons, links, labels and headings. It must work with the keyboard and on a narrow screen.
7. Put text from users into the page as text, never as HTML.
8. Avoid one query per row, index what is searched, send lists in pages, load large images and scripts late.
9. Start it, click through the main path and one error, and read the console and the server log. Then say how to run it and what must be set.
