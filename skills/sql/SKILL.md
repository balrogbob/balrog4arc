---
name: sql
description: Design tables, write and speed up SQL queries, and change a database safely.
---
1. Find out which database and version it is, and read the schema before writing a query.
2. Tables: one kind of thing each, a primary key, foreign keys, NOT NULL and UNIQUE where they hold. Money as decimal, times with their zone. Store a fact in one place.
3. Build a query from the inside out and look at each step. Name the columns instead of *. Know which join you need and what happens to rows without a partner.
4. Remember that NULL equals nothing, not even NULL: use IS NULL, and NOT EXISTS rather than NOT IN with a subquery.
5. Values always go in as parameters, never pasted into the text.
6. Slow query: look at the plan (EXPLAIN) with real amounts of data. Index what is filtered, joined and sorted, with the equality columns first. Each index makes writing slower.
7. Before an UPDATE or DELETE, run the same WHERE as a SELECT and count. Do it in a transaction, and only with the user's word on real data.
8. Migrations: small steps with a way back. On a live table first add, then fill in batches, then switch, and remove the old column last.
