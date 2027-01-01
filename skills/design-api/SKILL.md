---
name: design-api
description: Design or document an HTTP API: paths, fields, errors, paging, versions.
---
1. List who calls it and the five things they do most. Design for those, and write the example calls before the code.
2. Paths are nouns in the plural (/orders/42/items), the method is the verb. GET changes nothing; PUT and DELETE can be repeated without harm.
3. Status codes: 200, 201 with the new thing, 204 for nothing, 400 bad request, 401 not logged in, 403 not allowed, 404 not there, 409 conflict, 422 invalid, 429 too many, 500 our fault.
4. One form for all errors: a fixed code for programs, a sentence for people, and the field concerned. Never internals or stack traces.
5. The same names, date format (ISO 8601 with zone) and id type everywhere. Lists always in pages, with a limit; cursors if the data changes.
6. For POST that costs money or makes things, take a key that makes a repeated call harmless.
7. Login, rights per item, input checks and rate limits belong in the first version.
8. Adding optional fields is fine; removing or changing one needs a new version and a date for the old one.
9. Document it as OpenAPI with an example for each call and each error, and test the examples.
