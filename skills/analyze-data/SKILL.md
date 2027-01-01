---
name: analyze-data
description: Explore data with SQL or Python, test an idea, and choose and draw the right chart.
---
1. Ask what question the numbers should answer. Look at the data first: rows, columns, types, a few samples, smallest and largest values.
2. Check before you trust it: missing values, duplicates, impossible values, mixed units and time zones. Say what you dropped or filled in, and how many rows.
3. Work on a copy; never change the source file. Keep the steps in a script that can run again.
4. After each join, count the rows: a join that multiplies them makes every sum wrong.
5. Give the spread and the number of cases, not only an average. A difference between small groups may be chance: test it. Two things moving together do not prove that one causes the other.
6. Chart by purpose: compare with bars, a course over time with lines, a distribution with a histogram or box plot, a relation with a scatter plot, shares with stacked bars. Pie charts only for two or three parts.
7. Bars start at zero, axes have names and units, colors work for color-blind readers, the title says what is to be seen.
8. Answer the question first in one or two sentences, then the numbers, then how sure it is and what the data cannot tell.
