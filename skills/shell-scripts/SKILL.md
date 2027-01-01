---
name: shell-scripts
description: Write or fix Bash and PowerShell scripts that are safe to run twice.
---
1. Find out the system and shell it must run in. Bash: start with #!/usr/bin/env bash and set -euo pipefail. PowerShell: $ErrorActionPreference = "Stop".
2. Quote every variable: "$file", "$@". Names can hold spaces, line breaks and a leading dash; use -- and find -print0 with xargs -0, or arrays.
3. In PowerShell, pass objects instead of cutting text, use -LiteralPath for file names, and check $LASTEXITCODE after other programs.
4. Before anything is deleted or overwritten, make sure the variable is not empty and the path is the one you mean. Offer a dry run that only prints.
5. Temporary files with mktemp, removed by a trap. Write the result beside the target, then move it into place.
6. Make it safe to run again: create only what is missing, and say what was skipped.
7. Check arguments and needed programs first, print how it is used, send errors to stderr and end with a code other than 0.
8. Check with bash -n and shellcheck if they are there. Try it in an empty folder before real data.
