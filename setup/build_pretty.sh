#!/usr/bin/env bash
# Builds AndoC and prettysuite for Windows, from the commits in setup/pretty.pins, into bin/andoc and bin/pretty.
# Runs on Linux, or in WSL:   bash setup/build_pretty.sh      Needs git, make and gcc.
set -euo pipefail
export LC_ALL=C
root=$(cd "$(dirname "$0")/.." && pwd); work=$(mktemp -d); trap 'rm -rf "$work"' EXIT; jobs=$(nproc)

take() {  # fetches one commit, and nothing else
  read -r url commit < <(awk -v n="$1" '$1 == n { print $2, $3 }' "$root/setup/pretty.pins" | tr -d '\r')
  [[ $commit =~ ^[0-9a-f]{40}$ ]] || { echo "setup/pretty.pins needs the full commit of $1"; exit 1; }
  git init -q "$work/$1"; git -C "$work/$1" -c core.autocrlf=false fetch -q --depth 1 "$url" "$commit"; git -C "$work/$1" -c core.autocrlf=false checkout -q FETCH_HEAD
  [ "$(git -C "$work/$1" rev-parse HEAD)" = "$commit" ]; echo "$1 $commit"
}
take andoc; take prettysuite

# AndoC: gcc builds the first one, which builds its libraries for Windows and then itself as andoc.exe.
cd "$work/andoc"; export ANDOC_RESOURCE_DIR=$PWD
make -s -j"$jobs" andoc CC=gcc CFLAGS="-std=c11 -O1 -fno-common -w"; make -s rt-posix
for t in x86_64-windows x86_64-windows-posix; do make -s rt-cxx CXX_TRIPLE=$t CXX_STD_TRIPLE=$t CXX_DIR=lib/$t CXX_STD=libandocstd & done; wait  # the C++ library
for t in x86_64-windows x86_64-windows-posix; do [ -s lib/$t/libandocxx.a ] && [ -s lib/$t/libandocstd.a ]; done
mkdir obj; printf '%s\n' src/*.c | xargs -P"$jobs" -I{} sh -c './andoc --target=x86_64-windows-posix -O2 -Isrc -c "$1" -o "obj/$(basename "$1" .c).o"' _ {}
./andoc --target=x86_64-windows-posix -O2 -o andoc.exe obj/*.o -lm
to=$root/bin/andoc; rm -rf "$to"; mkdir -p "$to/lib"; cp andoc.exe LICENSE LICENSE-APACHE README.md "$to/"; cp andoc.exe "$to/andoc++.exe"; cp -r include "$to/"
for d in x86_64-windows x86_64-windows-posix; do mkdir "$to/lib/$d"; cp lib/$d/*.a "$to/lib/$d/"; cp lib/$d/*.def "$to/lib/$d/" 2>/dev/null || true; done

# prettysuite, with that AndoC. The programs with a window, and for commands a second copy without one, as PowerShell does not wait for the first kind.
cd "$work/prettysuite"; export ANDOC=$work/andoc/andoc; to=$root/bin/pretty; rm -rf "$to"; mkdir -p "$to/cli"
build() { (cd "$1"; if [ "$1" = shellpretty ]; then shell_ "$2"; exit; fi; ./build.sh windows ${3:-} > build.log 2>&1 || { tail -5 build.log; exit 1; }; cp "$1.exe" "$2/"); }
shell_() { "$ANDOC" --target=x86_64-windows-posix -std=c11 -O2 -I src -I ../searchpretty/src -I ../shared/prettycore/src src/*.c ../searchpretty/src/search.c ../shared/prettycore/src/pc.c -o "$1/shellpretty.exe" -lm -Wl,--stack,67108864; }  # its build.sh is for Linux only; with the usual 1 MB it ends at scripts of 70 commands
export -f build shell_
ls */build.sh | xargs -n1 dirname | xargs -P"$jobs" -I{} bash -c 'set -e; build {} "$1"; [[ {} = prettybox || {} = shellpretty ]] && mv "$1/{}.exe" "$1/cli/" || { case " $2 " in *" {} "*) build {} "$1/cli" --console;; esac; }' _ "$to" "docpretty slidepretty jsonpretty tablepretty bcpretty checksumpretty datepretty diffpretty hexpretty searchpretty dupretty sedpretty shrinkpretty mdpretty logpretty"
cp LICENSE NOTICE "$to/"
echo "The programs in this folder are compiled with AndoC (https://github.com/balrogbob/andoc). Their source: https://github.com/balrogbob/prettysuite" > "$to/README.txt"
du -sh "$root/bin/andoc" "$to"; ls "$to" "$to/cli"
