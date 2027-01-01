---
name: andoc
description: Compile C programs for Windows with AndoC, the compiler that comes with balrog4arc. Use it when a C program has to be built and no other compiler is installed, for a small native Windows program, or for a POSIX or X11 program that should also run on Windows.
---

# Compile C with AndoC

`andoc` takes the same options as gcc and clang: `-c`, `-o`, `-O2`, `-I`, `-D`, `-l`, `-std=c11`. Always give a target. Without one it builds for Linux and misses the headers.

| Goal | Command |
|---|---|
| Console program, native Windows | `andoc --target=x86_64-windows -O2 -o app.exe app.c` |
| Program with a window (Win32) | `andoc --target=x86_64-windows -mwindows -O2 -o app.exe app.c -luser32 -lgdi32` |
| DLL | `andoc --target=x86_64-windows -shared -O2 -o my.dll my.c` |
| POSIX program (threads, sockets, unistd.h, fork followed by exec) | `andoc --target=x86_64-windows-posix -O2 -o app.exe app.c` |

## Which target

- **`x86_64-windows`**: plain C and the Win32 API. The smallest choice.
- **`x86_64-windows-posix`**: for code written for Linux. It uses BP (Balrog POSIX) and, for X11 windows, BX (Balrog X). Both are linked into the program, so it runs on a PC without anything installed, and the same source builds on Linux with the system's compiler.
- In the POSIX target `long` has 64 bits, in the native one 32.

## Work in this order

1. If the user already has a compiler or a build system for the project (Visual Studio, gcc, CMake), use that.
2. Build with `-Wall` and read every warning.
3. Run the program and check its output. Programs in the sandbox cannot wait for input: give them arguments or files.
4. A program with a window: start it with the screenshot tool and look at it.

## Limits

- **C++ for Windows does not link yet** in the version that is included. Tell the user, and use another compiler or C.
- There is no debugger, and no address sanitizer.

## Tell the user when a program is going to be published

AndoC's license asks whoever publishes programs compiled with it, free or sold, to write "Compiled with AndoC" once for the package, for example in the README or an About window. Programs that stay private need nothing. Commercial use is allowed, and a one-time payment removes the credit: see https://github.com/balrogbob/andoc for the exact terms. Mention this once, when it matters.
