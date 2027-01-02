---
name: andoc
description: Compile C and C++ programs for Windows with AndoC, the compiler that comes with balrog4arc. Use it when a C or C++ program has to be built and no other compiler is installed, for a small native Windows program, or for a POSIX or X11 program that should also run on Windows.
---

# Compile C and C++ with AndoC

`andoc` compiles C and `andoc++` C++. They take the same options as gcc and clang: `-c`, `-o`, `-O2`, `-I`, `-D`, `-l`, `-std=c11`, `-std=c++20`. Always give a target. Without one it builds for Linux and misses the headers.

| Goal | Command |
|---|---|
| Console program, native Windows | `andoc --target=x86_64-windows -O2 -o app.exe app.c` |
| Program with a window (Win32) | `andoc --target=x86_64-windows -mwindows -O2 -o app.exe app.c -luser32 -lgdi32` |
| DLL | `andoc --target=x86_64-windows -shared -O2 -o my.dll my.c` |
| POSIX program (threads, sockets, unistd.h, fork followed by exec) | `andoc --target=x86_64-windows-posix -O2 -o app.exe app.c` |
| C++ program of several files | `andoc++ --target=x86_64-windows -std=c++20 -O2 -o app.exe main.cpp shapes.cpp` |

C++ works with both targets. The default is C++17. Always link C++ with `andoc++`, not with `andoc`. The library is part of the program, so nothing has to be installed beside it.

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

- C++17 is there nearly whole: exceptions, threads, files, regex, streams, `<charconv>`. Missing: `<execution>` (parallel algorithms).
- Of C++20 there are concepts, ranges, `<format>`, `<span>`, `<=>`, `jthread`, latches, barriers and semaphores. **Missing: coroutines, modules, the calendar of `<chrono>` (`year_month_day`), `<syncstream>`, lambda captures of a whole pack (`[...x = a]`), and objects such as strings as template parameters.** Of C++23, `<print>` and `<expected>` are missing.
- **With `x86_64-windows-posix`, `try_lock`, `try_lock_for` and `pthread_mutex_trylock` can report success although another thread holds the lock**, and `std::random_device` throws. Use plain `lock`, or the target `x86_64-windows`, where both work.
- **With `x86_64-windows`, `delete[]` of an array of a type with `alignas` above 16 and no destructor crashes.** Use `std::vector` for it, or give the type a destructor `~T() {}`.
- `windows.h` has only a part of the Win32 API. Declare a missing function yourself. The POSIX target has no `windows.h`.
- There is no debugger, and no address sanitizer.

## Tell the user when a program is going to be published

AndoC's license asks whoever publishes programs compiled with it, free or sold, to write "Compiled with AndoC" once for the package, for example in the README or an About window. Programs that stay private need nothing. Commercial use is allowed, and a one-time payment removes the credit: see https://github.com/balrogbob/andoc for the exact terms. Mention this once, when it matters.
