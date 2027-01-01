---
name: c-and-cpp
description: Write, fix or speed up C and C++ with safe memory use and clean builds.
---
1. Find out the standard, compiler, platforms and build commands. Keep the style of the code around you.
2. Say who owns each piece of memory. C++: values, containers and unique_ptr, no bare new and delete. C: one place that frees, also on the error paths.
3. Check every size and index before use. Watch signed and unsigned in comparisons, overflow in size calculations, and off-by-one with the final zero of strings.
4. Undefined behavior is a bug even if it works today: reading uninitialized memory, use after free, dangling references and iterators, signed overflow, breaking aliasing rules.
5. Check the result of every call that can fail. In C++, let destructors clean up so that an exception leaks nothing.
6. Threads: shared data needs a lock or an atomic. Hold locks briefly and always take them in the same order.
7. Build with warnings on (-Wall -Wextra or /W4) and fix them. Run the tests with -fsanitize=address,undefined where the compiler has it.
8. For speed, measure first. Memory layout and fewer allocations usually gain more than clever instructions.
