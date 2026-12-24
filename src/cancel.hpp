// Stops a batch of a prompt between two layers. The server hands every module a function that says whether the request at work was cancelled
// (b4a_cancel in module.cpp). A batch can take minutes while experts still come from a slow drive, so it must not be asked only between batches.
// What the batch has written by then is worthless: the server goes back to its last checkpoint.
#pragma once
#include <stdexcept>
namespace b4a {
inline bool (*cancel_asked)() = nullptr;
inline constexpr const char* kCancelled = "cancelled";
inline void may_stop() { if (cancel_asked && cancel_asked()) throw std::runtime_error(kCancelled); }
}
