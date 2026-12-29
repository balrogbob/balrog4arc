"""Keeps the server's work off the slow cores.

Windows may take a program without a visible window for one that has time, and then runs it on the efficiency cores of a processor that has two kinds, while the
fast ones stand idle: a merge of LoRAs ran five times slower that way. full_speed() tells Windows not to do so. All cores stay allowed. Tying a program to
the fast ones alone is no good: more threads than places then wait for each other."""
import ctypes, os


class State(ctypes.Structure):  # PROCESS_POWER_THROTTLING_STATE
    _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]


def full_speed(proc=None):
    """For this program, or for one that was just started (a Popen). False where the system does not know this; nothing is lost then."""
    if os.name != "nt": return False
    try:
        k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetProcessInformation.argtypes, k.SetProcessInformation.restype = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong], ctypes.c_int
        s = State(1, 1, 0)  # version 1; of the execution speed: we decide, and it is not held back
        return bool(k.SetProcessInformation(int(proc._handle) if proc else k.GetCurrentProcess(), 4, ctypes.byref(s), ctypes.sizeof(s)))  # 4: ProcessPowerThrottling
    except (OSError, AttributeError, TypeError, ValueError): return False
