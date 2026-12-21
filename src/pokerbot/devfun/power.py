"""macOS sleep and wake events, so the DevFun bot can leave the lobby before the
machine sleeps (a closed lid) and rejoin when it wakes.

The arena re-queues an agent after every hand and plays its turns by timeout when it
does not answer: one night asleep cost 259 folded hands.  ``PowerWatcher`` registers
with IOKit's system power notifications (``IORegisterForSystemPower``) through ctypes,
on a daemon thread running its own CoreFoundation run loop.  macOS holds off sleep
until the watcher acknowledges the "will sleep" message (up to 30 s), so ``on_sleep``
runs to completion first.  Only the standard library is needed.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import sys
import threading

# IOKit/IOMessage.h
CAN_SYSTEM_SLEEP = 0xE0000270  # idle sleep may be vetoed; we allow it
SYSTEM_WILL_SLEEP = 0xE0000280  # sleep is coming: acknowledge once ready
SYSTEM_HAS_POWERED_ON = 0xE0000300  # awake again


class PowerHandler:
    """What to do for each power message (kept apart from IOKit so it can be tested)."""

    def __init__(self, on_sleep, on_wake, allow, log=print):
        self.on_sleep, self.on_wake, self.allow, self.log = on_sleep, on_wake, allow, log

    def __call__(self, message: int, argument) -> None:
        if message == CAN_SYSTEM_SLEEP:
            self.allow(argument)
        elif message == SYSTEM_WILL_SLEEP:
            try:
                self.on_sleep()
            except Exception as e:  # never hold the machine awake on our error
                self.log(f"sleep hook failed: {e!r}")
            finally:
                self.allow(argument)
        elif message == SYSTEM_HAS_POWERED_ON:
            try:
                self.on_wake()
            except Exception as e:
                self.log(f"wake hook failed: {e!r}")


_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p)


class PowerWatcher:
    """Calls ``on_sleep()`` before the system sleeps and ``on_wake()`` after it wakes.

    ``start()`` returns False (and does nothing) where IOKit is unavailable."""

    def __init__(self, on_sleep, on_wake, log=print):
        self.log = log
        self.handler = None
        self._args = (on_sleep, on_wake)
        self._callback = None  # kept referenced for as long as IOKit may call it
        self.ready = threading.Event()
        self.ok = False

    def start(self) -> bool:
        if sys.platform != "darwin":
            return False
        threading.Thread(target=self._run, name="power-watcher", daemon=True).start()
        self.ready.wait(5)
        return self.ok

    def _run(self) -> None:
        try:
            iokit = ctypes.cdll.LoadLibrary(ctypes.util.find_library("IOKit"))
            cf = ctypes.cdll.LoadLibrary(ctypes.util.find_library("CoreFoundation"))
            iokit.IORegisterForSystemPower.restype = ctypes.c_uint32
            iokit.IORegisterForSystemPower.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                                                       _CALLBACK, ctypes.POINTER(ctypes.c_uint32)]
            iokit.IONotificationPortGetRunLoopSource.restype = ctypes.c_void_p
            iokit.IONotificationPortGetRunLoopSource.argtypes = [ctypes.c_void_p]
            iokit.IOAllowPowerChange.restype = ctypes.c_int
            iokit.IOAllowPowerChange.argtypes = [ctypes.c_uint32, ctypes.c_long]
            cf.CFRunLoopGetCurrent.restype = ctypes.c_void_p
            cf.CFRunLoopAddSource.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            mode = ctypes.c_void_p.in_dll(cf, "kCFRunLoopDefaultMode")

            port = ctypes.c_void_p()
            notifier = ctypes.c_uint32()
            root = ctypes.c_uint32(0)
            self.handler = PowerHandler(*self._args, allow=lambda arg: iokit.IOAllowPowerChange(
                root.value, ctypes.c_long(arg or 0)), log=self.log)
            self._callback = _CALLBACK(lambda refcon, service, message, argument: self.handler(message, argument))
            root.value = iokit.IORegisterForSystemPower(None, ctypes.byref(port), self._callback,
                                                       ctypes.byref(notifier))
            if not root.value:
                raise OSError("IORegisterForSystemPower failed")
            source = iokit.IONotificationPortGetRunLoopSource(port)
            cf.CFRunLoopAddSource(cf.CFRunLoopGetCurrent(), source, mode)
            self.ok = True
        except Exception as e:
            self.log(f"power watcher unavailable: {e!r}")
            self.ready.set()
            return
        self.ready.set()
        cf.CFRunLoopRun()
