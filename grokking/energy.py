"""Cumulative hardware energy counters, in joules. No extra packages.

WindowsRapl: the "Energy Meter" performance counter (CPU package, plus DRAM if the
machine reports it). It covers the whole processor, including other programs.
NvmlGpu: the GPU's own total-energy counter (GPU board only, no CPU or RAM).
"""
import ctypes
import sys

PWH_TO_J = 3.6e-9


class _Raw(ctypes.Structure):
    _fields_ = [("status", ctypes.c_uint32), ("low", ctypes.c_uint32), ("high", ctypes.c_uint32),
                ("first", ctypes.c_int64), ("second", ctypes.c_int64), ("multi", ctypes.c_uint32)]


class WindowsRapl:
    name = "windows-rapl-pkg+dram"

    def __init__(self):
        self.pdh = ctypes.WinDLL("pdh")
        self.query = ctypes.c_void_p()
        self._check(self.pdh.PdhOpenQueryW(None, None, ctypes.byref(self.query)))
        self.counters = []
        for part in ("PKG", "DRAM"):
            handle = ctypes.c_void_p()
            path = "\\Energy Meter(RAPL_Package0_%s)\\Energy" % part
            code = self.pdh.PdhAddEnglishCounterW(self.query, path, None, ctypes.byref(handle))
            if part == "PKG":
                self._check(code)
            if code == 0:
                self.counters.append(handle)
        self.read()

    @staticmethod
    def _check(code):
        if code:
            raise OSError("PDH error 0x%08x" % (code & 0xFFFFFFFF))

    def read(self):
        self._check(self.pdh.PdhCollectQueryData(self.query))
        total = 0
        for handle in self.counters:
            raw = _Raw()
            self._check(self.pdh.PdhGetRawCounterValue(handle, None, ctypes.byref(raw)))
            total += raw.first
        return total * PWH_TO_J


class NvmlGpu:
    name = "nvml-gpu"

    def __init__(self, index=0):
        self.lib = ctypes.CDLL("nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1")
        self.handle = ctypes.c_void_p()
        if self.lib.nvmlInit_v2() or self.lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(self.handle)):
            raise OSError("NVML not available")
        self.read()

    def read(self):
        millijoules = ctypes.c_uint64()
        if self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handle, ctypes.byref(millijoules)):
            raise OSError("this GPU has no total-energy counter")
        return millijoules.value / 1000


class NoMeter:
    name = "none"

    def read(self):
        return float("nan")


def get_meter(device):
    try:
        if device.startswith("cuda"):
            return NvmlGpu()
        if sys.platform == "win32":
            return WindowsRapl()
    except OSError as error:
        print("energy not measured:", error)
    return NoMeter()
