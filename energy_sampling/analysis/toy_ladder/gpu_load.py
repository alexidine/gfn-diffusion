"""The whole card's load, read from the NVIDIA driver's NVML library (ctypes; no pynvml package): utilisation (% of the
last sample period any kernel ran, every process counted) and memory in use. None where NVML is unavailable (no
NVIDIA driver, CPU-only runs), so callers treat None as 'no reading' and do not throttle."""
import ctypes
import os
import sys

_H = None


class _Util(ctypes.Structure):
    _fields_ = [('gpu', ctypes.c_uint), ('memory', ctypes.c_uint)]


class _Mem(ctypes.Structure):
    _fields_ = [('total', ctypes.c_ulonglong), ('free', ctypes.c_ulonglong), ('used', ctypes.c_ulonglong)]


def _handle(index=0):
    global _H
    if _H is None:
        try:
            if sys.platform == 'win32':
                path = os.path.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32', 'nvml.dll')
                lib = ctypes.CDLL(path)
            else:
                lib = ctypes.CDLL('libnvidia-ml.so.1')
            if lib.nvmlInit_v2() != 0:
                raise OSError('nvmlInit failed')
            h = ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index), ctypes.byref(h)) != 0:
                raise OSError('no device')
            _H = (lib, h)
        except OSError:
            _H = False
    return _H or None


def util(index=0):
    """GPU utilisation in percent (0-100), or None."""
    hl = _handle(index)
    if hl is None:
        return None
    u = _Util()
    return None if hl[0].nvmlDeviceGetUtilizationRates(hl[1], ctypes.byref(u)) != 0 else int(u.gpu)


def mem_frac(index=0):
    """Share of the card's memory in use (0-1, every process counted), or None."""
    hl = _handle(index)
    if hl is None:
        return None
    m = _Mem()
    return None if hl[0].nvmlDeviceGetMemoryInfo(hl[1], ctypes.byref(m)) != 0 else m.used / m.total


if __name__ == '__main__':
    print('util %', util(), 'memory used share', mem_frac())
