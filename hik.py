from pathlib import Path
import subprocess, ctypes, ctypes.wintypes as wt


class Blob(ctypes.Structure):
    _fields_ = [("size", wt.DWORD), ("data", ctypes.c_void_p)]


def address():
    data = bytes.fromhex(Path("camera.dpapi").read_text(encoding="ascii").strip())
    buf = ctypes.create_string_buffer(data)
    source = Blob(len(data), ctypes.addressof(buf))
    dest = Blob()
    if not ctypes.windll.crypt32.CryptUnprotectData(
        ctypes.byref(source), None, None, None, None, 1, ctypes.byref(dest)
    ):
        raise OSError("Параметры камеры недоступны в этой учётной записи Windows")
    try:
        return ctypes.string_at(dest.data, dest.size).decode("utf-16-le")
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(dest.data))
