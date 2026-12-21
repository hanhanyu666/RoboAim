"""Stage a single Windows executable in a fresh, zero-capability AppContainer."""

import ctypes as c
from ctypes import wintypes as w
from functools import cache
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from .build import ROOT, build


@cache
def launcher():
    source = ROOT / "arena/launch_appcontainer.cpp"
    revision = sha256(source.read_bytes() + (ROOT / "arena/build.py").read_bytes()).hexdigest()[:16]
    target = ROOT / "build" / f"appcontainer-{revision}.exe"
    if not target.is_file():
        try:
            build(source, target, log=sys.stderr)
        except PermissionError:
            if not target.is_file():
                raise
    return target


class AppContainer:
    def __init__(self):
        if sys.platform != "win32":
            raise RuntimeError("native arena programs require Windows AppContainer support")
        self.launcher = launcher()
        self.temp = TemporaryDirectory(prefix="entrant-", dir=ROOT / "build")
        self.directory = Path(self.temp.name)
        self.name = None
        self.userenv = c.WinDLL("userenv", use_last_error=True)

    def stage(self, exe):
        target = self.directory / "entrant.exe"
        shutil.copyfile(exe, target)
        name = f"WheelArena.{uuid4().hex}"
        sid = c.c_void_p()
        create = self.userenv.CreateAppContainerProfile
        create.argtypes = (w.LPCWSTR, w.LPCWSTR, w.LPCWSTR, c.c_void_p, w.DWORD, c.POINTER(c.c_void_p))
        create.restype = c.HRESULT
        status = create(name, "Wheel Arena entrant", "One arena process", None, 0, c.byref(sid))
        if status < 0:
            raise OSError(f"could not create entrant AppContainer (0x{status & 0xffffffff:08x})")
        self.name = name
        advapi = c.WinDLL("advapi32", use_last_error=True)
        kernel = c.WinDLL("kernel32", use_last_error=True)
        sid_text = w.LPWSTR()
        try:
            if not advapi.ConvertSidToStringSidW(sid, c.byref(sid_text)):
                raise c.WinError(c.get_last_error())
            grant = f"*{sid_text.value}:(RX)"
            for path in (self.directory, target):
                result = subprocess.run(["icacls.exe", str(path), "/grant", grant],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if result.returncode:
                    raise OSError(f"could not grant read access to staged entrant {path}")
            return [str(self.launcher), str(target), sid_text.value]
        finally:
            if sid_text:
                kernel.LocalFree(sid_text)
            advapi.FreeSid(sid)

    def close(self):
        try:
            if self.name is not None:
                delete = self.userenv.DeleteAppContainerProfile
                delete.argtypes = (w.LPCWSTR,)
                delete.restype = c.HRESULT
                status = delete(self.name)
                if status < 0:
                    raise OSError(f"could not delete entrant AppContainer (0x{status & 0xffffffff:08x})")
                self.name = None
        finally:
            self.temp.cleanup()
