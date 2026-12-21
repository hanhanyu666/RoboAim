"""Private OpenGL context for MuJoCo's offscreen camera renderer."""

import ctypes as ct
from ctypes import wintypes as win
import sys


class PixelFormat(ct.Structure):
    _fields_ = [
        ("size", win.WORD), ("version", win.WORD), ("flags", win.DWORD),
        ("pixel_type", win.BYTE), ("color", win.BYTE), ("color_layout", win.BYTE * 13),
        ("depth", win.BYTE), ("stencil", win.BYTE), ("aux", win.BYTE),
        ("layer", win.BYTE), ("reserved", win.BYTE), ("layer_mask", win.DWORD),
        ("visible_mask", win.DWORD), ("damage_mask", win.DWORD),
    ]


class OffscreenContext:
    def __init__(self, width, height):
        if sys.platform != "win32":
            raise RuntimeError("simulated camera rendering requires Windows OpenGL")
        self.user = ct.WinDLL("user32", use_last_error=True)
        self.gdi = ct.WinDLL("gdi32", use_last_error=True)
        self.gl = ct.WinDLL("opengl32", use_last_error=True)
        self.user.CreateWindowExW.argtypes = (
            win.DWORD, win.LPCWSTR, win.LPCWSTR, win.DWORD, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
            win.HWND, win.HANDLE, win.HINSTANCE, win.LPVOID,
        )
        self.user.CreateWindowExW.restype = win.HWND
        self.user.GetDC.argtypes = (win.HWND,)
        self.user.GetDC.restype = win.HDC
        self.user.ReleaseDC.argtypes = (win.HWND, win.HDC)
        self.user.DestroyWindow.argtypes = (win.HWND,)
        self.gdi.ChoosePixelFormat.argtypes = (win.HDC, ct.POINTER(PixelFormat))
        self.gdi.SetPixelFormat.argtypes = (win.HDC, ct.c_int, ct.POINTER(PixelFormat))
        self.gl.wglCreateContext.argtypes = (win.HDC,)
        self.gl.wglCreateContext.restype = win.HANDLE
        self.gl.wglMakeCurrent.argtypes = (win.HDC, win.HANDLE)
        self.gl.wglDeleteContext.argtypes = (win.HANDLE,)

        # A private window owns the context. It is never shown.
        self.window = self.user.CreateWindowExW(0, "STATIC", "Arena camera", 0x80000000,
                                                0, 0, width, height, None, None, None, None)
        self.dc = self.handle = None
        if not self.window:
            raise ct.WinError(ct.get_last_error())
        try:
            self.dc = self.user.GetDC(self.window)
            fmt = PixelFormat()
            fmt.size, fmt.version = ct.sizeof(fmt), 1
            fmt.flags = 0x04 | 0x20 | 0x01  # Window drawable, OpenGL and double buffer.
            fmt.color, fmt.depth, fmt.stencil = 32, 24, 8
            index = self.gdi.ChoosePixelFormat(self.dc, ct.byref(fmt))
            if not index or not self.gdi.SetPixelFormat(self.dc, index, ct.byref(fmt)):
                raise ct.WinError(ct.get_last_error())
            self.handle = self.gl.wglCreateContext(self.dc)
            if not self.handle:
                raise ct.WinError(ct.get_last_error())
            self.make_current()
        except BaseException:
            self.close()
            raise

    def make_current(self):
        if not self.gl.wglMakeCurrent(self.dc, self.handle):
            raise ct.WinError(ct.get_last_error())

    def close(self):
        if self.handle:
            self.gl.wglMakeCurrent(None, None)
            self.gl.wglDeleteContext(self.handle)
            self.handle = None
        if self.dc:
            self.user.ReleaseDC(self.window, self.dc)
            self.dc = None
        if self.window:
            self.user.DestroyWindow(self.window)
            self.window = None
