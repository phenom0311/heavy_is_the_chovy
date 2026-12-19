"""Match a named USB camera in the same enumeration used by OpenCV CAP_MSMF."""
import ctypes as c
import uuid
from ctypes import wintypes as w


def _guid(value):
    return (c.c_byte * 16).from_buffer_copy(uuid.UUID(value).bytes_le)


def _interface(obj, index, *args):
    table = c.cast(obj, c.POINTER(c.POINTER(c.c_void_p)))[0]
    return c.WINFUNCTYPE(c.c_long, c.c_void_p, *args)(table[index])


def _check(hr):
    if hr < 0:
        raise OSError(f"Windows 카메라 목록 조회 실패 (0x{hr & 0xffffffff:08X})")


def camera_names():
    """Read friendly names without opening a camera or grabbing a frame."""
    ptr = c.c_void_p
    com, mf = c.WinDLL("ole32"), c.WinDLL("mfplat")
    hr = com.CoInitializeEx(None, 0)
    if hr != -2147417850:  # RPC_E_CHANGED_MODE: the thread already has a COM apartment
        _check(hr)
    attributes = ptr()
    devices = c.POINTER(ptr)()
    count = w.DWORD()
    started = False
    try:
        _check(mf.MFStartup(0x20070, 0))
        started = True
        _check(mf.MFCreateAttributes(c.byref(attributes), 1))
        # IMFAttributes::SetGUID(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, ..._VIDCAP_GUID)
        _check(_interface(attributes, 24, ptr, ptr)(
            attributes, _guid("c60ac5fe-252a-478f-a0ef-bc8fa5f7cad3"),
            _guid("8ac3587a-4ae7-42d8-99e0-0a6013eef90f")))
        _check(c.WinDLL("mf").MFEnumDeviceSources(attributes, c.byref(devices), c.byref(count)))
        names = []
        for i in range(count.value):
            name = c.create_unicode_buffer(512)
            # IMFAttributes::GetString(MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME)
            _check(_interface(devices[i], 12, ptr, ptr, w.DWORD, ptr)(
                devices[i], _guid("60d0e559-52f8-4fa2-bbce-acdb34a8ec01"), name, len(name), None))
            names.append(name.value)
        return names
    finally:
        if devices:
            for i in range(count.value):
                _interface(devices[i], 2)(devices[i])  # IUnknown::Release
            com.CoTaskMemFree(devices)
        if attributes:
            _interface(attributes, 2)(attributes)
        if started:
            mf.MFShutdown()
        if hr >= 0:
            com.CoUninitialize()


def resolve_camera(name):
    devices = camera_names()
    matches = [i for i, value in enumerate(devices) if value.casefold() == name.casefold()]
    if len(matches) != 1:
        raise ValueError(f"{name} 한 대를 연결하고 다시 시작하세요. 내장 카메라는 사용하지 않습니다.")
    return matches[0]
