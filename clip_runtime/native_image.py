"""Board-native RGB/CHW preprocessing with the profile's exact input representation."""
import ctypes as C
import os
from pathlib import Path

import numpy as np

from .profiles import FP16


class NativeImage:
    def __init__(self, mean, std, profile=FP16):
        path = Path(__file__).with_name("libclip_preprocess.so")
        self.library = C.CDLL(str(path))
        if profile.image_scale:
            # The separate symbol prevents accidentally using the old half-up resize ABI.
            self.call = self.library.clip_preprocess_a16w8
            values = np.arange(256, dtype=np.float32) / np.float32(255)
            logical = (values - mean[:, None]) / std[:, None]
            table = np.clip(np.rint(logical / np.float32(profile.image_scale)), -32768, 32767).astype(np.int16)
        else:
            self.call = self.library.clip_preprocess
            values = np.arange(256, dtype=np.float32) * np.float32(1.0 / 255.0)
            table = ((values - mean[:, None]) / std[:, None]).astype(np.float16)
        self.table = np.ascontiguousarray(table)
        self.call.argtypes = [C.c_char_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_size_t]
        self.call.restype = C.c_int

    def __call__(self, path):
        out = np.empty((1, 3, 224, 224), dtype=self.table.dtype)
        error = C.create_string_buffer(512)
        rc = self.call(os.fsencode(path), self.table.ctypes.data, out.ctypes.data, error, len(error))
        if rc:
            raise ValueError(f"无法解码图片 {path}: {error.value.decode('utf-8', 'replace')}")
        return out
