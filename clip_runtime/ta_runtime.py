"""MES20 ta-runtime-api.h bindings for the matched CN-CLIP networks."""
import ctypes as C
import ctypes.util
import os
import threading

import numpy as np
from .profiles import FP16


U32 = C.c_uint32
Ctx = C.c_uint64
PCtx = C.POINTER(Ctx)


class TensorAttr(C.Structure):
    _fields_ = [("index", U32), ("dim_count", U32), ("dims", C.c_ulong * 8),
                ("dtype", U32), ("quant", U32), ("quant_data", U32 * 2),
                ("name", C.c_char * 256)]


class Input(C.Structure):
    _fields_ = [("index", U32), ("data", C.c_void_p), ("size", U32)]


class Buffer(C.Structure):
    _fields_ = [("data", C.c_void_p), ("size", U32)]


class IOCount(C.Structure):
    _fields_ = [("inputs", U32), ("outputs", U32)]


def load_sdk():
    soname = os.environ.get("TA_RUNTIME_LIB") or ctypes.util.find_library("ta_runtime")
    api = C.CDLL(soname or "/usr/local/lib/libta_runtime.so")
    signatures = {
        "init": [], "deinit": [], "load_model_from_file": [PCtx, C.c_char_p, U32],
        "destroy_context": [PCtx], "query": [PCtx, U32, C.c_void_p],
        "set_input_cva": [PCtx, U32, C.POINTER(Input)],
        "create_buffer": [PCtx, U32, C.POINTER(Buffer)],
        "destroy_buffer": [PCtx, C.POINTER(Buffer)], "set_output": [PCtx, U32, C.POINTER(Buffer)],
        "run_network": [PCtx], "invalidate_buffer": [PCtx, C.POINTER(Buffer)],
    }
    for name, args in signatures.items():
        function = getattr(api, "ta_runtime_" + name)
        function.argtypes = args
        function.restype = U32
    return api


def check(status, operation):
    if status:
        raise RuntimeError(f"ta_runtime {operation} failed (0x{status:08x})")


class Network:
    def __init__(self, api, path, core, shape, dtype, runtime_dtype, scale=0.0):
        self.api = api
        self.ctx = Ctx()
        self.loaded = self.buffer_created = False
        self.output = Buffer()
        try:
            check(api.ta_runtime_load_model_from_file(C.byref(self.ctx), os.fsencode(path), core),
                  f"load {path.name} on core {core}")
            self.loaded = True
            count = IOCount()
            check(api.ta_runtime_query(C.byref(self.ctx), 1, C.byref(count)), "query I/O count")
            if (count.inputs, count.outputs) != (1, 1):
                raise ValueError(f"{path.name} requires one input and one output")
            self._verify_attr(2, shape, runtime_dtype, scale)
            self._verify_attr(3, (512, 1), 0)
            # The SDK requires a 256-byte aligned CVA buffer kept alive for the context lifetime.
            size = int(np.prod(shape)) * np.dtype(dtype).itemsize
            self._storage = C.create_string_buffer(size + 255)
            aligned = (C.addressof(self._storage) + 255) & ~255
            self.input = Input(0, aligned, size)
            self.array = np.frombuffer((C.c_ubyte * size).from_address(aligned), dtype=dtype)
            check(api.ta_runtime_set_input_cva(C.byref(self.ctx), 1, C.byref(self.input)), "set input")
            check(api.ta_runtime_create_buffer(C.byref(self.ctx), 512 * 4, C.byref(self.output)),
                  "allocate output")
            self.buffer_created = True
            check(api.ta_runtime_set_output(C.byref(self.ctx), 1, C.byref(self.output)), "set output")
        except BaseException:
            self.close()
            raise

    def _verify_attr(self, query, dims, dtype, scale=0.0):
        attr = TensorAttr()
        check(self.api.ta_runtime_query(C.byref(self.ctx), query, C.byref(attr)), "tensor metadata")
        actual = tuple(attr.dims[:attr.dim_count])
        if scale and (attr.quant != 2 or np.uint32(attr.quant_data[0]).view(np.float32) != np.float32(scale)
                      or C.c_int32(attr.quant_data[1]).value != 0):
            raise RuntimeError("NB image affine scale/zero point differs from its released model profile")
        if actual != dims or attr.dtype != dtype or attr.quant != (2 if scale else 0):
            raise RuntimeError(f"Unexpected NB tensor (query={query}, dims={actual}, dtype={attr.dtype})")

    def run(self, value):
        with TaRuntime.lock:
            if not self.loaded:
                raise RuntimeError("NPU context has closed")
            if self.array.dtype == np.int16 and value.dtype != np.int16:
                raise ValueError("A16W8 image input requires affine-quantized int16 values")
            np.copyto(self.array, value.ravel(), casting="unsafe")
            check(self.api.ta_runtime_run_network(C.byref(self.ctx)), "run network")
            check(self.api.ta_runtime_invalidate_buffer(C.byref(self.ctx), C.byref(self.output)),
                  "invalidate output")
            return np.ctypeslib.as_array((C.c_float * 512).from_address(self.output.data)).copy()

    def close(self):
        if self.buffer_created:
            self.api.ta_runtime_destroy_buffer(C.byref(self.ctx), C.byref(self.output))
            self.buffer_created = False
        if self.loaded:
            self.api.ta_runtime_destroy_context(C.byref(self.ctx))
            self.loaded = False


class TaRuntime:
    """Owns two model contexts and shares the process-global SDK initialization."""
    lock = threading.RLock()
    _users = 0
    _sdk = None

    def __init__(self, models, profile=FP16):
        cls = type(self)
        self.image = self.text = None
        self.closed = False
        with cls.lock:
            if not cls._users:
                cls._sdk = load_sdk()
                check(cls._sdk.ta_runtime_init(), "initialize")
            cls._users += 1
            try:
                self.image = Network(cls._sdk, models / profile.image_name, 0, (224, 224, 3, 1),
                                     np.int16 if profile.image_scale else np.float16,
                                     5 if profile.image_scale else 1, profile.image_scale)
                self.text = Network(cls._sdk, models / profile.text_name, 0 if profile.image_scale else 1,
                                    (52, 1), np.int32, 8)
            except BaseException:
                self.close()
                raise

    def close(self):
        cls = type(self)
        with cls.lock:
            if self.closed:
                return
            self.closed = True
            for network in (self.text, self.image):
                if network is not None:
                    network.close()
            cls._users -= 1
            if not cls._users:
                cls._sdk.ta_runtime_deinit()
                cls._sdk = None
