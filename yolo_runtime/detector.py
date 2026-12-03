"""EA6530 NPU YOLO26s end-to-end COCO-80 object detector sharing TaRuntime SDK."""
import ctypes as C
import os
from pathlib import Path
import threading

import numpy as np

from clip_runtime.ta_runtime import (
    Buffer,
    Ctx,
    IOCount,
    Input,
    TaRuntime,
    TensorAttr,
    check,
    load_sdk,
)

COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)

# Classes relevant to the 5 commercial surveillance scenarios
COMMERCIAL_CLASS_IDS = frozenset({
    0,   # person
    1,   # bicycle
    2,   # car
    3,   # motorcycle
    5,   # bus
    7,   # truck
    15,  # cat
    16,  # dog
    24,  # backpack
    25,  # umbrella
    26,  # handbag
    28,  # suitcase
    63,  # laptop
    67,  # cell phone
})


class Yolo26Det(C.Structure):
    _fields_ = [
        ("x0", C.c_float),
        ("y0", C.c_float),
        ("x1", C.c_float),
        ("y1", C.c_float),
        ("score", C.c_float),
        ("class_id", C.c_int32),
    ]


def _load_ops():
    so_path = Path(__file__).with_name("libyolo26_ops.so")
    lib = C.CDLL(str(so_path))
    lib.yolo26_preprocess_file.argtypes = [
        C.c_char_p, C.c_int, C.c_int, C.c_void_p,
        C.POINTER(C.c_int), C.POINTER(C.c_int),
        C.POINTER(C.c_float), C.POINTER(C.c_int), C.POINTER(C.c_int),
    ]
    lib.yolo26_preprocess_file.restype = C.c_int
    lib.yolo26_preprocess_bytes.argtypes = [
        C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_void_p,
        C.POINTER(C.c_int), C.POINTER(C.c_int),
        C.POINTER(C.c_float), C.POINTER(C.c_int), C.POINTER(C.c_int),
    ]
    lib.yolo26_preprocess_bytes.restype = C.c_int
    lib.yolo26_postprocess_fp16.argtypes = [
        C.c_void_p, C.c_int, C.c_int, C.c_float,
        C.c_int, C.c_int, C.c_float, C.c_int, C.c_int,
        C.POINTER(Yolo26Det), C.c_int,
    ]
    lib.yolo26_postprocess_fp16.restype = C.c_int
    return lib


class Yolo26Detector:
    """Thread-safe EA6530 NPU YOLO26s detector (640x640 or 768x768 FP16)."""

    def __init__(self, model_path, core=1):
        self.model_path = Path(model_path).resolve()
        self.core = int(core)
        self.ops = _load_ops()
        self._lock = threading.RLock()
        self.ctx = Ctx()
        self.loaded = False
        self.buffer_created = False
        self.closed = False
        self.output = Buffer()

        with TaRuntime.lock:
            if not TaRuntime._users:
                TaRuntime._sdk = load_sdk()
                check(TaRuntime._sdk.ta_runtime_init(), "initialize")
            TaRuntime._users += 1
            self.api = TaRuntime._sdk
            try:
                check(
                    self.api.ta_runtime_load_model_from_file(
                        C.byref(self.ctx), os.fsencode(self.model_path), self.core
                    ),
                    f"load {self.model_path.name} on core {self.core}",
                )
                self.loaded = True
                count = IOCount()
                check(self.api.ta_runtime_query(C.byref(self.ctx), 1, C.byref(count)), "query I/O")
                if (count.inputs, count.outputs) != (1, 1):
                    raise ValueError(f"{self.model_path.name} expected 1 in / 1 out")

                in_attr = TensorAttr()
                check(self.api.ta_runtime_query(C.byref(self.ctx), 2, C.byref(in_attr)), "query in")
                out_attr = TensorAttr()
                check(self.api.ta_runtime_query(C.byref(self.ctx), 3, C.byref(out_attr)), "query out")

                self.input_w = int(in_attr.dims[0])
                self.input_h = int(in_attr.dims[1])
                self.num_boxes = int(out_attr.dims[0])
                self.num_channels = int(out_attr.dims[1])
                self.num_classes = self.num_channels - 4
                if self.num_classes != 80 or in_attr.dtype != 1 or out_attr.dtype != 1:
                    raise RuntimeError(
                        f"Unexpected YOLO26 NB layout: in_dims={tuple(in_attr.dims[:in_attr.dim_count])} "
                        f"in_dtype={in_attr.dtype} out_dims={tuple(out_attr.dims[:out_attr.dim_count])} out_dtype={out_attr.dtype}"
                    )

                in_bytes = self.input_w * self.input_h * 3 * 2
                self._storage = C.create_string_buffer(in_bytes + 255)
                self._aligned_in = (C.addressof(self._storage) + 255) & ~255
                self.input = Input(0, self._aligned_in, in_bytes)
                check(self.api.ta_runtime_set_input_cva(C.byref(self.ctx), 1, C.byref(self.input)), "set input")

                out_bytes = self.num_boxes * self.num_channels * 2
                check(self.api.ta_runtime_create_buffer(C.byref(self.ctx), out_bytes, C.byref(self.output)), "alloc out")
                self.buffer_created = True
                check(self.api.ta_runtime_set_output(C.byref(self.ctx), 1, C.byref(self.output)), "set out")
            except BaseException:
                self.close()
                raise

    def detect(self, image, conf_thresh=0.20, max_dets=120, commercial_only=False):
        """Run YOLO26s on a file path or JPEG bytes. Returns (detections, width, height)."""
        src_w, src_h = C.c_int(0), C.c_int(0)
        ratio = C.c_float(1.0)
        pad_l, pad_t = C.c_int(0), C.c_int(0)
        out_arr = (Yolo26Det * max_dets)()

        with self._lock:
            if self.closed:
                raise RuntimeError("Yolo26Detector has closed")
            if isinstance(image, (bytes, bytearray, memoryview)):
                buf = bytes(image)
                rc = self.ops.yolo26_preprocess_bytes(
                    C.c_char_p(buf), len(buf), self.input_w, self.input_h,
                    self._aligned_in, C.byref(src_w), C.byref(src_h),
                    C.byref(ratio), C.byref(pad_l), C.byref(pad_t),
                )
            else:
                rc = self.ops.yolo26_preprocess_file(
                    os.fsencode(image), self.input_w, self.input_h,
                    self._aligned_in, C.byref(src_w), C.byref(src_h),
                    C.byref(ratio), C.byref(pad_l), C.byref(pad_t),
                )
            if rc != 0:
                raise ValueError(f"YOLO26 failed to decode image: {type(image)}")

            with TaRuntime.lock:
                check(self.api.ta_runtime_run_network(C.byref(self.ctx)), "run yolo26")
                check(self.api.ta_runtime_invalidate_buffer(C.byref(self.ctx), C.byref(self.output)), "invalidate yolo26")

            count = self.ops.yolo26_postprocess_fp16(
                self.output.data, self.num_boxes, self.num_classes,
                C.c_float(conf_thresh), src_w.value, src_h.value,
                ratio.value, pad_l.value, pad_t.value,
                out_arr, max_dets,
            )

        w, h = src_w.value, src_h.value
        dets = []
        for i in range(count):
            d = out_arr[i]
            cid = int(d.class_id)
            if commercial_only and cid not in COMMERCIAL_CLASS_IDS:
                continue
            dets.append({
                "class_id": cid,
                "label": COCO_CLASSES[cid],
                "score": round(float(d.score), 4),
                "bbox": [round(float(d.x0), 1), round(float(d.y0), 1),
                         round(float(d.x1), 1), round(float(d.y1), 1)],
                "norm_bbox": [
                    round(float(d.x0) / w, 4), round(float(d.y0) / h, 4),
                    round(float(d.x1) / w, 4), round(float(d.y1) / h, 4),
                ],
                "rel_area": round(((d.x1 - d.x0) * (d.y1 - d.y0)) / max(1.0, float(w * h)), 5),
            })
        return dets, w, h

    def close(self):
        with self._lock:
            if self.closed:
                return
            self.closed = True
        with TaRuntime.lock:
            if self.buffer_created:
                self.api.ta_runtime_destroy_buffer(C.byref(self.ctx), C.byref(self.output))
                self.buffer_created = False
            if self.loaded:
                self.api.ta_runtime_destroy_context(C.byref(self.ctx))
                self.loaded = False
            if getattr(self, "api", None) is not None:
                TaRuntime._users -= 1
                if not TaRuntime._users:
                    self.api.ta_runtime_deinit()
                    TaRuntime._sdk = None
                self.api = None
