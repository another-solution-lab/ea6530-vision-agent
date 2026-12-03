"""Single-owner native InternVL image-engine worker, isolated from the HTTP server."""

import ctypes as C
import json
import os
from pathlib import Path
import socket
import sys
import time
from .contract import check_profile, render, requested_tokens


class Image(C.Structure):
    _fields_ = [("path", C.c_char_p), ("prompt", C.c_char_p)]


class Input(C.Union):
    _fields_ = [("image", Image), ("text", C.c_char_p), ("abi_storage", C.c_uint64 * 5)]


Stream = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_char_p)


class Native:
    def __init__(self, folder, mode="image", config_name="engine_strip.json"):
        t = time.monotonic()
        if config_name not in ("engine_strip.json", "engine_text_only.json"):
            raise ValueError("未知模型引擎配置")
        self.folder = folder.resolve()
        self.mode = mode
        self.name, self.slots = check_profile(self.folder)
        os.chdir(self.folder)
        self.lib = C.CDLL("libacuityllm_rt.so")
        h, s, o = C.c_void_p, C.c_char_p, C.POINTER(C.c_char_p)
        for key, ret, args in [
            ("load_engine", h, [s, s, C.c_int]),
            ("prepare_engine", C.c_int, [h]),
            ("release_engine", C.c_int, [h]),
            ("set_engine", C.c_int, [h, C.c_int, h]),
            ("generate_ex", C.c_int, [h, C.POINTER(Input), Stream, h, o]),
        ]:
            f = getattr(self.lib, "acuityllm_" + key)
            f.restype, f.argtypes = ret, args
        self.h = self.lib.acuityllm_load_engine(
            os.fsencode(self.folder / config_name),
            b"viplite",
            1 if mode == "text" else 4,
        )
        if not self.h:
            raise RuntimeError("Acuity 无法载入 InternVL3.5 图像引擎")
        try:
            rc = self.lib.acuityllm_prepare_engine(self.h)
            if rc:
                raise RuntimeError("Acuity 视觉引擎准备失败，返回 " + str(rc))
            rep_penalty = float(os.environ.get("EA_VLM_REP_PENALTY", "1.12"))
            for k, v in [
                (2, C.c_bool(False)),
                (3, C.c_int32(1)),
                (4, C.c_float(1)),
                (5, C.c_float(1)),
                (6, C.c_float(rep_penalty)),
            ]:
                if self.lib.acuityllm_set_engine(self.h, k, C.byref(v)):
                    raise RuntimeError("设置确定性视觉解码失败")
        except BaseException:
            self.close()
            raise
        self.load_ms = round(1000 * (time.monotonic() - t), 2)
        self.requests = 0

    def answer(self, image, question):
        requested_tokens(question, self.folder)
        if self.mode == "text":
            prompt = (
                "<|im_start|>user\n" + question + "<|im_end|>\n<|im_start|>assistant\n"
            ).encode()
            payload = Input(text=prompt)
        else:
            payload = Input(
                image=Image(os.fsencode(image), render(question, self.slots).encode())
            )
        chunks = []
        first = []

        @Stream
        def on_chunk(_, v):
            if v:
                if not first:
                    first.append(time.monotonic())
                chunks.append(v)
            return 0

        t = time.monotonic()
        returned = C.c_char_p()
        rc = self.lib.acuityllm_generate_ex(
            self.h, C.byref(payload), on_chunk, None, C.byref(returned)
        )
        if rc:
            raise RuntimeError("Acuity 视觉推理失败，返回 " + str(rc))
        raw = (b"".join(chunks) or returned.value or b"").decode("utf-8", errors="replace").strip()
        if not raw:
            raise RuntimeError("Acuity 视觉引擎未返回内容")
        self.requests += 1
        return dict(
            answer=raw,
            model="InternVL3.5-1B/" + self.name,
            vision_tokens=self.slots,
            ttft_ms=round(1000 * (first[0] - t), 2) if first else None,
            inference_ms=round(1000 * (time.monotonic() - t), 2),
            load_ms=self.load_ms if self.requests == 1 else 0,
            instance_load_ms=self.load_ms,
            cold_request=self.requests == 1,
        )

    def close(self):
        if self.h:
            self.lib.acuityllm_release_engine(self.h)
            self.h = None


def main():
    if os.environ.get("EA_VLM_CHILD_NICE") == "10":
        os.nice(10)
    s = socket.socket(fileno=int(sys.argv[1]))
    io = s.makefile("rwb")
    model = None
    try:
        for line in io:
            try:
                item = json.loads(line)
                if model is None:
                    model = Native(Path(sys.argv[2]), sys.argv[3])
                result = model.answer(item["image"], item["question"])
            except Exception as exc:
                result = {"error": str(exc)[:450]}
            io.write(json.dumps(result, ensure_ascii=False).encode() + b"\n")
            io.flush()
    finally:
        if model is not None:
            model.close()
        io.close()
        s.close()


if __name__ == "__main__":
    main()
