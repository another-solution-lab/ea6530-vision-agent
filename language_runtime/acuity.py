"""Qwen3 text generation through the public Acuity LLM C API."""
import ctypes as C
import os
from pathlib import Path
import time


class TextInput(C.Union):
    # The public union also holds larger inputs. Keep its full LP64 storage.
    _fields_ = [('prompt', C.c_char_p), ('abi_storage', C.c_uint64 * 5)]


Stream = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_char_p)


def checked(rc, stage):
    if rc:
        raise RuntimeError(f'{stage} 返回 {rc}')


def generate(request):
    started = time.monotonic()
    config = Path(request['source']).resolve(strict=True)
    os.chdir(config.parent)
    lib = C.CDLL('libacuityllm_rt.so')
    handle, chars, out = C.c_void_p, C.c_char_p, C.POINTER(C.c_char_p)
    for name, ret, params in [
        ('load_engine', handle, [chars, chars, C.c_int]), ('prepare_engine', C.c_int, [handle]),
        ('release_engine', C.c_int, [handle]), ('set_engine', C.c_int, [handle, C.c_int, handle]),
        ('generate_ex', C.c_int, [handle, C.POINTER(TextInput), Stream, handle, out]),
    ]:
        fn = getattr(lib, 'acuityllm_' + name)
        fn.restype, fn.argtypes = ret, params
    engine = lib.acuityllm_load_engine(os.fsencode(config), b'viplite', 1)
    if not engine:
        raise RuntimeError('Acuity load_engine 未能载入 Qwen')
    try:
        checked(lib.acuityllm_prepare_engine(engine), 'prepare_engine')
        for key, val in [(2, C.c_bool(False)), (3, C.c_int32(1)), (4, C.c_float(1)),
                         (5, C.c_float(1)), (6, C.c_float(1))]:
            checked(lib.acuityllm_set_engine(engine, key, C.byref(val)), 'set_engine')
        ready = time.monotonic()
        prompt = ('<|im_start|>system\n' + request['system'] + '<|im_end|>\n<|im_start|>user\n'
                  + request['prompt'] + '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
        model_input = TextInput(prompt=prompt.encode())
        chunks = []
        first_chunk = []

        @Stream
        def on_chunk(_, raw):
            if raw and not first_chunk:
                first_chunk.append(time.monotonic())
            chunks.append(raw or b'')
            return 0

        returned = C.c_char_p()
        rc = lib.acuityllm_generate_ex(engine, C.byref(model_input), on_chunk, None, C.byref(returned))
        checked(rc, 'generate_ex')
        # In Acuity 1.3.3.0 only the callback stream contains true deltas.
        return dict(outputs=[b''.join(chunks).decode('utf-8').strip()], generate_ex_rc=int(rc),
                    prepare_rc=0, backend='viplite', callback_chunks=len(chunks),
                    first_chunk_ms=round(1000*(first_chunk[0]-ready), 1) if first_chunk else None,
                    load_ms=round(1000*(ready-started), 1),
                    inference_ms=round(1000*(time.monotonic()-ready), 1))
    finally:
        lib.acuityllm_release_engine(engine)
