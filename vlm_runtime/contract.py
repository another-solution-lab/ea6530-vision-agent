"""The fixed, single-tile ChatML contracts compiled into the supported ALMs."""

import hashlib
import json
from pathlib import Path
import re
import unicodedata

PROFILES = {
    "0ab0387ff755bc73f341e5237570d198e2cf5b0664ce3eb2d4563aed8891f73c": (
        "flash64-a16w8",
        64,
        1760100352,
    ),
    "281fd9d1681fc424823bf56f11e2fffcd665343d58c64356de49956360e91ffa": (
        "flash256-a16w8",
        256,
        1737666560,
    ),
    "726b03b516be85049ef3338fa2595c0602d730e05c4b665dc6b7531d762160cf": (
        "normal256-a16w8",
        256,
        1737719808,
    ),
    "dbb635c1c440ddc5da0ac0b17e8c1ce41ea823b6935fdb677a8e0ffd790b0138": (
        "flash64",
        64,
        2491576320,
    ),
    "1ef8b08621d0c80de33506dc63149b5c82864619f594d69862521f85039ecb5f": (
        "flash256",
        256,
        2428125184,
    ),
    "7b0cf0d98e298fff1e14e7041b3f48b76d652df5dc16a7e1b5d5682f51e5b5e1": (
        "standard256",
        256,
        2428133376,
    ),
}
SYSTEM = "你是书生·万象，英文名是InternVL，是由上海人工智能实验室、清华大学及多家合作单位联合开发的多模态大语言模型。"
TOKENIZER_SHA = "6581c44164d273d4222df982905a7e0450dcf3a4a7ebe98f9ec53e4de05beffe"
SPACE = re.compile(r"\s+")


def check_profile(folder):
    cfg = folder / "engine_strip.json"
    try:
        raw = cfg.read_bytes()
        profile = PROFILES.get(hashlib.sha256(raw).hexdigest())
        if not profile:
            raise RuntimeError("无法识别 InternVL3.5 引擎配置")
        contents = json.loads(raw)
        if (folder / contents["alm_file"]).stat().st_size != profile[2]:
            raise RuntimeError("InternVL3.5 模型文件长度不匹配")
        if (
            json.loads((folder / "processor_config.json").read_text())[
                "image_seq_length"
            ]
            != profile[1]
        ):
            raise RuntimeError("模型视觉令牌与处理器配置不一致")
    except OSError as exc:
        raise RuntimeError("无法读取 InternVL3.5 模型目录或模型文件") from exc
    return profile[:2]


def plain(text):
    text = SPACE.sub(" ", unicodedata.normalize("NFC", str(text))).strip()
    if not text or any(
        s in text
        for s in ("<|", "<image", "<img", "</img", "<IMG_CONTEXT", "</think", "<think")
    ):
        raise ValueError("模型输入需为普通可见文字")
    return text


def render(question, n):
    return (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n<img>"
        + "<IMG_CONTEXT>" * n
        + "</img>\n"
        + plain(question)
        + "<|im_end|>\n<|im_start|>assistant\n"
    )


def requested_tokens(question, folder):
    """Exact Hugging Face preflight when installed. Otherwise use a conservative
    dependency-free Qwen byte-BPE for normalized single-line questions. The
    fixed image template leaves up to 81 tokens for the user's question.
    """
    q = plain(question)
    if len(q.encode()) + 48 <= 128:
        return
    try:
        from tokenizers import Tokenizer
    except ImportError:
        from .tokens import content_count

        if content_count("\n" + q, folder) + 47 > 128:
            raise ValueError("输入条件超过当前模型的输入长度，请缩短描述")
    else:
        tok = _hf_tokenizer(str(folder / "tokenizer.json"), Tokenizer)
        ids = tok.encode(render(q, 64), add_special_tokens=False).ids
        if len(ids) > 192 or ids[40:106] != [151669] + [151671] * 64 + [151670]:
            raise ValueError("输入条件超过当前模型输入长度或视觉位置不符")


from functools import lru_cache


@lru_cache(maxsize=2)
def _hf_tokenizer(path, cls):
    return cls.from_file(path)
