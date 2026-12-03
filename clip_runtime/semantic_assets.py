"""Build and read version-bound CN-CLIP text anchors without any image or event data."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .profiles import profile_by_id


DESCRIPTION = (
    ('person', '画面中有一个人'),
    ('person2', '监控画面拍到一个人的身影'),
    ('empty', '空无一人的房间'),
    ('empty2', '空无一人的走廊'),
    ('chair', '画面中有一把椅子'),
    ('chair2', '办公室里的办公椅'),
    ('box', '画面中有一个纸箱'),
    ('box2', '一个棕色的纸箱'),
    ('car', '画面中有一辆汽车'),
    ('car2', '停着的一辆汽车'),
    ('bike', '画面中有一辆自行车'),
    ('bike2', '一辆有两个轮子的自行车'),
    ('dark', '一个穿着深色上衣的人'),
    ('black', '一个穿着黑色上衣的人'),
    ('light', '一个穿着浅色上衣的人'),
    ('white', '一个穿着白色上衣的人'),
    ('blue', '一个穿着蓝色上衣的人'),
    ('red', '一个穿着红色上衣的人'),
    ('green', '一个穿着绿色上衣的人'),
    ('yellow', '一个穿着黄色上衣的人'),
    ('camo', '一个穿着迷彩服的人'),
    ('holding', '有人手里拿着纸箱'),
    ('empty_handed', '一个人空手走路'),
    ('desk', '一张没有人的办公桌'),
)
PARCEL = ("拿箱子的人", "有人手里拿着纸箱", "一个人双手抱着纸箱走过来",
          "门口地上放着一个纸箱", "桌子上放着一个纸箱", "一个人空手走路")
BAG = ("一个人背着双肩包", "一个人背着斜挎包", "一个人拎着手提袋", "一个人身上没有包")
PROMPTS = tuple(dict.fromkeys([p for _, p in DESCRIPTION] + list(PARCEL) + list(BAG)))
FILENAME = "semantic-anchors.npz"


def _unpack(path, profile=None):
    with np.load(path, allow_pickle=False) as archive:
        model_id = archive["model_id"].item()
        expected = profile or profile_by_id(model_id)
        if (expected is None or not expected.is_a16w8
                or model_id != expected.model_id
                or json.loads(archive["hashes"].item()) != expected.hashes
                or archive["prompts"].tolist() != list(PROMPTS)):
            raise ValueError("语义锚点的模型或提示词签名不符")
        vecs = archive["vectors"]
        if (vecs.dtype != np.dtype("<f4") or vecs.shape != (len(PROMPTS), 512)
                or not np.isfinite(vecs).all() or not np.allclose(np.linalg.norm(vecs, axis=1), 1, atol=3e-5)
                or hashlib.sha256(vecs.tobytes()).hexdigest() != archive["vector_sha256"].item()):
            raise ValueError("语义锚点内容校验失败")
    by_prompt = dict(zip(PROMPTS, vecs))
    def matrix(prompts):
        values = np.asarray([by_prompt[p] for p in prompts])
        values.flags.writeable = False
        return values
    return {"description": ([k for k, _ in DESCRIPTION], matrix(p for _, p in DESCRIPTION)),
            "parcel": matrix(PARCEL), "bag": matrix(BAG)}


@lru_cache(maxsize=4)
def _read(path, inode, size, modified, changed, expected_model_id):
    return _unpack(path, profile_by_id(expected_model_id))


def banks_for(clip):
    raw = getattr(clip, "raw", clip)
    profile = profile_by_id(getattr(raw, "model_id", None))
    if profile is None or not profile.is_a16w8 or getattr(raw, "backend", None) != "ea6530-npu":
        return None
    path = Path(raw.assets_dir) / FILENAME
    stat = path.stat()
    return _read(path, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, profile.model_id)


def build(clip):
    profile = getattr(clip, "profile", None) or profile_by_id(getattr(clip, "model_id", None))
    if profile is None or not profile.is_a16w8 or clip.backend != "ea6530-npu":
        raise ValueError("生成锚点需使用同版 A16W8 板端文本编码器")
    folder = Path(clip.assets_dir)
    folder.mkdir(exist_ok=True)
    values = np.asarray([clip.text(prompt) for prompt in PROMPTS], dtype="<f4")
    with tempfile.NamedTemporaryFile(dir=folder, prefix=".anchors-", delete=False) as fp:
        path = Path(fp.name)
    try:
        with path.open("wb") as out:
            np.savez_compressed(out, model_id=profile.model_id, hashes=json.dumps(profile.hashes, sort_keys=True),
                                prompts=PROMPTS, vectors=values, vector_sha256=hashlib.sha256(values.tobytes()).hexdigest())
            out.flush()
            os.fsync(out.fileno())
        _unpack(path, profile)
        os.replace(path, folder / FILENAME)
    finally:
        path.unlink(missing_ok=True)
    return folder / FILENAME


if __name__ == "__main__":
    import argparse
    from clip_backend import ClipBackend
    parser = argparse.ArgumentParser(description="使用实板文本塔生成该版本的事件描述、拿箱和背包锚点")
    parser.add_argument("--models", required=True, type=Path)
    options = parser.parse_args()
    backend = ClipBackend("ea6530-npu", model_dir=options.models)
    try:
        path = build(backend)
        print(json.dumps({"path": str(path), "model_id": backend.model_id, "text_encodes": len(PROMPTS),
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}))
    finally:
        backend.close()
