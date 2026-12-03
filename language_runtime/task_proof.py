"""Identity of the exact, board-evaluated task prompts and their deployed model."""
import hashlib
import json
import re

EXAMPLES = ("帮我看一下如果有快递到了提醒我", "有人手拿箱子时提醒我")
SCHEMA = "parcel_tool_v1"
STAMP_FILE = ".verified-bundle.json"


def task_prompt(original):
    inspection = re.search(r'检查.{0,30}(?:摄像头|摄像机|镜头|是否有|有没有)', original)
    context = '用户正在部署持续检测。这里“检查摄像头”表示开启持续观察。用户原话：' if inspection else ''
    return context, context + original


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_stats(folder, manifest):
    result = {}
    for name in manifest:
        st = (folder / name).stat()
        result[name] = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
    return result


def prompt_identity(folder, system, tools):
    # These two exact prompts take the direct, unprefixed _parse_task path.
    workers = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
               for name in ("worker.py", "acuity.py")}
    return fingerprint([SCHEMA, system, tools, [task_prompt(t)[1] for t in EXAMPLES], workers])


def verified_examples(backend, folder, system, tools):
    if backend.mode != "board" or not backend.cache_enabled:
        return {}
    try:
        proof = json.loads((folder / "task_proofs.json").read_text())
        manifest = json.loads((folder / "board_sha256.json").read_text())["qwen"]
        model = backend._source()
        if model.name != "engine.json" or proof["model_sha256"] != fingerprint(manifest):
            return {}
        if proof["prompt_sha256"] != prompt_identity(folder, system, tools):
            return {}
        observed = file_stats(model.parent, manifest)
        if observed != proof["verified_file_stats"]:
            stamp = json.loads((model.parent / STAMP_FILE).read_text())
            if stamp != {"model_sha256": fingerprint(manifest), "file_stats": observed}:
                return {}
        return {text: result for text, result in proof["results"].items()
                if text in EXAMPLES and result.get("original") == text
                and result.get("tool_schema") == SCHEMA and result.get("prompt_context") == ""
                and result.get("executed") is True and result.get("mode") == "ea6530_npu"
                and result.get("outputs") == ["1"] and result.get("proposed_tool") == "create_parcel_task"}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}
