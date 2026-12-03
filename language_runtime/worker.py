"""Isolated, local Qwen3 text worker. No camera frames enter this process."""
import json
from pathlib import Path
import sys
import time


def reference(request):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(4)
    started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(request['source'], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(request['source'], local_files_only=True,
                                                 torch_dtype=torch.float32, low_cpu_mem_usage=True).eval()
    ready = time.monotonic()
    messages = [{'role': 'system', 'content': request['system']},
                {'role': 'user', 'content': request['prompt']}]
    ids = tokenizer.apply_chat_template(messages, tokenize=True, return_tensors='pt',
                                        add_generation_prompt=True, enable_thinking=False)
    with torch.inference_mode():
        output = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                max_new_tokens=48, pad_token_id=tokenizer.eos_token_id)
    text = tokenizer.decode(output[0][ids.shape[1]:], skip_special_tokens=True).strip()
    return dict(outputs=[text], load_ms=round(1000*(ready-started), 1),
                inference_ms=round(1000*(time.monotonic()-ready), 1))


def main():
    output = Path(sys.argv[1]).absolute()
    try:
        request = json.load(sys.stdin)
        if request['mode'] == 'board':
            from acuity import generate
            result = generate(request)
        else:
            result = reference(request)
        if not result['outputs'][0]:
            raise RuntimeError('Qwen 未返回文本')
    except Exception as exc:
        result = {'error': '%s: %s' % (type(exc).__name__, exc)}
    output.write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
