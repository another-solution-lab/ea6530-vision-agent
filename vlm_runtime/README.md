# 本地 InternVL3.5-1B 运行器

任务 Agent 与文图精搜共用已预热的本地模型。通过摄像头和容量检查的每一次创建请求都通过 `text(question)` 调用板端 InternVL。模型返回检测条件、对照画面或不执行的决定。任务解释器校验这些字段并将计划绑定到摄像头。任务日志记录是否实际推理、模型原答、所选工具及推理耗时，工作台的「查看任务解析」可查看本次结果。

文搜对每个候选的实际命中画面提取证据，图搜在一个画板上对照上传图和候选图。首次固定筛选前 20 条，继续搜索时只处理后面 10 个。在每个候选之间优先处理摄像头和等待中的 Agent。原始 CLIP 告警直接记录和通知。

默认模型目录为 `models/internvl35/current`，部署可通过 `DEMO_VLM_MODEL_DIR` 指定已经校验的变体。`stage_models.py` 负责模型文件核验和分发准备。`close()` 负责释放原生进程。单次生成超时由 `DEMO_VLM_TIMEOUT_SECONDS` 设置，默认 180 秒。

Flash64 A16W8 的配置标识为 `flash64-a16w8`，前代 FP16 Flash64 标识为 `flash64`。两个变体均使用 448×448 单图、64 个视觉 token 和同一分词器。共享常驻引擎可减少加载开销，重复提交的任务指令仍会重新推理。可单独从发布 ZIP 提取 13 个运行文件，再核验实际部署的目录。

```sh
python3 vlm_runtime/stage_models.py ./staged-models "$A16W8_ZIP"
python3 tools/select_internvl.py --check-directory ./staged-models/flash64-a16w8 --expect flash64-a16w8
```

开发台的独立诊断命令如下。正式服务由 `AgentRuntime` 管理共享进程，生产验收通过 [verify_demo.py](../tools/verify_demo.py) 使用同一实例。

```sh
python3 -m vlm_runtime --kind agent --question '只回答好。'
python3 -m vlm_runtime --kind ask --image /tmp/comparison.jpg --question '两张候选哪张更符合查询？'
```

历史逐图核验的报告和实验边界见[冻结验收记录](validation/README.md)。
