<p align="center"><img src="customization/tops-agent/assets/icon-192.png" width="72" alt="TopsAgent"></p>
<h1 align="center">TopsAgent</h1>
<p align="center"><strong>简体中文</strong> · <a href="README.en.md">English</a></p>
<p align="center">TopsAgent 是面向 EA6530 平台的基础 Harness，基于 DeepSeek Harness 0.2.2-rc.1。</p>
<p align="center"><a href="#开始使用">开始使用</a> · <a href="#当前功能">当前功能</a> · <a href="#适用范围">适用范围</a> · <a href="https://docs.topsfuture.com/docs/1.7.0/em20dk_intro">开发板文档</a></p>

通过浏览器处理代码、文件与任务，在右侧栏查看终端和硬件状态，围绕 EA6530 平台逐步扩展业务能力。

![开发板工作区实测界面](docs/images/workspace.png)

## 当前功能

| 能力 | 当前情况 |
| --- | --- |
| 对话与任务 | 标准模式，可配置模型服务，处理代码、文件与命令 |
| 工作区 | 浏览、编辑文件，围绕会话工作区执行任务 |
| 定时与提醒 | 保留标准模式的调度能力 |
| 系统终端 | 右侧栏内嵌，支持普通账号和 root，使用当前系统密码 |
| 性能监视器 | 每秒更新 CPU、内存、NPU、媒体、网络、存储，保留 60 秒趋势 |
| 主题与手机 | 素白品牌蓝 / 石墨暗色，适配手机窄屏 |
| 官方插件 | 上传 .topsagent 文件并校验发行清单；当前正式插件清单为空 |
| 工作区沙箱 | Bubblewrap 实机验证，新会话默认 workspace-write，扩大权限沿用审批 |

<table><tr><td width="65%"><img src="docs/images/performance.png" alt="每秒性能看板"></td><td width="35%"><img src="docs/images/mobile.png" alt="手机性能看板"></td></tr><tr><td>桌面性能看板</td><td>手机窄屏</td></tr></table>

截图来自开发板实测。引擎休眠或驱动没有上报时显示无数据，媒体指标展示驱动上报的 FPS。

## 适用范围

| 适合 | 使用条件与边界 |
| --- | --- |
| EM20-DK 上的原型、演示和二次开发 | 已验证 Linux riscv64、Node.js 24.21.0，终端扩展对应 CPython 3.12 |
| 单机的代码、脚本、文件和运维任务 | 模型推理由配置的模型服务提供 |
| 基于板端工具扩展业务 | NPU 推理、视频分析等业务需要接入模型、SDK 或插件 |
| 工作区内文件修改约束 | 当前沙箱允许宿主读取与网络访问，多租户、机密隔离和硬资源配额需要进一步适配 |

当前开发配置使用测试期 Web 免登录入口，适合受控开发网络。对外服务时应结合部署环境配置访问控制，终端独立使用系统账号认证。

## 开始使用

推荐把下面的指令交给具备终端与 SSH 能力的 Agent，并提供开发板连接方式。

```text
请部署 TopsAgent 到我授权的 EA6530 EM20-DK 开发板。
项目 https://github.com/another-solution-lab/TopsAgent
先阅读 AGENTS.md 和 DEPLOY_WITH_AGENT.md，
参考 https://docs.topsfuture.com/docs/1.7.0/em20dk_intro。
核对板型、系统、网络与已有安装，准备依赖并部署当前版本，
完成启动和功能验证，交付访问地址、验证结果与回滚位置。
模型 API 凭证在目标设备本地配置。
```

准备可通过 SSH 访问的 EM20-DK 与可用的模型 API 服务。Agent 按目标环境完成部署，首次新板全流程需现场验收。[Agent 部署指南](DEPLOY_WITH_AGENT.md) · [EM20-DK 官方文档](https://docs.topsfuture.com/docs/1.7.0/em20dk_intro)

## 开发与部署

| 目录 | 用途 |
| --- | --- |
| customization/tops-agent-core | 模式、插件、终端、性能页与沙箱源码 |
| customization/tops-agent | 品牌、主题与移动端适配 |
| deployment | 当前部署所需的锁定依赖、原生适配、服务模板和运行覆盖文件 |

更新至 2026-12-02。迁移上游或固件版本时重新验收，文件完整性可用 `sha256sum -c SHA256SUMS` 检查。

第三方代码保留原许可，字体、图标与品牌素材来源见[第三方声明](customization/tops-agent/THIRD_PARTY_NOTICES.md)。
