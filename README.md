# dsh-crosssession-memory

Cross-window memory plugin for [DeepSeek Harness](https://github.com/deepseek-ai)。

给 DeepSeek Harness 用的跨窗口记忆插件：自动存档每个窗口的对话原文，把结论记成带时间、带标签的条目，新窗口开场时按档位把该带的记忆带回来。

## 它做什么

- 自动把每个窗口的对话原文存下来
- 让你（和助手）能把结论记成条目，带时间、带标签
- 新窗口开场自动带回该带的记忆
- 能按关键词检索，也能顺着实体连到相关条目

## 安装

```bash
dsh plugin --profile <profile> add dsh-crosssession-memory
```

插件由 DSH 的 `plugin_manager` 管理，不要手工改 profile 的配置。

## 数据在哪

默认落在 `<DSH_HOME>/memory-plugin`（通常是 `~/.dsh/memory-plugin`），可用环境变量 `DSH_MEMORY_DIR` 改。

```
notes.jsonl      结论条目
raw.jsonl        原始消息
profiles.json    每个窗口的档位
debug.log        排查用
```

只增不删。想清理自己备份后删文件，插件不会覆盖已有内容。

## 档位

三个：`work`（工作）、`talk`（对话）、`chat`（聊天）。默认 `work`。

聊天窗口里可以让助手调 `memory_profile` 切到 `chat`，记忆会带得更全。

## 工具

- `memory_search` —— 找记忆
- `memory_note` —— 记一条结论
- `memory_tune` —— 改一条记忆的权重、状态、内容
- `memory_forget` —— 作废一条记忆（仍可检索，不再进开场摘要）
- `memory_profile` —— 看/改当前窗口档位
- `memory_import` —— 从豆包 / 千问 / Kimi 的导出里导入

## 在哪能找到它

- npm：https://www.npmjs.com/package/dsh-crosssession-memory
- cordis.run（DeepSeek Harness 插件市场）：https://cordis.run
- awesome-dsh-plugin 精选列表：https://awesome-dsh-plugin.com

## License

MIT
