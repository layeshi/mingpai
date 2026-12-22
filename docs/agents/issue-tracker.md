# 本地 Markdown 任务管理

每个功能使用独立目录 `.scratch/<feature-slug>/`。

- 需求规格放在 `spec.md`。
- 实施任务每项一个文件，路径为 `issues/<NN>-<slug>.md`，从 `01` 开始编号。
- 在任务开头用 `Status:` 记录状态，取值见 `triage-labels.md`。
- 讨论记录追加到文件末尾的 `## Comments` 下。
- 发布时在对应目录新建文件，按需创建目录。读取时按路径或功能内的任务编号查找。

## /wayfinder 决策记录

- 在 `.scratch/<effort>/map.md` 记录笔记、已有决策和未决问题。
- 每个问题单独写入 `issues/NN-<slug>.md`，从 `01` 开始编号。
- `Type:` 取 research、prototype、grilling 或 task。`Blocked by:` 列出前置编号。
- 前置问题全部 resolved 后，按编号优先领取尚未解决且无人领取的问题。
- 开始前保存 `Status: claimed`。解决后在 `## Answer` 下追加答案，改为 `Status: resolved`，并将摘要和链接补入 map.md 的已有决策部分。
