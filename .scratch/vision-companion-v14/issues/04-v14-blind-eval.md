Status: ready-for-agent

# 04 新牌墙独立长局盲测与归档（Gate 2）

## 范围

Gate 1 验收通过并冻结 v1.4 候选代码后，新抽独立牌墙（排除全部历史已开分牌墙 ≥ 366 副，包含本人明杠、暗杠、加杠/补张正例），严格执行一次盲测，封存全部预测后再调用 C++ 裁判统一评分并归档至 `brain/evidence/vision-companion-v1.4/`。

## 验收

- 合法首报覆盖率 `≥ 90%`、`illegal=0`、`absent=0`、`stale=0`、平均错误持续 `≤ 1.5` 手、P95 `≤ 200 ms`。
- 如实报告本人杠/补张正例结果与剩余限制。

## Comments

- 2027-01-01 Gate 2 一次性 26 路配对盲测完成并归档至 [brain/evidence/vision-companion-v1.4/README.md](../../../brain/evidence/vision-companion-v1.4/README.md)。
  - 13 盘全新独立牌墙（10 `long` 120 手 + 3 `kong` 31 手，共 14,996 帧、151 手，与 366 副历史牌墙 0 重叠）。
  - `all`：`meld=151/151 (100%)`、`b10_cond=111/111 (100%)`、`own_supplements=4/4 (100%)`、`calls=42/44 (95.45%)`、`fp=0/404`、`extra_calls=0`、`absent=illegal=stale=0`、`P95=94.4 ms`、`peak_mib=434.38 MiB`；相对 `v1.3` 整桌 `119→124/151`、牌河 `128→133/151`、平均错误段长 `2.46→2.08`、平均持续 `3.31→2.63`。
  - `v14-upgrade`：`exact 0→5/9`、`river 0→5/9`（开局理牌守卫跨牌墙生效）。
  - 未达理想门槛与边界：`long` 总分母覆盖 `102/120 (85.00%)`（受 12 手 `self_kong_lock` + 6 手不可见摸牌限制；可见可比 `102/102 = 100%`）；`extra_plays=6`（两版相同）；`v14-long-03` 漏碰 2 次（`uncertain_lock`）；`mean_persistence_turns` 为 `2.90 (long) / 2.63 (all)`（两处远端他家河牌误读）；单帧最大尖峰 `1001.9 ms`。上述 13 盘已开分，不再用于新的独立盲测。

