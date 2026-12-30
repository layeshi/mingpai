# 06　对冲突动作做公开规则约束的局部解码
Status: ready-for-agent

[任务清单](../spec.md) · [计划](../../../docs/plans/2026-12-30-v22-vision-optimization.md) · [验收](../validation.md)

**依赖**　[02](02-ledger.md)。先用原有观测，后加 [05](05-table.md)。参考 `brain/include/regional.hpp`、`brain/src/regional.cpp`、`brain/vision/tiles/web/turn_order.js`。拟新增 `brain/vision/tiles/event_decode.py`、`brain/vision/tiles/public_rules.cpp`、`brain/tests/test_event_decode.py`。若需要构建新目标，单独核实 `brain/CMakeLists.txt` 已有工作。

1. 固定局部起点为冲突出现前最后一次经核实的玩家视角。保存当前可信手牌、公开位置、在场座位和可确认的动作顺序。开局或历史缺失时显式保留缺口。
2. 首轮只枚举归属座位变化、弃牌被取或仍在、碰转补杠和无法判断。对每个来源建立唯一消费关系。测试碰后原牌重复、补杠多消一张、同名牌误删、退出后跳座和吃牌方向不合法。一次取牌只消耗一个来源。
3. 仅复用不依赖暗牌、牌墙或未来动作的 C++ 规则。对公开约束输出通过、冲突或未知。现有完整裁判持有四家暗牌和牌墙，不得直接喂入或把未见牌随意补齐。其他玩家不按最优策略行动不构成非法。
4. 比较 V21、单条解释和局部保留 2、4、8 条解释。分数用于排序，合法性负责排除。重复或共享观测不反复加分。分支被截断、缺口无界或证据分不出高下时保留未知。只把有明确依据的局部修订送给 02。03 只有在独立证明覆盖完备时才可判断一致。
5. 记录每次候选生成时刻、正确解释是否曾存在、是否因裁剪消失、为何排除和生效时间。用未来片段替换测试确认早先输出不变。对照只加配准、只加规则、二者联合及各自关闭的结果。

```sh
.venv/bin/python -B -m unittest brain.tests.test_event_decode brain.tests.test_public_audit
node --test brain/tests/event_book_test.cjs brain/tests/turn_order_test.cjs
```

**停止条件**　若正确解释主要在视觉生成时就缺失，不再加大候选数，转 07。若多分支没有跨盘增加合格手，保留更轻方案。只要错删同名牌、违背先后关系或使用未来证据，停止接入并保留失败样本。

## Comments

- 2026-12-30 V22.9 执行完成。已将来源、离场和增量手牌接入正式 EventBook 及 event_stream，删除临时 DecodeBook。60 条零修订流逐字段一致，V22A 全部 796 手复现。整排补组 17 盘 +0，3680715 第 357、358 帧河牌少记，关闭。双帧余牌无合格触发，关闭。早证归座保留视觉复核，3690766 在第 510 帧取得截止为第 514 帧的比较证据，截止为第 455 帧的机会仍暂停。最终组合为 04 + 05 + 06 加 early_table_seat。详见[验收记录](../../../brain/evidence/vision-event-recovery/README.md)。
