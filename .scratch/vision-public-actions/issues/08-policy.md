# 08　核对录像玩家视角，再接入分玩法策略
Status: ready-for-agent

本项单独评估，不阻塞 V21 自动验收。先做字段对照和离线测试。遵照 [ADR 0002](../../../docs/adr/0002-shared-mahjong-player.md)、[0003](../../../docs/adr/0003-separate-mahjong-rules.md)、[0004](../../../docs/adr/0004-player-information-boundary.md)、[0005](../../../docs/adr/0005-variant-specific-strategies.md)。优先保持同一规则下策略实现、合法动作和玩家视角一致。

**现状**　[现有请求](../../../brain/vision/tiles/lesson.py)只接受规则、本人定缺、手牌、四家牌河和副露。[比较程序](../../../brain/vision/tiles/lesson.cpp)按普通弃牌建立简化视角，调用 B10。切换长沙规则已支持 cs-v2。现有 B10 也能比较 cs-v2 普通弃牌，独立视觉旧基准只包含 cs-v1 和 sc-v1。当前本地竞技场与安卓的 CS2 接入改动有部分未提交，安卓练习的四川策略列表未提供 B15。执行时先核对当前提交和本地差异。

| 录像真实规则 | 保留 | 试验策略 | 何时可以使用 |
|---|---|---|---|
| 长沙 cs-v1 | B10 | 无 | 禁止用更改标签的方式将旧片交给 CS2 |
| 长沙 cs-v2 | B10 | CS2 | 普通弃牌已核实，版本匹配，必要玩家视角可可靠还原 |
| 四川 sc-v1 | B10 | B15 | 普通弃牌及本人定缺已核实，必要玩家视角可可靠还原 |

1. 对照 [View](../../../brain/include/mcr.hpp)、[Table::snapshot](../../../brain/src/regional.cpp)、[CS2 特征](../../../brain/lab/cs_v2/features.hpp)、[四川 B15](../../../brain/lab/b15_sichuan.hpp) 和[竞技场调用](../../../brain/lab/live_table.cpp)。列出各策略在普通弃牌路径实际使用的字段、合法取值和证据来源。先查摸后与吃碰后阶段、庄家及座位映射、所摸牌、已被取走的弃牌历史、各家副露、余牌、长沙锁牌与本人过胡、四川各家定缺与离场。严格区分未知和确认为零。
2. 先新增 `brain/tests/test_lesson_policy.py`、`brain/tests/lesson_policy_test.cpp`。写入策略错配、缺字段、禁用阶段、同种超量、非法定缺、过期证据和不允许的输入。特别测试旧载荷不能静默触发新策略，以及变更未来画面、他家手牌或后续牌墙不能影响当前建议。先确认新断言失败。
3. 只从决策前可见且实际取得的记录还原必要字段。若某策略所需信息无法验证，先显示缺少什么并停用该项，保留可显式选择的原 B10 路径。严禁把当前未知信息按零填充、传入录像后续、真实弃牌、裁判状态、他家暗牌、随机种子或牌墙。合法动作存在争议时按旧安全条件暂停所有策略。
4. 拟新增 `brain/vision/tiles/lesson_policy.cpp` 和 `lesson_policy.py`，在 [CMake](../../../brain/CMakeLists.txt) 新增独立目标 `mingju_review_policy`，链接已有 `mingju_cs_v2` 和 `mingju_b15`。沿用 `regional::gold::play` 与 `regional::b15Sichuan`。先离线对比经过筛选的同规则合法玩家视角。对固定视角要求桌面复盘和策略直接调用的合法集合、所选动作完全一致。裁判只供测试端校对，不能把完整视角复制给录像端冒充可恢复。
5. 有可靠输入时再扩展 [本机服务](../../../brain/vision/tiles/web.py)、[比较控件](../../../brain/vision/tiles/web/teaching.html) 和[请求生命周期](../../../brain/vision/tiles/web/teaching.js)。保留旧请求及原二进制独立可复算。按真实桌规仅显示兼容策略及缺失原因，明确展示实际调用的规则、策略版本、证据时间和是否含人工确认。变更规则或策略立即取消请求并清除过期结果。禁止静默回退后仍标为 CS2 或 B15。
6. 用新的 cs-v2 合法普通弃牌和 sc-v1 合法普通弃牌分别验收。同一规则下先核对可用视角比例、缺失字段、拒绝原因、策略一致性、耗时和失败处理。安卓仅核对确实具备相同策略和版本的路径。牌力用另行同规则对局检验。旧版 26/72 和新增覆盖率均以原 B10 计算。

```sh
cmake -S brain -B build/v21/policy -DCMAKE_BUILD_TYPE=Release
cmake --build build/v21/policy --target mingju_review_policy lesson_policy_test
build/v21/policy/lesson_policy_test
.venv/bin/python -B -m unittest brain.tests.test_lesson_policy brain.tests.test_replay_advice
```

**停止条件**　若合法玩家视角还原不足，交付字段缺口表与拒绝用例，保持试验策略关闭。输入充分的样本需要逐项一致，本文命令中的新目标和测试均待实现。无须训练或改动手机端。

## Comments

2026-12-29　触发停止条件。对照 16 副已开分牌墙重新按各自规则发牌，缺失视角字段使 CS2 和 B15 选择分别变化 88/120、39/116。保留 B10，未启用试验策略。使用独立本机测试程序，未增加生产服务目标。见 [离线证据](../../../brain/evidence/vision-public/policy.json)及[复算方法](../../../brain/evidence/vision-public/reproduce.md)。
