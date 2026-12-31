# 明局

明局以**长沙经典麻将和四川血战到底**的教学与复盘为主，目标是在一台普通安卓手机上离线分析牌局。实桌练习须全员知情同意、无赌注。

[后续训练、策略优化和实战评测](docs/plans/2026-12-23-brain-external-evaluation.md)聚焦这两种玩法。国际麻将（复式国标）保留已有功能和历史成绩，不再优化。

P0–P3 已交付基础牌理、复式国标四人裁判、B0–B2 固定对手及电脑研究台。[验收记录](brain/evidence/README.md)包含 12,288 盘外部回放、800 盘开发对照和安卓 ARM64 模拟器一致性测试。

P4–P7 已开发国标模型对照、离线安卓练习、长沙经典和四川血战练习版。[操作说明和验证数据](brain/evidence/p4-p7/README.md)列出开发预试和待验项目，6 GB 中端真机长测与新用户签收尚未开展。

三种玩法均可在对局或复盘的「策略」中选择「增强试验版」。[无人对战报告](brain/evidence/strength/README.md)列出同墙得分、和牌率、放铳率和安卓模拟器验证结果。

## 自由牌桌识别

连续复盘可双击 [试用 V18.3 录像复盘](试用V18.3录像复盘.command)。核对吃碰来源、旧副露重新入镜、四川亮牌和吃碰后的整手。运行 `./打开记牌评测.command --v183` 查看逐手增减。[操作与复算](brain/vision/tiles/V18.3.md) · [验收记录](brain/evidence/vision-continuity/README.md)

录像复盘可双击 [试用 V18.2 录像复盘](试用V18.2录像复盘.command)。从头连续识别，暂停后选规则和本人出牌，核对手牌及公开牌。四川还需确认本人定缺，可回看和牌离场、补记或撤销。迟到的吃碰杠从来源与成组证据齐全时起重算。运行 `./打开记牌评测.command --v182` 可逐手对照。[操作与复算](brain/vision/tiles/V18.2.md) · [验收记录](brain/evidence/vision-turn-order/README.md) · [保留的 V18.1 对照](试用V18录像复盘.command)

在 Mac 上双击 [打开牌面识别.command](打开牌面识别.command) 使用 V14。要核对转头、移牌和同名牌分组，双击 [试用V15牌面识别.command](试用V15牌面识别.command)，确认页头显示「V15C · 本机识别」。V15 在新盘上的改进有限，牌河与超量指标尚未达标。启动器保留旧版会话，在 8779 至 8786 中选择端口。V15C 支持绿背、蓝背样例和本地图片与录像，按相对座位筛选手牌、牌河、副露和牌墙。点选检测框查看编号与局部，连续识别时可区分当帧所见与记忆局面。吃、碰、杠按座位分组，点其中任一张牌可以核对来源和记录时间。点「复核座位」或「比较候选」查看有争议的弃牌，展开「查看整桌位置」核对两帧中牌的位置。在「局面变化」可核对牌河移出、同组换号和本人手牌扣减。旧牌重新入镜时，点「对照原位置」检查两次画面。跨区换号会标明原编号，换牌期间会提示手牌待确认。点「核对保留依据」可查看超过 30 秒的牌河记录，点「核对两张同名牌」可比较两处落点。点「比对副露与手牌」可核对重新入镜的同名牌。点「查看取牌依据」或「查看接收方」检查为什么撤销旧记录。点「比对两排位置」查看手牌和副露之间的间隔，点「分开核对两组」检查同名牌是否被误并成一组。支持导出单帧或追踪记录。

要更正识别结果并回看公开动作，双击 [试用 V17 牌面识别](试用V17牌面识别.command)，打开录像，点「连续识别」后查看「练习牌谱」。改座位或牌名会重算后续记录，可撤销和重做。拖动进度或换片前请先导出。[V17 试用说明](brain/vision/tiles/V17.md) · [历史回归](brain/evidence/vision-verify/DEVELOPMENT.md) · [新盘验证](brain/evidence/vision-verify/README.md)

要核对碰牌升级、第二组副露和同名牌落座，双击 [试用V16牌面识别.command](试用V16牌面识别.command)。新盘中仍有真实弃牌被错误移出原牌河，默认入口继续使用 V14。用 `./打开记牌评测.command --v16` 打开对照页，可切换两批常规和专项录像。[V16 三版结果](brain/evidence/vision-recovery/README.md) · [首次使用与复算](brain/vision/tiles/V16.md)

[数据集、模型及命令行说明](brain/vision/tiles/README.md) · [单帧测试](brain/evidence/vision-tiles/README.md) · [分座、连续追踪及限制](brain/evidence/tracking/README.md)。跨区域搬动和遮挡后仍可能换号，候选弃牌需人工核对。尚未建立完整牌谱或接入安卓与实物眼镜。

双击 [打开记牌评测.command](打开记牌评测.command) 比较 V14 与 V15 最后一轮（V15C）的常规八盘，切换「查看专项组」另看八盘转头和同名牌样本。按弃牌、局面、追踪或牌面定位错例。[V15 测试与限制](brain/evidence/vision-reconcile/README.md) · [运行与复算](brain/vision/tiles/V15.md) · [V14 测试与限制](brain/evidence/vision-rivers/README.md) · [V14 复算](brain/vision/tiles/V14.md) · [V13 记录](brain/evidence/vision-moves/README.md) · [V12 记录](brain/evidence/vision-packs/README.md) · [V11 记录](brain/evidence/vision-settling/README.md) · [V10 记录](brain/evidence/vision-identity/README.md) · [V09 记录](brain/evidence/vision-claims/README.md) · [V08 记录](brain/evidence/vision-actions/README.md) · [V07 记录](brain/evidence/vision-retrain/README.md) · [此前 V06 记录](brain/evidence/vision-evaluation/README.md)。评测只在预测结束后核对答案。

## 长沙 cs-v2 训练

[CS2 训练与独立对战](brain/evidence/cs-v2/README.md) · [新版规则](docs/mahjong-brain/12-changsha-training-rules.md) · [运行和复核](brain/evidence/cs-v2/reproduce.md)

CS2 在长沙新版裁判下完成训练。面对三名固定基础对手，5 万面新牌墙轮换四座，每版 20 万盘。CS2 每盘净得 2.664145 分，较同批 B14 提高 13.93%，较 762 提高 7.62%。与 762 相比，放铳率接近，每盘放铳支出增加 0.02908 分。下文旧版长沙成绩均对应 cs-v1。

[算法竞技场](http://127.0.0.1:8814/)新开桌默认使用长沙新版。首席和人机提示使用 CS2，另三席保留 B10、基础、B11。[虚拟牌局](brain/virtual/STUDIO.md)默认四家 CS2，也可切换阵容。安卓练习在「长沙经典」下可选「长沙 v2 · CS2」，首次进入仍为 v1。[阵容对照与验证范围](brain/evidence/cs-v2/defaults/README.md)

## 四川 B15 攻防兼备

在桌面竞技场选择「四川血战到底」后，可为机器人选择「B15 · 攻防兼备」。独立主测每版 20 万盘，B15 每盘净得 0.94558 分，比同批 B14 提高 17.21%，放铳率 31.48%，低于同批 B13 的 33.28%。长沙的 762 和 794 仅作为实验参数保存，未通过正式验收。默认策略保持不变。

[保留参数及复核方法](brain/evidence/b15/retained/README.md) · [版本及攻防指标对照](brain/evidence/b15/versions.md) · [训练与验收记录](brain/evidence/b15/README.md)

## 长沙与四川 B14 进张推演

[训练、独立对战与复现](brain/evidence/b14/README.md) · [长沙逐项结果](brain/evidence/b14/cs-validation/summary.json) · [四川逐项结果](brain/evidence/b14/sc-validation/summary.json)

在[本机竞技场](http://127.0.0.1:8814/)选择「B14 · 进张推演」。面对三名固定基础对手，两地各 10 万副新牌墙，B14 相比 B13 每盘净得分在长沙提高 22.12%，四川提高 23.49%。两地主对照的放铳率分别升至 12.01% 和 37.05%。[长沙另取 24 万墙复核](brain/evidence/b14/cs-confirm/summary.json)，提升 20.23%，95% 区间为 18.91%–21.58%，尚不能确认稳定超过 20%。B13 仍可选择，当时沿用原阵容和 B11 提示。结果限于桌面模拟。

## 长沙与四川 B13 稳健攻守

[训练与独立验证](brain/evidence/b13/README.md) · [逐项成绩](brain/evidence/b13/validation/summary.json)

在桌面竞技场的座位下拉框选择「B13 · 稳健攻守」。面对三名固定基础对手，B13 在 41.6 万盘同墙轮座对照中，相比 B12 每盘净得分在长沙提高 24.52%，四川提高 39.02%。放铳率在长沙从 13.69% 降至 10.76%，四川从 37.38% 降至 33.22%。两地和牌率均有提高。当时沿用原阵容和 B11 人机提示。结果限于桌面模拟。

## 长沙与四川 B12 训练结果

[训练与独立对战报告](brain/evidence/b12/README.md) · [策略权重](brain/evidence/b12/training/weights.json)

桌面竞技场的四个座位均可选「B12 · 净得分」。对三名固定基础对手，各用 10,000 副新牌墙轮座验证，长沙每盘净得分从 B11 的 0.3092 提高到 0.7281，四川从 0.1560 提高到 0.4637。两地高分和牌增多，整体和牌率下降、放铳率上升。默认阵容与提示不变，未做安卓或真人验收。

## 长沙与四川对战复盘

[首轮实测、牌谱格式及启动命令](brain/evidence/external/README.md) · [打开本地复盘页](http://127.0.0.1:8766/regional.html)

长沙比较 B11 与 B10，四川比较 B11 与外部 ONNX 适配版。两组各 100 副牌墙、800 盘，净得分差的区间均跨零。可查看最大退步盘、切换玩家视角、核对首次分歧和模拟接管结果，或导入单盘明局 JSON。两种玩法均未取得真人实战样本。

## 第二轮开发

[开发记录与复现](brain/evidence/round2/README.md) · [视觉输入说明](brain/vision/README.md) · [专项题库](brain/bank/README.md)

- 三种玩法的对局和复盘均可选「攻守试验版」B11。相对「增强试验版」B10，国标与长沙的放铳率下降，尚无稳定净得分提升的证据。默认策略保持原样。
- 启动竞技场后在「版本与专项题库」按玩法查看版本、设备和题目。国标对战可直接比较 B11 与 B10，完成后在「退步分析」检查首次分歧。
- [牌面识别原型](http://127.0.0.1:8765/vision.html)支持五行布局的合成样例、本地图片、录像和浏览器相机输入。点击「确认并计算牌效」核对结果。尚未验证实拍环境或眼镜。
- 九类合成题共 65,000 道。网页版开放 39,000 道开发题，验证和本机封存各 13,000 道。

## 安卓离线练习

Android 12 及以上 ARM64。构建环境见[复现说明](brain/evidence/p4-p7/README.md#复现)。

```sh
bash brain/mobile/build.sh
adb install -r build/practice/mingju.apk
```

打开「明局练习」，先选桌规。可从「单手练习 → 载入示例」开始，或新开一盘，在结算后试走不同选择。默认无须导入模型。

## 启动算法竞技场

本机可双击 [打开算法竞技场.command](打开算法竞技场.command) 进入 [8814 竞技场](http://127.0.0.1:8814/)，沿用 `build/b14/arena` 下的历史。下面的命令在 8765 端口启动独立服务，记录目录由 `--store` 指定。

```sh
cmake -S brain -B build/brain -DCMAKE_BUILD_TYPE=Release
cmake --build build/brain --parallel 4
python3 brain/arena/server.py
```

打开 [明局算法竞技场](http://127.0.0.1:8765)。首页先预览牌桌。可以保留「长沙新版 · v2」或选择「长沙经典 · v1」「四川血战到底」，点击「开始对战」或「入座开打」才会新开牌局。

- **人声报牌**。牌桌顶部可选普通话、长沙话或四川话。选「分席」可在上桌阵容中为每位玩家选择男声或女声，轮座时声音跟随玩家。也可全桌统一选「男声」或「女声」。开桌前切换时试听「三万」。重新打开页面默认静音，点击喇叭恢复上次选择。[六套语音和补录清单](brain/arena/web/voices/README.md)均可离线使用。
- **看 AI 对战**。分别选择四席策略，默认每次摸打约 2.5 秒。可调到 0.25–4 倍速、暂停、单步和回看。选择某一家可隐藏其余暗牌，指向明牌可放大。右侧展开「动作记录与决策依据」查看已发生的动作。
- **我来打**。选择自己坐哪一席，桌面自动把你转到下方。点牌选中，再点同一张或按「打出」确认。能吃碰杠和时牌桌会等你选择。点「提示」后本盘标为辅助练习。长沙新版使用 CS2，长沙旧版和四川使用 B11。四川先和离场后仍要等整盘结束才能查看四家。
- **连打与回放**。每场 1–100 盘，可逐盘轮座、指定种子、自动下一盘。退出网页会停止推进。打开「对战记录」可续打、回放或删除整场，命令行默认保存在 `build/experiments/tables.sqlite`。同桌输赢只计本场。

四川的外部 ONNX 选项需要[已核验的本机模型和运行环境](brain/evidence/external/README.md)。在准备好 `build/external-src/mahjong_AI` 和对应依赖后，可用 `build/external-env/bin/python brain/arena/server.py` 启动。没有模型时仍能使用内置策略。

原有[配对评测](http://127.0.0.1:8765/research.html)保留国标默认 16 盘实验、版本与专项题库、退步盘分析和历史恢复。点击「只看退步盘」，可从首次分歧步数查看双方选择。

## 运行概念牌例

在仓库根目录使用 CMake 3.18 及以上版本、C++17 编译器和 Python 3。

```sh
cmake -S brain -B build/brain -DCMAKE_BUILD_TYPE=Release
cmake --build build/brain
ctest --test-dir build/brain --output-on-failure
build/brain/mingju_check < brain/fixtures/concept.view
```

基础玩法下，首选打东风，三条和六条各有 4 张未见。开启国标 8 番限制会改变这手牌的和牌条件，详见[规则判例](docs/mahjong-brain/02-rules.md)。

## 项目入口

- [核心代码、输入格式及 JNI 验证](brain/README.md)
- [麻将大脑总体设计](docs/mahjong-brain/README.md) · [术语表](GLOSSARY.md)
- [评价与验收标准](docs/mahjong-brain/06-evaluation.md) · [分阶段计划](docs/mahjong-brain/09-roadmap.md) · [研发任务](docs/mahjong-brain/10-tasks.md)

`src/` 保存早期概念片的制作脚本和示例手牌。核心测试使用其中的牌例数据，无需渲染视频或下载模型。
