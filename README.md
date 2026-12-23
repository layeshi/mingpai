# 明局

明局以**长沙经典麻将和四川血战到底**的教学与复盘为主，目标是在一台普通安卓手机上离线分析牌局。实桌练习须全员知情同意、无赌注。

[后续训练、策略优化和实战评测](docs/plans/2026-12-23-brain-external-evaluation.md)聚焦这两种玩法。国际麻将（复式国标）保留已有功能和历史成绩，不再优化。

P0–P3 已交付基础牌理、复式国标四人裁判、B0–B2 固定对手及电脑研究台。[验收记录](brain/evidence/README.md)包含 12,288 盘外部回放、800 盘开发对照和安卓 ARM64 模拟器一致性测试。

P4–P7 已开发国标模型对照、离线安卓练习、长沙经典和四川血战练习版。[操作说明和验证数据](brain/evidence/p4-p7/README.md)列出开发预试和待验项目，6 GB 中端真机长测与新用户签收尚未开展。

三种玩法均可在对局或复盘的「策略」中选择「增强试验版」。[无人对战报告](brain/evidence/strength/README.md)列出同墙得分、和牌率、放铳率和安卓模拟器验证结果。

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

```sh
cmake -S brain -B build/brain -DCMAKE_BUILD_TYPE=Release
cmake --build build/brain --parallel 4
python3 brain/arena/server.py
```

打开 [明局算法竞技场](http://127.0.0.1:8765)。点击「发起对战」运行默认的 16 盘。选择「只看退步盘」，点击首次分歧步数查看双方选择。运行记录保存在 `build/experiments/`，重新打开可从「实验记录」恢复。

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
