# 明局

明局面向麻将教学与复盘，目标是在一台普通安卓手机上离线分析牌局。实桌练习须全员知情同意、无赌注。

当前可在电脑上运行 C++ 基础牌理验证，支持门清四组一对的向听数、进张和弃牌比较。完整国标算番、地方玩法决策和安卓真机验证仍待完成。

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
