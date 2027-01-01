# Companion v1.4 Gate 2 独立盲测预登记

2027-01-01，长沙 `cs-v1`，合成录像 `1024×576`、5 帧/秒，从发牌至结算。沿用摄影台四家 B11 与既有 V24/V23 权重，识别后由 B10 给出本人弃牌建议。

## 冻结基线与隔离边界

- 候选代码提交：`a4d106b3022e15fd8c875d2251cec2a803a4486c`
- 盲测控制器提交：`1b1cf5c`（[blind.py](../../vision/companion_v14/blind.py)）
- 冻结 `long_game.py` SHA-256：`d4bdd44a11f4b641f5f5c62e6ae7f92ed74ca2902fb3199aeebb41596103561c`
- 排除牌墙：**366 副**（合并 v1.3 排除的 351 副、v1.3 已开分全部 15 副，以及本机既有含 `video.mp4` 的 `record.json` 牌墙）；入选 13 盘两两互异且与排除集重叠为 **0**。
- 全部 13 盘取牌墙哈希首 8 位整数模 10 余 9 的独立桶，在预设种子区间按升序选取首个符合规则条件的新牌墙，不按时长、画质或识别表现挑片。

## 槽位定义

| 分组 | 盘名 | 起始种子 | 座位 | 筛选条件 | 实选盘数 / 帧 / 手 |
| --- | --- | ---: | ---: | --- | --- |
| `long` | `v14-long-00`..`09` | `7500000 + 10000*i` | `i % 4` | 本人弃牌 `>= 10`（全组 `>= 100`） | 10 盘 / 11,781 帧 / 120 手 |
| `kong` | `v14-claimed` | `7200000` | 1 | 本人弃牌 `>= 6`，末次弃牌前含他家来源 `BU`/`OPEN` | 1 盘 / 1,383 帧 / 15 手 |
| `kong` | `v14-concealed` | `7210000` | 2 | 本人弃牌 `>= 6`，末次弃牌前含本人来源 `BU`/`OPEN` | 1 盘 / 895 帧 / 7 手 |
| `kong` | `v14-upgrade` | `7220000` | 3 | 本人弃牌 `>= 6`，末次弃牌前含 `UPGRADE` | 1 盘 / 937 帧 / 9 手 |

合计 **13 盘 / 14,996 帧 / 151 手**。明细见 [selection.json](selection.json)。

## 封存收据与复现

- 本机目录：`build/companion/v14/blind/`
- `registration.json` SHA-256：`91d796c8a230cfe12eeda6fc56907023795915c997e4d1004340a10d5793293c`
- `selection.json` SHA-256：`9730cd8a8a4de0de0b607d75a53dd4dbc324eb24c0dfd1c07b50b2224eb4e60e`
- `evaluate` 在隔离临时目录内仅挂载匿名硬链接 `input.mp4` 与冻结 `code/`，分别对每盘运行 `v1.4`（`LongGameEngine`）与 `v1.3`（`KongEngine`）共 26 路，使用 `Core ML StaticFinder + StaticFaces + watch_grip=True`、`cv2.setNumThreads(2)`、`VECLIB_MAXIMUM_THREADS=1`。全部 26 路封存并验签 `sealed.json` 后才统一调用 C++ 裁判开分。

```sh
.venv/bin/python -B -m brain.vision.companion_v14.blind status
PYTHONPATH=build/companion/v13/bench-env VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -B -u -m brain.vision.companion_v14.blind evaluate
```
