"""Run on a disposable offline API 31 emulator with the practice APK installed."""

import os
import re
import sys
import subprocess
import xml.etree.ElementTree as ET

assert os.environ["ANDROID_SERIAL"].startswith("emulator-")


def shell(*args):
    return subprocess.check_output(["adb", "shell", *args], text=True)


def read():
    shell("uiautomator", "dump", "/data/local/tmp/mingju.xml")
    global nodes
    nodes = {
        e.get("text"): list(map(int, re.findall(r"\d+", e.get("bounds"))))
        for e in ET.fromstring(shell("cat", "/data/local/tmp/mingju.xml")).iter("node")
        if e.get("text")
    }
    print(list(nodes)[:12], flush=True)


def click(text):
    x, y, r, b = nodes.get(text) or next(v for k, v in nodes.items() if text in k)
    shell("input", "tap", str((x + r) // 2), str((y + b) // 2))
    read()


shell("am", "start", "-W", "cn.mingju.practice/mingju.Main")
read()
if "--balance" in sys.argv:
    for region in ("复式国标", "长沙经典", "四川血战"):
        click(region)
        click("新开一盘")
        click("策略")
        click("攻守试验版")
        assert any("攻守试验版" in s for s in nodes)
        click("查看参考与依据")
        assert not any("暂停" in s for s in nodes)
        click("知道了")
        click("练习首页")
    print("B11 UI passed")
    sys.exit(0)
click("单手练习")
for i in range(5):
    click("1万")
assert any("第 5 张" in k for k in nodes)
click("知道了")
click("撤销")
click("载入示例")
click("东")
assert any("听牌与替代" in k for k in nodes)
click("知道了")
click("练习首页")
click("新开一盘")
try:
    levels = [
        "",
        "停止预计算",
        "停用模拟",
        "停用搜索",
        "轻量策略",
        "低帧率",
        "基础讲解",
    ]
    for step in list(range(1, 7)) + list(range(5, -1, -1)):
        shell("cmd", "thermalservice", "override-status", str(step))
        read()
        assert (
            any(levels[step] in k for k in nodes) if step else not any("热负载" in k for k in nodes)
        )
finally:
    shell("cmd", "thermalservice", "reset")
for i in range(80):
    if any("本盘结算" in k for k in nodes):
        break
    a = next(k for k in nodes if k in ("和", "过") or k.startswith("打 "))
    click(a)
else:
    raise AssertionError("no end")
click("逐步复盘")
click("下一步")
click("上一步")
click([k for k in nodes if k.startswith("打 ")][-1])
assert any("试走 " in k for k in nodes)
click("知道了")
click("练习首页")
click("删除本盘")
assert not any("删除本盘" in k for k in nodes)
for region, step in [("长沙经典", "请选择动作"), ("四川血战", "选同一花色")]:
    click(region)
    click("新开一盘")
    assert any(step in k or "起手胡" in k for k in nodes)
    click("练习首页")
print("offline UI passed")
