package mingju

import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.os.PowerManager
import android.widget.*
import kotlin.random.Random

class Main : Activity() {
    private val runtime = Runtime()
    private val model by lazy { Model(this) }
    private val recommendations = mutableListOf<String>()
    private var dialog: AlertDialog? = null

    private fun resetMoves() {
        moves.clear()
        recommendations.clear()
    }

    @Deprecated("Activity result callback")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != 5 || resultCode != RESULT_OK) return
        val uri = data?.data ?: return
        val appModel = model
        Thread {
                val success = runCatching { appModel.install(uri) }.isSuccess
                runOnUiThread {
                    if (!isFinishing && !isDestroyed) {
                        toast(if (success) "国标单模型已核验" else "不匹配，保留原策略")
                        if (hasWindowFocus() && screen == "home") render()
                    }
                }
            }
            .start()
    }

    private val rules = listOf("mcr-v1", "cs-v1", "sc-v1")
    private val names = listOf("复式国标", "长沙经典", "四川血战")
    private val suits = listOf("万", "筒", "条")
    private val tiles =
        "wpb".flatMap { s -> (1..9).map { "$s$it" } } + "ESWNRGH".map { it.toString() }
    private val codes =
        "WBT".flatMap { s -> (1..9).map { "$s$it" } } +
            listOf("F1", "F2", "F3", "F4", "J1", "J2", "J3")
    private val words =
        mapOf(
            "PLAY" to "打",
            "HU" to "和",
            "GANG" to "杠",
            "BUGANG" to "补杠",
            "PASS" to "过",
            "PENG" to "碰",
            "CHI" to "吃中张",
            "BU" to "补张",
            "OPEN" to "开杠",
            "SHOW" to "起手胡",
            "SWAP" to "换",
            "LACK" to "缺",
            "W" to "万",
            "B" to "筒",
            "T" to "条",
            "BIRD" to "鸟",
            "TAKE" to "要海底",
            "DICE" to "骰子",
            "PAIR" to "杠后双张",
            "SEA" to "海底漫游",
            "BLOOM" to "杠上开花",
            "CANNON" to "杠上炮",
            "CHECK" to "查叫",
            "ROB" to "抢杠",
            "SELF" to "自摸",
            "HUANG" to "荒牌",
        )
    private var profile = 0
    private var changshaV2 = false
    private val rule
        get() = if (profile == 1 && changshaV2) "cs-v2" else rules[profile]

    private var screen = "home"
    private var policy = 2
    private var missing = 2
    private var publicMode = false
    private val entries = mutableListOf<Int>()
    private val moves = mutableListOf<String>()
    private var seed = 0
    private var index = 0
    private var version = 0
    private lateinit var root: LinearLayout
    private val green = Color.rgb(18, 90, 75)
    private val ink = Color.rgb(24, 50, 45)
    private val paper = Color.rgb(246, 246, 239)
    private val light = Color.rgb(220, 235, 226)
    private val power by lazy { getSystemService(PowerManager::class.java) }
    private val thermal =
        PowerManager.OnThermalStatusChangedListener { level ->
            if (runtime.tier.ordinal != level.coerceIn(0, 6)) {
                runtime.load(level, "thermal")
                if (hasWindowFocus()) render()
            }
        }

    private fun dp(n: Int) = (n * resources.displayMetrics.density).toInt()

    private fun tile(i: Int) = if (i < 27) "${i%9+1}${suits[i/9]}" else "东南西北中发白"[i - 27].toString()

    private fun human(s: String): String {
        val parts = s.trim().split(" ")
        // In MCR, a call includes the required follow-up discard.
        if (
            profile == 0 &&
                ((parts.first() == "CHI" && parts.size == 3) ||
                    (parts.first() == "PENG" && parts.size == 2))
        ) {
            val meld = if (parts.first() == "CHI") "吃中张 " + human(parts[1]) else "碰"
            return meld + " 后打 " + human(parts.last())
        }
        return parts.joinToString(" ") {
            val n = codes.indexOf(it)
            if (n >= 0) tile(n) else words[it] ?: it
        }
    }

    private fun label(s: String, size: Int = 15, bold: Boolean = false): TextView =
        TextView(this).apply {
            text = s
            textSize = size.toFloat()
            setTextColor(if (bold) green else ink)
            if (bold) typeface = Typeface.DEFAULT_BOLD
            setPadding(dp(4), dp(6), dp(4), dp(6))
            setLineSpacing(dp(3).toFloat(), 1f)
            root.addView(this)
        }

    private fun row() = LinearLayout(this).also { root.addView(it) }

    private fun button(
        s: String,
        parent: LinearLayout = root,
        active: Boolean = false,
        click: () -> Unit,
    ) {
        val b =
            Button(this).apply {
                text = s
                isAllCaps = false
                textSize = if (parent == root) 16f else 14f
                setTextColor(if (active) Color.WHITE else green)
                background =
                    GradientDrawable().apply {
                        cornerRadius = dp(10).toFloat()
                        setColor(if (active) green else light)
                    }
                minWidth = 0
                minimumWidth = 0
                setPadding(dp(2), dp(6), dp(2), dp(6))
                setOnClickListener { click() }
            }
        val lp =
            if (parent == root) LinearLayout.LayoutParams(-1, -2)
            else LinearLayout.LayoutParams(0, -2, 1f)
        lp.setMargins(dp(2), dp(3), dp(2), dp(3))
        parent.addView(b, lp)
    }

    private fun grid(items: List<String>, cols: Int, select: (Int) -> Unit) {
        var line = row()
        items.forEachIndexed { i, s ->
            if (i > 0 && i % cols == 0) line = row()
            button(s, line) { select(i) }
        }
    }

    private fun toast(s: String) = Toast.makeText(this, s, Toast.LENGTH_SHORT).show()

    private fun message(title: String, s: String) {
        dialog =
            AlertDialog.Builder(this)
                .setTitle(title)
                .setMessage(s)
                .setPositiveButton("知道了", null)
                .show()
    }

    @Suppress("DEPRECATION")
    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        window.statusBarColor = green
        window.decorView.setOnApplyWindowInsetsListener { view, insets ->
            if (android.os.Build.VERSION.SDK_INT >= 35) {
                val bars = insets.getInsets(android.view.WindowInsets.Type.systemBars())
                view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            }
            view.onApplyWindowInsets(insets)
        }
        window.addFlags(android.view.WindowManager.LayoutParams.FLAG_SECURE)
        if (state != null) {
            profile = state.getInt("profile")
            changshaV2 = state.getBoolean("changshaV2", false)
            screen = state.getString("screen") ?: "home"
            entries.addAll(state.getIntegerArrayList("entries") ?: emptyList())
            recommendations.addAll(state.getStringArrayList("choices") ?: emptyList())
            moves.addAll(state.getStringArrayList("moves") ?: emptyList())
            seed = state.getInt("seed")
            index = state.getInt("index")
            missing = state.getInt("missing")
            policy = state.getInt("policy")
            publicMode = state.getBoolean("public")
        }
    }

    override fun onSaveInstanceState(state: Bundle) {
        super.onSaveInstanceState(state)
        state.putInt("profile", profile)
        state.putBoolean("changshaV2", changshaV2)
        state.putString("screen", screen)
        state.putIntegerArrayList("entries", ArrayList(entries))
        state.putStringArrayList("moves", ArrayList(moves))
        state.putStringArrayList("choices", ArrayList(recommendations))
        state.putInt("seed", seed)
        state.putInt("index", index)
        state.putInt("missing", missing)
        state.putInt("policy", policy)
        state.putBoolean("public", publicMode)
    }

    override fun onStart() {
        super.onStart()
        runtime.load(power.currentThermalStatus, "resume")
        render()
        power.addThermalStatusListener(thermal)
    }

    override fun onStop() {
        power.removeThermalStatusListener(thermal)
        dialog?.dismiss()
        runtime.invalidate()
        root.removeAllViews()
        super.onStop()
    }

    override fun onDestroy() {
        runtime.close()
        super.onDestroy()
    }

    @Deprecated("API 31 back callback")
    override fun onBackPressed() {
        if (screen == "home") finishAndRemoveTask() else go("home")
    }

    private fun go(next: String) {
        screen = next
        render()
    }

    private fun render() {
        dialog?.dismiss()
        runtime.invalidate()
        version++
        val scroll = ScrollView(this)
        scroll.setBackgroundColor(paper)
        root = LinearLayout(this)
        root.orientation = LinearLayout.VERTICAL
        root.setPadding(dp(14), dp(18), dp(14), dp(24))
        scroll.addView(root)
        setContentView(scroll)
        if (screen == "home") home()
        else {
            val nav = row()
            button("‹  练习首页", nav) { go("home") }
            button(names[profile] + " · " + rule.substringAfter("-"), nav) { rulesInfo() }
            if (runtime.tier != Tier.FULL) label("热负载 · " + runtime.tier.label)
            if (screen == "hand") hand() else game()
        }
    }

    private fun rulesInfo() {
        message(
            "练习桌规",
            if (profile == 0) "无花，东圈东家，8 番起和。各席独立牌墙，和牌优先，取最近一家。吃碰时须同时指定弃牌。"
            else if (rule == "cs-v2") assets.open("cs-v2.txt").bufferedReader().use { it.readText() }
            else
                assets
                    .open("rules.txt")
                    .bufferedReader()
                    .use { it.readText() }
                    .substringAfter("共用万筒条")
                    .let { "共用万筒条" + it },
        )
    }

    private fun home() {
        label("明局   /   离线练习", 15, true)
        label("这手牌，你会怎么打？", 25, true)
        label("先选桌规，再从一手牌或一整盘开始。")
        val line = row()
        names.forEachIndexed { i, s ->
            button(s, line, i == profile) {
                if (i != profile) {
                    profile = i
                    changshaV2 = false
                    entries.clear()
                    resetMoves()
                    policy = if (i == 0) 2 else 1
                    publicMode = false
                    render()
                }
            }
        }
        if (profile == 1) {
            val modes = row()
            for ((useV2, title) in listOf(false to "长沙 v1", true to "长沙 v2 · CS2")) {
                button(title, modes, changshaV2 == useV2) {
                    if (changshaV2 != useV2) {
                        fun switchRule() {
                            changshaV2 = useV2
                            policy = if (useV2) 902 else 1
                            entries.clear()
                            resetMoves()
                            publicMode = false
                            render()
                        }
                        if (moves.isEmpty() && entries.isEmpty()) switchRule()
                        else dialog = AlertDialog.Builder(this)
                            .setMessage("切换桌规将清除本盘记录和已录手牌。")
                            .setNegativeButton("保留本盘", null)
                            .setPositiveButton("切换桌规") { _, _ -> switchRule() }
                            .show()
                    }
                }
            }
        }
        label(if (rule == "cs-v2") "五种起手胡 · 双张开杠 · 通炮 · 海底漫游"
              else listOf("8 番起和 · 每席独立牌墙", "二五八将 · 起手胡 · 扎两鸟", "换三张 · 定缺 · 和后离场")[profile])
        button("单手练习    ›", active = true) { go("hand") }
        button("新开一盘  ·  对战三名 AI") { newGame() }
        if (moves.isNotEmpty()) {
            button("接续本盘") { go("game") }
            button("逐步复盘  ·  ${moves.size} 次选择") {
                index = 0
                go("review")
            }
            button("删除本盘记录") {
                resetMoves()
                seed = 0
                render()
            }
        }
        button("查看桌规与计分") { rulesInfo() }
        label("仅供无赌注练习。牌局只保留在当前任务，切换玩法或新开一盘会清除原盘。", 13)
        if (profile == 0) {
            if (model.path.isEmpty())
                button("导入本地国标模型 · 可选") {
                    startActivityForResult(
                        Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                            type = "*/*"
                            addCategory(Intent.CATEGORY_OPENABLE)
                        },
                        5,
                    )
                }
            else
                button("移除国标 B5 模型") {
                    if (model.remove()) {
                        policy = 2
                        render()
                    }
                }
        }
        button("清除并退出") { finishAndRemoveTask() }
    }

    private fun hand() {
        val mine = entries.filter { it < 34 }
        val seen = entries.filter { it >= 34 }.map { it - 34 }
        label("单手练习", 22, true)
        label("门清 13 张查听，14 张先选弃牌。最后录入摸牌，公开牌只计一次。", 14)
        val edit = row()
        button("手牌 ${mine.size}/14", edit, !publicMode) {
            publicMode = false
            render()
        }
        button("公开 ${seen.size}", edit, publicMode) {
            publicMode = true
            render()
        }
        button("撤销", edit) {
            entries.removeLastOrNull()
            render()
        }
        button("清空", edit) {
            entries.clear()
            render()
        }
        if (profile == 2) {
            val r = row()
            suits.forEachIndexed { i, s ->
                button("缺$s", r, i == missing) {
                    missing = i
                    render()
                }
            }
        }
        label(mine.sorted().joinToString(" ") { tile(it) }.ifEmpty { "点下方牌面录入，或载入示例。" }, 18, true)
        if (seen.isNotEmpty()) label("公开   " + seen.joinToString(" ") { tile(it) }, 14)
        if (mine.size >= 13) {
            if (mine.size == 13) button("查看听牌", active = true) { explain(-1) }
            else {
                label("先选一张要打的牌", 15, true)
                val options =
                    mine.distinct().sorted().filter {
                        profile != 2 || mine.none { it / 9 == missing } || it / 9 == missing
                    }
                grid(options.map { tile(it) }, 5) { explain(options[it]) }
            }
        }
        if (mine.size < 14 || publicMode) {
            grid((0 until if (profile == 0) 34 else 27).map { tile(it) }, 6) { i ->
                if (mine.count { it == i } + seen.count { it == i } >= 4) {
                    message(
                        "不能加入第 5 张" + tile(i),
                        "手牌第 " +
                            mine.indices.filter { mine[it] == i }.map { it + 1 } +
                            " 位，公开第 " +
                            seen.indices.filter { seen[it] == i }.map { it + 1 } +
                            " 位。请撤销或点下方纠错。",
                    )
                } else {
                    entries.add(i + if (publicMode) 34 else 0)
                    render()
                }
            }
        }
        val tools = row()
        button("载入示例", tools) {
            entries.clear()
            publicMode = false
            missing = 2
            entries.addAll(
                if (profile == 0) listOf(0, 1, 2, 3, 4, 5, 13, 13, 15, 16, 17, 21, 22, 27)
                else listOf(0, 1, 2, 3, 4, 5, 10, 11, 12, 15, 16, 17, 13, 0)
            )
            render()
        }
        if (entries.isNotEmpty())
            button("纠错 · 移除一张", tools) {
                val opts = entries.map { (if (it >= 34) "公开 " else "手牌 ") + tile(it % 34) }
                AlertDialog.Builder(this)
                    .setItems(opts.toTypedArray()) { _, i ->
                        entries.removeAt(i)
                        render()
                    }
                    .show()
            }
        if (mine.size >= 13 && runtime.tier == Tier.FULL) analyze(null)
    }

    private fun explain(pick: Int) = analyze(pick)

    private fun analyze(pick: Int?) {
        val mine = entries.filter { it < 34 }
        val phase = if (mine.size == 13) "draw" else "discard"
        val suffix = listOf("- 0", "-", "wpb"[missing].toString())[profile]
        val body =
            "hand " +
                mine.joinToString(" ") { tiles[it] } +
                "\n" +
                entries
                    .filter { it >= 34 }
                    .mapIndexed { i, t -> "${i+1} 1 out " + tiles[t - 34] }
                    .joinToString("\n")
        val header = "1 $version 1 0 $phase"
        val req = "$rule $header $suffix\n$body"
        runtime.run(
            req,
            prepare = pick == null,
            work = { Brain.analyze(req) + "|" + Brain.analyze("basic-v1 $header -\n$body") },
        ) { result ->
            if (result == "TIMEOUT" || result == "ERROR") {
                toast("计算已暂停，请重试")
                return@run
            }
            val (actual, shape) = result.split("|")
            if (actual.startsWith("error")) {
                message("请检查录入", actual)
                return@run
            }
            if (actual.startsWith("win")) {
                message("已和牌", "当前桌规下已满足和牌条件。")
                return@run
            }
            val selected = if (pick == null || pick < 0) "draw" else tiles[pick]
            val waits = actual.lines().drop(1)
            val legal = waits.map { it.substringBefore(" ") }
            fun name(s: String) = tiles.indexOf(s).let { if (it < 0) "摸牌" else tile(it) }
            fun describe(s: String): String {
                val lines = waits.filter { it.substringBefore(" ") == s }
                if (profile != 0)
                    return lines
                        .firstOrNull()
                        ?.split(" ")
                        ?.drop(1)
                        ?.joinToString("、") {
                            name(it.substringBefore("=")) + " ×" + it.substringAfter("=")
                        }
                        .orEmpty()
                return lines
                    .mapNotNull {
                        val a = it.split(" ")
                        val ok = a.last().takeLast(2)
                        if (ok == "NN") null
                        else
                            name(a[1]) +
                                " ×" +
                                a[2].substringAfter("=") +
                                when (ok) {
                                    "NY" -> " 仅自摸"
                                    "YN" -> " 仅点和"
                                    else -> " 点和或自摸"
                                }
                    }
                    .joinToString("、")
            }
            val improvements =
                shape
                    .lineSequence()
                    .firstOrNull { line ->
                        line.removePrefix("best ").removePrefix("also ").substringBefore(" ") ==
                            selected
                    }
                    ?.substringAfter(" unseen=", "")
                    ?.split(" ")
                    ?.drop(1)
                    ?.joinToString("、") {
                        name(it.substringBefore("=")) + " ×" + it.substringAfter("=")
                    }
                    .orEmpty()
            val rows =
                shape
                    .trim()
                    .lines()
                    .filter { it != "win" }
                    .map {
                        val a = it.removePrefix("best ").removePrefix("also ").split(" ")
                        a[0] to
                            ("常规形向听 " +
                                a[1].substringAfter("=") +
                                "，改良未见 " +
                                a[2].substringAfter("="))
                    }
                    .filter { profile == 0 || it.first in legal }
            val all =
                (rows.map { it.first } + mine.distinct().map { tiles[it] }).distinct().filter {
                    if (phase == "draw") it == "draw" else profile == 0 || it in legal
                }
            val leading = rows.firstOrNull()?.second
            val tied = rows.filter { it.second == leading }.map { name(it.first) }
            val reference =
                if (phase == "discard" && tied.isNotEmpty())
                    "常规牌效优先 · " + tied.joinToString("、") + "\n"
                else ""
            val text =
                all.sortedBy { it != selected }
                    .joinToString("\n\n") { s ->
                        (if (s == selected) "你的选择  " else "") +
                            name(s) +
                            "   " +
                            (rows.toMap()[s] ?: "") +
                            "\n可和 · " +
                            describe(s).ifEmpty { "暂无未见听口" }
                    }
            message(
                "听牌与替代选择",
                "未见张数包含他人暗牌。常规形只比较牌形，实际听口按本桌规则。\n${reference}所选常规形改良 · ${improvements.ifEmpty{"暂无"}}\n\n$text",
            )
        }
    }

    private fun newGame() {
        seed = Random.nextInt(1, Int.MAX_VALUE)
        resetMoves()
        go("game")
    }

    private fun game() {
        val replay = screen == "review"
        val offset = if (replay) index else moves.size
        val actual = runtime.tier.policy(rule, policy)
        val versionName =
            if (actual == 902) "CS2"
            else if (actual == 11) "攻守试验版"
            else if (actual == 10) "增强试验版"
            else if (profile == 0) "B$actual"
            else (if (profile == 1) "CS" else "SC") + (if (actual == 1) " 基础" else " 共享 B2")
        val heading = label(
            if (replay) "复盘   ${index+1} / ${moves.size}" else "东家   ·   第 ${offset+1} 次选择",
            21,
            true,
        )
        val modelPath = if (actual == 5) model.path else ""
        val menu = row()
        button("策略  $versionName", menu) {
            val list =
                if (profile == 0)
                    listOf(
                        1 to "B1 牌形连接",
                        2 to "B2 向听进张",
                        3 to "B3 两步进攻",
                        4 to "B4 攻守",
                        7 to "概率抽样",
                        11 to "攻守试验版 · 结合牌河与副露",
                        10 to "增强试验版 · 番型与听口",
                    ) + (if (model.path.isNotEmpty()) listOf(5 to "B5 单模型 · 研究") else emptyList())
                else (if (rule == "cs-v2") listOf(902 to "CS2") else emptyList()) + listOf(
                    1 to (if (rule == "cs-v2") "本地基础" else "本地独立 v1"),
                    2 to "共享牌形 B2",
                    11 to "攻守试验版 · 结合牌河与副露",
                    10 to if (profile == 1) "增强试验版 · 保将与吃碰" else "增强试验版 · 换牌与杠分",
                )
            AlertDialog.Builder(this)
                .setItems(list.map { it.second }.toTypedArray()) { _, which ->
                    policy = list[which].first
                    render()
                }
                .show()
        }
        if (replay) {
            if (index > 0)
                button("上一步", menu) {
                    index--
                    render()
                }
            if (index < moves.lastIndex)
                button("下一步", menu) {
                    index++
                    render()
                }
        }
        val status = label("正在还原玩家视角…")
        val prefix = "$rule $seed $actual\n" + moves.take(offset).joinToString("\n")
        fun fetch(deep: Boolean) {
            runtime.run(
                prefix,
                deep,
                work = { Brain.practice(prefix, modelPath, (it - 15).coerceAtLeast(1)) },
            ) { result ->
                if (result == "ERROR" || result == "TIMEOUT") {
                    status.text = "本次建议已暂停。可重试或切换轻量策略。"
                    button("重新分析 · 最长 3 秒") {
                        renderDeep = true
                        render()
                    }
                    return@run
                }
                val a = result.split("|")
                val history = a[5].split(";").filter { it.isNotBlank() }.map { human(it) }
                if (a[0] == "END") {
                    heading.text = "东家   ·   已结算 · 共 ${moves.size} 步"
                    status.text = "本盘结算   ·   东 南 西 北"
                    label(a[6], 23, true)
                    if (profile == 0) {
                        val end = a[7].split(" ")
                        label(
                            if (end[0] == "HUANG") "荒牌"
                            else "东南西北"[end[1].toInt()] + "家和牌 · " + end[2] + " 番"
                        )
                    } else label(a[7].split(";").joinToString("\n") { human(it) })
                    if (moves.isNotEmpty())
                        button("逐步复盘", active = true) {
                            index = 0
                            go("review")
                        }
                    button("再来一盘") { newGame() }
                } else {
                    status.text =
                        when (a[0]) {
                            "SWAP" -> "选同一花色三张，交给下家"
                            "LACK" -> "选择定缺，四家同时公开"
                            "START" -> "可亮起手胡，亮牌后继续"
                            "SEA" -> "海底漫游 · 是否要最后一张牌？"
                            "BLOOM" -> "开杠双张 · 可自摸"
                            "CANNON" -> "开杠双张 · 可和杠上炮"
                            "DRAW",
                            "DISCARD" -> "请选择动作"
                            else -> "回应 " + history.lastOrNull()
                        }
                    label(human(a[1]), 19, true)
                    if (a[6].isNotBlank())
                        label("副露  " + a[6].split(";").joinToString(" ") { human(it) })
                    if (history.isNotEmpty()) label(history.takeLast(4).joinToString("   "), 14)
                    val opts = a[2].split(";").filter { it.isNotBlank() }
                    fun reason(s: String) =
                        s.replace("shape=", "结构向听 ")
                            .replace("live=", " 改良未见 ")
                            .replace("links=", " 连接分 ")
                            .replace("fan=", "番数 ")
                            .replace("cs-eye=", "保将评分 ")
                            .replace("sc-clear=", "清缺评分 ")
                            .replace("triplet", "组成刻子")
                            .replace("closed", "保留门清路线")
                            .replace("replacement", "杠后补摸")
                            .replace("short-suit", "优先清理较少的花色")
                            .replace("rule", "按本桌规则")
                            .replace("only", "唯一合法动作")
                            .replace("draws=", "试摸次数 ")
                            .replace("riskCost=", "风险代价 ")
                    if (replay) {
                        label("原选  " + human(moves[index]) + "    参考  " + human(a[3]), 16, true)
                        val original = recommendations.getOrNull(index)?.split("|")
                        if (original != null)
                            label(
                                "当时 " +
                                    original[0] +
                                    "  " +
                                    human(original[1]) +
                                    " · " +
                                    reason(original[2]),
                                14,
                            )
                        val next =
                            (index + 1..moves.lastIndex).firstOrNull { j ->
                                recommendations.getOrNull(j)?.split("|")?.get(1) != moves[j]
                            }
                        if (next != null)
                            button("跳至下个分歧 · 第 ${next+1} 步") {
                                index = next
                                render()
                            }
                        label(reason(a[4]) + "\n不同选择不代表失分。点选其他动作可试走一步。", 14)
                    }
                    if (!replay)
                        button("查看参考与依据") {
                            message(human(a[3]), reason(a[4]) + "\n仅比较当前策略，不代表胜率。")
                        }
                    grid(
                        opts.map { human(it) },
                        when {
                            opts.any { it.length >= 10 } -> 2
                            opts.any { it.length > 7 } -> 3
                            else -> 4
                        },
                    ) { i ->
                        val move = opts[i]
                        if (replay) {
                            val branch = prefix.trimEnd() + "\n" + move
                            runtime.run(
                                branch,
                                true,
                                work = {
                                    Brain.practice(branch, modelPath, (it - 15).coerceAtLeast(1))
                                },
                            ) { value ->
                                val b = value.split("|")
                                message(
                                    "试走 " + human(move),
                                    when {
                                        b.size < 7 -> "推演已暂停"
                                        b[0] == "END" -> "结算 " + b[6]
                                        else -> "下次选择时的手牌\n" + human(b[1]) + "\n参考 " + human(b[3])
                                    } + "\n原盘保持不变",
                                )
                            }
                        } else {
                            recommendations.add(versionName + "|" + a[3] + "|" + a[4])
                            moves.add(move)
                            render()
                        }
                    }
                }
                if (history.isNotEmpty())
                    button("查看公开记录") {
                        message("0 东  ·  1 南  ·  2 西  ·  3 北", history.joinToString("\n"))
                    }
                if (moves.isNotEmpty() && !replay)
                    button("撤销上次选择") {
                        moves.removeAt(moves.lastIndex)
                        recommendations.removeLastOrNull()
                        render()
                    }
            }
        }
        fetch(renderDeep || replay)
        renderDeep = false
    }

    private var renderDeep = false
}
