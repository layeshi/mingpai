# B15 训练进度

以 [目标](../../brain/evidence/b15/plan.md)、[训练日志](../../brain/evidence/b15/README.md) 为准。仍在开发，未用独立验收墙。B13、B14 及默认提示保留，完成后将验收过的参数接入竞技场，注意工作区有并行开发的语音、虚拟牌桌等改动。未授权推送或部署。

- 各次生成或对战至多 8 个进程、3600 秒、零额外费用，根目录 .venv/bin/python。训练命令使用 brain/lab/train_balance.py、fit_risk.py、fit_pairs.py、fit_dual.py、cs_dual.py、cs_linear.py、fit_history.py、train_exchange.py、fit_plans.py。CMake 产物在 build/b15、build/b15v2。资料在 brain/evidence/b15/，实验临时原始文件在 build/b15。导出权重以浮点常量装入 C++，从归档逐个核对。删除本次生成的临时 raw 前先核对 samples.json 中逐文件摘要。
- 截至开发第 6 组，四川有接近的组合，无全部达标的候选。第五组的第 1 个候选在另取的诊断集得到 0.9370、69.06%、34.50%、25.25%。长沙第一轮仍差，重点改进碰碰胡和清一色机会。每组 .json 的 items 是参数，rows 是成绩。用相同牌墙对照，绝不跨组拼各项最好值。
- 各次开发实验经 brain/lab/screen_balance.py 启动，固定使用 build/b15/regional_score，运行中不要覆盖对应程序。四川开发墙已用到 180124095，长沙已预留到 181042047，下一批可从 180130000、181050000 开始。训练已分配到 112351999，另取 113000000 起。独立验收使用 brain/lab/verify_balance.py，按计划先冻结，至少 5 万新墙、同墙四座、三名基础对手为主，另测混合与 B13。用新 seed 时注意 regional_score 的上限已扩展至 10 亿。完成后从原始表复算、回归测试、核对隐藏信息、默认值及竞技场。
- build/b15 下有可重复执行的各次筛选脚本和日志。下一组四川开局对照由 sc7.py 产生 pairs7.json。随后长沙路线模型由 fit_plans.py 训练，build/b15/apply_plans.py 只运行一次，将该网络接入 B15 的开发接口，再使用 cs2.py 产生 cs2.json。保留失败组合。未达到联合目标时继续训练。

## 后续实验
- 4,096 墙四川开局对照已归档在 brain/evidence/b15/swap/pairs7.json。第七候选 0.98138 分、69.82% 和牌、33.51% 放铳、25.09% 高分，未达标。换三张和定缺网络均已接入。长沙 35.2 万盘手牌机会网络也已接入，已运行 build/b15/apply_plans.py，不能重复执行。开发筛选看 build/b15/cs2.json。
- 正在进行四川 113010000 起 24 万盘分歧局面再训练，见 build/b15/focus.log、build/b15/focus/。完成后自动复制 focusDual.inc，核对 b15.cpp 文件摘要未变后才应用 build/b15/b15-focus.cpp 并编译 build/b15/regional_score，随后自动运行 build/b15/sc8.py 同墙对照，结果看 build/b15/build9.log、pairs8.log、pairs8.json。在此之前不要改动 brain/src/b15.cpp 或重建当前在用二进制。对应生成任务和等候后续编译、评测的任务分别为 71647 与 66125，先核实实际进程、日志与会话，勿重复启动。完成后将模型目录 JSON 和开发成绩归档到 brain/evidence/b15/focus，核对权重。后续四川开发从 180140000 起，长沙从 181050000 起，训练从 114000000 起。
- 当前仅 regional_score 对战程序支持 balance 参数入口。正式通过前不替换默认值。新模型最终需固化配置、接入桌面竞技场并检查 CTest、扩展回放和验证记录。B15 新增的玩家视角单测 build/b15v2/balance_test 已通过，未做全量验收。程序仍在变动，联动的规则裁判只添加玩家可见记录，不得改动结算和对手。前面运行单元测试期间与 8 个对战进程短暂重叠，后续实验按队列运行。

## 当前进度（10:59，取代上面的进程和种子安排）

- 四川 focus、加大对手网络、分歧线性修正、局面交叉熵训练、残局评测均已完成。详见 brain/evidence/b15/README.md、trade/pairs10.json、trade/pairs11.json。最近四川第 11 组第 7 个候选每盘 0.87793，相对 B14 +17.36%，和牌率 68.54%，放铳率 32.0496%，高分和牌率 25.23%，绝对得分与放铳率仍未通过。长沙 B13/B14 后续网络已完成，cs4 曾超时，后用相同配置重跑完整归档。第 3 个候选 1.22770 分，38.51%、10.19%、7.99%，缺净分和高分。未使用独立验收墙。
- 运行中的队列按顺序执行，勿重复启动。会话 59289 使用 caffeinate -i 防止本机自动闲置，已从 build/b15/continue_roll.sh 进入长沙 16 万盘双分支，build/b15v2/roll_cs 8 进程，115000000 起。检查当前 ps、build/b15/roll/ 的 raw 数量（共 320 份）、build/b15/roll.log 与 train_roll_cs.py。结束后自动将 csRoll.inc 放入 brain/src/。会话 45958 等待它，自动运行 build/b15/connect_roll.py 将已准备的 build/b15/roll-infer.txt 接入 brain/src/b15.cpp，重建 build/b15/regional_score 后开始 181100000 起的 screen_roll.py，日志 build/b15/build12.log、cs5.log。会话 49470 监控 cs5.json 所有七项完成后自动使用已有 build/b15v3/regional_score 在 180200000 起 1 万副四川开发墙上运行 screen_safety.py，见 build/b15/trial12.log、pairs12.json。检测到失败直接看日志，超时保留原始记录。评测时勿覆盖在用的对应程序。不要因为会话暂时无输出重启。合计需十几分钟以上。
- 结果需复制到 brain/evidence/b15/{roll,trade} 归档，roll 包括 roll.json、samples.json、plan.json、cs5.json；trade 新增 pairs12.json。重跑 .venv/bin/python brain/lab/audit_b15.py 核对全部权重（已核对前 21 个导出，预留了 csRoll）。此前 raw 除 build/b15/{focus,csdual,dual,teacher,roll} 都已核对归档摘要后清理。11 组前后使用的开发成绩不能替代验收。下一轮新墙建议四川 180220000 起，长沙 181120000 起，训练 116000000 起。
- 当前最新层是 C++ regional_score balance 24 项开发参数。待通过后按验收的两地真实参数接入竞技场，不改预设和 B11 提示。完整 CTest、测试脚本、主验证加混合强对手与证明重放仍需完成。上一轮改动测试增加了只读本家既有放铳支付字段核对，仍需重建测试。请持续保留 main 里其它正在开发的虚拟桌面、报牌等无关内容。

## 11:30 的实测和安排（取代前述进程）
- 已完成 16 万盘长沙动作再训练、两地第一轮整盘权重训练、入围复测、长沙手牌快速估计和 20 万盘余牌估计、四川模拟换牌复测。所有成绩在 brain/evidence/b15/README.md。前 25 个导出模型已经核对。未动验收墙，未达到目标。
- build/b15/after_second.sh 顺序运行 build/b15combo/regional_score 的组合复测（combined）和清缺复测（clearing），会话 47091。build/b15/iterate.sh 只等 clearing/reference.json 完成后再启动 117000000 起的 16 万盘四川训练，使用 build/b15policy/policy_pairs。检查进程与结果后再做后续实验，不要重复启动。训练中止开关 build/b15/stop。留出最后 8,000 墙核对误差。不要覆盖正在使用的二进制。下一批另取 118000000 起训练，四川 180340000 起开发，长沙 181240000 起开发。验收仍按原定目标及范围。

## 11:38 的状态
- 四川新教师分支 16 万墙、长沙组合、清缺对照均已结束并归档。brain/evidence/b15/teacher-screens.json 是 3 批完全相同参数的四川开发结果合并，共 90,112 盘。每盘 0.89868，相对 B14 +11.19%、和牌 69.10%、放铳 32.23%、高分和牌 25.62%。新训练的策略模型在 postpolicy 中可降低放铳至 30.94%，但高分回落到 23.72%。已复核 26 份导出。未冻结、未验收。
- 会话 57385 用 build/b15risk/regional_score 训练长沙 tune-fast 共 10 代和 finalists-fast，已完成前面四川 postpolicy 的阶段。build/b15/after_fast.sh 等待 brain/evidence/b15/finalists-fast/reference.json 后逐盘重算，随后用 build/b15policy/regional_score 训练四川 tune-policy 与 finalists-policy，留存所有结果。每次续接检查 ps 和日志，不要重复启动。所有最新组合会在比较阶段保留原始逐盘压缩表。
- 新开发范围下一批四川从 180410000 起、长沙从 181280000 起。训练从 118000000 起。原计划墙号和验收阈值不变，等达标才接入。

## 11:44 的状态
- 长沙 10 代训练与 4,096 墙复测结束，最高 1.1434 相对 B14 +3.09%，仍未通过。开发复核看 brain/evidence/b15/finalists-fast/recheck.json。新训练的两个偏好模型已接入、重新导出核对 28 份权重。新增 build/b15check 全量编译通过。
- 7559 正在用 build/b15policy/regional_score 运行四川 8 代训练（tune-policy）和 12,288 墙复测（finalists-policy）。55370 为 build/b15/run_direct.sh，只等前者的 brain/evidence/b15/finalists-policy/recheck.json，自动运行 build/b15check 的 CTest 与额外 regional_training 回放，再测两个偏好模型各六套权重，对照组为四川 180410000 起 8192 墙和长沙 181280000 起 3072 墙。各自的日志、检查结果在 build/b15/{check_all,check_region,direct-sc,direct-cs,recheck-direct-sc,recheck-direct-cs}.log，归档在 brain/evidence/b15/。接续先查进程与文件，不重复执行。新开发从四川 180430000、长沙 181290000 起。新训练从 118000000 起。未进行独立验收，默认版本未更改。

## 11:54 的进度
- 四川进攻权重、直接排序、开局和攻守补偿复测结束。长沙直接排序复测结束。brain/evidence/b15/README.md 顶部是逐批复算概览，同一配置合并后的四川得分增益 13.68%，放铳 32.40%、高分 24.76%，未达标。两地新排序模型共 28 份参数审计通过。build/b15check 的 CTest 19 项和另附竞技场的旧版本回放 10 项通过。早先新测试把补摸的牌也改动，已修正测试牌墙，保留初次失败和修正后成功的日志在 parity/。没有改变裁判。
- 会话 72970 由 build/b15/after_margin.sh 启动，build/b15experts/cs_experts 在 118000000 起生成长沙 12 万训练墙，每份 500，检查 build/b15/experts.log 及 build/b15/experts/ 下 240 份 .raw 的进度。会话 88708 等归档的 experts/samples.json，随后运行 build/b15/fit_and_screen_experts.sh，自动拟合、注入、检查导出 29 份、编译同目录 regional_score 和 4,096 墙复测。请先查看当前进程、日志与文件，不要重复启动。build/b15/install_experts.py 为一次性接入脚本，用精确的源码匹配，安装结束之前不要改 b15.cpp，勿覆盖在用二进制。若失败保留档案并处理。118000000 训练后的新样本从 119000000 起，开发四川 180470000 起、长沙 181310000 起，仍未冻结或使用独立验收。临时原始文件清理前须确认有归档的同样哈希，没有其他任务仍需使用。

## 12 月 24 日中午的状态
- 72970 已完成，12 万墙 151,756 对训练动作、10,915 对留出。88708 已安装 csExperts 和 b15_expert_rank.hpp，已审计 29 份权重，正使用 build/b15experts/regional_score 运行 181290000 起 4,096 墙的 cs-expert-test。脚本结束后自动归档。
- 附加训练已完成四川 scLimits 六组参数，保存在 brain/evidence/b15/limits/，会话 45053 等前一项复测有 recheck.json 后由 build/b15/after_experts.sh 调用 build/b15/connect_limits.py，接入模型并审计 30 个导出。接着在 build/b15suite 全量编译，180470000 起 12,288 墙对照并复跑 CTest。不要在接入前修改 b15.cpp，脚本依赖准确的字符串。检查 build/b15/{cs-expert-test,recheck-experts,audit30,build20,test-limits,recheck-limits,all-third}.log 和实时进程，不重复启动。新开发墙四川 180490000 起、长沙 181310000 起、训练从 119000000 起。验收尚未进行，不能宣称达标。

## 12:04 的进度（取代上述运行中信息）
- 两组均已归档，29 和 30 份导出已核对。build/b15suite 完成全量编译与 CTest 19 项，加入组合实验前均通过。四川直接排序在三组相同配置 131,072 盘中提升 13.53%，和牌 68.98%、放铳 32.46%、高分 24.69%，仍差净分与放铳、大牌。长沙新攻守选择得分最高的配置同批 +4.60%，1.20447，离目标更远。见 brain/evidence/b15/README.md。未使用独立验收，未接入竞技场或改变默认值。
- 当前正在运行会话 94068，脚本 build/b15/train_blends.sh，使用 build/b15blend/regional_score，不要覆盖这个二进制。已通过四川组合原权重与原策略逐盘一致性诊断；按顺序运行四川 10 代、16384 墙与 B13/B14 复测，长沙 8 代、6144 墙复测。自动将每组归档并复查全部门槛。检查 ps，build/b15/{blend-sc,blend-test-sc,recheck-blend-sc,blend-cs,blend-test-cs,recheck-blend-cs}.log；停止开关仍为 build/b15/stop。后续新开发墙从四川 180560000 起，长沙 181350000 起，训练从 119000000 起。通过完整开发指标再按 plan.md 预先冻结验收。一直未动独立验收，监控与最新状态以实际进程为准。当前加入组合后还要额外全量回归。

## 12:08
- 四川 10 代组合和每组 65,536 盘复测已完成，见 brain/evidence/b15/blend-test-sc/recheck.json，第 2 个候选三项率和防守通过，净分 0.89607，增益 10.33%。第 4 个仍差放铳与净分。会话 94068 现已进入长沙 8 代和 6,144 墙复测，实际检查 build/b15/blend-cs.log、blend-test-cs.log 等。会话 55160 编译 build/b15checkblend 完成后等待前述长沙复测归档再复跑全套 CTest（日志 check_blend_all.log）。此二进制对应增加四川残局对照之前的版本。build/b15/settle.sh 等全套 CTest 完成再用 build/b15settle/regional_score 运行四川末段对照，已分配 180560000 起。下一批四川从 180580000 起，长沙 181350000 起，训练从 119000000 起。无独立验收记录。

## 12:20 的进程和记录
- 两地组合、四川残局、四川下家换牌试验均已完成，见 brain/evidence/b15/README.md 顶部。对 blend-test-sc 第 4 个候选、settle-sc 第 6 个和 gift-test 第 0 个候选，核对 24 个参数完全相同，三个开发批次合并 131,072 盘，净分 0.90948，相对提升 14.31%，和牌 68.41%、放铳 32.17%、高分 25.08%，放铳支出 0.51605。未达到净分、相对提升和放铳阈值。长沙 40,960 盘的已复测同一配置见 expert-two.json，相对 +6.95%。31 份权重已核对。build/b15checkblend 的全量测试 19 项通过，此为新换牌与时序前的版本。
- 17617 使用 build/b15temporal/cs_temporal 生成 120000000 起 160,000 墙训练样本，并拟合 6 组估值，build/b15/temporal 目录 320 份 raw，日志 build/b15/temporal.log。73411 等待归档后按 build/b15/review_temporal.sh 执行。build/b15/connect_temporal.py 只安装一次（完成前不要改动 brain/src/b15_expert_rank.hpp），自动核对 32 份、编译、测试与复查，日志 build/b15/{audit32,build27,temporal-test,recheck-temporal}.log。build/b15/condition.sh 等待时序复测后用 build/b15condition/regional_score 自动运行四川按局面调整风险训练 12 代、测试 16,384 墙并复算，日志 build/b15/{condition,condition-test,recheck-condition}.log。三项按序实施，先检查进程和实况，勿覆盖在用程序，勿重复启动。新开发从 180680000（四川）、181370000（长沙）起，新训练从 121000000 起。尚未使用独立验收。接入后须全量测试。

## 12:37 进度
- 长沙连续决策、九分类、四川组合附加训练均复测结束，证据见 brain/evidence/b15/README.md，最新四批长沙同参结果在 expert-four.json。新四川分支训练 121000000 起共 240,000 墙完成。35 份参数审计和 19 项测试通过。已按样本清单逐个核对后清理本次自生成的旧 supply/raw、focus、csdual 目录内临时 .raw，保留全部归档 JSON、权重和样本清单。
- 26772 现用 build/b15round/regional_score 对四川第二轮 12,288 墙同局复测。见 build/b15/continued-test.log、recheck-continued.log、brain/evidence/b15/continued-test/recheck.json。62429 为 build/b15/start_joint.sh，仅当上述候选没有一组全部通过时，自动开始 build/b15joint/joint_samples 的四川 122000000、长沙 123000000 三家合并放铳风险样本和拟合。若有通过，该脚本提前退出，请优先冻结四川独立验收，不能把开发集当验收。23285 为 build/b15/review_joint.sh，等两地联合风险的 done.json 均归档才由 build/b15/connect_joint.py 自动接入，重跑全部权重核对、全编译、CTest 和两地对照，见 build/b15/{joint-sc,joint-cs,audit37,build33,all37,joint-test-sc,joint-test-cs,recheck-joint-sc,recheck-joint-cs}.log。此脚本安装前不要改动 b15.cpp、b15_blend.hpp 或 b15_expert_rank.hpp 的相关文本。续接先核对最新活跃进程与文件。新开发四川 180720000、长沙 181410000 起，新训练 124000000 起，独立验收未使用。已保留原有模型和默认配置，尚未发布。

## 12:51 进度
- 四川第二轮迭代与两地三家联合风险已结束，未过目标，build/b15joint 全套 CTest 19 项通过，37 份参数一致。长沙 124000000 分歧后摸牌控制变量训练已结束，先后 38、39 份导出已核对。使用回归预测未能提高得分，另有直接优化偏好六组准备测试。详见 brain/evidence/b15/README.md。临时原始样本只删过本人生成且已检查过散列的文件，历史归档未删。
- 会话 80059 由 build/b15/chance.sh 启动四川 125000000 起 192,000 墙，查看 ps、build/b15/chance.log、build/b15/chance/*.raw（共 96 份），随后拟合原始与扣除随机波动后的两组权重。投影检查 138 对动作 528 列完全一致。41767 为 build/b15/review_chance.sh，等 brain/evidence/b15/chance/scAdjusted.json 后自动由 build/b15/connect_chance.py 接入。接入前不要修改 b15.cpp、b15_blend.hpp 中对应字符串。接着核对全部权重（文件名 audit40.log 但实际应有 41 份），build/b15chance 全量编译、CTest 后运行 180720000 起四川复测，日志 build/b15/{build37,all40,chance-test,recheck-chance}.log。若任一候选通过所有开发门槛，应按 plan.md 预先冻结独立验收。否则 build/b15/review_benefit.sh 等上一步结果后自动跑 181430000 起长沙收益复测，日志 build/b15/{benefit-test,recheck-benefit}.log。下一批四川从 180740000 起，长沙从 181450000 起，训练从 126000000 起。至今未动独立验收。优先核对进程与实况、勿重复执行。brain/lab/repeated.py 可以在完成各组后重算相同 24 个参数的全部批次并更新 {sc,cs}-repeated.json，重算后要同步更新训练记录头部统计。

## 12:53 更新
- 97525 为 build/b15/review_benefit.sh，等待 41767 完成四川复测。此时 80059 正由 8 个 policy_pairs chance 进程生成样本，尚无完成或失败信息。接续以实际进程、会话和日志为准。不要改动 connect_chance.py 所依赖的源文件行，安装后检查编译、测试和复算。已核对 brain/lab/repeated.py 自动聚合同一参数的全部已完成开发批次并同步训练日志顶部，当前为四川 163,840 盘 +13.60%、长沙 106,496 盘 +4.87%。作用限于两组锚定配置，参数编码变化时不合并。两地均未达到全部验收门槛，没有使用独立验收牌墙。停止文件 build/b15/stop。

## 13:02 首次独立验收
- 四川训练 192,000 墙，估算分歧后摸牌造成的波动并扣除。新开发 49,152 盘中 #0 和 #9 全部过线。预先选择 #9，使用 200000000 起主验 50,000 墙，混合和强对手各 4,096 墙，记录在 plan.md。会话 36969 顺序执行 verify_balance.py、--audit。日志 build/b15/{validate,verify}-sc-01.log。完整冻结文件见 brain/evidence/b15/sc-validation-01，程序及源码副本 build/b15/frozen-sc-01。开发通过不代表独立通过。
- 会话 35788 对应 build/b15/after_validation_01.sh，复算成功后自动顺序执行 build/b15width 全套 20 测试、长沙 benefit-test 和未过线玩法的 width 试验，查看 build/b15/{width-ctest,benefit-test,width-sc,width-cs}.log。若新候选全过线优先按计划预登记下一批独立验收，新独立墙号 200100000 起，未通过的墙永不复用。下一批训练 126000000，四川开发 180760000，长沙开发 181470000。

## 13:11 更新
- 四川 #9 独立主测未通过。九张表已复算一致，第 1 次封存程序和 116 份源码已核对，副本在 build/b15/frozen-sc-01。四川净分 0.898005、增益 13.56%、放铳 32.08%，其余达标。绝不能在这批牌墙再选模。新独立批从 200100000 起。
- 两地吃碰弃牌、扩大候选及长沙实际收益均未通过。四川新训练 812,205 对分歧，score 4902 新组合在新开发 49,152 盘 +18.90%，仅放铳率 33.04% 未过。详见 brain/evidence/b15/README.md。42 个导出核对通过。82333 为 build/b15/new-context.sh，正运行 context-cs，见 build/b15/context-cs.log 和 recheck-context-cs.log。长沙新听口核对及对照生成程序 build/b15wait 编译中，尚未启动样本。前期会话均已正常退出。注意停止文件 build/b15/stop，训练和评测串行跑，每次最多八个对战进程。当前启动的新墙号先读 plan.md。

## 13:18 更新
- context-cs 未通过。四川 liability 未通过，训练记录已补齐。四川固定 4902 在 [context-pooled.json] 两批 98,304 盘 +16.78%，0.92763，68.31%，大牌26.15%，唯一差距为放铳 33.04%。加重首次放铳惩罚带来查叫损失。新的 scFrontier 已用相同 812,205 对样本附加查叫与放铳约束拟合，六种均留存，接入模式 4907–4912，目前 43 份参数核对通过。
- 会话 13833 对应 build/b15/run-waits.sh，完成 build/b15wait 21 项全回归，1,216,935 种补牌与裁判相符。通过 128 墙试跑 310 对分歧后，在训练长沙 126000000 起 96,000 墙（192 份原始表）。见 build/b15/train-waits.log。会话 44562 为 build/b15/review_waits.sh，等 brain/evidence/b15/waits/csWaits.json 后会自动用 build/b15/connect_waits.py 接入模式 511–516，期间不得修改其依赖的 b15.cpp、tests/b15_policy_test.cpp、audit_b15.py 的对应行。重编译、核对模型和全部测试（build/b15/{audit43,config43,build43,all43}.log，文件名 43 实际应 44），自动做长沙听牌复测 build/b15/{waits-test,recheck-waits-test}.log。35285 对应 build/b15/review_frontier.sh，等复测完成且无同时过线的长沙候选，再进行四川 180800000 起 12,288 墙新开发，见 build/b15/{frontier-test,recheck-frontier,repeated-frontier}.log。中途任何步骤失败需检查并补跑剩余步骤。没有启动第 2 次独立验收。
- 新训练从 127000000，四川开发从 180820000，长沙从 181510000，独立验收从 200100000。开发过线才新冻结。build/b15/confirm.py（尚未用）可用来核对选定候选和原始对照首 64 墙，要求源文件与程序与筛选时一致、24 个参数精确匹配、从未使用该配置独立验收。独立新批须预先记录 plan.md，运行后 verify_balance.py --audit 并核对二进制、源文件。独立验收失利过的墙和参数不可重复送验，训练端禁用独立结果。

## 13:36 更新
- 长沙 waits-test 未通过，四川 frontier-test 第 2 个复测净分 0.90491、放铳 32.15%。利用既有 80 万对样本训练新换牌策略，四川换牌第 4 个和原中盘 4908 的组合 [4700,100,70,350,160,4908,其余为0但 w22=100] 在三批 245,760 盘 0.93239，+15.72%、和牌 68.88%、高分 25.20%、放铳 32.13%，仅最后一项未通过。未再用独立验收牌墙。最新开发数据见 brain/evidence/b15/README.md。45 份参数和 21 项测试通过。
- 复用了 122000000、123000000 的联合风险两组训练牌墙，加入对手副露后可能和牌组合的枚举。新的 47 份参数全部核对。会话 33750 经 build/b15/test_shapes.sh 自动编译 build/b15shapes、全回归和两地 10 组新开发对照。日志 build/b15/{audit47,build47,all47,completions-test-sc,completions-test-cs,recheck-completions-sc,recheck-completions-cs}.log。任何新组合全部过线时该脚本以 23 退出，优先按严格流程冻结和验证，其他玩法继续。前期其他会话均执行完毕。新开发墙号四川 180920000、长沙 181530000 起，训练 127000000，独立墙 200100000 起。如果 build/b15/stop 存在，禁止启动新实验。不修改原牌规，不用隐藏牌决策。只使用开发墙选模。未发布。

## 13:40 四川第二次独立验收
- 33750 以 23 退出，符合预期。build/b15shapes 22 项全回归通过，47 份权重核对完成。四川 completions-test-sc 第 6 个唯一过线，65,536 开发盘净分 0.92186、+15.56%，放铳 31.87%、高分和牌 25.024%。已通过 build/b15/confirm.py 复算 64 墙 768 盘 12 列，保存在 brain/evidence/b15/completions-test-sc/confirm-candidate.json。对应参数 [4700,100,70,350,160,4908,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,106,100,0]。程序和 128 份源码与 freeze.json 全部一致。冻结副本 build/b15/frozen-sc-02。
- 会话 94303 为 bash build/b15/validate-sc-02.sh，13:38:37 启动四川第二次独立验收，200100000 起主验 5 万墙，混合、强对手各 4,096 墙，见 plan.md。按顺序生成 brain/evidence/b15/sc-validation-02 的全部记录、--audit 并核对源码，然后续跑长沙 completions-test-cs。见 build/b15/{validate-sc-02,verify-sc-02,sources-sc-02,completions-test-cs,recheck-completions-cs}.log。此前其他会话都已结束。在 verify 完成前不要修改 brain/src 或 include 全部文件、lab/{train_regional.py,verify_balance.py,regional_score.cpp}。独立成功则锁定该版本，不再训练四川，另测长沙；否则保留失败不用来调参。下一批独立从 200200000 起，开发四川 180920000 起，长沙 181530000 起，训练 127000000 起。未发表或发布。没有启用实验以外的任何 B15 策略。

## 13:47 更新
- 四川第 2 次独立主测与附加组均已完成，两次 --audit 与源码核对一致。每版 20 万盘，B13 0.64611、B14 0.813375、候选 0.927995，和牌率 68.596%，高分 25.249%，放铳 31.9265%，放铳支出 0.51727。相对增益仅 14.09%，置信区间 11.84%–16.40%，唯一未过线，绝不复用这版或已试验的牌墙。长沙副露估计开发未过。新的四川分动作拟合 6 组，各有 3 种参数，整盘最大增益相对旧基线 +0.02243、标准误 0.00399，放铳也增加 0.45 个百分点。
- 会话 45542 编译 build/b15responses，已核对 49 份训练参数，运行全回归与长沙分动作不同评分对照。日志 build/b15/{build49,all49,responses-test,recheck-responses}.log。39000 对应 build/b15/run-specialist.sh，会在长沙完成且未全过线时自动运行四川联合调整，见 build/b15/{specialist-test,recheck-specialist}.log，新的 24,576 墙。优先检查现状，若有一组通过，严格按照最新 plan.md 选择余量较大的新配置，先用 .venv/bin/python build/b15/confirm.py specialist-test 索引 build/b15responses/regional_score sc-03 核对原始 64 墙，预先记录范围 200200000 起并将计划写入 plan.md，进行 verify_balance.py 以及 --audit，核对 build/b15/verify-sources.py sc-03。长沙如过线优先同法冻结 cs-01。后续独立范围每次增加 100000，不重复测试任何已送验配置。之后新开发墙号四川 180970000、长沙 181550000，训练新样本 127000000 起。没有发布或修改用户界面。

## 13:50 更新
- 会话 45542 已完成 49 个导出与 22 项回归，但长沙 B14 旧对照 181530013 第 3 号座位超时。该组全部作废，原始证据保留在 brain/evidence/b15/failures/responses-timeout-01/。按预登记在会话 63660 将相同程序、参数的十二个候选加 B13、B14 统一在 181550000 起的新 4,096 墙全部重测，并发降至 4，时间上限不变。日志 build/b15/{responses-retest,recheck-responses}.log。39000 仍等这组的 recheck.json 后自动继续四川 specialist-test。现下一批新范围长沙 181570000 起。其他沿用 13:47 记录。

## 13:59 更新
- 63660 和 39000 均已成功完成，均未全过线。长沙新一轮 181550000 起最高 1.24982、+7.22%，和牌 34.81%、放铳 11.07%、高分 9.73%。四川 specialist-test 里原分动作第 6 个候选复测取得 0.91665，+15.86%，和牌 68.41%、高分 25.67%、放铳 32.48%。详见 brain/evidence/b15/README.md。新的整盘长沙自摸和支出权重优化做了八轮，会话 27850 当前在 build/b15responses/regional_score 181720000 起以 4 进程执行新墙复测，见 build/b15/{tune-draws,draws-test,recheck-draws}.log。新的 127000000 起四川定缺样本由会话 12736 的 build/b15/run-declare.sh 自动在上述复测所有候选未通过后执行，见 build/b15/train-declaration.log、build/b15/declaration/*.raw，288 份文件。不修改 build/b15/declare_pairs.cpp、b15_declare.hpp 或依赖的头文件。
- 28025 为 build/b15/review_declare.sh，将在 brain/evidence/b15/declaration/scDeclare.json 后调用 build/b15/connect_declare.py 接入，暂不要改动 brain/src/b15.cpp、CMakeLists.txt、brain/lab/audit_b15.py。检查 build/b15/{audit50,build50,all50,declaration-test,recheck-declaration}.log，先核查 128 墙试跑与正式 CMake 编译的结果逐字节一致，接着做全部测试和定缺对照，任何环节失败后诊断后只补剩余环节。若长沙 draws-test 通过，12736 和 28025 将退出，优先冻结长沙独立 200200000 起对照，四川定缺仍需另行续跑。若四川通过筛选，冻结方式同上，注意 .venv/bin/python build/b15/confirm.py declaration-test 索引 build/b15declare/regional_score sc-03。新的开发范围四川 182000000 起（跳过已用长沙范围），长沙 181740000，训练 128000000 起，独立 200200000 起。任何已用独立牌墙和送验参数都不得再用作验收。

## 14:03 更新
- 27850 的 8 轮与 8,192 墙复测完成，未通过。12736 已检查定缺 128 墙公开信息、290 列与选项一致性，生成中。28025 等定缺训练后自动接入、复测试验。详情本文件 13:59 段。继续核对后优先完成本轮四川和新的长沙训练，仍未发布。不得复用独立验收的牌墙和两组已送验配置。开发新范围从四川 182000000 和长沙 181740000 起。所有实验的原始记录在 brain/evidence/b15，涉及失败的放在 failures 下，程序和临时文件在 build/b15，核查集中查看日志即可。

## 14:06 更新
- 12736 正常结束。在 127000000 起 288,000 个训练起点完成 133,548 对训练、7,933 对留出定缺动作，50 份导出核对一致。28025 已接入、编译并完成 declare-check 128 墙与原样本二进制核对，现跑全量 CTest 及随后四川 180970000 起 24,576 墙对照。见 build/b15/{build50,all50,declaration-test,recheck-declaration}.log。80823 为 build/b15/run-routes.sh，等到四川本轮复测未达标后由 build/b15/enable_routes.py 自动启用长沙基于预计大牌机会连续切换权重的版本 541。在此之前不要改动 brain/src/b15_expert_rank.hpp、brain/tests/b15_policy_test.cpp。随后自动编译 build/b15opportunity、试验 8 轮与 181890000 起 8,192 墙复测，见 build/b15/{audit-opportunity,build-opportunity,all-opportunity,opportunity,opportunity-test,recheck-opportunity}.log。若四川有过线组，该脚本按预期退出 23，请优先按 plan.md 选择、核对、预登记独立验收并在结束后再启动长沙工作。新开发四川 182000000 起、长沙 181910000 起，新训练 128000000，独立 200200000，其他条件同前。

## 14:13 更新
- 28025 已完成，四川定缺均不能改善放铳。80823 已启用 mode 541 并通过 50 份参数、22 项回归和 8 轮训练。现进行长沙新开发 8,192 墙，日志 build/b15/{opportunity-test,recheck-opportunity}.log。
- 87860 是 build/b15/run-safety.sh，等长沙无全过线的参数才自动启动新训练，使用新编的 build/b15/safe-src/policy_pairs safety，经 127900000 起 128 墙一致性检查后跑 128000000 起 192,000 个训练起点，比较相同决策原策略与较安全备选的完整结算。查看 build/b15/train-safety.log 和 build/b15/safety/*.raw（全量为 192 份）。51154 是 build/b15/review_safety.sh 等 brain/evidence/b15/safety/scSafer.json 后，自动通过 build/b15/connect_safety.py 从临时编译区接入，接入前严禁修改 build/b15/before-safe.json 记录的五个文件与 build/b15/safe-src；随后自动核对、全量构建 build/b15safety、128 墙正式程序和原始样本 cmp、CTest 全套及 182000000 起四川整盘复测。日志 build/b15/{audit51,build51,all51,safety-test,recheck-safety}.log。若机会分段的长沙通过，87860 和 51154 将退出 23，应先冻结长沙 cs-01 执行独立对照，随后恢复四川试验。新独立 200200000，新训练 129000000，开发四川 182030000 和长沙 181910000 起。不存在用户停止授权时自动降标准、放宽时限或复用旧验收的情况。没有发布。

## 14:21 更新
- 80823、87860 完成并已收取，长沙机会分段复测最高 1.24820、+4.47%，和牌 36.39%、高分 9.70%、放铳 10.79%。四川按安全程度分支生成 210,704 对训练、19,280 对留出动作，六套拟合完成，51 份参数已接入。会话 51154，见 build/b15/review_safety.sh，当前编译 build/b15safety，接着核查原始样本、回归、四川复测。会话 86513 对应 build/b15/restore.sh，仅在四川无任何过线参数时自动用 build/b15safety/regional_score 执行长沙恢复大牌的 181910000 起重测，日志 build/b15/{restore-test,recheck-restore}.log。若某轮通过先按计划冻结、独立验收。下个候选的独立墙预定从 200200000 起。下一批开发四川 182030000、长沙 181930000，训练 129000000。其他仍以 14:13 和前文为准。

## 14:38 更新
- 51154、86513 均已收取退出成功，但均未达标。四川 threshold-test 和 original-test 全量执行并未同时过线，日志 build/b15/{recheck-threshold,recheck-original}.log。最近较好配置汇总见 brain/evidence/b15/README.md、open-four-pooled.json、cs-opportunity-both.json。尚未进行第三次独立验收。
- 当前 97179 正运行 build/b15pursuit/pursuit_pairs 129000000 起 96,000 墙，查看 build/b15/pursuit.log 和 build/b15/pursuit/*.raw（共 192 份），对长沙分段打法第 3 个候选和更倾向大牌的打法作成对试验。38713 是 build/b15/review_pursuit.sh，训练样本结束后会根据 brain/evidence/b15/pursuit/probe.json 调用 fit_pursuit.py、build/b15/connect_pursuit.py 自动接入 551–556。此之前不要修改 brain/src/b15.cpp、brain/tests/b15_policy_test.cpp 和 brain/lab/audit_b15.py 的对应行。全量编译、128 墙一致性检查、CTest 和长沙复测日志 build/b15/{fit-pursuit,audit52,build52,all52,pursuit-test,recheck-pursuit}.log。如有错误按实际情况修正，从失败点继续后续任务。45287 是 build/b15/run-payments.sh，等长沙复测若全部不达标则执行四川 12 轮整盘权重学习和 32,768 墙复测，日志 build/b15/{payments,payments-test,recheck-payments}.log。若长沙过线其会退出 23，应先按计划冻结长沙 cs-01。新范围训练 130000000，开发长沙 181950000，四川 182180000，独立 200200000。新候选先看 plan.md 冻结门槛和选择规则，build/b15/confirm.py、verify-sources.py 的调用方式见之前段落。

## 14:44 更新
- 97179 和 38713 已正常结束，52 份权重导出验过，22 项全回归通过。长沙 pursuit-test 无任何候选通过，结果已记在 brain/evidence/b15/README.md。45287 当前进行四川 payments 的 12 轮整盘权重优化，结束自动做同墙 32,768 墙复测。详见本文件 14:38 段。仍未使用 200200000 和之后的独立牌墙。不要修改 build/b15pursuit 对应的 brain/src、include、lab/verify_balance.py、lab/regional_score.cpp、lab/train_regional.py 等源文件直到知道是否应冻结。独立验收前必须明确记录方案，核实对应用户目标和 plan.md 规则。不得把单次开发过线当作发布。

## 14:54 更新
- 45287 已完成，四川支付权重 12 轮没过线。仍未发布，独立两次均失败，新独立仅允许从 200200000 起，在新完整参数同批开发验过全部门槛后先预登记。会话 88356 在运行 .venv/bin/python brain/lab/train_diverse.py build/b15/diverse_pairs，使用 130000000 起 160,000 墙，每份一千，含两种后续全部输出并对训练分歧控制摸牌波动；之后拟合 csDiverseDual。日志 build/b15/train-diverse.log，检查 build/b15/diverse/*.raw 数量。29426 即 build/b15/review_diverse.sh，在 .json 归档后读取 build/b15/connect_diverse.py 自动接入 561 版本，核对、编译 build/b15diverse、核对正式程序与生成器的 128 墙原始样本、CTest 与 181950000 起长沙开发，日志 build/b15/{audit53,build53,all53,diverse-test,recheck-diverse}.log。
- 95378 即 build/b15/launch_closing.sh，等上述长沙筛选无过线配置时使用 build/b15/closing-src/policy_pairs 训练四川末段，131000000 起 192,000 墙（192 份），日志 build/b15/train-closing.log。14460 即 build/b15/review_closing.sh，等 scClosing.json 存档后用 build/b15/connect_closing.py 安装编译、检查原始样本与回归、四川 182180000 起 24,576 墙开发对照。日志 build/b15/{audit54,build54,all54,closing-test,recheck-closing}.log。事先不要改动这两组 connect 脚本依赖的源文件，出错后核查原因并只续跑未完成的步骤。若长沙通过，95378 与 14460 会退出 23，要优先独立冻结长沙，结束后继续四川。累计已训练多个权重模型并非各自独立可用。最新结果先读证据及活动进程。之后新四川开发 182210000，长沙 181970000，训练 132000000，独立 200200000 起。停止文件 build/b15/stop。

## 15:08 更新
- 88356、29426 已退出并收取。长沙 diverse 160,000 墙训练输出 csDiverseDual，354,162 对训练、18,658 对留出。整盘复测未达标。95378 完成 192,000 墙四川末段采样，249,059 对训练、22,560 对留出，模型 scClosing。14460 接入第 54 份权重后全量构建，接着执行样本 cmp、回归、四川复测，见 build/b15/{audit54,build54,all54,closing-test,recheck-closing}.log。另在长沙扩展训练样本上拟合六套选择修正 csSelective，结果 brain/evidence/b15/selective。39228 即 build/b15/review_selective.sh 等四川完成且无合格候选才经 build/b15/connect_selective.py 接入。此之前不要改动 brain/src/b15_expert_rank.hpp、tests/b15_policy_test.cpp、lab/audit_b15.py 对应行。随后检查 build/b15/{audit55,compile-selective,build55,all55,selective-test,recheck-selective}.log。若有过线配置须优先冻结并独立验证，不重用旧独立配置/墙。下一批四川开发 182210000，长沙开发 182500000（避开 1820 开头的已用四川墙），训练 132000000，独立从 200200000 起。注意 181970000 起的长沙测试仍在计划内，必须等待执行结果。停止文件 build/b15/stop，若用户停止立即停发新实验。

## 15:18 更新
- 四川末段 98,304 盘对照失败，第 1 个候选提升 16.30%，净分 0.91229，放铳 32.37%。长沙第 55 份参数已接入；最初独立 C++ 检查因误取临时目录旧头文件编译失败，指定项目头文件后已核对通过。55 份导出验证和 22 项回归通过，长沙 selective-test 未达标。详见 brain/evidence/b15/README.md。以上会话均已结束。
- 四川按中盘和末段、此前是否放铳分开策略，在 build/b15phase 全套 22 项回归通过。14991 第一次开发共享计算在 8 个进程发生超时，复现 8 墙全部单独成功，每墙 44 盘，原批作废、记录归档 brain/evidence/b15/failures/phase-timeout-01。保持相同程序、所有 11 组参数、同一 500ms 上限，59699 在 182240000 起 24,576 个全新开发墙以 4 进程复测，见 build/b15/{phase-retest,recheck-phase}.log。结束后先看 brain/evidence/b15/phase-test/recheck.json，若过线预登记独立 200200000 起 sc-03，以 .venv/bin/python build/b15/confirm.py phase-test 序号 build/b15phase/regional_score sc-03 复核与快照。后继新开发四川 182270000、长沙 182500000，新训练 132000000。两个已送验四川版本均未通过，不复用已送验墙、参数。长沙无正式验收。尚未发布。

## 15:37 更新
四川 phase-test 四进程重测、phase-fit-test 中盘末段联合训练和 lack-test 固定换牌只调定缺，长沙 accept-test 选择性过胡，以上均已完整复核且没有六项同时过线的配置，见 brain/evidence/b15/README.md。build/b15accept 全部 22 项回归和 56 份导出通过。四川两次独立验收失败，长沙没有进入正式验收。严禁复用验收参数和墙。下一次可用 200200000 起，先在同批开发墙通过完整目标再按证据计划冻结。
当前会话 62484 运行 brain/lab/train_live_wait.py，在长沙 133000000 起训练 320,000 墙，build/b15/train-live-wait.log 及 live-wait/，以 132900000 起 128 墙作前置检查。下一批四川开发 182380000，长沙 182520000，训练 134000000。保持 build/b15/stop 停止指令。没有发布。

## 15:42 更新
长沙 live-wait 已完成，57 份导出和 22 项回归通过，九组听口策略均至少有一项未过线。见 brain/evidence/b15/README.md。6363 运行 build/b15/train_sca.sh，正在从 134000000 起 384,000 墙训练四川收到和牌时是否该继续等，见 build/b15/train-sca.log、sc-accept/，最初采样程序编译缺 numeric，已补齐且预检 128 墙成功。接下来自动执行 build/b15/review_sca.sh，见 build/b15/{audit58,build58,all58,sc-accept-test,recheck-sca}.log。对应四川开发从 182380000 起，若同批全过，先以 .venv/bin/python build/b15/confirm.py sc-accept-test 序号 build/b15sca/regional_score sc-03 再核对并快照，按照冻结流程预登记 200200000 起。四川两次独立未通过，现有未过线的配置不得重复送验。后续四川 182410000，长沙 182540000，训练 135000000。

## 15:48 更新
6363 完成，已在 384,000 墙上训练四川接受和牌模型 scAccept，留出比较见 brain/evidence/b15/sc-accept。47360 运行 build/b15/review_sca.sh，已完成 58 份权重复核、128 墙原始样本一致及全部 22 项回归。继续看 sc-accept-test.log 和 recheck-sca.log。若没有新候选完整过线，按计划执行 bash build/b15/review_margin.sh 使用同一程序从 182410000 起 32,768 墙复测更重视防守的候选。若有完整通过则须优先冻结。长沙准备的新牌型穷举策略 build/b15/goal-shapes/（首轮 257565 次比对一致，75 个和牌判定），等四川开发结束和必要的独立验收完成后，执行一次 bash build/b15/review_targets.sh 接入、验证和长沙 182540000 起复测；执行前不能变化该脚本关联源码。后续四川开发 182450000、长沙 182560000，训练 135000000，独立先用 200200000。查 build/b15/stop。

## 15:56 更新
47360 完成，sc-accept-test 得分最高 0.98662，守不住。90655 已完成，sc-margin-test 第 9 个候选只差高分率 24.51%。57176 执行 bash build/b15/review_retain.sh，复用 sc-accept 原训练样本分割拟合 scRetain，59 份导出和 22 项回归通过，正在 182450000 起筛选。读 build/b15/{retain-test,recheck-retain}.log，开发结束后 .venv/bin/python build/b15/passing.py retain-test 筛选，若有完整达标则先 .venv/bin/python build/b15/confirm.py retain-test 序号 build/b15retain/regional_score sc-03 ，写入冻结计划 200200000 起，正式 5 万墙和两个额外阵容、独立审计验证，依照以前两次脚本，检查版本摘要。若未过线考虑针对具体差距调中盘和过胡。下一批四川 182480000。长沙准备中 build/b15/review_targets.sh 尚未执行，见前文。brain/evidence/b15/versions.md 汇总各版本区别。所有目标仍未达成。

## 16:04 更新
57176 已完成，开发未过线。70959 已完成，convert-test 中六个新参数完整过线，按最小标准化余量优先选第 6 个。已按流程先核对并冻结程序（build/b15/frozen-sc-03）和参数，然后写入计划。82076 运行 bash build/b15/validate-sc-03.sh 独立 200200000 起，包含 --audit 和 verify-sources.py。见 build/b15/{validate,verify,sources}-sc-03.log 与 brain/evidence/b15/sc-validation-03/summary.json。一定要等此任务结束并完成独立复核再做任何源码编译修改。若完整过线保留此四川版本，不能再重新验收或修改它。若未过线留档，继续训练，禁止重用已验收权重或牌墙。下一轮独立 200300000 起。长沙待执行 bash build/b15/review_targets.sh，先读计划。下一批未安排的开发墙 182570000 起，训练 135000000。实际 182480000 起四川开发墙和长沙 182500000 开发墙部分交叠，已注明，保证之后各开发范围互相错开。

## 16:15 更新
四川 B15 第三次正式主测全部六项实测独立通过，停止四川训练；密封程序 build/b15/frozen-sc-03，三阵容九表已审计，154 个来源摘要核对。主测 200,000 盘，见 brain/evidence/b15/README.md 顶部，得分 +17.21%、高分 25.1375% 两项 95% 下界仍略低于目标。保留全部历史。仅四川 B15 以可选项接入桌面源码，不变默认/B11 提示，参数见 brain/lab/b15_sichuan.hpp。build/b15desktop 全部 23 项 CTest 和 11 项扩展测试含冻结分数重放核对、临时数据库浏览器开局通过。会话 11803 是用户本地预览服务 http://127.0.0.1:8815/ ，独立目录 build/b15/arena，浏览器核对长沙无 B15、四川有，保留运行，勿打断已有 8765/8767/8814 服务。不要更改并行用户 UI 其他修改。说明 brain/evidence/b15/versions.md。长沙 53642 targets-test 完成未过，9385 bash build/b15/review_target_fit.sh 使用 build/b15desktop/regional_score，日志 build/b15/{target-fit,target-fit-test,recheck-target-fit}.log。9 轮再复核，之后开发墙从 182620000 起、训练 135000000 起。长沙仅同配置六项同时达标后才可验证，独立从 200300000 起 cs-01，预先登记。四川冻结不再调。检查 build/b15/stop。

## 16:26 更新
9385 结束，长沙九轮大牌评分练习独立于验收的 target-fit-test 复测失败（最好 +8.47%，防守不足）。69885 经 bash build/b15/launch_target_choice.sh 在 135000000 起 128000 墙训练长沙大牌选择，见 build/b15/train-target-choice.log、target-choice/，128 墙检查已有 148 个分歧。63575 等 brain/evidence/b15/target-choice/csTargetChoice.json 写完后执行一次 bash build/b15/review_target_choice.sh，验证第 60 项导出、128 墙复现、23 项单测与四川桌面冻结重放、182620000 起长沙开发。查看 build/b15/{audit60,build60,all60,desktop-sc60,target-choice-test,recheck-target-choice}.log；之前不要变动该脚本关联源码。会话 11803 保留本地 http://127.0.0.1:8815 供用户使用。下一批训练 136000000，开发 182640000。独立 200300000 起 cs-01 仅限新模型同配置同批六项全过，严禁复用前次独立权重或牌墙。四川 sc-03 已过线，不再训练，固定权重保持。尚未推送或在外部发布。

## 16:39 更新
长沙 69885 和 63575 已完成，导出 60 份、样本复现、23 项回归及四川 B15 固定版本分数核对通过。长沙 target-choice-test 第 2 个候选净分 1.23193，相对 B14 高 7.40%，和牌率 35.10%、放铳 10.40%，高分 9.29%。全部未达标，详见 brain/evidence/b15/README.md。91932 即 bash build/b15/review_push.sh 正在用 build/b15targetchoice/regional_score 进行长沙目标牌型更高权重开发对照，182640000 起 8192 墙，build/b15/{target-push,recheck-push}.log。按计划复核各条目。可合并同配置 target-choice-test 第 2 个与 target-push 第 0 个作诊断，用 brain/lab/paired_screens.py 的 compare，不能当作正式验收。之后开发从 182660000 起、训练从 136000000 起。四川已通过全部六项实测，保留冻结版本及本地可选入口和 http://127.0.0.1:8815 进程 11803。在检查停止文件 build/b15/stop 后继续长沙。未授权远端发布或替换已有服务。

## 16:43 更新
91932 结束。长沙 target-push 全部未过线。target-choice-test 第 2 个与 target-push 第 0 个合计 49,152 盘的同配置结果已归档 choice-pooled.json，较 B14 多 5.00%，和牌 35.16%，放铳 10.48%，高分 9.24%。39485 在运行 bash build/b15/review_choice_fit.sh，长沙 182660000 起 10 轮选择权重、182680000 起 8,192 墙复测，日志 build/b15/{choice-fit,choice-fit-test,recheck-choice-fit}.log。结束后按原计划记录，下一批新开发 182700000 起，新训练 136000000 起，首次长沙独立只在通过同批六项全部实测且预先冻结后开始 200300000 起。建议如简单权重已到平台转向更强的攻势决策或实际对手分布建模。保持四川冻结版本、原竞技场默认提示和 11803 本地服务不变。仍按要求继续训练直到两地都通过。未推送。

## 16:54 更新
39485 结束，choice-fit-test 未达标，三批同参数 632 合计 81920 盘，增益 4.03%、放铳 10.5078%、和牌 35.29%、高分 9.31%。见 brain/evidence/b15/{choice-three,choice-payouts}.json，落后集中在大牌接和。16042 已开始按顺序执行 build/b15/launch_horizon.sh 和 build/b15/review_horizon.sh。136000000 起 14.4 万墙，见 build/b15/train-horizon.log、horizon/，第 61 个模型，预检 128 墙产生 1192 条记录。其后自动复核导出、构建 build/b15horizon、样本复现、回归及四川冻结行为对照、182700000 起开发，日志 build/b15/{audit61,build61,all61,desktop-sc61,horizon-test,recheck-horizon}.log。等模型完成需额外执行 .venv/bin/python brain/lab/check_horizon.py 然后 cp build/b15/horizon/held-check.json brain/evidence/b15/horizon/，比较原 B14 后续估值和新模型误差。下一批新开发 182720000，训练 137000000，验收 cs-01 200300000，先同批开发全部通过才可验证。11803 仅为保留的桌面本地服务。冻结的四川 B15 主测已经达标，不得再改动行为。

## 17:12 更新
16042 训练完 61 份模型，已完成 check_horizon.py 并存档留出误差、128 墙记录、23 项回归及四川重放核对。进入长沙分项预测第一批关闭修正对照超时，98576 第二次批量对照也超时，均已作废。两次时刻分别吻合系统合盖后的唤醒时刻，均已重放确认，失败保留于 brain/evidence/b15/failures/horizon-parity-0{1,2}/。机器 AppleClamshellState 是 Yes，未修改电源设置。75558 已在运行 .venv/bin/python build/b15/await_stable.py 监视稳定运行窗口，日志 build/b15/wait-horizon.log，稳定后自动 exec bash -e build/b15/awake_horizon.sh，同一 build/b15horizon 程序与原参数和 500ms 上限，新 182740000 开发，日志 build/b15/{horizon-awake,recheck-horizon}.log。等同一会话，不要重复启动或在合盖休眠时强制运行评测。如再次因睡眠失败，保留失败，打开电脑后用新墙复测。尚未送验长沙，下一批未用开发 182760000，训练 137000000，首次独立 cs-01 从 200300000 起，仍只允许同配置同批开发全部达标后冻结。四川独立已过，继续保留 11803 本地预览和原默认设置。任务未完成，不应暂停。

## 17:28 更新
用户已开盖。75558 于 17:19:33 自动确认稳定后用新墙完成 182740000 起长沙分项预测复测，960 盘一致性和主批全部通过程序检查，9 个改动都低于 632 基线，未过牌力目标，见 horizon-test/recheck.json。额外复用 135000000 原有训练样本进行四折方差加权，首版常数列未移除作废，已修正，见 choice-variance/，不足以替换原 632，没有进入决策。9468 运行 brain/lab/train_claim_value.py 配合 build/b15/claims-src/claim_pairs，137000000 起 96,000 个长沙训练起点，日志 build/b15/train-claim-value.log。43489 待其结束后自动检查留出、执行 bash build/b15/review_claim_value.sh，导出 62、样本复现、23 项回归、四川已冻结成绩回归、182760000 起 4,096 墙新长沙复测，见 build/b15/{held-claim-value,audit62,build62,all62,desktop-sc62,claim-value-test,recheck-claim-value}.log。不要重启运行中的任务。查看 build/b15/stop。下一批长沙开发 182780000 起、训练 138000000 起，首次独立仍从 200300000 起。11803 为用户本地预览服务，四川 B15 已通过，不再调整。长沙未达标。

## 17:50 更新
9468、43489 已完成。只改碰牌每盘净分提升 6.07%、和牌 35.58%、放铳 10.25%、高分 9.47%，仍未达标。之后 10591 和 55212 已完成，用 138000000 起 192000 墙训练预计摸牌余量 csPace（63 份导出一致），完成 128 墙核对和 23 项回归、四川 B15 归档复现。pace-test 未过线，详见 brain/evidence/b15/README.md。62820 正在跑 bash build/b15/review_pace_fit.sh，build/b15pace/regional_score，十轮从 182800000 起、8192 墙复测从 182820000 起。日志 build/b15/{pace-fit,pace-fit-test,recheck-pace-fit}.log。不要重开。后续全新训练范围 139000000 起，开发 182840000 起。先检查 build/b15/stop。保持 11803 用户本地预览，四川已冻结验收，长沙仍未送验。若关盖且超时，保留日志和对应配置，检查状态和系统睡眠记录后再用新开发墙复测，不能放宽 500ms 限制。用户已在上一轮表示开盖并已成功复测。

## 17:55 更新
62820 第 8 轮已结束仍在运行，等十轮和 8192 墙评测。65761 会话等待 62820 结束且新长沙开发仍无全过候选后才用 build/b15/launch_duel.sh，以 139000000 起 96,000 墙训练 B14 与 632 最终选择不同的局面。日志 build/b15/train-duel.log。69894 会话接着在训练参数存档后执行一次 build/b15/review_duel.sh，使用 connect_duel.py 写入源码并将原 22 处重复编译的 b15.cpp 改为桌面共享静态库，验证 64 份导出、128 墙核对、CTest、四川重放和长沙 182840000 起 4096 墙开发。查看 build/b15/{audit64,build64,all64,desktop-sc64,duel-test,recheck-duel}.log。未验证之前不要再次执行同名脚本或修改相关源码。若联合优化有配置过线优先按计划冻结 cs-01。之后开发 182860000 起，训练 140000000 起，独立仍 200300000 起。检查停止标志 build/b15/stop。

## 18:24 更新
62820、65761、69894 均完成。pace-fit-test、duel-test 都没达到长沙要求。已验证桌面工具内 b15.cpp 只编译一次共享，64 份导出一致，四川回归通过。按起手分组，八批对照 180224 盘，参考 starting-shape.json 和 README。70143 已完成，提前强保清一色的 flush-test 全部降分。69013 bash build/b15/review_flexible.sh 在执行保留普通进度时的灵活清一色比较，182880000 起 4096 墙，看 build/b15/{build-flexible,all-flexible,desktop-sc-flexible,flexible-test,recheck-flexible,by-hand-flexible}.log。完毕检查 brain/evidence/b15/flexible-test/recheck.json，写入证据与决定。后续训练从 140000000，开发 182900000 起。当前可用编译静态库 build/b15flexible/libmingju_b15.a + libmingju_core.a，前者必须在后者之前链接。原 B15 四川 sc-03 已通过，保持服务 11803 http://127.0.0.1:8815 以及各版本行为，不得再训练四川。长沙独立 cs-01 从 200300000 起，仅新配置同批全部六项达标才可按计划冻结，固定新权重对应的程序和来源文件，核对 dev 然后预登记再验收。先查 build/b15/stop。

## 18:46 更新
flexible-test 与 mates-test 全部完成，没有过线。见 README、high-replay.json 和 plan.md。65 份权重一致，23 项测试和四川重放全过。长沙清一色 141000000 起训练进行中，53924 进程产生 build/b15/train-commit.log 和 build/b15/commit/，复查后 66 份权重和 23 项测试及四川重放，评测 182920000 起 4096 墙。留意 build/b15/{build66,all66,desktop-sc66,commit-test,recheck-commit,by-hand-commit}.log。先检查 build/b15/stop，等 build/b15/review_commit.sh 结束，不要重复运行 connect_commit.py。后面可用开发 182940000 起，训练 142000000 起。cs-01 独立仍 200300000 起，仅在新配置同批过线后允许冻结、复核、预登记、独立验收。四川已通过已接入桌面，保留 11803 本地服务，不更改 B11 默认。

## 18:52 更新
53924、19739 完成。连续保留清一色的 commit-test 最高 1.27545，增益 6.99%，未通过。23708 正执行 bash build/b15/eyes_start，已核对 66 份导出，691 九组原训练对局 3456 盘逐行一致，检查 build/b15/{all-eyes,desktop-sc-eyes,eyes-test,recheck-eyes,by-hand-eyes}.log 和 brain/evidence/b15/eyes-test/recheck.json。部署和独立验收条件不变。下一开发 182960000 起，训练仍 142000000 起。注意同一 691 第 4 组在 mates-test 第 4、commit-test 第 0、eyes-test 第 0（已关闭所在方案新增调整）都是对照，可复算原始归档。

## 18:56 更新
23708 结束，eyes-test 未通过，README 已记录。compare_mates.py 复算同策略三批对照 49,152 盘，见 mates-three.json。92586 正执行 bash build/b15/fit_eyes.sh。8 轮训练和另一批 8192 墙复测，留意 build/b15/{eyes-fit,eyes-fit-test,recheck-eyes-fit}.log 和 brain/evidence/b15/eyes-fit-test/recheck.json。不要重启、覆盖 build/b15eyes/regional_score，先查 build/b15/stop。独立 cs-01 的条件不变。新开发范围 183000000 起，训练仍 142000000 起。四川已通过，可在 http://127.0.0.1:8815 使用，服务 11803 保留。勿改 B11 默认。若再次只改善一项，优先考虑不同于加权的小型对手出牌时序模型、真实对局的多步策略提升或闭环训练，聚焦让大牌自摸增加且不扩大放铳，不应把多次开发对照中碰巧最好的数字当作已验证提升。

## 19:22 更新
92586、35962、67364、76371、38767、69198、37224 均完成。旧版 632、691 因吃碰后番值为 −4 误跳过重排；纠正阶段判断和专门训练的 post-test 以及新风险 trace-test 均未通过，见 README。build/b15trace 最新二进制 68 份导出一致，24 项回归和四川复核通过。仅在 721–723 或 731–733 启用新调整，旧模型保留作原样对照。7622 正回放五批 98,304 盘 691 与 B14 首个分歧，查看 build/b15/difference.log 和 brain/evidence/b15/first-difference.json。下一开发 183040000 起，训练 145000000 起；独立 cs-01 仍 200300000 起，先查 build/b15/stop。保持 11803 运行。

## 19:30 更新
7622 已完成，first-difference.json 发现首次打出不同牌且尚未副露时大牌少 134，首个差异是 691 吃而 B14 过时少 77。这是开发表按首次动作的探索性归因。54259 正执行 bash build/b15/review_closed.sh，所有 68 份导出一致，24 测试及四川回放通过，已通过关闭调整与单组批量核对。长沙首副露前 741 开始八轮训练，之后 8,192 墙复测。关注 build/b15/{closed-fit,closed-fit-test,recheck-closed-fit}.log 及 brain/evidence/b15/closed-fit-test/recheck.json，不要重启，不要替换 build/b15closed/regional_score。先查 build/b15/stop。新开发 183080000 起，训练 145000000 起，独立 cs-01 仍 200300000 起。若同一新配置六项全过，按原冻结、复核、预登记、独立验收步骤执行。四川 sc-03 和本地 11803 服务保留。链接时 b15_claim_test 提示忽略重复静态库，下次构建将其从 CMakeLists.txt 的 mingju_core 测试同组去掉，改为单独 add_executable 和 add_test，仍链接 mingju_b15。当前没影响回归结果。

## 20:57 更新
首副露、碰碰胡、两条路线选择、整局对称弃牌调整均未通过，原阶段已收尾。侧聊按用户要求转入新学习机制的建议，未授权改变目标。保留全部原始成绩，未使用任何长沙独立验收墙。仅当天新生成的可重复生成的 trace 和 trace-adjust .raw 在逐文件哈希及权重记录核对后清理，恢复磁盘余量。曾因长沙头文件同名覆盖四川 b15_contrast.hpp，已从 sc-03 冻结副本原样恢复，SHA256 06ca44519471a78fd5bfbeb61963004a5ff65538d36519d3f51866b4c7aa9c1c，长沙是 b15_cs_contrast.hpp。此后的全量测试及四川回放均通过。不要执行 when_shrink.sh，收缩模型不接入。详见 README.md 与 plan.md。

当前采用独立全动作网络，brain/src/b15_legal.hpp（全部合法动作，不读隐藏牌）与 b15_actor.hpp，brain/lab/actor/。781 模仿学习，782-785 为 1/2/4/8 轮混合对手自我对弈策略，见 actor-series-test/recheck.json。第 8 轮每盘净得分 1.18329（比 B14 高 4.60%），和牌 35.40%，放铳 11.01%，高分 8.85%，低于目标。第一轮通过 collect.py 和 fit_actor.py，训练区间 148000000，后续 rollout.py 和 improve.py、iterate.py 调用 C++ actor_self_play。第一阶段训练产物在 build/b15/actor-il（含 normalization.json 必须保留）、actor-rl、actor-rl2...actor-rl8。各轮权重有完整来源校验，采样清单在 brain/evidence/b15/actor-iterations/。额外 archive 函数仅在训练采样摘要核对后清除当轮自己生成的 raw。

现在 6651 正运行 brain/lab/actor/iterate.py build/b15/actor-bin/paired_play --paired，从第 8 轮开始做 4 轮成对策略改进，对同一局面独立按策略抽两次，分歧分别打完，将两种决策的收益差作为强化学习优势。第 1 轮已完成，20:56 开始第 2 轮。查看 build/b15/paired-series.log。when_paired.sh 自动等其结束，调用一次 add_paired.py 将模型 786/787 接入开发工具，复核 78 份导出、24 项测试、四川归档、重放核对、同墙复测 183360000 起每版 32,768 盘。看 build/b15/{audit78,build78,actor-verify-paired,all78,desktop-sc78,actor-paired-test,recheck-actor-paired}.log 和 brain/evidence/b15/actor-paired-test/recheck.json。不要重启或覆盖正在运行的程序。下一次训练可用 150400000 起（前 50000 处作 128 墙检查），开发 183460000 起。若未过线继续策略自我对弈和对手公开历史推断，优先比较策略迭代是否稳定提升，也可以在关键决策中加入受限多步模拟。保留固定 762、781、785 做比较。原目标全部有效，先查 build/b15/stop。四川 sc-03 本地预览 11803 保持，其他并行开发的 UI 等不动。长沙 cs-01 仍 200300000 起，只在同批有新配置过全部六项后冻结、复测前64墙、预登记及独立验收；避免将开发结果当作验收。

## 21:40 更新
全动作第八轮之后又进行了四轮成对改进，没有稳定提升。持牌分布的多步推演 791、792 与整手形状修正 793 均已在同墙完整开发检验，详见 brain/evidence/b15/README.md 与 plan.md。每座 64 候选抽样虽改善听牌率校准但未通过整局。80 个权重、26 项回归与四川重放通过。用户经侧聊提出的建议都已试验，维持原六项门槛和四川冻结方案。保留 11803 服务，未动前端。
正在进行下一次决策价值估计。brain/lab/actor/*traj*、returns.hpp、critic.py 已完成，64,000 墙 816,467 个 762 决策的训练与留出检查，价值模型在 build/b15/trajectories，末轮留出净分误差 9.73779 对固定基准 11.47981。保持其中 critic.bin 及 json 等。79457 正运行 transitions.py 对 40,000 墙做时序差分成对采样，build/b15/transitions.log。尾 2,000 墙将两条分支均打到终局。采样通过后运行 bash build/b15/review_td.sh，一次性训练、导出、接入 794、检查并整盘开发对照（183500000 起），不能重复 integrate_td.py。查看 build/b15/{fit-transition,audit81,build81,all81,desktop-sc81,transition-test,recheck-transition}.log。未来训练从 153200000 起，开发从 183520000 起，验收 200300000 仍未使用。不得在未过六项时消耗验收墙。其他约束按前文。

## 21:54 更新
794 和只允许原本放弃时转吃碰的复测已完成并归档，见 brain/evidence/b15/README.md。794 第 2 个候选每盘 1.24438，同批 B14 增益 10.07%，和牌 35.22%，放铳 10.49%，支出 0.23358，高分 9.53%，3 项未过，不得验收。762 完全相同权重 5 批开发汇总见 fixed-762.json，相对 B14 提升约 4.08%。确认脚本 build/b15/confirm.py 与 brain/lab/verify_balance.py 后续冻结已扩展覆盖全部 217 个编译用源文件，校验用 .venv/bin/python build/b15/check_dependencies.py build/b15calls，不改既往四川验收。竞技场服务 11803 原样保留。不动其他线程的文件。

43736 正运行 brain/lab/actor/releases.py build/b15/td-bin/release，采集 153200000 起 64,000 面牌墙进行成对动作多步修正训练，8 进程最后 4,000 墙留出，查看 build/b15/release.log 及 build/b15/release/*checked 文件数（共256个）。探针 153190000 起 128 墙 185 对，基础对手在相关处 1,071 个动作全部复原，两次生成样本一致。生成完自动归档 brain/evidence/b15/release/*.json。
71677 正轮询该报告，自动执行一次 bash build/b15/review_release.sh，包含 fit_release.py、一次性 integrate_release.py 将 795/796 接入 794 并审核 83 个权重、编译、核验重放、测试、四川回归、183550000 起 4,096 墙新对照。不要重复运行 integrate_release.py。用 build/b15/{fit-release,audit83,build83,all83,desktop-sc83,release-test,recheck-release}.log 和 brain/evidence/b15/release{,-test}/*.json 确认。若失败从对应步骤继续。完成后更新 README.md。后续训练墙可从 153300000 开始，开发从 183570000 开始，仍未使用长沙独立验收墙。四川保持通过的 sc-03 冻结版本，B11 默认不变。用户让一直训练 B15 直到目标达成，侧聊通过用户授权传来了建议，未停止或更改既有目标。每次先检查 build/b15/stop，不能同批过六项不启动长沙独立验收。详细要求见 .scratch/b15/spec.md 和 brain/evidence/b15/plan.md。

## 21:58 更新
43736 完成。训练样本、拟合、预测误差已写 README.md。已导出 795/796，71677 已执行 integrate_release.py，绝对不要重复。不带修正、带条件摸牌修正的末轮分歧误差都未优于 794。83 份权重导出、219 份编译依赖、程序两次采样、26 项测试和四川归档重放都通过。71677 正运行 build/b15/review_release.sh 中最后的完整开发对照，日志 build/b15/release-test.log，结束后自动复制并在 brain/evidence/b15/release-test/recheck.json 复算，需检查 build/b15/recheck-release.log，然后更新 README.md 和进展。没有新配置过全部六项就不开长沙独立验收墙。下一轮可用训练 153300000 和开发 183570000 起。保留四川和所有既有门槛。建议后续诊断 762 和 794 在保留大牌路线中为何多次在局部改进后未能在整局复现，评估早中盘是否反复切换目标，可改用跨多个回合训练的完整路线策略，不再单纯重调单步加分。每次先查 build/b15/stop。

## 12 月 25 日 07:32 更新
已完成 795/796 的 release-test 复算与归档。尝试持续保留最近的高分路线，代码 brain/lab/continuation/。797 留出模型未胜原策略，合盖睡眠期间 183570000 批次合批超时，183590000 批次候选全都未过净分且在 B14 对照中超时。错误与所有可用表已归档，均不可用于验收。旧的 retain-test 是四川的归档，不能拿它当作长沙对照。期间系统合盖后反复休眠，07:24 起再次观察到开盖。未改电源设置。
798 是第一张到达来源预测，brain/lab/arrival/；85 份导出与 26 项测试、四川重放均通过。arrival-test 每版 16,384 盘，原策略 762 净分 1.27448，相对 B14 高 10.00%，所有改听口的模型都不如原 762。预先统计 4096 局只有 96 局被常规参数改变。已写入 README.md。当前研究提前到尚未听牌、两次进张能否做大牌。brain/lab/arrival/two.hpp，pairs.cpp，train_two.py。153520000 起 128 墙探针发现 22 个分歧，逐牌核验有效听口。34964 正在采样 153530000 起 48,000 墙，每 125 墙落盘，支持续跑，见 build/b15/prewait.log，完成后模型 build/b15/prewait/csPrewait.json，脚本 build/b15/review_prewait.sh 用一次性 install_prewait.py 安装 799，构建 build/b15prewait 及 86 份权重校验、26 项测试和四川固定版重放，183630000 起 4096 墙 6 进程开发复测。日志 build/b15/{audit86,build86,all86,desktop-sc86,prewait-test,recheck-prewait}.log。后续训练从 153600000 起，开发 183650000 起。目标、验收和本地资源限制均按此前约定，四川与 11803 服务保留。每次检查 build/b15/stop。

## 07:34 更新
已完成 48,000 墙采样与拟合 799，已执行唯一一次 build/b15/install_prewait.py，不再重复。7,866 对训练分歧，516 对留出，具体结果写 README.md。已更新 versions.md 的 691 至 799 表。86 份权重、229 个程序依赖、128 墙两次进张样本重放、798 预测对齐、全部 26 项回归、四川重放均通过。当前 99335 正执行 build/b15/review_prewait.sh 的 screen_two.py 同墙复测，6 进程。首先查 build/b15/stop、build/b15/prewait-test.log 和 ps 的 build/b15prewait/regional_score，轮询 99335。结束后确认 build/b15/recheck-prewait.log、brain/evidence/b15/prewait-test/recheck.json，更新 README.md 和 versions.md。独立主测仍严格按原要求，未过六项时不用独立验收牌墙。下一步避免继续微调已有候选和只比较个别听牌。建议重审对手策略推断的弱项或用新的高杠杆决策对照，特别是前几轮至第一次副露的成型路线、主动改变摸牌和出牌次序、如何同时提高大牌自摸与和牌。尚未证明哪个方向有净收益。后续训练起点 153600000，开发起点 183650000。曾因合盖出现单步超时，已如实保留两次记录。07:34 复查系统为开盖。活跃目标仍为训练 B15 直到两地独立主测通过。11803 本地竞技场保持。不要调用子代理、改桌面默认、推送或发布。

## 12 月 25 日 08:22 更新
799 的每版 16,384 盘测试已完成，最高一组 1.26447、35.62%、10.47%、高分 9.55%、放铳支出 0.23401，较 B14 多 6.71%，四项未达标，见 prewait-test/recheck.json。未动任何独立验收墙。新分支为三家联合牌型预测 801 和座次碰牌价值 802，见 brain/lab/table_model/、brain/src/b15_{table,position}.hpp、brain/evidence/b15/README.md、plan.md、versions.md。801 采集 96,000 墙、54,985 个局面，八轮；802 先 4,096 墙检查再扩大到 48,000 墙，按座位和局面分组对比，训练完成。88 份导出一致。第一次 801 开发 183650000 起合批校验通过，Mac 又合盖休眠，6 进程 group timeout，废弃整批归档 table-incomplete/，禁止使用不完整成绩。后续定时对局必须仍执行单步 500 ms 与每次有效运行 3,600 s 限制，未改变电源设置。
当前 11803 四川 B15 竞技场服务保持原样。62408 PID 53406 运行 bash build/b15/table_fresh.sh，每 20 秒检查盖子和 build/b15/stop，开盖自动启动 801 新整批 183670000 复测，看 build/b15/table-fresh-test.log、recheck-table-fresh.log 和 brain/evidence/b15/table-fresh-test/recheck.json。1841 PID 79133 执行 bash build/b15/build_position.sh 的回归，尚需检查 build/b15/{all88,desktop-sc88}.log。76338 PID 80492 的 bash build/b15/position_screen.sh 等待 PID 53406 结束且开盖后自动核对 88 测试通过再跑 802 整批 183690000 起，看 build/b15/position-test.log、recheck-position.log 和 brain/evidence/b15/position-test/recheck.json。不要重复启动已存在进程，不要再次执行一次性 build/b15/install_position.py。时间可能因合盖维护唤醒而突然跳跃，先检查日期、盖子、进程和结果。用户之前已说开盖，系统之后多次合盖。不要调整系统睡眠设置。08:22 仍是合盖，已告知用户。当前 801 和 802 未取得正式复测成绩。
下一训练可从 154000000 起，开发从 183710000 起，独立 cs-01 保留 200300000 起。保持本地 CPU、每次有效运行上限 3600 秒、合计对战进程不超过八个；801 和 802 复测互相串行，各自六进程。因此若进行其他独立训练，要限制为两进程，直到不再有合批复测排队。每次先判定 build/b15/stop。项目开发其他线程文件不动，四川 sc-03 版原样保留。未达全部门槛不冻结。用户要求直到目标达成，侧聊建议没有授权放宽门槛或停止。验收脚本见前文。

08:23:38 已收取 1841，退出码 0，26 项与四川重放均通过，235 份编译依赖核对通过。62408 PID 53406 和 76338 PID 80492 两个等待进程仍活跃，系统显示 AppleClamshellState = Yes。不要重新开启这些进程。

## 08:35 更新
Mac 仍合盖。62408 PID 53406 和 76338 PID 80492 正常等待开盖，依次实测 801、802。不启动第二个。新实现 803 单张组学习 brain/lab/singles/（见 plan.md），在 154010000 起 4096 墙中，有 2476 盘触发，18068 个不同弃牌分支中 2081 盘存在分数变化，单看保留配对机会的改选降低了和牌率。原始 154000000 探针中的吃碰统计已改为实际成功动作，辅助计数有变化，结算和特征均未变化，正式探索与训练都用修正后的程序，见 README.md。154020000 起 128 墙已做扩展记录重放检查。当前 62486 通过 build/b15/learn_singles.sh 在 154030000 起 40960 墙用 2 进程按 64 墙一批落盘，末 4096 墙留出，查看 build/b15/label-singles.log 及 build/b15/singles-train 下的 .raw 数，共 640。85783 PID 84031 在等，采样结束后自动跑 build/b15/fit_singles.sh 末尾的 fit_set.py 并存档 fit.json，检查 build/b15/fit-singles.log。64655 是等待 fit.json 后自动执行 bash build/b15/build_singles.sh（内含一次性 install_singles.py，切勿重复）再自动运行 bash build/b15/screen_singles.sh。89 份导出和样本重放、26 项测试、四川归档后等待 PID 80492 完成且开盖，183710000 起 4096 墙正式开发对照。查看 build/b15/{audit89,build89,all89,desktop-sc89,singles-test,recheck-singles}.log。后续训练可从 154100000、开发从 183730000。不要动 11803。每次先检查 build/b15/stop；不要绕过 500 毫秒限制或改电源设置。所有现有定时评测等待条件和会话都要先核实。上次核对 08:35，子进程实际采样进行中，约 134/640 批。严守同时最多 8 个对战进程。

## 08:51 更新
62486、85783 均正常完成并收取，803 完成 40,960 个训练区间起点，22,540 组训练、2,498 组留出共 183,231 次完整分支。通过 89 份权重重导出、238 项依赖、607 条模型对齐、全部 26 项回归及四川重放，已记录 README.md 和 versions.md。不要再执行一次性 install_singles.py。实际有三个等待中的复测，08:51:22 系统 AppleClamshellState = Yes。62408 PID 53406 的 table_fresh.sh 等开盖；76338 PID 80492 的 position_screen.sh 等前者退出并检查开盖；64655 PID 84388 已完成构建转入 screen_singles.sh 等前者退出和开盖。11803 竞技场仍保留。勿重启已有脚本，勿更改电源设置。先查 build/b15/stop、date、ioreg、ps 与三个试验日志。分别看 build/b15/table-fresh-test.log、position-test.log、singles-test.log 及 recheck-table-fresh.log、recheck-position.log、recheck-singles.log。全新的开发墙需从 183730000 起，训练从 154100000 起，原六项和独立墙隔离规则不变。最多同时额外两进程。单张模型的留出表现不能证明有实战收益，下一阶段要结合各组的攻防退化和同墙配对结果，避免仅调阈值。当前默认及四川配置不变。

## 08:56 更新
08:19 起电源日志确认接电且完全唤醒，盖子状态未跟随，已终止三个仍等待的旧包装进程 62408、76338、64655，各自均未开始对应复测，均已收取。现 67711 PID 90383 的 build/b15/awake_queue.py 串行执行原三组复测，开始前检查用户活动或开盖、停止标记，每组仍使用六进程。勿重复启动。11803 保留。801 整批已完成，802 运行中。离线 direct.py 五折与留出均失分，43709 已收取。

## 09:03 更新
67711 顺利完成 801、802、803 全套并已收取。README.md、versions.md 与 fixed-794.json 已更新。794 四批合并按同墙各 65,536 盘，比 B14 高 5.80%，净分、高分率与相对增益尚不足。65230 运行 position_repeat.sh 在 183730000 起复查 802（每版 49,152 盘，六进程），已通过批量核对。8743 运行 brain/lab/futures/collect.py，多次后续牌序的新方法，原 154100000 起 128 墙复现一致，24673 已收取。154110000 起 4,096 墙的试验，前 1,536 墙两进程，剩余 2,560 墙在 position-repeat/recheck.json 出现后切换八进程。日志 build/b15/{position-repeat,futures-pilot}.log。勿重启。11803 保留。下一次训练 154120000 起，开发 183750000 起。原 500 毫秒，按实验 3600 秒。保持 200300000 起独立验收封存。

## 09:07 更新
65230 与 8743 结果及退出码 0 已收取。802 复测比同批 794 低 0.031 分，未复制初筛。多次结算试验降噪通过。44594 自 09:07:22 运行 build/b15/futures_train.sh，八个进程正在生成 154120000 起 24576 墙 768 批，每批 32 面，末 4096 墙单独留出，计划见 brain/evidence/b15/plan.md。看 build/b15/futures-train.log、build/b15/futures-train/*.raw 数、build/b15/futures-fit.log 和 fit.json。已用 128 墙探针跑通两种训练的流程，梯度核对通过，正式训练结束才允许执行一次性 build/b15/install_futures.py 并构建。勿干扰 11803。未使用独立验收墙。

09:08:19 会话 58519 正在等 44594 的 bash PID 93578 结束。之后如果生成 fit.json，自动执行 build/b15/build_futures.sh（含一次性 install_futures.py，切勿重复），再按条件执行 build/b15/screen_futures.sh 做 183750000 起复测，仍需检查退出码和证据。留意 build/b15/{audit91,build91,all91,desktop-sc91,futures-test,recheck-futures}.log。训练用完 154144575，下组从 154160000 起。开发下组从 183770000 起。四组内核和模型文件由构建脚本安装，其余不要动。当前定时任务待命，勿重复启动。

## 09:32 更新
44594、58519 均成功完成，已收取。804、805 编译入实验分支，91 份导出一致，240 项依赖、26 项回归和四川归档通过，勿再执行 build/b15/install_futures.py。完整复测 183750000 起 4,096 墙且 pairs.json 已存档，805 比 794 净分低 0.0192、放铳下降同时和牌减少。直接优化与逐牌残差网络已经训练存档并按计划未入实战，详见 README.md、versions.md。11803 保持不动。新 54846 正运行 bash build/b15/window_samples.sh --train，154180000 起 131072 墙共 1024 批（每批 128 墙），查看 build/b15/pung-window.log 与 build/b15/pung-window/*.raw。到 09:32 已约 471 批。此为新的训练标记，固定后续事件估计碰碰胡的可达性。brain/lab/pung_window/fit.py 已完成在探索数据上核对梯度，待采集完成用 .venv/bin/python -u brain/lab/pung_window/fit.py 训练并将 fit.json model.json 存档。见 plan.md 门槛。所有实验前先查 build/b15/stop，8 进程、本地、3600 秒上限不变；长沙开发新墙从 183770000，训练从 154320000，独立验收依旧封存。

## 09:37 更新
54846、54250、83835 已收取，806 训练及前置检查通过。不要重复执行 build/b15/build_window.sh 或一次性 install_window.py。92 个权重与 243 个依赖核对完毕，26 项回归、四川重放、合批 768 盘一致。4318 执行 bash build/b15/screen_window.sh，六进程在 183770000 起 4096 墙比较 806，使用 build/b15window/regional_score。看 build/b15/{window-test,recheck-window}.log。成功后用 .venv/bin/python brain/lab/actor/aggregate_794.py 合并原 794 对照（包括测试通过的等效开关），然后更新 README 和 versions。11803 正常保留。下轮新开发从 183790000，训练从 154320000。独立封存不动。

## 09:42 更新
4318、49572 已收取，806 未过。原固定 794 七批 147,456 盘汇总增益 4.44%（1.82%–7.10%），和牌 35.30%、放铳 10.535%、高分 9.21%。新墙完成 797 补测，原两次超时仍无效，第 5 组有小幅收益。87449 Bash build/b15/retention_repeat.sh 在 183810000 起 16,384 墙新开发复测，六进程，检查 build/b15/retention-repeat.log、recheck-retention-repeat.log。下轮开发从 183830000 起，独立验收仍未动。每次先检查 build/b15/stop。11803 仍保留。

## 09:49 更新
87449 成功完成，797 第 5 组相对 762 复测差 0.00197、标准误 0.00189，未确认提升。82450 清一色检查取得 42 个新增机会，低于 50 个，不扩大。接和新试验 brain/lab/continue_win，重用了 brain/lab/futures/reshuffle.hpp，后者从 futures/collect.cpp 移出，下次构建应重新跑 futures_collect 154100000 128 比较新旧 probe1.raw。初次 24853 数组越界已修复，预检已核对两遍输出一致。98120 通过，653 个等待更有利的训练局面。新 23076 自 09:49:29 运行 bash build/b15/continue_samples.sh --train，154360000 起 98304 墙，末 8192 留出。八个工作进程。查看 build/b15/continue-win.log、build/b15/continue-win/*.raw（共 768 批）。下一次新训练从 154480000 起，开发 183830000 起，独立 cs-01 保留。四川不变，竞技场 11803 保留。注意检查 build/b15/stop。

## 09:58 更新
23076 数据采集完成，continue_win/fit.py 条件通过第 0 组（只优化净分）。已接入 807，81154 与 14951 退出成功，93 份导出、246 项依赖、26 项回归、四川重放及四种 128 墙重放都一致。5510 正运行 bash build/b15/screen_continue.sh，用 build/b15continue/regional_score 在 183830000 开始 8192 墙复测 807，对照 794。11340 运行 brain/lab/actor/replay_794.py build/b15/continue-bin/high，只回放七组同墙 794 和 B14 高分，二进程。看 build/b15/{continue-win-test,recheck-continue-win,high-794}.log。794 七批逐盘得分分解已归档，见 fixed-794-income.json 和 README.md。11803 正常保留。新开发从 183850000 起，新训练从 154480000 起，独立墙封存。仍需更新 807、七批重放结果到 README 和 versions。

## 10:02 更新
5510、11340 已收取，均成功。807 在完整实战中比 794 多得 0.01276 分，但和牌低 1.11 个百分点、放铳高 0.24 个百分点，六项全未通过。七批 27,508 盘高分局全部重放，794 清一色少了 665 盘，碰碰胡和七对却有所增加，具体见 high-794/summary.json、README.md。为此用新训练墙估计 B14 与 794 在保留同花色上的分歧，三条分支全部打到真实结算。14942 预检已收取，45 个触发局面两次一致。84897 运行 build/b15/suit_choice_samples.sh，154481000 起 16,384 墙，查看 build/b15/suit-choice-check.log。计划接下来可从 154500000 起训练，开发从 183850000，独立验收封存。不要改变默认或四川，11803 保留。

## 10:05 更新
84897 结果已归档，清一色真实分支扩大条件通过。26367 自 10:04:01 运行 bash build/b15/suit_choice_train.sh --train，PID 14819，八进程。154500000 起 131,072 墙共 1,024 批，末 16,384 墙留出。看 build/b15/suit-choice.log 与 build/b15/suit-choice/*.raw 计数。3488 正等待 PID 14819 退出，随后验证 summary.json 再自动执行 build/b15/suit_choice_fit.sh，将模型与检查结果存档至 brain/evidence/b15/suit-choice，勿重复启动。拟合代码在独立试验样本上跑通过维度、系数重建检查。拟合后看 build/b15/suit-choice-fit.log 和 fit.json 的 advance，只有两个分区实际净分都为正的方案才进实战。已有脚本不包含下一步接入。预期编号 808。下组开发墙从 183850000 起，新训练从 154650000 起。先查 build/b15/stop，最多八个对战进程，单实验上限 3600 秒，未改系统电源。11803 保留。

## 10:13 更新
26367 和 3488 已收取。清一色 808 训练 131,072 墙完成，40,229 个训练分歧、5,854 留出。条件选择九组都通过实战前检查。新代码已接入，24779 正在运行 build/b15/build_suit_choice.sh，94 项导出、探针重放通过，26 项回归正在进行。完毕后 bash build/b15/screen_suit_choice.sh 在 183850000 起 4,096 墙复测，六进程。日志 build/b15/{audit94,build94,all94,desktop-sc94,suit-choice-test,recheck-suit-choice}.log。严禁重复启动已有对局，先查 build/b15/stop、实际目录和进程。下一开发从 183870000 起，新训练从 154650000 起，长沙独立验收仍未使用。11803 保留。

## 10:20 更新
24779、3296 均已收取。94 份导出、249 项依赖、26 项回归与四川重放一致，808 九组在全新开发墙得分均低于 794。84701 原留出重放核对 5854 个原始分歧输入和三条分支结算、52686 个判断全部一致，原留出即使完整重放仍有正收益。58465 自 10:19:34 正在跑 bash build/b15/repeat_suit_choice.sh，六进程在 183870000 起 16,384 墙比较 794 和 808 的 2、8、1 组。程序 build/b15suitchoice/regional_score；日志 build/b15/suit-choice-repeat.log 和 build/b15/recheck-suit-choice-repeat.log。不要重复启动。成功后 .venv/bin/python brain/lab/actor/aggregate_794.py --ten 汇总固定 794 和两对照模型的十批原始表，含七批，不另加。新开发从 183890000 起、训练从 154650000 起。独立墙未用，继续检查 build/b15/stop 和 11803。四川冻结不动。

## 10:28 更新
58465 成功完成，固定 794 十批汇总 fixed-794-ten.json 已核对：每版 262,144 盘，B13 每盘 0.94578，B14 每盘 1.15098，794 每盘 1.18349，增加 2.82%，95% 开发区间 0.86% 至 4.77%，和牌 35.24%、放铳 10.45%、高分 9.20%，放铳支出 0.23364，三项实测未过。808 新每版 65,536 盘也未达标。README.md、versions.md 已更新。新方向 brain/lab/bellman 已写入 plan.md，154650000 起核对。11803 保持，其他实验先检查 build/b15/stop；新开发 183890000 起，独立主验仍未启动。

## 10:30 更新
92677 重放与 54643 小试已成功收取。83077 PID 23002 自 10:29:46 执行 bash build/b15/bellman_samples.sh --train 生成 65,536 面墙，最后 4,096 留出。25330 等 PID 23002 退出后核实归档成功再调用 bash build/b15/bellman_fit.sh 训练两套 8 轮网络。不要重复启动，检查 build/b15/bellman/*.raw 共 1024 批，build/b15/{bellman,bellman-fit}.log 和 fit.json。训练脚本已经在 128 墙探针验证投影形状和留出标签。预定满足条件则同时比较 csBellmanOne 和 csBellmanFour，注意保留加分使用固定 794 原选择，旧 785 先验，不能把 762 标记混用。新训练从 154740000 起，新开发 183890000 起，独立从 200300000 起封存。11803 正常保留。当前未满足长沙独立验收资格，目标保持 active。

## 10:34 更新
83077 和 25330 因合盖休眠在 10:33:06 至 10:33:15 出现八次同时超时，均已收取。初次中断的 443 个文件全部单独留在 build/b15/bellman-incomplete，日志和计划已归档，不进入训练。重新唤醒后于 10:34:20 用 5149 执行 bash build/b15/bellman_retry.sh，使用相同二进制和原定纯训练区间从头完整运行，成功的每批生成 .ok 摘要。先检查会话，不能重复启动，查看 find build/b15/bellman -name '*.ok' |wc -l、build/b15/{bellman,bellman-fit}.log，检查摘要和 1024 批全部成功后自动运行拟合脚本。若再次因睡眠失败，先收取确认无同进程且已完全唤醒，按 plan.md 运行同一 retry.sh，checkpoint.py 将检查已完成的 .ok 再续生成未完成训练批次，并保留每次耗时与不完整数据。限时不变，未动独立验收。不启动其他对战工作直到八进程采样结束。11803 保持。

## 10:46 更新
5149 已成功重放 1024 批并训练两版，均有小幅预测改善，提前指定的升级条件通过。84102 成功完成 96 份导出、251 个依赖、26 个回归、四川重放和样本一致性核对。85414 自 10:46:16 自动串行执行 bash build/b15/screen_bellman.sh，含 bellman-test 每版 16384 盘和 bellman-large 65536 盘，固定对照 762 和 794，809 与 810 先用六组筛选。勿重复执行。每次查看 build/b15/{bellman-test,bellman-large,recheck-bellman-test,recheck-bellman-large}.log 及 brain/evidence/b15/{bellman-test,bellman-large}/{recheck,milestones}.json。结束后分别运行 .venv/bin/python brain/lab/bellman/intervals.py brain/evidence/b15/bellman-test 以及同名 bellman-large 用于配对区间。侧聊最新用户建议增加近期和进阶里程碑，已在 plan.md、versions.md 单独列示，正式目标不变。用户关心各模型特点及攻防提升。下一开发 183930000 起，训练从 154740000，独立主验墙封存；11803 保留。

## 11:00 更新
85414、53929、39022 已完成并收取。810 的原第 5 组小批得分提升 9.04%，B13 放铳支出 3611，810 放铳支出 3613，近期里程碑未过。扩大新墙每版 65,536 盘，762、794、810 得分相对 B14 提升分别为 5.33%、2.79%、1.35%，没有组满足近期、进阶或正式目标，配对区间、逐盘收入、十批敏感性测算见 README.md、versions.md 和 fixed-794-income-ten.json。侧聊建议保留原门槛，分开记里程碑。新方向为以 762 为起点，比较在首次分歧时切换到 794 的当步选择与后续行动的独立影响。
5109 PID 36136 运行 bash build/b15/switching_samples.sh --train，共 1,536 批，每批 64 墙（154760000 起 98,304 墙，末 8,192 墙留出），参见 build/b15/switching.log 和 find build/b15/switching -name '*.ok' |wc -l。14709 等 PID 36136 退出确认归档后自动运行 build/b15/switching_fit.sh，生成 build/b15/switching-fit.log 与 brain/evidence/b15/switching/{model,fit}.json，待检查结果。两项不要重复启动。若意外中断，先查进程与 Mac 电源日志；仅成功的 .ok 受信，按 brain/lab/shard_training.py 逻辑同一采样脚本可以续跑。每次先检查 build/b15/stop。新开发墙 183930000 起，新训练 154880000 起，独立 200300000 起封存。下一版本号可用 811。11803 服务保留。原六项必须同一新配置、同一批同时通过再进入独立验收，不得按里程碑宣告原目标完成。

## 11:21 更新
5109、14709、46423、25342 训练和回归全部收取。811 实战未过，放铳 11.24%，没有扩测资格；另做了 9 批同墙 762 和 794 各 196608 盘配对，见 parents-paired.json，每版偏好已记录 README.md。11803 竞技场保留。新方向为 762 在末 20 张中不缩减听口时是否应换安全牌。23407 和 12030 已收取，8,192 墙中 912 处可切换，即时风险下降但和牌损失明显。28041 PID 44542 运行 bash build/b15/latecs_samples.sh --train，154900000 起 131072 墙末 8192 留出，2,048 个 .ok 标记见 build/b15/latecs/。9303 等 PID 44542 结束后自动跑 bash build/b15/latecs_fit.sh。查看 build/b15/{latecs,latecs-fit}.log 和 brain/evidence/b15/latecs/{summary,fit,model}.json，再按计划决定是否实战（新开发从 183970000 起）。共享成对回归已加权且确认单位权重与原版结果一致。若有新模型，可用 812。新采样从 155050000 起，独立 cs-01 仍未动。全部实验先检查 build/b15/stop，八进程和每次 3600 秒上限，500 毫秒时限不变。

## 11:27 更新
28041 和 9303 已收取，末段防守八套方案折外均损失净分与和牌，按计划不进实战。新方向 812 为按四类决策分别使用 762 或 794，完整跑十六种组合。51354 已收取，97 组导出、255 项依赖、26 项回归、四川重放及 probe 一致。54575 自 11:27:30 正运行 bash build/b15/screen_families.sh，六进程。183970000 起 8,192 墙，合格才自动跑 184000000 起的 16,384 新墙。查看 build/b15/{families-test,families-effects,families-large,recheck-families-test,recheck-families-large}.log 和 brain/evidence/b15/families-test/{recheck,milestones,effects,selected,intervals}.json。首轮 mask 的位 0 弃牌，位 1 吃，位 2 碰杠，位 3 和牌与起手；1 代表 794。0 是 762，15 是 794。再次复测顺序为 0、15 和入围者，详见 plan.md。勿重复启动。下轮新开发从 184020000，训练从 155050000，独立墙 200300000 起封存。检查 build/b15/stop 和真实进程。11803 竞技场服务保持不动。临时文件均在 build/b15，未推送，默认 B11 与四川不变。

## 11:48 更新
54575 复测成功完成，812 第 2 组从初筛收益 +8.89% 回落到 +3.04%，各档未过，已写入 README 与 versions。96629 预检和 43581 小试已收取。新训练 brain/lab/compound 计划把响应同时与成功后的实际弃牌建模，按层等权。新增 brain/src/b15_legal.hpp::choices(bool includeForcedDiscard=false) 只显式允许单个强制弃牌，旧调用不变。build/b15compound 已完成 --target compound_collect，但仍需编译全部运行回归。96304 PID 55802 从 11:46:57 运行 bash build/b15/compound_samples.sh --train，在 155060000 起 32768 墙，共 512 个 .ok 检查，末 4096 墙留出。10187 等待 PID 55802 后自动跑 bash build/b15/compound_fit.sh，留意 build/b15/{compound,compound-fit}.log，查看 brain/evidence/b15/compound/{summary,fit}.json 的 advance。单轮小试训练端梯度通过。若满足实战条件可接入新编号 813。务必检查 build/b15/stop，八进程 3600 秒限制。11803 服务保持。新训练从 155110000 起，开发从 184020000 起，验收从 200300000 起封存。

## 11:55 更新
96304、10187、93124 完成。98 组导出、259 项依赖、26 项回归、四川重放、联合模型两版成功吃碰 698 次弃牌一致。86011 从 11:54:38 运行 bash build/b15/screen_jointcall.sh，六进程。184020000 起 8192 墙，若两套 813 任一高于 762 净分或高分提升且放铳下降，自动在 184040000 起 16384 墙扩测。顺序 762、794、813 兼顾攻守、813 强调高分。检查 build/b15/{compound-test,compound-large,recheck-compound-test,recheck-compound-large}.log。下轮开发 184060000、训练 155110000、验收 200300000 起封存。11803 服务保持。开始新任务先查 build/b15/stop。

## 12:00 更新
86011 初筛结束并自动在 12:00:14 开始 compound-large 184040000 起 16,384 墙，六进程。813 净分比 762 多 0.00729，标准误 0.02421，未通过。12676、20560 完成。brain/lab/pair_gate 新试验以 762 门清多对首次可碰为起点，具体门槛和墙号见 plan.md。69360 两进程运行 bash build/b15/pair_gate_train.sh，自 12:00:41 使用 155120000 起 65,536 墙，检查 build/b15/pair-gate/*.ok 共 1024，训练末 8192 墙留出。采集器编译在 build/b15pairgate，通用 shard_training.py 支持 1–8 个进程。本轮实验照看 86011、69360，11803 原服务保持。下一训练墙从 155200000，开发 184060000，验收 200300000 起封存。开始前检查 build/b15/stop。

## 12:08 更新
86011 仍在 compound-large，预计先完成候选再跑 B14、B13。63053 等待同一脚本结束后跑 bash build/b15/expand_813.sh，计算 813 新墙分项及十三批 762、794、B13、B14 比较，查看 build/b15/{payoffs-813-large,extended-parents}.log。813 初筛分项已归档 README。69360 正在两进程跑门清训练，66140 监听其成功结束后跑 bash build/b15/pair_gate_fit.sh，检查 build/b15/pair-gate-fit.log。1121、62639 已收。futures 已有训练资料重查三条牌序选动作在另一条表现下降，诊断已归档。新采集器 brain/lab/replicas 编译在 build/b15pairgate。72655 等待 86011 退出后自动 bash build/b15/replicas_check.sh，先两次 155200000 起 128 墙重复性核对，再六进程与门清训练并行，155201000 起 2048 面训练墙每次对比两个预先确定的打法，在 16 条后续牌序上完整结算。所有任务先检查 build/b15/stop。原服务 11803 不动。新训练从 155210000，开发 184060000，验收 200300000 封存。继续核对 813 复测并写 versions.md，复查门清训练留出门槛和 16 牌序小试的扩大条件。

## 12:16 更新
86011、63053、69360、66140、72655、1121 均完成。813 复测净分低于 762 约 0.05 分，门清 6 种偏好训练折外全部未过。十三批同墙 393,216 盘每版已更新 README 和 versions。16 牌序小试达到扩大条件。25107 PID 67522 从 12:15:07 运行 bash build/b15/replicas_train.sh，8 个训练进程，155210000 起 16,384 墙，末 3,072 墙留出，预计约 10–14 分钟。在 build/b15/replicas 查看 *.ok 共 256 个及 build/b15/replicas.log。拟合脚本 build/b15/replicas_fit.sh 需要前序完成，输出 build/b15/replicas-fit.log 和 brain/evidence/b15/replicas/fit.json 的 advance。新采集器、门清组在 build/b15pairgate 编译，尚需正式接入后完整回归。模型如过留出方可实战，814 未占用。新训练墙从 155240000，开发 184060000，验收 200300000 仍封存。若上游任务已自动开始，勿重复启动。新实验先检查 build/b15/stop，11803 服务不动。

## 12:23 更新
25107 PID 67522 继续八进程采集（build/b15/replicas 共 256 个 .ok），19175 已排队，前序成功后会自动 bash build/b15/replicas_fit.sh。拟合脚本完成训练冒烟和标签隔离检查。另有 85056 在同一前序成功退出后自动跑 bash build/b15/inverse_new.sh，六进程、155240000 起两次同一 128 墙及 155241000 起 8,192 面新训练墙，日志 build/b15/inverse-new.log，检查校验前后无需复制未验证数据。若要实战，必须先看 build/b15/replicas-fit.log 及 brain/evidence/b15/replicas/fit.json 的 advance，先写 plan，等待 85056 结束腾出进程数。181~184 开发墙下一轮从 184060000 起，训练从 155260000，验收从 200300000 起封存。69677 和 22508 已收取。对手末次弃牌逆向核对及风格分类仅用旧 belief 训练记录，见 brain/lab/inverse_play 与 brain/evidence/b15/inverse-play。85056 检查 32 份公开假设的加权估计对比原样本，手牌持有均方误差及和牌风险均方误差均下降才考虑进一步。有停止请求不启动新实验，build/b15/stop 先检查。11803 原服务不动。

## 12:28 更新
25107、19175、85056 已收取。16 次结算模型通过留出的只有模型 4 的两种防守评分，已接入 814，参数 [6,k]+[0]*21+[814]，k=0/1/2/3 分别 762、794、814 净分和攻守。对手手牌反推的三种加权方式在 8192 面新训练墙上持牌均方误差和接和风险均变差，按计划不接入。11273 PID 70630 自 12:28:15 运行 bash build/b15/build_replicas.sh，99 份权重检查通过。43543 自动等待前序成功后运行 bash build/b15/screen_replicas.sh，184060000 起 8192 面开发墙，符合预设条件才会扩大 184080000 起 16384 墙，6 进程。查看 build/b15/{build99,all99,desktop-sc99,replicas-test,replicas-large,recheck-replicas-test,recheck-replicas-large}.log。扩测后应补充对 762 的成对变化，更新 README、versions，原目标不变。11803 保持。新开发从 184100000，训练 155260000，独立验收 200300000 封存。先查 build/b15/stop，不重复启动。

## 12:39 更新
11273、43543 已收取。814 两套实战都损失净分和高分，未过扩大条件。原同批十三批的高分及收入诊断见 parents-offense-13.json。56744 首次缺 actor 头文件，已补，21224 和 4607 通过一致性、小试。新方向 brain/lab/gpi 三种当前动作和三种后续策略组合，各自均可为 762、794 或 B14。6037 PID 75913 自 12:37:49 正跑 bash build/b15/gpi_train.sh，看 build/b15/gpi/*.ok 共 1024，训练 155270000 起 65,536 墙，末 8,192 墙留出。build/b15/gpi_fit.sh 将在成功采集后拟合并输出 build/b15/gpi-fit.log 和 brain/evidence/b15/gpi/fit.json。新模型若满足条件可接 815，实验前须 check build/b15/stop，严格六项，八个进程且每试验不超过 3600 秒。11803 原服务不动。新训练从 155350000，开发 184100000，验证 200300000 仍封存。

## 13:03 更新
6037、34977、19448、80219、32714、74493、9661、63323、41942、28189 完成。GPI 三种策略组合 4 组留出均未过，已无法大牌的普通牌阶段只有 157/8192 个局面净分不同，未扩大。首次吃牌的阈值训练 131072 墙含 40378 个训练位置，岭回归及独立分叶决策树八组折外未达到净分和和牌等条件。纯色多步估值仅改变 146/8192，未扩大。README 与 versions 新增所有证据、早期基线、模型区别和净分敏感性。新方案正在 45819 PID 83718 跑 bash build/b15/screen_high.sh，用已验 99 导出 26 回归以及四川重放的 build/b15replicas/regional_score 及 brain/lab/actor/screen_high.py，14 组 794 改变高分奖励的同墙对照含 762 及原 794，184100000 起 8192 墙。满足预定条件则自动扩大到 184120000 起 16384 墙。八进程。查看 build/b15/high-reward-test.log 及 brain/evidence/b15/high-reward-test 下 recheck、milestones、intervals、selected。下一新开发 184140000，训练 155720000，验收 200300000 仍封存。关注 build/b15/stop，不改变限制与目标。11803 原服务保持。此前全部未接入的试验为研究代码，编译单个采集器可 c++ -std=c++17 -O3 -Ibrain/include brain/lab/<dir>/collect.cpp build/b15replicas/libmingju_b15.a build/b15replicas/libmingju_core.a -framework Accelerate -o build/b15/<dir>-bin/collect，控制并发。未推送。四川保持原样。

## 13:12 更新
45819 完成。75 批 602 组截至 814 的同口径历史计数在 before-high-reward.json。原 794 四种高分奖励及三组攻守权重合计 14 组，13:03 至 13:09 跑完未达扩大条件。高分率最高 12.13%，总和牌率只有 21.89%。提高奖励到 14 得到高分率 10.75%、和牌 31.12%、放铳 11.46%。清点起手支付发现 794 和更激进的模型偶尔错过起手亮牌。已接入 815，复用既有 794 模型分别控制三个决策类别，固定 762 起手。47072 已收取，99 份权重与 263 项依赖、26 项回归与四川重放通过。22965 PID 86987 bash build/b15/screen_parts.sh，13:11:39 开始 184140000 起 8192 墙的 reward-parts-test，8 进程；若满足预先指定条件自动在 184160000 起 16,384 墙复测。11 组顺序 762，794，原 794 高分奖励 14，以及八组位掩码 0 至 7，最低位改变弃牌，其次吃碰，最高位有合法和牌时。实战完成后 .venv/bin/python brain/lab/reward_parts/effects.py 计算整墙配对的类别平均影响与区间，更新说明文档。下轮开发从 184180000、训练 155720000、验收 200300000 封存。新试验先检查 build/b15/stop，原服务 11803 保留。

## 13:19 更新
47072 和 22965 已收取。815 无扩大，brain/evidence/b15/reward-parts-test/effects.json 已重算，README 和 versions 已更新。主效应弃牌使和牌下降 2.324pp、放铳增加 0.627pp，吃碰和牌下降 1.387pp、放铳增加 0.272pp，后者净分 +0.01868 区间跨零。32957 和 57693 通过。新方向只学 794 与高分偏好在响应吃碰上的分歧，起手 762。18200 PID 90183 从 13:17:38 跑 bash build/b15/claim_reward_train.sh，155730000 起 196,608 面训练墙，3072 个 .ok 在 build/b15/claim-reward。58917 等前者成功退出会自动 bash build/b15/claim_reward_fit.sh，脚本已通过冒烟与输入隔离，关注 build/b15/{claim-reward,claim-reward-fit}.log 及 brain/evidence/b15/claim-reward/fit.json 的 advance。有入围才接 816，复测先登记。最新可用程序 build/b15parts/regional_score。下一开发从 184180000 起，训练从 156000000 起，独立墙 200300000 起封存，原服务 11803 保持。所有新实验查 build/b15/stop，原六门槛不变，八进程、单项 3600 秒、不花额外费用。不推送、默认不改。

## 13:30 更新
18200、58917、87584 完成。唯一入围 [2,1,1] 采用连续标签估计分组均值，交叉点至少 7 且原本过、建议改吃时按表改选。816 已接入，100 权重与 266 项依赖、26 回归、四川重放均通过，4974 个位置判断相同。18565 从 13:29:50 左右运行 bash build/b15/screen_claimreward.sh，8 进程在 184180000 起 16384 墙每版 65536 盘，顺序 762 原版、794 原版、起手用 762 而其他时刻照 794、816。进展 build/b15/claim-reward-test.log 以及 recheck-claim-reward-test.log。结束后核对 brain/evidence/b15/claim-reward-test/{recheck,intervals,milestones,effect}.json，effect.retest 为真按 plan 重新登记扩大复测；若正式全过按原先验收流程，不能用已用过开发墙替代。补 README 和 versions。新开发从 184210000，训练从 156000000，验收 200300000 继续隔离。所有新试验查 build/b15/stop。11803 原服务不动。

## 13:43 更新
18565 完成。816 比相同起手 794 只多 0.00218 分，CI 跨零，放铳 10.54%，未达到扩测要求。已归档。开始新学习路线。95081、94454 成功，96,000 面训练墙的 6 轮约束自我对弈共 1,183,074 个决策与 8,320,071 个选项，留出墙 12000 面。brain/lab/constrained/train.py 与 evidence/b15/constrained 有全量记录及每轮压缩权重，build/b15/constrained-r1至r6 的自生成 raw 已在无损压缩并逐片核对后保留为 .raw.gz。新版本 817/818/819 分别从 785 延续第 2/4/6 轮。77808 运行 bash build/b15/build_adaptive.sh（已执行勿重跑安装）及 bash build/b15/screen_adaptive.sh。build/b15adaptive/regional_score 核对 103 个权重、269 编译依赖、三版 1568 次评分和选择完全一致、26 回归和四川重放通过。13:42:26 起 adaptive-test，8 进程每版 8192 墙，顺序 762、794、785、817、818、819，满足 plan.md 扩大条件才自动在 184230000 起 16384 墙复测。看 build/b15/adaptive-{test,large}.log 与 brain/evidence/b15/adaptive-{test,large}/{recheck,milestones,intervals}.json。完成后执行 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python brain/lab/constrained/paired.py （如扩大再加 --large）存 vs-785.json，补充 README 和 versions。开始新训练墙从 156650000、开发 184250000，验收 200300000 封存。新实验先查 build/b15/stop，有 15GiB 余量须节约，八进程、每项 3600 秒。原 11803 服务保持。用户目标未达成继续。

## 13:51 更新
77808 已收取。817/818/819 对照均比 785 净分更低，未达扩大条件，vs-785.json 已验证。新训练从 785 开始，沿用前一阶段前四轮的效用权重。actor/paired_play.cpp 增加 --distinct 可选分支，主对局独立抽样不变，备选以 min(1,s/0.20) 概率从其余动作抽，s 代表其他动作总概率，训练乘 max(s,.20) 还原未裁剪贡献。90345 已完成 128 墙主局全部相同且不同动作分支从 400 到 808。94127 PID 6666 在运行 .venv/bin/python -u brain/lab/constrained/distinct.py，四轮分别 156700000、156800000、156900000、157000000 各 16000 面。build/b15/distinct.log 看进度。33230 会在前序自动完成后运行 bash build/b15/build_distinct.sh（含权重和代码安装，勿重复）及 bash build/b15/screen_distinct.sh。参考 build/b15/{audit105,build105,all105,desktop-sc105,distinct-test,distinct-large}.log，若完成则 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python brain/lab/constrained/paired.py --distinct （如扩测加 --large）生成 paired.json，前四行依次 817、818、844、845 对 785，然后分别 844 对 817 和 845 对 818。编号跳过 821–843 避免旧策略冲突。新训练起点从 157100000、开发 184300000、验收 200300000 封存。剩余空间要检查，原服务 11803 保留。执行新实验前检查 build/b15/stop，按计划八进程、单项 3600 秒。

## 14:01 更新
94127、33230 已收取。4 轮成对训练和 844、845 复测完成，105 组导出、271 依赖、26 测试及四川通过。新模型未通过，但对照 762 在 distinct-test 32768 盘净分 1.23297，+8.66%，和牌35.33%，放铳10.42%，高分9.494%，达近期未达进阶。88790 运行 bash build/b15/confirm_near.sh，从 14:00:06 固定原 build/b15distinct/regional_score 和参数，开发里程碑复核 184300000–184349999 五万面新开发墙，四座每版 200000 盘，8 进程。原始计划 stage-lock.json。构建对手表前会先输出两个候选的矩阵。查看 build/b15/stage-test.log 进度、ps -Ao etime,command |grep '[b]15distinct/regional_score'|tail -2。脚本自动校验并存 brain/evidence/b15/stage-test/ 下 comparison、recheck、milestones、intervals。完成后还有 .venv/bin/python brain/lab/actor/stage_audit.py 必跑，核对原始对局、对照和各座表现，写入 README 与 versions。该批留给里程碑复核，不能拿去训练、调参或替代正式验收。保留 200300000 起独立墙。下个训练从 157100000 开发 184360000。检查 build/b15/stop。原 11803 服务保留。约 13 GiB，不要生成大量冗余文件。

## 14:07 更新
88790 14:05:35 合盖睡眠一秒出现两个合批超时（184328085 和 184328014），整批作废归档。2877 从 14:06:27 跑 bash build/b15/confirm_retry.sh，完全相同策略和 binary，stage-retry-lock.json，184360000 起 50,000 面新开发墙，8 进程。查看 build/b15/stage-retry-test.log，完成后自动复制到 brain/evidence/b15/stage-retry-test 并运行 check_screen、milestones、intervals、stage_audit.py。核对 seat-audit.json 和 README、versions。新的开发墙从 184420000，训练仍从 157100000，200300000 独立保留。所有新实验先查 build/b15/stop，11803 保持。

## 14:27 更新
新侧聊已要求转达聚焦 762、保留 794 防守参考，用户未修改目标或下令停。2877 成功，762 新开发墙 20 万盘净分 1.18091、+3.80% CI 1.75%–5.96%、和牌 34.709%、放铳10.6595%、支出0.235985、高分9.371%。未过里程碑。794 1.16154、35.014%、10.399%、0.233975、9.201%。52334 复算此前 19 批每版 622592 盘（不含本次 20 万盘）结果与侧聊一致，见 parents-paired-19.json。762 每万盘比 794 多普通放铳 12.6 次，少大牌放铳 4.9 次，平均净分多0.02034、放铳支出少0.00291；比 B14 少19.35次高分接和。先研究如何少放小牌同时保住大牌防守、接和、自摸与普通和牌效率。暂不继续大规模新架构试验。README 和 versions 已更新。57353、40557 完成。小试 build/b15/small-loss-check 16384 墙有3958次 762 与 794 不同且 794 可减少普通风险保持听口，当步少普通放铳65次，整盘却多7次，接和大牌少26次。86638 PID 21194 自 14:25:38 用八进程运行 bash build/b15/small_loss_train.sh，157120000 起 131072 墙，末 16384 墙留出，build/b15/small-loss/*.ok 共 2048。build/b15/small_loss_fit.sh 脚本将在前序成功后自动启动，检查 build/b15/small-loss-fit.log 与 brain/evidence/b15/small-loss/fit.json 的 advance。若通过才接 846。下一训练从 157260000、开发 184420000、验收 200300000 仍封存。先查 build/b15/stop。11803 原服务不动。

## 14:52 更新
86638、11147 完成。762 只改一次普通放铳分歧在 28,242 个位置少 85 次普通放铳却多 21 次大牌放铳，少 38 次高分接和。两套折外入围在留出都损失净分。23882、77222、54156、57811 结束。65,536 墙 762 比 B14 少 339 盘到高分活听，少84次高分接和。1,316 处有未见张数更多的弃牌，新墙实战强制选张数更多的反而损失高分接和和自摸。主动放过大牌的全部 36 盘直和赚 340 分，原来等赚 616 分。37782、26826、82484 完成。普通接和 32768 墙小试记录 568 次，改成立即和牌多和 160 次，少自摸154次，少高分 33 次，少454分。21514 PID 31190 从 14:50:55 在跑 bash build/b15/take_small_train.sh，157440000 起 262,144 训练墙，末32768面留出，build/b15/take-small 共4096 个 .ok。75091 在等前序成功后自动跑 bash build/b15/take_small_fit.sh。检查 build/b15/take-small{,-fit}.log 及 brain/evidence/b15/take-small/fit.json 的 advance。若入围才接 846。仍以打磨 762 和守住高分接和、和牌和防大牌为优先，暂不做大范围架构尝试。下一训练从 158000000 起，开发 184420000，验收 200300000 封存。每次启动先查 build/b15/stop，八进程、本地实验 3600 秒。原服务11803保持。

## 15:15 更新
21514、75091 完成。762 在 4,102 处放过普通和牌，直接和多赢 1127 次却少得2845分，12组无入围。19批 116797 次大牌和牌回放，762 比 B14 少 1205 次高分接和，其中首吃清一色少 1774 次。51575、32294 完成。open-flush-check 首吃与后续分别替换 B14，均未同时增加清一色接和和高分接和。76042、42039 完成，closed-suit-check 门清主色至少六张、改弃外色单张，单次保留高分和牌增 43 次，普通少 155 次，放铳多 72 次，净分少 94 分。连续保留不扩大。59977 PID 41212 自 15:12:09 在跑 bash build/b15/closed_suit_train.sh，158440000 起 131072 面新训练墙，最后24576面留出，build/b15/closed-suit/*.ok 共2048。94663 等它完成后自动跑 bash build/b15/closed_suit_fit.sh 拟合，检查 brain/evidence/b15/closed-suit/fit.json 的 advance。10725 已编译下一轮按动作顺序分解差额的采集器，63726 也等59977完成后自动跑 bash build/b15/prefix_value_probe.sh，先128面两遍再158801000起16384面，8进程，build/b15/prefix-value-check/*.ok 共256。结果见 brain/evidence/b15/prefix-value-check/summary.json。继续打磨762，不降低目标。846未用，下一训练从159000000，开发184420000，正式验收200300000封存，先查build/b15/stop，11803原服务不动。

## 15:30 更新
59977、94663 结束。门清保同色 4/12 入围、均未通过留出。63726 完成，prefix-value-check 16,384 面分摊累计与原分差一致。99308 分别只改 B14 门清早期、794 首吃仍同色晚段弃牌，159001000 起 16384 面新训练墙均比 762 差。45499、44988 完成。762 的原标签来自 691 与多步替代，实战重新判断；replan-check 两种路线切换到 762 实际后续，有 12.81% 及 14.31% 净分差变化。57003 PID 47243 自 15:29:20 跑 bash build/b15/replan_train.sh，159330000 起 196608 面训练墙，最后32768面留出，3072个 build/b15/replan/*.ok。11519 会在完成后自动执行 bash build/b15/replan_fit.sh。查看 build/b15/replan{,-fit}.log、brain/evidence/b15/replan/{fit,summary}.json 的 advance，仅入围才接到 C++ 846 并按同墙四座全盘评估。下一训练从159800000，开发184420000，正式验收200300000封存；先查build/b15/stop，11803原服务保持。重点继续 762，794作防守参考。
