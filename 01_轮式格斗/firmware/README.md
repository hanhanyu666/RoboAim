# 实车算法高级基准

从 `robot-arena` 运行以下命令。

```powershell
python run.py build
python firmware/verify.py
python run.py build sdk/crew_example.cpp
python run.py match --blue firmware --blue-crew build/crew_example.exe --yellow long --out output/firmware-match.json.gz
python firmware/verify.py --replay output/firmware-match.json.gz --trace output/firmware-trace.jsonl
```

编译器直接读取 2026 实车工程 `code/CombatCar_Code/User` 下的 `Task_Main`、`Task_Stage`、`Task_Danger`、`Track_Enemy`、`PID`、`StageModel`、`DangerModel` 和 `Motor`。修改或替换实车算法及模型后重新运行 `build`。生成的 `build/firmware.source.json` 保存源码、头文件、适配层和可执行文件的 SHA-256，可供比对每次对局所用的版本。用 `--out` 可同时保留多个版本进行回归对照。

Windows 适配层用 1 ms 虚拟时钟调度三个任务，保留任务内部的 `osDelay` 和原始 PWM 限幅。GPIO、IMU、小激光、视觉和雷达数据来自裁判发给该车的观测。开局根据裁判分配的队色模拟对应侧的发车手势。雷达实时缓冲和冻结缓冲都读取选手接口最近交付的整圈数据，驱动指令在每次裁判决策时更新。

默认验证用相同的传感器协议回放正前、左前、右前目标，检查两边开局反向驱动，以及追踪时左右轮差速的符号。目标偏离约 29° 时，验证两轮仍持续向前。`--replay` 会将指定队伍已记录的观测再次输入当前编译出的程序。可选的 `--trace` 输出状态机状态、模型调用次数、StageModel 特征有效位、模型标签及危险减速状态。`state_enter_ms` 使用车载时钟，重启后从零计时。`edge_suppressed` 表示临时光电屏蔽，`edge_type` 的 `0/1/2/3` 分别表示无、左、右、双侧触发。

## 仿真调优

```powershell
python run.py build --firmware-profile no-danger
python run.py build --firmware-profile tuned
python run.py match --blue firmware-tuned --blue-crew build/crew_example.exe --yellow long --yellow-crew build/crew_example.exe --seed 17 --out output/firmware-tuned.json.gz
python firmware/verify.py build/firmware-tuned.exe --replay output/firmware-tuned.json.gz --trace output/firmware-tuned-trace.jsonl
```

`no-danger` 仅关闭 `Task_Danger` 的随机森林减速，供单变量对照，运行时给 `--blue firmware` 额外传 `--blue-bot build/firmware-no-danger.exe`。`firmware-tuned` 也关闭该模型，索敌使用实车的 `Track_Enemy` 和 PID 轮指令，靠差速边走边转。桌面车载程序用雷达测距和 IMU 估计台沿余量和制动距离。车尾朝台内时先倒出转向空间，随后选定一条朝台内的斜线，通常转约 100°。台角会继续倒出空间，两侧都无短转路径时可朝台心脱困。台沿脱困保持到车体进入台内、朝向稳定且启用的光电恢复。`StageModel`、轮边光电以及实车发车和重登台程序继续运行。固件源文件和比赛物理参数可用原始 `firmware` 作对照。

`drive_mode` 记录每帧输出使用的控制路径，`match_ms` 是该帧在比赛回放中的时间。调优用的制动余量和转向增益以当前仿真为准。可用换边和不同对手检查掉台、在台时长及推块得分。

星河战舰的调优版默认忽略前铲的竖装黄光电（`edge_yellow/shovel`）。车身轮边的 `edge/body` 仍参与保护，回放也照常记录黄光电原始读数。`python run.py build --firmware-profile tuned --with-yellow-edge` 可以恢复这组探头。用 `--out` 可保留一份独立对照程序。`--trace` 的 `requested_pwm` 和 `output_pwm` 分别是桌面调优介入前后的左右轮 PWM。

用 `no-extra-protection` 构建星河战舰时，桌面程序在发令后的第一份有效 IMU 数据上初始化姿态并起步。索敌跟踪的基础值为 350 PWM，转向 PID 的比例和角速度阻尼增益随跟踪速度上调。目标偏角大时用更大的差速，并降低前进速度。目标对准且雷达持续跟住时，直线攻击为 850 PWM。攻击中，前铲一级黄光电任一侧报出台沿时，前进分量限到 500 PWM。近 200 ms 内检测到任意 AprilTag 时限到 350 PWM，同时触发一级黄光电则降到 250 PWM。转向继续由 PID 控制。铲下的平躺二级开关直接触发后退避边，巡台避边后退后的转向持续 250 毫秒。正常巡台速度为 180 PWM。

重登台期间每 20 ms 复核台面，包含贴墙前进、倒车和末尾转向。两颗平躺开关（`edge/body`）都看到表面时，可以按 StageModel 的台上判断确认，或用雷达定位和 IMU 确认车身水平且四轮轮心投影都在台面。切到台下状态前也会用这组读数复核，避免贴身交战时误进入重登台。确认回台后取消贴墙指令、清空台下投票并恢复平躺开关的后退保护。车尾有空间时，两轮给 −300 PWM 持续 180 ms。随后左轮 −550 PWM、右轮 +550 PWM 原地旋转 360 ms，到时直接交回正常索敌。平躺开关触发时优先避边。前铲竖装黄光电（`edge_yellow/shovel`）负责提前限速。 星河战舰按 3.20 kg 整车测试。开局沿用选手包的倒车登台时序，主推 650 ms，再低速倒车 100 ms，然后转向。底层碳板与台沿和地面的滑动接触沿用原登台导板的仿真摩擦系数 0.10。台上根据雷达定位、航向和轮距估算沿行驶方向的剩余空间，前进避边与倒车避边都限制朝台外的速度。

桌面索敌检查只在有效视野统计无回波点。车体和线束的量程内回波会给出最近距离，由固件原有的屏蔽角剔除。小于测距盲区或射线没有交点时会报无读数。有效视野仍使用 40 个无回波点与连续 6 个无回波点的限制。

每圈雷达只处理一次。近处的轮胎和车壳回波可以合并为同一个连续轮廓，仍须通过宽度和背景距离检查。完整且有明显背景间隔的车体轮廓可以首圈锁定，其他候选至少用两圈确认。两圈之间由 IMU 修正方位。跟踪过程中优先保留方位和距离连续的目标。

台下搜索时，车载程序连续 1.2 秒检测不到有效位移或转动就尝试脱困，朝空间更大的一侧短移 200 ms，随后继续原有的台下搜索流程。

```powershell
python run.py build --firmware-profile no-extra-protection
python run.py match --blue firmware-no-extra-protection --yellow firmware-2025-tuned --seed 23 --out output/starship-track-350.json.gz
```

桌面适配器从 `tag/body` 读取所有标签的 ID 和四个像素角点，按投影面积选取一枚交给原固件。仿真调优版用朝台内的转弯和短距离前进去绕己方块，并在 1.75 秒内合并同一己方标签的重复避让请求。推车长时间没有位移或台沿脱困时车身被抬斜，程序会尝试有限时倒车和转向脱离；雷达失去外墙时，可用至少三个相互一致的低位测距回波继续估位。整车被对方铲托离地面时，轮胎仍可能空转，场边程序可按规则判断是否请求重启。

`no-extra-protection` 版用己方标签的四个角点、97.5 mm 黑框边长和已知相机内外参自行估算方块相对位置。它用车体尺寸检查当前轮指令对应的行驶路线。己方块挡路时，先按雷达估计的台沿余量和车尾测距倒车，再制动，朝远离方块的一侧用两轮正反 550 PWM 原地掉头 360 ms，到时直接交回正常索敌。标签短暂出画时，根据 IMU 航向和轮指令继续估计方块的相对位置，最多保留 420 ms。`--trace` 中 `friendly_block_phase` 记录倒车、制动和转身阶段。同样的角点也提供给选手和国赛基准。

```powershell
python run.py match --blue firmware-tuned --yellow designs/cantilever/robot.json --seed 17 --out output/calibration/cad-demo-recovery.json.gz
python firmware/verify.py build/firmware-tuned.exe --replay output/calibration/cad-demo-recovery.json.gz --trace output/calibration/cad-demo-recovery-trace.jsonl
```

得科基准回放 `output/firmware-deke.json.gz` 中，蓝车在 3.260 s 收到右侧二级光电危险信号，直到 3.520 s 解除登台后的屏蔽才进入 `EDGE_ESCAPE`。19.280 s 的另一次触发发生在保护开启时，随后车头转向台内，固件仍持续倒车，19.700 s 掉台。两段可以分别检查光电触发时机和倒车方向。

`post-climb-edge-protection.patch` 是单变量对照，只把登台动作结束后的光电屏蔽从 500 ms 调为 0 ms。测试版编译在独立的源码副本中，原回放仍是实车固件基准。同种子对照回放在 `output/calibration/edge-blind-17.json.gz`。此补丁只解决保护启用过晚，仍需单独验证转向中固定倒车的脱困逻辑。
