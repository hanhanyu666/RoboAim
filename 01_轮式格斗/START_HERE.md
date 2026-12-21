# 第一届AI机器人大赛 · 轮式格斗参赛包

本页是快速上手与交卷清单。完整赛程、纪律红线与机械奖评审见 [开赛提示词](PLAYER_PROMPT.md)，详细赛规、器材参数、供电与回放说明见 [参赛手册](RULES.md)。随时运行 `python clock.py` 查看当前阶段与剩余时间。

## 设计战车

在 `submissions/` 下建立本队目录。按参赛手册填写 `robot.json` 的车辆和接线字段。整车限重 **4 kg**，收拢后按车体 X/Y 方向实测总长、总宽，各不超过 **300 mm**。轮胎和全部装配须完整落入本队 **40 × 50 cm** 的出发区。[车辆配置语法](RULES.md#填好车辆配置) · [固定与接线语法](RULES.md#固定与接线)

可以合理参考 `designs/low-profile/robot.json`、`designs/starship/robot.json` 及历史比赛回放的机械、程序设计、工程思路与布线写法。但整车机械与程序须由本队独立设计完成，严禁直接复制、照抄或在基准文件上微调交卷。

组合轮胎按尺寸、胎皮厚度与 `design.wheels.hub_material`（默认 `pa6_cf`）计算质量和惯量，胎皮与轮毂均支持自定义配色。电池和硬件模块可用 90° 整倍数的 `roll`、`pitch` 竖装，并以 `yaw` 设置水平旋转。MaixCAM Pro 可选 `"case": "screw_base"` 和双孔螺丝固定。独立的 `luckfox-board` 可用扎带、热熔胶或魔术贴固定。具体语法见参赛手册。

车架、护板和铲子等结构实体写在 `design.parts` 中，可为各分件独立配色。开孔水平板可用 X/Y 凸形截面和 `plate` 同板 ID 表达，所有分片都参与验车。正式回放、碰撞和机械外观评审均使用通过验车的结构实体、器材和走线。 [结构与安装语法](RULES.md#填好车辆配置)

## 写两份程序

- **车载程序 `bot.cpp`**：读本车传感器，输出左右轮组指令，参考 [车载样例](sdk/example.cpp)。
- **场边程序 `crew.cpp`**：摆己方块、发车并按公开赛况决策重启，参考 [场边样例](sdk/crew_example.cpp)。
- **可选视觉程序 `vision.cpp`**：处理相机标签并通过串口传给主控，参考 [视觉样例](sdk/vision_example.cpp)。

复制样例时请按本车器件 ID 取读数，并按实测调整登台动作。车载程序在沙箱内每 `10 ms` 调用一次，单拍须轻量快速返回，避免阻塞超时。车载与场边程序各自使用独立接口，场边赛况仅供场边决策。

## 验车、自测与交卷

主办方已在 Windows 上用 64 位 Python 3.12 和 **Visual Studio Build Tools 2022 的 x64 MSVC** 编译通过官方样例。本机实测的编译器是 `cl.exe 19.44.35228`（工具集 14.44.35207），Windows SDK 是 10.0.26100.0。直接在普通 PowerShell 使用下面的 `run.py build` 即可，构建器会加载 C++ 标准库和 Windows SDK。将 `your-team` 换成本队目录名。

```powershell
python run.py validate submissions/your-team/robot.json
python snapshot.py submissions/your-team/robot.json --out output/your-team-preview.png
python run.py build submissions/your-team/bot.cpp --out submissions/your-team/bot.exe
python run.py build submissions/your-team/crew.cpp --out submissions/your-team/crew.exe
python run.py match --require-hardware --layout A --progress --blue submissions/your-team/robot.json --blue-bot submissions/your-team/bot.exe --blue-crew submissions/your-team/crew.exe --yellow starship --out output/your-team-vs-starship-A.json.gz
```

若在自己的终端里直接调用 `cl.exe` 遇到 C1083，提示缺少 `array` 或 `crtdbg.h`，请使用上面的构建命令。需要手工调用编译器时，可打开 Visual Studio 2022 的 “x64 Native Tools Command Prompt” 再编译。

`validate` 会标出全部可检测的装配与尺寸问题；`snapshot.py` 导出含 300 × 300 mm 验车框的四视图 PNG 用于检查外观与探头视野。把 `--yellow starship` 换成 `--yellow chanfei` 即可试打另一台公开基准；若使用视觉程序，编译 `vision.cpp` 并在试打命令加 `--blue-vision`。

**交卷终检清单**：最后一次修改后务必复跑 `validate`、重新编译，并用 `--require-hardware` 测通 `start_poses` 中的 `--layout A` 与 `--layout B` 两套摆位。`submissions/your-team/` 顶层只保留当轮最终的 `robot.json`、`bot.cpp`、`bot.exe`、`crew.cpp`、`crew.exe`（可选 `vision.cpp`/`vision.exe`）和 `notes.md`，历史备份请存到 `backups/` 等单独目录以免干扰收卷。

车体、源码和可执行程序严格按截止时间收卷，超时修改不计入当轮成绩；若倒计时结束时正在整理 `notes.md` 总结，主办方可酌情给予少量延时并单独留存。比赛使用截止时刻封存的车体和程序。
