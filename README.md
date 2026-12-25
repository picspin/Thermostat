# MR热统计系统 (MR Thermostat System)  
> Author: Xiaolei Zhu, zxl1412@gmail.com  

MR热统计系统是一个用于磁共振成像（MRI）热图分析的Python应用程序，可以从DICOM图像计算组织温度变化。

## 主要功能

1. **热图计算与显示**
   - 通过相位差重构（PRF）方法计算温度变化
   - 可调整窗宽窗位的温度图像显示
   - 移除坐标轴，适合医学应用的清晰显示

2. **ROI分析**
   - 手动绘制感兴趣区域（ROI）
   - 计算ROI内的温度统计数据（平均值、标准差、最大/最小值）
   - 保存和加载ROI掩膜，便于后续分析

3. **DICOM文件处理**
   - 批量加载DICOM文件功能
   - 自动识别实部、虚部图像和采集时间
   - 支持B0场图校正
   - 可选的运动校正功能

4. **结果导出**
   - 导出温度图为图像格式
   - 导出温度数据为NumPy或CSV格式
   - 导出ROI统计信息

5. **CEM43 热剂量（Cinema 序列）**
   - 序列完成后按 Sapareto & Dewey 1984 做体素级累积：CEM43 = Σ Δtᵢ · R^(43−Tᵢ)。整段 Δt 用该间隔结束时的温度，不重建间隔内的升温过程
   - T < 43°C 时 R = 0.25，T ≥ 43°C 时 R = 0.5；Δt 来自各期相 DICOM 的 AcquisitionTime
   - AcquisitionTime 缺失或间隔无效时停止并报告，不假定等间隔
   - 只有勾选运动校正（每帧相对第一帧的绝对温度）才显示 CEM43 图、ROI 温度曲线和累积剂量。未勾选时每帧是相邻温差加基线，界面只说明原因，不把该数当成 CEM43
   - 39°C、CEM43 = 2 和 CEM43 = 9 只是可选参考线，来源为 van Rhoon 等，Eur Radiol 2013 的 MR 射频安全建议，不是治疗完成
   - 低信噪比或无效温度的体素不累积。若掩膜排除了超过 95% 的有温度体素，摘要会写出比例，并说明单个亮像素可能抬高 10% 幅值阈值

## 系统要求

- Python 3.11 或更高。CI 只在 3.11 上测试；3.12 及以上未验证。
- 操作系统：Windows, macOS 或 Linux

从 GitHub Release 下载的是 `MR_Thermometry-windows.zip`，不是单个 exe。解压整个 `MR_Thermometry` 目录后运行里面的 `MR_Thermometry.exe`，不要把 exe 单独拷走（它依赖同一目录下的 `_internal`）。目前的 Windows 包没有代码签名。第一次打开时 Windows SmartScreen 可能提示“Windows 已保护你的电脑”或“未知发布者”。这不是安装失败，也不代表文件被改动：点“更多信息”，再点“仍要运行”即可。如果电脑由医院或公司 IT 管理，可能需要请 IT 放行。我们计划在符合条件后通过 SignPath 为 Windows 包签名，签名上线后会在 Release 说明里注明。

## 安装步骤

1. **创建并激活Python虚拟环境**（推荐）

   ```bash
   # 创建虚拟环境
   python -m venv venv
   
   # Windows激活虚拟环境
   venv\Scripts\activate
   
   # macOS/Linux激活虚拟环境
   source venv/bin/activate
   ```

2. **安装依赖项**

   ```bash
   pip install -r requirements.txt
   ```

3. **运行应用程序**

   ```bash
   python run.py
   ```

## 使用说明

界面文字是英文。下面用的是窗口上的原标签。

### 两帧温度
1. 主窗口分组 **Two-frame temperature** 里只有两次导入：**Load Baseline Sequence**（基线，原来的第 1 帧）和 **Load Sequence**（要比较的那一组）。需要 B0 时再点 **Load B0 Map DICOM**，B0 不在这两次导入里。主窗口没有四个 Real / Imaginary 单张按钮，也没有名为 “Batch Load DICOM Files” 的按钮。
2. 两帧温度用基线序列的第一帧对序列的第一帧。只导入了一个自带时间轴的序列时，第 0 个体就是基线，下一帧用来比较。然后点 **Calculate Temperature Change**。

### 序列（Cinema、CEM43、ROI 曲线）
1. 同一次导入可以是文件夹，也可以是文件。菜单 **File → Load → Load Sequence** 和 **Batch → Load Sequence** 与主窗口的 **Load Sequence** 是同一个入口；基线用 **Load Baseline Sequence**。
2. 对话框里 **Add Folder** 递归扫描文件夹，**Add Files** 直接加入 DICOM 或 NIfTI。不要求 `.dcm` 后缀。也接受 `.nii` 和 `.nii.gz`。
3. DICOM 的实部 / 虚部认 Image Type `(0008,0008)` 或 Complex Image Component `(0008,9208)` 里的 REAL / IMAGINARY，幅度 / 相位认 MAGNITUDE / PHASE。西门子和飞利浦常用的第三值单字母也认：`M` 幅度、`P` 相位、`R` 实部、`I` 虚部（必须是第三个值本身，`MPR` 不算）。标签没有时再看文件名或 Series Description 里的完整词 REAL、IMAG、MAG、PHASE。幅度加相位会合成 PRF 用的复数。相位：Rescale Slope/Intercept 不是 1 和 0 时，缩放结果必须落在 −π…π，否则拒绝；没有有效缩放时，只把无符号 0–4095 的整数码映射到 −π–π（4095 对应 +π，不是按 4096 份来分）。有符号的 −2048…2047 不映射。原始整数不会当成弧度。B0 只认独立词 B0、FIELD、MAP，不会因为描述里有 MAGNITUDE MAP 就把幅度图当成 B0。认不出的文件会在错误里写出文件名和看到的 Image Type、Complex Image Component。读失败的文件跳过，文件名出现在摘要里；路径不存在会写成 Not found，而不是 unreadable。
4. 一个 4D NIfTI 按体序当时间序列，第 0 个体是基线。SimpleITK 读出来的数组里，长度为 2 的那一轴是分量（优先轴 1，所以形状 `(2, 2, H, W)` 会当成两个时相的 real/imag，而不是两个层面）。默认 real/imag；文件名或导入时选了 Magnitude + phase 则按幅度/相位。3D NIfTI 只接受单层（可以有一个长度为 1 的层面），两个单层文件可以是一对 real+imag 或 magnitude+phase。同一次导入不要混 DICOM 和 NIfTI，混在一起会拒绝而不是接成一条时间序列。NIfTI 没有 Acquisition Time。文件头 `aux_file` 或 `ITK_FileNotes` 里可以写 `TE=<ms>;B0=<tesla>`。一次新导入会先丢掉上一次的 Echo Time 和 B0；这份数据里没有这些参数时，温度计算会拒绝，不会沿用上一份，也不会发明默认值。
5. 加载后状态栏右侧保持 “Sequence:” 帧数，例如 `4 real, 4 imag`。缺实部或虚部时写成 `(missing: real)` 或 `(missing: imag)`。基线导入也会在状态里写缺哪一侧。不完整的两帧缓冲会被清掉，不会拿上一次的帧接着算。Cinema / CEM43 用序列里按时间排好的各帧，第一帧就是参考。同一层、回波号不同、采集时间离组里最近一个回波不超过 1 秒的回波合成一帧。没有合成、但相距在 1 到 10 秒的不同回波号会在日志里写 not combined；更远的不再提示。后面重复同一回波号的单回波动态是普通时相，也不提示。有日期的采集时间按真正的时间排，只有 Acquisition Time 的文件排在有日期的文件之后。CEM43 缺 Acquisition Time 时仍拒绝，不会假设等间隔。

### 计算温度图
1. **Baseline Temperature (°C)** 默认是 37.0。
2. 按需要勾选 **Apply Gaussian Filter**、**Apply B0 Correction**、**Apply Background Drift Correction**、**Apply Motion Correction**。漂移校正默认不勾，阶数是 **Drift polynomial order** 的 1 或 2（默认 2，参考区盖不住两个方向时会降到 1）。画了 ROI 时，ROI 当作加热区，不参与拟合；没画时用外圈高信号带。它不自动找水模。参考相位贴近 ±π 时不减（分不清是缠绕还是很大的真实漂移），拟合残差大于 0.35 rad 时也不减。不做解缠绕。**Water–fat separation (fat internal reference)** 只有读到多回波后才能勾，用脂肪体素做同一套漂移内参；单回波时是灰的。这不是 Dixon 水图，也不是 QSM。B0 图校正仍在漂移多项式之后。运动校正的部位用 **Body part:**，选项是 Abdomen、Head、Joint，默认 Abdomen。**Use coarse liver ROI** 默认不勾，而且只在腹部并同时勾选运动校正时才参与配准。
3. 点 **Calculate Temperature Change**。配准在后台线程里跑，进度窗口不挡住主窗口，取消只丢掉还没应用的结果。

### ROI 分析
1. 在温度图上右键拖动绘制 ROI。左侧说明是 “Right-click and drag to draw ROI”。
2. 统计出现在 “ROI Analysis” 里，格式是 Average、Min、Max 和 Pixels。
3. 保存和加载 ROI 掩膜在菜单 **Tools → ROI Management** 的 **Save ROI Mask** 和 **Load ROI Mask**，不是主窗口按钮。主窗口上的 **Save ROI Stats** 只保存统计数字。

### 窗宽窗位
1. **Window Center (°C)** 是显示中心。
2. **Window Width (°C)** 是显示范围。
3. 点 **Auto Window** 按当前温度图调整。

### Cinema 和 CEM43
1. 先用主窗口 **Load Sequence** 装入至少两个时相（实部和虚部都要有，幅度/相位会先合成）。还没加载时，**Generate Cinema** 会提示先用 **Load Sequence**，并写明缺的是 real 还是 imag。
2. 点 **Generate Cinema**，或用菜单 **Batch → Cinema**。计算期间主窗口仍可操作（可以看图、画 ROI）；**Load Baseline Sequence**、**Load Sequence** 和 **Calculate Temperature Change** 会先被拒绝，避免把正在算的序列换成另一套。进度窗口标题是 “Generating Temperature Sequence”，可以取消。取消只停止下一帧，已经算出的帧保留。播放窗口标题是 “Temperature Map Cinema”，按钮是 Play、Stop、Save Video。
3. 未勾选 **Apply Motion Correction** 时会弹出 “CEM43 thermal dose”，说明不显示 CEM43，因为这时每帧是相邻温差加基线，界面不给出剂量数字。勾选运动校正后，每一帧相对第一帧，配准被接受的帧才会进入 “CEM43 thermal dose” 窗口。配准使误差变大或折叠的帧会被丢掉，不会用上一帧填上。
4. 剂量窗口里的 **39°C reference line**、**CEM43 = 2 reference line**、**CEM43 = 9 reference line** 默认不勾。说明文字写明这是 van Rhoon 等 Eur Radiol 2013 的射频安全参考，不是治疗完成。主窗口上先画好 ROI，再点 **Update ROI curves** 更新曲线。剂量窗口和播放器都是非模态的。
5. **Generate Thermostat** 需要已经算完的 Cinema 序列和主窗口上的 ROI，窗口标题是 “ROI Temperature-Time Curve”。这个曲线窗口也是非模态的，打开时仍可以在主窗口画 ROI。

## 开发与测试

运行单元测试：

```bash
pip install -r requirements.txt -r requirements-dev.txt
QT_QPA_PLATFORM=offscreen python -m pytest
```

测试不连接真实显示器，但会建 Qt 界面。`tests/conftest.py` 只会 `setdefault("QT_QPA_PLATFORM", "offscreen")`；环境里已经设成别的平台时，它不会改回来，所以无显示的 Linux / SSH 不要省掉上面的环境变量。`tests/test_left_panel_layout.py` 会创建 `QApplication`、实例化 `ThermometryView` 并 `view.show()`。配准模块的单元测试不依赖 Qt。不要写成“模型状态测试只使用 QObject”。

勾选运动校正时，默认改为刚体对齐后再做约 40 mm 网格的 B-spline，相似度是半径 4 体素的局部相关，mask 是 Otsu 组织区再膨胀 12 mm。这会改变勾选后的温度图。`RegistrationConfig()` 仍是原来的单阶段 B-spline 和 Mattes MI，需要旧结果时显式传入。MIND 只有在配置里显式写 `metric="mind"` 时才启用，勾选框不会改用它，INR 也不变。它使用半径 1 的邻域自相似（2D 为 8 邻域，3D 为 26 邻域），采样步长默认 2 个体素：半径 1 已经覆盖相邻体素，步长 2 在每个内部邻域里留一个样本，又避免 Mattes 那种 10% 随机采样漏掉小结构。采样格在高索引一侧会空出最后一行/列；步长大于 `2 * radius + 1` 时，有的邻域里会一个样本都没有。两者都可以在配置里改，不改时就是这两个默认值。全局强度平移不改变这个描述子。归一化除的是整幅图的均值，不是逐体素邻域均值，这样和 INR 描述子保持同一个公式。moving 图像先变到固定网格再算描述子，邻域方向始终在固定图像上，旋转不会把通道对错。梯度是这次线性重采样的斜率，不生成整幅描述子梯度体。刚体和仿射的平移预热与完整求解共用 `iterations`，上报的迭代数不超过这个上限。mask 只按初始位姿取一次，初始偏差很大时可能直接失败。没有肝脏分割模型。运动校正勾选后的 mask 仍是 Otsu，不能把胸腹壁从肝脏里分开。界面上的部位选择默认是腹部，用 `liver_respiratory()`（刚体，再接约 40 mm 的 B-spline）。改成头部或关节后改用刚体预设：不用 40 mm 呼吸网格，也不用粗肝脏 ROI。头部和关节的掩膜仍是已有的 Otsu 再膨胀，没有新的肝分割。头部运动通常比腹部小，这只是预设理由，不是多期对齐已经验证；仓库里没有真实头部或关节序列。大幅屈伸可能失败，Cinema 仍丢掉该帧，不用上一帧冒充。另有一个默认不勾选的 “Use coarse liver ROI”：只有部位是腹部，并且它和运动校正同时勾选时，才改用粗肝脏 ROI。头部和关节即使勾着这个框，也不会改成 `mask_kind="coarse_liver"`。这个 ROI 用幅值 √(real²+imag²)，不用实部；没有虚部时才用 |real|。相位把组织实部变成负数或零时，实部会把 ROI 选成体壁，或直接报没有组织。配准度量本身仍然只看实部。这个 ROI 用图像四角估计空气噪声（四角中位数加 5 倍稳健标准差；四角不比内部更暗时改回 Otsu，避免没有空气背景的图被切空），把高于噪声的组织都留下。Otsu 在脂肪和肝脏之间切开时往往会只留下胸腹壁，这一步不会。然后再去掉约 20 mm 的体壁，只保留剩下的最大连通域。闭合半径是 `min(5 mm, 壁厚 / 2)`，用来补上被阈值断开的包膜，借来的外壳仍落在后面要删掉的壁里。它不是肝脏分割：体壁厚过 20 mm 会留下一圈，被组织包住的胃腔会被填上，脾或胃比剩下的区域更大时会选错。物体薄于这个壁厚时不去掉体壁，也不返回空 mask。`RegistrationConfig()` 和 `liver_respiratory()` 都不选它；代码里要写 `mask_kind="coarse_liver"`。只勾选这个 ROI、不勾选运动校正时，温度图不变。校正结果额外记录 NCC、MAE、位移和折叠比例，但这些数值不改变是否接受这次校正。界面上的运动校正在后台线程运行，进度窗口不挡住主窗口，取消会丢弃尚未应用的结果，不改变已经完成的配准。Cinema 只有在勾选运动校正时才配准，并且每一帧都以第一帧为参考；序列也在后台计算，进度窗口同样不挡住主窗口，取消只停止下一帧，已经算出的帧保留。另有一个必须显式启用的单病例 INR 容积校正（定位像投影轮廓加 MIND；不进入勾选框，也不进入温度计算），以及独立的低秩加稀疏分析；说明见 [docs/inr_volume_correction.md](docs/inr_volume_correction.md)。

Cinema 序列完成后会另外计算 CEM43。计算在 `mvc/models/thermal_dose.py`，不调用配准，也不读取 `RegistrationConfig`。它直接使用已经算出的温度图，不改配准、不改温度值。未勾选运动校正时，每一帧仍是相邻两帧的温差再加基线，不是相对第一帧的温度；这时不显示剂量数字，只报告原因，因为 CEM43 对温度是指数敏感，用温差去累加会把剂量低估几个数量级。勾选运动校正后，每一帧都相对第一帧，才显示 CEM43 图。剂量窗口、Cinema 播放器和 ROI 温度曲线都是非模态的，播放时仍可在主界面画 ROI 并刷新曲线。未勾选运动校正时仍然只说明为什么没有 CEM43，不显示那个数。Δt 只来自 DICOM Acquisition Time (0008,0032)；没有这个标签就停止，不会改用 SeriesTime，也不会换成等间隔。低信号体素沿用温度计算里已有的 10% 幅值掩膜，温度图本身不改。掩膜把超过 95% 的有温度体素排除时，摘要会说明比例，并指出单个亮像素可能抬高阈值。ROI 曲线只统计每一帧都有效的体素。39°C、CEM43 = 2 和 CEM43 = 9 默认不画，勾选后也只标注为 van Rhoon 等，Eur Radiol 2013 的 MR 射频安全参考，不能当成治疗完成。

推送和拉取请求会运行 `.github/workflows/tests.yml`：安装依赖、`compileall` 和 `pytest`。CI 显式设置 `QT_QPA_PLATFORM=offscreen`。测试不连接真实显示器，但会建 Qt 界面。

## 许可证

本项目采用[MIT许可证](LICENSE)。
引用本项目时请保留版权信息。
