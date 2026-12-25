# 给后续修改

本文件描述当前代码实际怎么分工，以及怎么跑测试和冒烟。不要按理想化的 MVC 去搬代码。

## 启动

`mvc/main.py` 的 `main()` 组装对象并显示主窗口。仓库里用 `python run.py`（把仓库根放进 `sys.path` 再调用 `mvc.main.main`）。`main()` 在创建 `QApplication` 之前调用 `configure_high_dpi()`。`icon.png` 留在仓库根：`ThermometryView` 用 `mvc/views/thermometry_view.py` 的 `../../icon.png` 找它，PyInstaller 的 `packaging/mr_thermometry.spec` 也用 `datas` 带上它，并带上 `mvc/views/thermometry.qss`。

`setup.py` 的 `mr_thermometry=mvc.main:main` 是 `console_scripts`，不打包 `icon.png`。用 pip 安装后再跑这个入口，窗口能开，但会打印 `Icon not found`。发布包不走这个入口。Windows 上 `console_scripts` 还会带一个控制台窗口；这里不改成 `gui_scripts`。

## 代码实际落在哪

温度公式在 `mvc/models/thermometry_model.py`（两帧 PRF、B0、滤波）。CEM43 在 `mvc/models/thermal_dose.py`：没有 Qt，不调用配准，也不改已经算出的温度图。DICOM / NIfTI 导入在 `mvc/models/sequence_import.py`。

`mvc/models/registration.py` 没有 Qt，可以用 numpy 在无界面测试里跑。`RegistrationConfig()` 仍是历史的单阶段 B-spline 加 Mattes MI。勾选运动校正时不用这个，而用 `RegistrationConfig.liver_respiratory()`。`mvc/controllers/thermometry_controller.py` 未注入配置时用 `default_registration_config()`，也就是腹部的这个预设。`mvc/controllers/background_work.py` 只把已经决定好的计算放到后台线程，不选择预设。

`mvc/models/cinema_model.py` 算序列各帧的温度。只有勾选运动校正才配准，并且每一帧相对第一帧。它同时 import 了 `matplotlib.pyplot`、`matplotlib.animation` 和 `cv2`，用来把序列存成视频，不是纯数据层。`mvc/models/thermostat_model.py` 是 ROI 温度-时间曲线。

`mvc/views/thermometry_view.py` 是主窗口，会发信号，但也持有序列文件列表和温度图，并 import 配准辅助函数。同文件里的 `ROIManager` 自己算 ROI mask。`mvc/views/thermal_dose_dialog.py` 是剂量窗口。左栏是 **1 Load**、**2 Process**、**3 Results**。窗宽窗位在图像上方。处理日志只看显式级别，不按消息里的关键词。样式只在 `mvc/views/thermometry.qss`。作者署名在 Help → About。File → Load 是唯一的加载菜单；Cinema 和 Thermostat 在 Tools。按钮能不能点仍只由相位刷新，不要另写一套 `setEnabled`。

`mvc/controllers/advanced_features_controller.py` 决定何时跑 Cinema、CEM43 和 ROI 曲线，序列默认不配准，除非勾了运动校正。它也自己建对话框、用 matplotlib 画图，不是只发一个“开始计算”的信号。

`mvc/models/liver_mask.py` 不是永远关着。腹部、运动校正和 “Use coarse liver ROI” 同时勾上时，粗肝脏 mask 会走到这个模块。只勾粗肝脏 ROI、不勾运动校正时，温度图不变。`mvc/models/mind.py` 只有配准配置显式写 `metric="mind"` 才用，勾选框不会打开它。`mvc/models/inr_registration.py` 必须单独启用，不进勾选框，也不进温度计算。

## 硬约束

来自 #41。打包、文档和界面清理都不得改变这些：

- 不改温度公式，不改 CEM43 公式、Δt 和拒绝条件。
- 不改配准预设。腹部默认 `liver_respiratory()`（刚体，再接约 40 mm 的 B-spline）。头部和关节是刚体（`RegistrationConfig.head()` / `joint()`）。无参 `RegistrationConfig()` 保持历史单阶段 B-spline。
- 不改默认部位。界面默认 Abdomen；没有部位选择时也按腹部。
- 不改 ROI 和 Cinema 的数值输出。
- 不宣称监管认证或临床可用性。发布说明保留「不能当成治疗终点」，见 `docs/release.md`。`setup.py` 不再标 `Development Status :: 5 - Production/Stable`。

## 按钮状态（#46 / #56）

本文件不实现显式状态机。#56 正在加 `mvc/models/app_state.py`。按仓库里有没有这个文件为准，不要和 #56 各写一套相反的做法：

- 还没有 `mvc/models/app_state.py`：按钮是否可点仍由 view 和 controller 直接改。不要在无关的清理里顺手加状态机。
- 已经有 `mvc/models/app_state.py`：按钮是否可点由那个相位推导，view 只按相位刷新。不要把 `setEnabled` 快照写回去，也不要恢复成散落的 `setEnabled` 当唯一依据。`sequence_busy` 应是 Cinema 相位的派生量，不要再做成 `ThermometryView` 上单独维护的动态属性。

## 测试

```bash
pip install -r requirements.txt -r requirements-dev.txt
QT_QPA_PLATFORM=offscreen python -m pytest
```

无显示的 Linux / SSH 不要省掉 `QT_QPA_PLATFORM=offscreen`。`tests/conftest.py` 只会 `setdefault` 这个变量；环境里已经设成别的平台时，它不会改回来。CI（`.github/workflows/tests.yml`）在 Ubuntu、Python 3.11 上显式设了 offscreen，然后 `compileall` 和 `pytest`。

测试不连接真实显示器，但会建 Qt 界面。`tests/test_left_panel_layout.py` 创建 `QApplication`、实例化 `ThermometryView` 并 `view.show()`。剂量对话框和序列流程的一部分测试也要 `QApplication`。配准单测本身不 import Qt。不要写成“模型状态测试只用 `QObject`”。

## 冒烟

打包冒烟不在 pytest 里，而在 `.github/workflows/windows-build.yml`。PR、push 到 `main`、以及 `v<数字>.<数字>.<数字>` tag 都会构建并上传 zip / DMG artifact。GitHub Release 只在这种 tag 上发。PR 不读签名 token。

- Windows：`pyinstaller --noconfirm packaging/mr_thermometry.spec`。spec 在命令行上时，`--onefile` / `--windowed` 会被忽略。产物是 onedir `dist/MR_Thermometry/MR_Thermometry.exe`，旁边必须有 `_internal`。进程要活过 90 秒；提前退出才失败。
- macOS：`pyinstaller --noconfirm --clean packaging/mr_thermometry.spec`，arm64 onefile `.app`。冒烟用 `lipo -archs` 确认只有 arm64；打成 DMG 并挂载后再查一次。同样只在 90 秒内退出时失败。

冷启动秒数和告警阈值还没有。等 #43 在干净 Windows 11 上记完 v1.1.0 的基线再写。不要编造秒数，也不要把上面的 90 秒存活检查改成计时告警。

## 不要再提交

`.gitignore` 已经忽略：

- `__pycache__/`、`*.pyc`
- `/Output/`，以及根目录的 `delta_temperature.jpg`、`delta_temperature2.jpg`（没有文档引用，不要挪进 `docs/assets/`）
- `venv/`（`install_and_run.sh` / `.bat` 在仓库根创建）和 `*.egg-info/`
- `build/`、`dist/` 和本地 PyInstaller 产物

不要把这些再加回索引。`icon.png` 要留在仓库里。
