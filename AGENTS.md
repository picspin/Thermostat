# 给后续修改

本文件描述当前代码的边界，以及怎么跑测试和冒烟。这里不实现 #46 的显式状态机；按钮是否可点仍由 view 和 controller 直接改，不要在清理或文档改动里顺手换掉。

## MVC

`mvc/main.py` 的 `main()` 组装对象并显示主窗口。本地用 `python run.py`（把仓库根放进 `sys.path` 再调用 `mvc.main.main`）。安装后的入口是 `setup.py` 里的 `mr_thermometry=mvc.main:main`。

模型不画界面：

- `mvc/models/thermometry_model.py`：两帧 PRF 温度、B0 和滤波。温度公式在这里。
- `mvc/models/cinema_model.py`：序列各帧的温度。只有勾选运动校正才配准，并且每一帧相对第一帧。
- `mvc/models/thermostat_model.py`：ROI 温度-时间曲线。
- `mvc/models/thermal_dose.py`：CEM43。没有 Qt，不调用配准，也不改已经算出的温度图。
- `mvc/models/registration.py`：SimpleITK 配准，没有 Qt，可以用 numpy 在无界面测试里跑。`RegistrationConfig()` 仍是历史的单阶段 B-spline 加 Mattes MI。勾选运动校正时不用这个，而用 `RegistrationConfig.liver_respiratory()`。
- `mvc/models/sequence_import.py`：DICOM 和 NIfTI 导入。
- `mvc/models/liver_mask.py`、`mind.py`、`inr_registration.py`：必须显式打开。勾选框和默认配准都不会走到 INR 或 MIND。

视图只发信号、刷新界面：`mvc/views/thermometry_view.py` 是主窗口，`mvc/views/thermal_dose_dialog.py` 是剂量窗口。

控制器决定何时计算，不改公式：

- `mvc/controllers/thermometry_controller.py`：加载、两帧温度、运动校正。未注入配置时用 `default_registration_config()`，也就是腹部的 `liver_respiratory()`。
- `mvc/controllers/advanced_features_controller.py`：Cinema、CEM43 和 ROI 曲线。序列默认不配准，除非勾了运动校正。
- `mvc/controllers/background_work.py`：把已经决定好的计算放到后台线程。它不选择配准预设。

## 硬约束

来自 #41。打包、文档和界面清理都不得改变这些：

- 不改温度公式，不改 CEM43 公式、Δt 和拒绝条件。
- 不改配准预设。腹部默认 `liver_respiratory()`（刚体，再接约 40 mm 的 B-spline）。头部和关节是刚体（`RegistrationConfig.head()` / `joint()`）。无参 `RegistrationConfig()` 保持历史单阶段 B-spline。
- 不改默认部位。界面默认 Abdomen；没有部位选择时也按腹部。
- 不改 ROI 和 Cinema 的数值输出。
- 不宣称监管认证或临床可用性。发布说明保留「不能当成治疗终点」，见 `docs/release.md`。

粗肝脏 ROI 和 MIND 都不是上述默认。只勾选粗肝脏 ROI、不勾选运动校正时，温度图不变。

## 测试

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest
```

CI 在 `.github/workflows/tests.yml`：Ubuntu、Python 3.11、`QT_QPA_PLATFORM=offscreen`，然后 `compileall` 和 `pytest`。测试不打开图形界面。配准单测不依赖 Qt；模型状态测试只用 `QObject`。

## 冒烟

打包冒烟不在 pytest 里，而在 `.github/workflows/windows-build.yml`。PR 只上传产物；`v<数字>.<数字>.<数字>` tag 才发布。

- Windows：`pyinstaller --noconfirm packaging/mr_thermometry.spec` 打出 onedir `dist/MR_Thermometry/MR_Thermometry.exe`，旁边必须有 `_internal`。进程要活过 90 秒；提前退出才失败。
- macOS：同一份 spec 打 arm64 onefile `.app`。同样只在 90 秒内退出时失败，并用 `lipo -archs` 确认只有 arm64。

冷启动秒数和告警阈值还没有。等 #43 在干净 Windows 11 上记完 v1.1.0 的基线再写。不要编造秒数，也不要把上面的 90 秒存活检查改成计时告警。

## 不要再提交

`.gitignore` 已经忽略 `__pycache__/`、`*.pyc`、`/Output/`，以及根目录的 `delta_temperature.jpg` 和 `delta_temperature2.jpg`。这些样例图没有文档引用，不要挪进 `docs/assets/`，也不要再加回索引。`icon.png` 是应用图标，留在仓库里。
