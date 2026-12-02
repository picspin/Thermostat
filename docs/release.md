# 发布

Issue #41 里已经定下的发布方式。温度公式、CEM43、配准预设、默认部位、ROI / Cinema 数值不因打包改变。本软件没有监管认证，不能当成治疗终点。

面向用户的安装步骤和未签名提示以 `.github/workflows/windows-build.yml` 的 release body 为准。这里只记维护者决策，避免两处各写一份。

## 已定

- Windows 发布形式是 zip，不是安装器。zip 里是 onedir 目录 `MR_Thermometry/`：`MR_Thermometry.exe` 旁边有 `_internal`。不要把 exe 单独拿出去。
- Windows 签名先不接进 CI。路径用 [SignPath Foundation](https://signpath.org/)（开源项目免费；私钥在对方 HSM，不进本仓库）。不用 Azure Artifact Signing，也不买 OV/EV 证书。
- macOS 只出 Apple Silicon arm64 DMG，不出 Intel，也不出 universal2。arm64 暂保持未签名、未公证的 onefile `.app`。onedir `.app` 会把 cv2 拆开，导入时递归，所以现在不改 onedir，也不做公证。
- `v1.1.1` 到 `v1.2.x` 的每个 `vMAJOR.MINOR.PATCH` tag 都发 GitHub Release。workflow 对所有这种 tag 发布，不只有 `v1.2.0`。PR 不打 tag，也不接触签名密钥。

## 怎么发

1. 要发布的提交在 `main` 上。
2. 打 tag 并推送，例如 `v1.1.1`。只接受 `v<数字>.<数字>.<数字>`。
3. `.github/workflows/windows-build.yml` 的 release job 要同时拿到 Windows zip 和 arm64 DMG 才发布。缺一边就拒绝。
4. Release 说明保留「不能当成治疗终点」，并写明 Windows exe 由 SignPath Foundation 签名、macOS 仍未签名也未公证。面向用户的原句以 workflow 的 release body 为准。

## 回滚

从上一个 GitHub Release 取 zip 和 DMG。不要改已经发出的 tag。需要撤回时把该 Release 标成 pre-release 或删除，再另发下一个 patch。

## SignPath

Foundation 已批准本仓库。签名 job 在 `.github/workflows/windows-build.yml` 里，只在 `v*` tag 上运行。PR 不读 token。缺下面任何一项时，tag 失败，不会发出未签名的 zip。

在仓库 Settings → Secrets and variables → Actions 里添加（值来自 SignPath 控制台，不要写进 git）：

| 种类 | 名字 | 值 |
| --- | --- | --- |
| Secret | `SIGNPATH_API_TOKEN` | 有 Submitter 权限的 CI 用户 token |
| Variable | `SIGNPATH_ORGANIZATION_ID` | 组织 ID |
| Variable | `SIGNPATH_PROJECT_SLUG` | 项目 slug |
| Variable | `SIGNPATH_SIGNING_POLICY_SLUG` | 不填则用 `release-signing` |
| Variable | `SIGNPATH_ARTIFACT_CONFIGURATION_SLUG` | 不填则用 `windows-exe` |

仓库里的 `.signpath/artifact-configuration.xml` 只是粘贴来源，CI 不读它。生效的是 SignPath 控制台里 slug `windows-exe` 的那份副本。改其中一处时同步另一处。内容是只对 `MR_Thermometry.exe` 做 Authenticode，`_internal` 不签。策略若要人工批准，签名请求最多等约 5 小时 45 分；job 超时是 390 分钟，验签和重新打包留有余量。签完用 `signtool verify /pa /tw` 检查时间戳，通过后才把 exe 放回 zip 并发布。

面向用户的说法以 workflow 的 release body 为准。
