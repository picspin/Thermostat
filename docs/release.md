# 发布

Issue #41 里已经定下的发布方式。温度公式、CEM43、配准预设、默认部位、ROI / Cinema 数值不因打包改变。本软件没有监管认证，不能当成治疗终点。

面向用户的安装步骤和未签名提示以 `.github/workflows/windows-build.yml` 的 release body 为准。这里只记维护者决策，避免两处各写一份。

## 已定

- Windows 发布形式是 zip，不是安装器。zip 里是 onedir 目录 `MR_Thermometry/`：`MR_Thermometry.exe` 旁边有 `_internal`。不要把 exe 单独拿出去。
- Windows 签名先不接进 CI。路径用 [SignPath Foundation](https://signpath.org/)（开源项目免费；私钥在对方 HSM，不进本仓库）。不用 Azure Artifact Signing，也不买 OV/EV 证书。
- macOS 只出 Apple Silicon arm64 DMG，不出 Intel，也不出 universal2。当前仍是未签名、未公证的 onefile `.app`。onedir `.app` 会把 cv2 拆开，导入时递归，所以 macOS 先保持 onefile。
- `v1.1.1` 到 `v1.2.x` 的每个 `vMAJOR.MINOR.PATCH` tag 都发 GitHub Release。workflow 对所有这种 tag 发布，不只有 `v1.2.0`。PR 不打 tag，也不接触签名密钥。

## 怎么发

1. 要发布的提交在 `main` 上。
2. 打 tag 并推送，例如 `v1.1.1`。只接受 `v<数字>.<数字>.<数字>`。
3. `.github/workflows/windows-build.yml` 的 release job 要同时拿到 Windows zip 和 arm64 DMG 才发布。缺一边就拒绝。
4. Release 说明保留「不能当成治疗终点」，并写明 Windows 未签名、macOS 未签名也未公证。

## 回滚

从上一个 GitHub Release 取 zip 和 DMG。不要改已经发出的 tag。需要撤回时把该 Release 标成 pre-release 或删除，再另发下一个 patch。

## SignPath 还没接上

Foundation 还没有批准这个仓库，CI 里也没有 API token。批准前 tag 仍发布，说明里不要写成已经签名。用户看到的提示写在 workflow 的 release body 里。

批准之后：

1. 按 [SignPath 的 GitHub 可信构建](https://docs.signpath.io/trusted-build-systems/github) 接入。token 放在 Actions secret。
2. 签名 job 只在 `v*.*.*` tag 上运行。PR 不读这个 secret。
3. 签 exe（以及将来若有的安装器），带 RFC 3161 时间戳。`signtool verify /pa` 通过后再把「未签名则不发布」开起来。
4. 签名不等于 SmartScreen 立刻消失，信誉要积累。说明里照实写。
