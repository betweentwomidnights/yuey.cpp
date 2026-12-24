# packaging and releases

Experimental Linux core/CUDA/Vulkan builds: [Linux packaging](LINUX_PACKAGING.md).

every yuey release comes with prebuilt Windows and macOS packages. they follow the native
runtime package contract that gary4local installs all of its GGML services by:
[`docs/native-runtime-packages.md`](https://github.com/betweentwomidnights/gary-localhost-installer/blob/main/docs/native-runtime-packages.md)
in gary-localhost-installer. that document is the source of truth for the
format. this page is yuey's side of it: what a release contains, how it's
built, and the checklist for cutting one.

## what a release contains

| asset | contents | for |
|---|---|---|
| `yuey-vX.Y.Z-windows-x64-core.zip` | `yue2-server.exe`, `yue2-generate.exe`, `yue2-transcribe.exe`, `yue2-lora-convert.exe`, `yue2-tokenizer-convert.exe`, the native training tools (`yue2-train-run.exe`, `yue2-train.exe`, `yue2-ar-train.exe`, `yue2-score.exe`, `yue2-semantic-tokenize.exe`, `yue2-vae-encode.exe`), `yue2.dll`, `ggml.dll`, `ggml-base.dll`, every `ggml-cpu-*.dll` variant, the Visual C++ runtime (`msvcp140`, `vcruntime140`, `vcruntime140_1`, `vcomp140`), `LICENSE`, `LICENSE-ggml.txt`, `THIRD_PARTY_NOTICES.md`, `BUILD-INFO.json` | supervisors |
| `yuey-vX.Y.Z-windows-x64-cuda.zip` | `ggml-cuda.dll` | supervisors, NVIDIA |
| `yuey-vX.Y.Z-windows-x64-vulkan.zip` | `ggml-vulkan.dll` | supervisors, AMD and Intel |
| `yuey-vX.Y.Z-windows-x64-standalone.zip` | all of the above, plus the CUDA runtime (`cudart64_12`, `cublas64_12`, `cublasLt64_12`, `NVIDIA-CUDA-EULA.txt`), `models.cmd` and a README | running yuey on its own |
| `SHA256SUMS` | one `sha256  name` line per zip, LF endings | everyone |
| `yuey-vX.Y.Z-macos-universal.zip` | universal server, CLI tools and `libyue2.dylib`, GGML dylibs, precompiled Metal libraries, C ABI headers, `models.sh`, licenses, README and `BUILD-INFO.json` | macOS 13.3+, Apple Silicon (Metal/CPU) and Intel (CPU) |
| `SHA256SUMS-macos` | SHA-256 of the macOS zip, separate from the Windows checksum file | macOS |

the macOS archive is one flat runtime rather than split core/backend packages.
keep the executables and dylibs together. release binaries have Developer ID
signatures and hardened runtime, and the zip must pass Apple notarization
before upload. bare binaries cannot be stapled; Gatekeeper checks their ticket
online. the macOS job runs the fixture-free tests and checks the packaged C ABI
and server startup on both slices, with Rosetta for Intel. hosted CI checks
CPU execution; real Metal inference needs validation on an Apple Silicon Mac.

a supervisor unpacks core and exactly one backend zip into the same folder.
ggml loads backend DLLs from the executable's folder, so that's all the backend
selection there is. the CUDA backend also needs the CUDA runtime on `PATH`,
which a supervisor installs once for all its services. gary4local gets it from
gary-localhost-installer's `runtime-cudart-*` release, not from here.

the standalone zip is for everyone else. unzip it, run `models.cmd`, then run
`yue2-server.exe --models-dir models`. it works on any GPU because ggml loads
whichever backend the machine can use, and the CUDA DLL just fails to load on a
machine without an NVIDIA driver. it's about 711 MB, and most of that is the
CUDA runtime.

every zip in a release is attested:

```bash
gh attestation verify yuey-v0.2.0-windows-x64-core.zip -R betweentwomidnights/yuey.cpp
```

that proves the file was built by `.github/workflows/release.yml` from the
tagged commit.

## how the packages are built

`ci/package-windows.ps1` builds, tests, stages and zips everything. the release
workflow runs it and so can a developer machine, so a package built by hand is
the package CI would have built. it builds with:

- `GGML_NATIVE=OFF`, `GGML_BACKEND_DL=ON` and `GGML_CPU_ALL_VARIANTS=ON`.
- no CUDA architecture list, so ggml's portable default applies (Maxwell
  through Blackwell).
- in CI, CUDA 12.8.1 and Vulkan SDK 1.4.350.0 (the official LunarG installer) on the pinned `windows-2022`
  runner with Visual Studio 2022.
- the Visual C++ runtime in the core zip, from the redistributable folder of
  the Visual Studio that built it. Windows loads DLLs from an executable's own
  folder before System32, so yuey runs on the runtime it was built against,
  whatever the machine has installed, and no one needs an administrator
  install of the redistributable.

the script also enforces the release rules:

- it refuses a `-Version` that isn't `vX.Y.Z`, or that differs from what the
  built server reports. the version is written once, in `project(VERSION)` in
  `CMakeLists.txt`, and `yue2::version()`, `--version`, `/health` and `/props`
  all report it.
- a GPU backend DLL that leaks into the core zip fails the build.
- it empties the output folder first, so a release never uploads a stale zip.
- a Visual C++ runtime older than the compiler that built the package fails
  the build: binaries from a newer toolset can crash on an older `msvcp140`.
  the runtime and the compiler are both read from the build's own CMake
  configuration, never from whichever Visual Studio is newest.
- the staged `yue2-server.exe --props` runs under a DLL-load recorder, and the
  build fails unless all four runtime DLLs load from the package's own folder.
  the build machine has them in System32 too, so this proves the copies are
  the ones Windows picks.
- `BUILD-INFO.json` records the service, version, yuey and ggml commits, CUDA
  and Vulkan SDK versions, the Visual C++ runtime version, and build time. `dirty: true` marks a hand-built
  package from a checkout with local changes. CI never makes one.

```powershell
ci\package-windows.ps1 -Version v0.2.0               # what CI runs
ci\package-windows.ps1 -Version v0.2.0 -CudaRuntime  # also the cudart zip, for a local supervisor test
```

with `-CudaRuntime`, `dist\` holds everything gary4local installs. point
`GARY4LOCAL_NATIVE_PACKAGE_DIR` at it to test an install before a release
exists.

### reusing ggml-cuda

compiling `ggml-cuda.dll` is over 90% of a Windows build: close to two hours on
a hosted runner. it depends only on the ggml pin, the CUDA toolkit, the
compiler, and how `CMakeLists.txt` and `ci/package-windows.ps1` configure ggml
(yuey turns CUDA graphs on). `ci\package-windows.ps1 -PrintGgmlCudaKey` names
all of that, leaving out the `project(VERSION)` line, so a version bump alone
doesn't change it.

`release.yml` builds the DLL in its own job with `-GgmlCudaOnly` and keeps it,
with the CUDA runtime, as a 90-day attested artifact named
`ggml-cuda-<key>`. a later run with the same key packages that build with
`-PrebuiltCuda` instead of compiling, so a release after a dry run takes
minutes and ships the DLL the dry run tested. the packaging job checks the
build's attestation against this repository's `release.yml`, and the package
script refuses a bundle whose key isn't the one the checkout computes.
`BUILD-INFO.json` names the run and commit that built the DLL. dispatch with
`-f rebuild_ggml_cuda=true` to compile regardless.

## cutting a release

1. **version and notes.** bump `project(VERSION)` in `CMakeLists.txt`, add the
   release's section to `CHANGELOG.md`, and merge both to `main`.
2. **dry run.** build the packages in CI without publishing anything:

   ```bash
   gh workflow run release.yml -R betweentwomidnights/yuey.cpp --ref main
   ```

   with no tag, the workflow packages `main` under the version CMake declares
   and keeps the zips as a workflow artifact for 14 days. download them and
   install them through gary4local (`GARY4LOCAL_NATIVE_PACKAGE_DIR`), on CUDA
   and on Vulkan.
   this is the slow run when the key has changed (see
   [reusing ggml-cuda](#reusing-ggml-cuda)). the release then reuses its build.
3. **publish.** create the GitHub release `vX.Y.Z` from `main`. publishing
   starts the workflow, which builds the tag, attests the zips and attaches them
   with `SHA256SUMS`. if a runner fails, run it again for the same tag. assets
   get replaced, not duplicated:

   ```bash
   gh workflow run release.yml -R betweentwomidnights/yuey.cpp -f tag=vX.Y.Z
   ```

4. **verify.** check the attached `SHA256SUMS` and attestations against the
   downloaded zips.
5. **pin it in gary4local.** in gary-localhost-installer:

   ```bash
   node control-center/src-tauri/scripts/pin_native_release.mjs --service yuey --repo betweentwomidnights/yuey.cpp --tag vX.Y.Z
   ```

   then test an install from the published URLs, with no override set, before
   a gary4local release ships the pin.

6. **promote it.** once it's been tested from gary4local, mark it stable:

   ```bash
   gh workflow run release.yml -R betweentwomidnights/yuey.cpp -f tag=vX.Y.Z -f publish_stable=true
   ```

   this builds nothing. it checks that every package is attached, then checks
   them against `SHA256SUMS`, their attestations and their `BUILD-INFO.json`
   (the tagged commit, a clean checkout), and marks the release stable and
   latest. the zips it promotes are the ones gary4local pinned.

once gary4local pins a release, it doesn't change. a fix is a new patch
version, never new assets under an old tag. the one exception is rerunning the
workflow to attach assets that are missing, before anything has pinned the
release. that rerun, `-f tag=vX.Y.Z` without `publish_stable`, rebuilds and
replaces every zip, and the new builds hash differently.

## macOS builds

`ci/package-macos.sh --version v0.2.1 --jobs 3` builds both slices on an Apple
Silicon Mac. `YUEY_SIGN_IDENTITY`, `YUEY_NOTARY_KEY` (a P8 file path),
`YUEY_NOTARY_KEY_ID` and `YUEY_NOTARY_ISSUER` enable signing and notarization;
`--require-signing` rejects missing credentials. CI imports the Developer ID
certificate into a temporary keychain from `MACOS_CERT_P12` and
`MACOS_CERT_PASSWORD`, uses `APPLE_TEAM_ID` to select the identity, and reads
`APPLE_NOTARY_KEY_P8`, `APPLE_NOTARY_KEY_ID` and `APPLE_NOTARY_ISSUER_ID` for
notarization. temporary credentials are removed even after a failed job.

dispatch accepts `platforms=all`, `windows`, or `macos`. for a macOS-only dry
run, use `gh workflow run release.yml --ref main -f platforms=macos` without a
tag. with a tag, the workflow requires signing, attests the zip, and attaches
it and `SHA256SUMS-macos` to the existing release.

### building on a self-hosted Mac

hosted macOS arm64 runners are often unavailable: the job is cancelled with
"not acquired by Runner of type hosted even after multiple attempts". when that
happens, dispatch the macOS package onto the maintainer's Apple silicon Mac:

```
gh workflow run release.yml --ref main -f platforms=macos -f macos_runner=self-hosted
gh workflow run release.yml --ref main -f tag=v0.3.8 -f platforms=macos -f macos_runner=self-hosted
```

the first is a dry run; the second builds, signs, notarizes, attests and
attaches to an existing release. only a dispatch can pick the Mac. a release
event, and anything a pull request starts, has no inputs and runs hosted. the
job takes Xcode from `/Applications/Xcode_26.2.app` when it exists and
otherwise the selected Xcode, and it needs the macOS 26 SDK. the signing
keychain it creates is removed afterwards and the user's keychain search list
restored. on a real Apple GPU, the Metal tests that CI's paravirtual device
skips actually run.

setting up the Mac, once per repository:

1. the repository requires approval before running workflows from **all**
   outside contributors (Settings → Actions → General → "Fork pull request
   workflows from outside collaborators"). the repository is public; with
   anything less, a pull request from a returning contributor could run its
   own workflow on the Mac.
2. install Xcode 26, Rosetta (`softwareupdate --install-rosetta
   --agree-to-license`), CMake and the GitHub CLI.
3. Settings → Actions → Runners → New self-hosted runner, macOS, ARM64, and
   follow its commands in a folder of their own. keep the default labels
   (`self-hosted`, `macOS`, `ARM64`). each repository registers its own runner,
   since the account has no organization to share one; one Mac can run them all.
4. run it as a service (`./svc.sh install && ./svc.sh start`) or with
   `./run.sh` while a release needs it. the service keeps the `PATH` from
   when it was configured, so configure it from a shell where `cmake` and
   `gh` are found. the Mac has to be awake and online for the job.

for a production release, dispatch from the tagged source revision with
`platforms=all` and `publish_stable=true`. after both jobs finish, CI verifies
every archive's checksum and attestation, checks the packaged source and GGML
revisions and macOS signing status, then marks the release stable and latest.
it refuses promotion if the tag moves during the run. ordinary rebuilds keep
the existing prerelease status.
