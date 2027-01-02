# Puts a release together from the built bin folder: a zip that runs from anywhere, and the installer (Inno Setup 7).
#   setup\package.ps1 -Version 0.1.0 [-NoInstaller]      Needs uv for the Python that comes with it. The results are in setup\out.
param([string]$Version = "0.0.0", [switch]$NoInstaller)
$ErrorActionPreference = "Stop"; $ProgressPreference = "SilentlyContinue"
$root = Split-Path $PSScriptRoot; $stage = "$PSScriptRoot\stage\balrog4arc"; $out = "$PSScriptRoot\out"
foreach ($d in "$PSScriptRoot\stage", $out) { if (Test-Path $d) { Remove-Item -Recurse -Force $d }; New-Item -ItemType Directory $d | Out-Null }
function Run { param($exe) & $exe @args; if ($LASTEXITCODE) { throw "$exe failed with code $LASTEXITCODE" } }

# Everything in the repository that is needed to run, and nothing that is only on this computer.
$skip = '^(src|tests|probe|setup|modules|tools|app|\.github)/|^results-|^build|^\.git|/test_[^/]*\.py$'
foreach ($f in (git -C $root ls-files) | Where-Object { $_ -notmatch $skip }) { $to = "$stage\$f"; New-Item -ItemType Directory -Force (Split-Path $to) | Out-Null; Copy-Item "$root\$f" $to }
Get-ChildItem "$root\modules" -Directory | ForEach-Object { $n = $_.Name; $sig = (Get-Content "$($_.FullName)\signature.txt" -TotalCount 1).Trim(); $dll = "$root\bin\modules\$n.$sig.dll"; if (-not (Test-Path $dll)) { throw "the engine $n is not built" }; New-Item -ItemType Directory -Force "$stage\bin\modules" | Out-Null; Copy-Item $dll "$stage\bin\modules"
    if (Test-Path "$($_.FullName)\cpu.txt") { $dll = "$root\bin\modules\cpu\$n.$sig.dll"; if (-not (Test-Path $dll)) { throw "the engine $n for the processor is not built" }; New-Item -ItemType Directory -Force "$stage\bin\modules\cpu" | Out-Null; Copy-Item $dll "$stage\bin\modules\cpu" } }
foreach ($f in "balrog.exe", "moss.exe", "moss_xe.exe", "pixal.exe", "music.exe", "music_xe.exe", "speech.exe", "speech_xe.exe", "video.exe", "cutout.exe", "train.exe", "vision_qwen.dll", "media_lfm.dll") { if (-not (Test-Path "$root\bin\$f")) { throw "bin\$f is not built" }; Copy-Item "$root\bin\$f" "$stage\bin" }
if (-not (Test-Path "$root\bin\runtime\sycl8.dll")) { throw "bin\runtime is missing: run tools\collect_runtime.bat" }
Copy-Item -Recurse "$root\bin\runtime" "$stage\bin\runtime"
# The window around the page. It lies beside the start files, and the single file below is the same program with everything behind it.
if (-not (Test-Path "$root\bin\balrog4arc.exe")) { throw "bin\balrog4arc.exe is not built: run build_app.bat" }
Copy-Item "$root\bin\balrog4arc.exe" $stage
Set-Content "$stage\VERSION" $Version
# prettysuite's programs and the AndoC compiler, built from their own repositories by setup/build_pretty.sh, with their licenses.
foreach ($f in "andoc\andoc.exe", "andoc\andoc++.exe", "andoc\lib\x86_64-windows\libandocstd.a", "andoc\lib\x86_64-windows-posix\libandocstd.a", "andoc\LICENSE", "andoc\LICENSE-APACHE", "pretty\LICENSE", "pretty\NOTICE", "pretty\README.txt", "pretty\cli\prettybox.exe", "pretty\cli\shellpretty.exe", "pretty\docpretty.exe") { if (-not (Test-Path "$root\bin\$f")) { throw "bin\$f is missing: run setup/build_pretty.sh on Linux or in WSL" } }
foreach ($d in "andoc", "pretty") { Copy-Item -Recurse "$root\bin\$d" "$stage\bin\$d" }
if (Test-Path "$stage\bin\pretty\unix") { Remove-Item -Recurse -Force "$stage\bin\pretty\unix" }  # links that the server makes by itself

# A complete Python of its own, with the packages in requirements.txt: nothing on the computer has to be installed or is changed.
$py = "$PSScriptRoot\stage\py"; Run uv python install 3.14 --install-dir $py --no-bin
$found = Get-ChildItem $py -Directory | Where-Object { Test-Path "$($_.FullName)\python.exe" } | Select-Object -First 1
Copy-Item -Recurse $found.FullName "$stage\python"; Get-ChildItem "$stage\python" -Recurse -Filter EXTERNALLY-MANAGED | Remove-Item
Run uv pip install --python "$stage\python\python.exe" --link-mode copy -r "$root\requirements.txt"
foreach ($d in "Lib\test", "Lib\idlelib", "Lib\ensurepip", "include", "libs") { if (Test-Path "$stage\python\$d") { Remove-Item -Recurse -Force "$stage\python\$d" } }
Get-ChildItem "$stage\python" -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force
Run "$stage\python\python.exe" -I -c "import jinja2, numpy, PIL, huggingface_hub, tkinter, sys; print('Python', sys.version.split()[0], 'is complete')"
Run "$stage\python\python.exe" "$stage\serve\server.py" --help | Select-Object -First 1
Get-ChildItem $stage -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force

# balrog4arc-VERSION.exe: one file to download and start. It unpacks itself once, then runs from there.
$p = Start-Process "$root\bin\balrog4arc.exe" "--pack `"$stage`" `"$out\balrog4arc-$Version.exe`" $Version" -Wait -PassThru
if ($p.ExitCode) { throw "the single file could not be packed: " + (Get-Content "$root\bin\pack-error.txt" -Raw) }
Compress-Archive "$stage" "$out\balrog4arc-$Version-windows-x64.zip" -CompressionLevel Optimal
if (-not $NoInstaller) {
    $iscc = "$env:INNO7\ISCC.exe", "$env:ProgramFiles\Inno Setup 7\ISCC.exe", "$env:LOCALAPPDATA\Programs\Inno Setup 7\ISCC.exe" | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $iscc) { throw "Inno Setup 7 was not found: install it, or set INNO7 to its folder" }
    Run $iscc /Qp "/DVersion=$Version" "/DStage=$stage" "/O$out" "$PSScriptRoot\balrog4arc.iss"
}
Get-ChildItem $out | ForEach-Object { "{0}  {1:N0} MB" -f $_.Name, ($_.Length / 1MB) }
