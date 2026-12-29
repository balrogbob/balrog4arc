# Fetches Microsoft's WebView2 kit from nuget.org, the place it is published, and unpacks it: header and library for app\app.cpp.
param([string]$Version, [string]$To)
$ErrorActionPreference = "Stop"; $ProgressPreference = "SilentlyContinue"
$hash = @{ "1.0.4443.33" = "a570cb0767db31c525040c4f889aa32cedbd71ff92d5fc2e0e98b85f9530d44b" }[$Version]
New-Item -ItemType Directory -Force $To | Out-Null; $zip = Join-Path $To "kit.zip"
Invoke-WebRequest "https://api.nuget.org/v3-flatcontainer/microsoft.web.webview2/$Version/microsoft.web.webview2.$Version.nupkg" -OutFile $zip
if (-not $hash -or (Get-FileHash $zip -Algorithm SHA256).Hash -ne $hash) { throw "the WebView2 kit is not the expected file" }
Expand-Archive -Force $zip $To
