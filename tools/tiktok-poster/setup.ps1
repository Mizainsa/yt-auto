# ناشر تيك توك — installer (run by install.bat). Writes its progress to setup-log.txt beside this file.
# native tools write warnings to stderr: keep going on those and check exit codes; cmdlets use -ErrorAction Stop
$ErrorActionPreference = 'Continue'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$Src = $PSScriptRoot
$Dir = Join-Path $env:USERPROFILE 'tiktok-poster'
$LogFile = Join-Path $Src 'setup-log.txt'
Set-Content -Path $LogFile -Value '' -Encoding UTF8
function Say([string]$m) {
  $line = (Get-Date -Format 'HH:mm:ss') + '  ' + $m
  Write-Host $line
  Add-Content -Path $LogFile -Value $line -Encoding UTF8
}

try {
  Say "1/8 copy files to $Dir"
  New-Item -ItemType Directory -Force -Path $Dir -ErrorAction Stop | Out-Null
  foreach ($f in 'poster.py', 'app.py', 'page.html', 'icon.ico', 'NOTICE.txt', 'requirements.txt') {
    Copy-Item -LiteralPath (Join-Path $Src $f) -Destination $Dir -Force -ErrorAction Stop
  }

  Say '2/8 find Python 3.10-3.13'
  $py = $null
  foreach ($v in '3.13', '3.12', '3.11', '3.10') {
    try {
      $p = & py "-$v" -c "import sys; print(sys.executable)" 2>$null
      if ($LASTEXITCODE -eq 0 -and $p) { $py = "$p".Trim(); break }
    } catch { }
  }
  if (-not $py) {
    $found = Get-ChildItem "$env:LOCALAPPDATA\Programs\Python\Python31[0-3]\python.exe" -ErrorAction SilentlyContinue |
      Sort-Object FullName -Descending | Select-Object -First 1
    if ($found) { $py = $found.FullName }
  }
  if (-not $py) {
    Say '   Python not found: installing Python 3.12 with winget'
    winget install -e --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements | Out-Null
    $py = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
    if (-not (Test-Path $py)) { throw 'Python 3.12 install failed' }
  }
  Say "   python: $py"

  Say '3/8 virtual environment and packages'
  $venv = Join-Path $Dir 'venv'
  $vpy = Join-Path $venv 'Scripts\python.exe'
  $vpyw = Join-Path $venv 'Scripts\pythonw.exe'
  if (-not (Test-Path $vpy)) { & $py -m venv $venv; if ($LASTEXITCODE -ne 0) { throw 'venv failed' } }
  & $vpy -m pip install -q --disable-pip-version-check --upgrade pip 2>&1 | Out-Null
  $pipOut = & $vpy -m pip install -q --disable-pip-version-check -r (Join-Path $Dir 'requirements.txt') 2>&1
  $pipOut | ForEach-Object { Add-Content -Path $LogFile -Value "   $_" -Encoding UTF8 }
  if ($LASTEXITCODE -ne 0) { throw 'pip install failed' }
  $chrome = @("$env:ProgramFiles\Google\Chrome\Application\chrome.exe", "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
              "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
  if ($chrome) { Say "   chrome: $chrome" } else {
    Say '   Chrome not found: installing Playwright Chromium'
    & $vpy -m playwright install chromium 2>&1 | Out-Null
  }

  Say '4/8 link with the Drive archive, drop the old videos, Zuzu from now'
  $out = & $vpy (Join-Path $Dir 'poster.py') setup 2>&1 | Out-String
  Say ('   ' + $out.Trim())
  if ($LASTEXITCODE -ne 0) { throw 'poster setup failed' }

  Say '5/8 scheduled task every 30 minutes'
  $action = New-ScheduledTaskAction -Execute $vpyw -Argument ('"' + (Join-Path $Dir 'poster.py') + '" run') -WorkingDirectory $Dir
  $trigger = New-ScheduledTaskTrigger -Once -At ((Get-Date).AddMinutes(3)) -RepetitionInterval (New-TimeSpan -Minutes 30)
  $trigger.Repetition.Duration = ''
  $settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 50) -MultipleInstances IgnoreNew
  Register-ScheduledTask -TaskName 'TikTok Poster' -Action $action -Trigger $trigger -Settings $settings -ErrorAction Stop `
    -Description 'TikTok poster for Ranked and Zuzu wa Kiki (tiktok-poster\poster.py run)' -Force | Out-Null
  $t = Get-ScheduledTask -TaskName 'TikTok Poster' -ErrorAction Stop
  Say ('   state=' + $t.State + ' every=' + $t.Triggers[0].Repetition.Interval + ' for=' + $(if ($t.Triggers[0].Repetition.Duration) { $t.Triggers[0].Repetition.Duration } else { 'indefinitely' }) +
       ' batteries=' + (-not $t.Settings.DisallowStartIfOnBatteries) + ' whenAvailable=' + $t.Settings.StartWhenAvailable)

  Say '6/8 desktop shortcut'
  $desk = [Environment]::GetFolderPath('Desktop')
  $ws = New-Object -ComObject WScript.Shell
  # WScript.Shell cannot save a shortcut under an Arabic name: save it under a plain name, then rename it
  $tmp = Join-Path $desk 'tiktok-poster-app.lnk'
  $final = Join-Path $desk 'ناشر تيك توك.lnk'
  $lnk = $ws.CreateShortcut($tmp)
  $lnk.TargetPath = $vpyw
  $lnk.Arguments = '"' + (Join-Path $Dir 'app.py') + '"'
  $lnk.WorkingDirectory = $Dir
  $lnk.IconLocation = (Join-Path $Dir 'icon.ico') + ',0'
  $lnk.Description = 'TikTok poster'
  $lnk.Save()
  if (Test-Path -LiteralPath $final) { Remove-Item -LiteralPath $final -Force -ErrorAction Stop }
  Rename-Item -LiteralPath $tmp -NewName 'ناشر تيك توك.lnk' -ErrorAction Stop
  Say ('   shortcut ok: ' + (Test-Path -LiteralPath $final))
  Start-Process -ErrorAction Stop -FilePath $vpyw -ArgumentList ('"' + (Join-Path $Dir 'app.py') + '"') -WorkingDirectory $Dir

  Say '7/8 TikTok sign-in: a Chrome window opens on TikTok, sign in there (waits up to 15 minutes)'
  $out = & $vpy (Join-Path $Dir 'poster.py') login 2>&1 | Out-String
  Say ('   ' + $out.Trim())

  Say '8/8 full trial: newest Zuzu Short posted as only-me'
  $out = & $vpy (Join-Path $Dir 'poster.py') test 2>&1 | Out-String
  Say ('   ' + $out.Trim())
  Say 'DONE'
} catch {
  Say ('FAILED: ' + $_.Exception.Message)
  exit 1
}
