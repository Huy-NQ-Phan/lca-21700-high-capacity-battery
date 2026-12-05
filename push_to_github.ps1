# Push this folder to a new, empty GitHub repository.
# Usage (PowerShell, inside this folder):  .\push_to_github.ps1 -RepoUrl https://github.com/<user>/<repo>.git
# Uses your existing git login (Git Credential Manager); no credentials are stored by this script.
param(
    [Parameter(Mandatory = $true)][string]$RepoUrl
)
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

# Files that git would publish (ignores what .gitignore excludes)
if (-not (Test-Path ".git")) { git init -b main | Out-Null }
$files = git ls-files --cached --others --exclude-standard | Where-Object { $_ -ne "" }

# 1) Safety checks: stop before anything is pushed
$problems = @()
$imageExt = @(".png", ".pdf", ".svg", ".tif", ".tiff", ".jpg", ".jpeg", ".eps", ".gif", ".bmp", ".webp")
$needle = "huy" + "ph"                      # Windows user name must not appear in paths or text
$secretNames = @(".env", "credentials.json", "id_rsa", "id_ed25519", ".netrc", ".pypirc")
$totalBytes = 0
foreach ($f in $files) {
    $item = Get-Item -LiteralPath $f
    $totalBytes += $item.Length
    if ($item.Length -gt 50MB) { $problems += "larger than 50 MB: $f" }
    if ($imageExt -contains $item.Extension.ToLower()) { $problems += "image file: $f" }
    if ($secretNames -contains $item.Name.ToLower() -or $item.Name -like "*.pem" -or $item.Name -like "*.key") {
        $problems += "credential-like file: $f"
    }
    if ($f.ToLower().Contains($needle)) { $problems += "path contains the user name: $f" }
    elseif ($item.Length -lt 20MB) {
        $text = Get-Content -LiteralPath $f -Raw -ErrorAction SilentlyContinue
        if ($text -and $text.ToLower().Contains($needle)) { $problems += "text contains the user name: $f" }
    }
}
if ($problems.Count -gt 0) {
    Write-Host "Not pushing. Fix these first:" -ForegroundColor Red
    $problems | ForEach-Object { Write-Host "  $_" }
    exit 1
}

# 2) Summary and confirmation
Write-Host ("Files to publish: {0}   total size: {1:N1} MB" -f $files.Count, ($totalBytes / 1MB))
Write-Host "Remote: $RepoUrl"
$answer = Read-Host "Push to GitHub now? (Y/N)"
if ($answer -notmatch "^[Yy]") { Write-Host "Stopped, nothing pushed."; exit 0 }

# 3) Commit (only if there is something to commit), with your own git identity
git add -A
git diff --cached --quiet
if ($LASTEXITCODE -ne 0) {
    git commit -m "Initial public release: code and data for LCA 21700 paper"
} else {
    Write-Host "Nothing new to commit."
}

# 4) Remote and push
$remotes = git remote
if ($remotes -contains "origin") { git remote set-url origin $RepoUrl } else { git remote add origin $RepoUrl }
git branch -M main
git push -u origin main
