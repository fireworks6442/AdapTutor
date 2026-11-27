# Publish this folder to GitHub as fireworks6442/<Repo>.
#
#   .\publish.ps1                          # uses repo name agent_evolving-main
#   .\publish.ps1 -Repo AdapTutor          # custom repo name
#   $env:GITHUB_TOKEN="ghp_..." ; .\publish.ps1   # token auth, no browser prompt
#
# Requires Git for Windows. The remote repository must already exist on GitHub
# (create it empty at https://github.com/new, without a README).

param(
    [string]$Repo = "agent_evolving-main",
    [string]$User = "fireworks6442",
    [string]$Branch = "main"
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "git not found. Install Git for Windows first: https://git-scm.com/download/win"
}

if ($env:GITHUB_TOKEN) {
    $remote = "https://x-access-token:$($env:GITHUB_TOKEN)@github.com/$User/$Repo.git"
} else {
    $remote = "https://github.com/$User/$Repo.git"
}

if (-not (Test-Path ".git")) {
    git init -b $Branch | Out-Null
}

git add -A
git -c user.name="$User" -c user.email="$User@users.noreply.github.com" `
    commit -m "AdapTutor: ACT-MOOC reproduction package (code, results, figures)" 2>$null

git remote remove origin 2>$null
git remote add origin $remote
git push -u origin $Branch

git remote set-url origin "https://github.com/$User/$Repo.git"
Write-Host "Pushed to https://github.com/$User/$Repo" -ForegroundColor Green
