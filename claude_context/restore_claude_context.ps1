# Restore Taqi's Claude Code chat (session + subagents + memory) so it can be resumed from this folder.
# Run from the repo root:   powershell -ExecutionPolicy Bypass -File claude_context\restore_claude_context.ps1
# Then:                     claude --resume 6def1fb9-faf0-4eed-b3ab-2a3a13aca34a
$repo = (Get-Location).Path
$name = ($repo -replace '[^A-Za-z0-9]', '-')            # Claude Code's project-folder naming
$dest = Join-Path $HOME ".claude\projects\$name"
New-Item -ItemType Directory -Force $dest | Out-Null
Expand-Archive -Force (Join-Path $repo "claude_context\claude_session.zip") $dest
Write-Host "Restored to $dest"
Write-Host "Now run:  claude --resume 6def1fb9-faf0-4eed-b3ab-2a3a13aca34a"
