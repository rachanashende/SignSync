# Owner-only manual PR update instructions

No Git/GitHub operations or clone modifications were performed by the assistant. Run these yourself only after reviewing the public allowlist and confirming code-sharing policy. This procedure copies only the new versioned public package; private data and weights are excluded. Do not use bulk `git add .`, force-add ignored files or copy the entire handoff/results trees.

From PowerShell, first verify the source package with an existing Python interpreter. Set these roots yourself; the source project and existing clone must be different directories:

```powershell
$SourceRoot = (Resolve-Path -LiteralPath (Read-Host 'Source ASL project root')).Path
$CloneRoot = (Resolve-Path -LiteralPath (Read-Host 'Existing Git clone root')).Path
if ($SourceRoot -eq $CloneRoot) { throw 'Use the separate existing clone' }
$Package = Join-Path $SourceRoot 'handoff/isolated_word_v1/final_20261204_55a1'
python -B (Join-Path $Package 'verify_package.py')
if ($LASTEXITCODE -ne 0) { throw 'Source package verification failed' }
$Rows = Import-Csv -LiteralPath (Join-Path $Package 'PUBLIC_PR_ALLOWLIST.csv')
foreach ($Row in $Rows) {
    $Source = [IO.Path]::GetFullPath((Join-Path $SourceRoot $Row.source_project_relative))
    $Dest = [IO.Path]::GetFullPath((Join-Path $CloneRoot $Row.destination_clone_relative))
    if (-not $Source.StartsWith($SourceRoot.TrimEnd('\')+'\', [StringComparison]::OrdinalIgnoreCase) -or
        -not $Dest.StartsWith($CloneRoot.TrimEnd('\')+'\', [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Path escapes intended roots'
    }
    if (Test-Path -LiteralPath $Dest) {
        if ((Get-FileHash -LiteralPath $Source).Hash -eq (Get-FileHash -LiteralPath $Dest).Hash) { continue }
        throw "Existing destination differs; inspect manually: $Dest"
    }
    New-Item -ItemType Directory -Path (Split-Path -Parent $Dest) -Force | Out-Null
    Copy-Item -LiteralPath $Source -Destination $Dest
}
python -B (Join-Path $CloneRoot 'handoff/isolated_word_v1/final_20261204_55a1/verify_package.py')
if ($LASTEXITCODE -ne 0) { throw 'Copied package verification failed' }
```

Only after the copy verifies, review the existing branch/worktree and stage the exact paths yourself:

```powershell
git -C $CloneRoot status --short
$Paths = @($Rows.destination_clone_relative)
git -C $CloneRoot add -- $Paths
git -C $CloneRoot diff --cached --name-only
git -C $CloneRoot diff --cached --stat
```

If Git reports ignored files, stop and inspect the clone's ignore policy; do not force-add anything. If unrelated files are already staged, resolve that before committing. Confirm every staged path is on this allowlist and no private arrays/weights are present. Then manually commit/push to your existing ML branch and update the existing PR according to team workflow. No branch, remote or PR number was assumed here.

Point the PR description and Member3 to this final README. Do not add the earlier PR allowlists, partial/blocked READMEs, stale export_status.json or private-fixture audit files as active instructions. If prior versions are already in the PR, label them historical and link this version as authoritative; do not silently rewrite their hashes or remove project history. The new package supersedes their current-status guidance without changing their numerical contracts.
