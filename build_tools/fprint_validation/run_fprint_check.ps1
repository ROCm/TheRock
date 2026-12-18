<#
=============================================================================
 Fingerprint validation (#9525 correctness/stability + #9060/#10574 build-dir): Windows
 v2: CONFIGURE-ONLY by default (fingerprints are a configure-time artifact; no
     full build needed - matches erman's original validation). -FullBuild adds a
     real build + artifact reproducibility scan (needs CMake >= 3.31, etc.).

   Usage:   .\run_fprint_check.ps1 [-Repo C:\path\to\TheRock]
   Scope:   -Families gfx110X-all  -ScopeArgs "-DTHEROCK_ENABLE_ALL=OFF -DTHEROCK_ENABLE_CORE=ON"
   Full:    .\run_fprint_check.ps1 -FullBuild

 Output under .\_fprint_proof\<timestamp>\ (logs + REPORT.md).
=============================================================================
#>
[CmdletBinding()]
param(
  [string]$Repo = (Get-Location).Path,
  [string]$Families = "gfx110X-all",
  [string]$ScopeArgs = "-DTHEROCK_ENABLE_ALL=OFF -DTHEROCK_ENABLE_CORE=ON",
  [switch]$FullBuild,
  [string]$BuildRoot = ""
)
$ErrorActionPreference = "Continue"
$Repo = (Resolve-Path $Repo).Path
$ts   = Get-Date -Format "yyyyMMdd-HHmmss"
$Out  = Join-Path $Repo "_fprint_proof\$ts"
$Report = Join-Path $Out "REPORT.md"; New-Item -ItemType Directory -Force -Path $Out | Out-Null
# Build dirs. Default: under $Out. -BuildRoot C:\b uses short paths (C:\b\<ts>\a)
# to dodge Windows MAX_PATH during the amd-llvm full build (RC compile C1083).
# Two distinct dirs under one root so the two-build-dir comparison stays valid.
if ($BuildRoot) { $BR = Join-Path ((New-Item -ItemType Directory -Force -Path $BuildRoot).FullName) $ts
                  $BA=Join-Path $BR "a"; $BB=Join-Path $BR "b"; $BD=Join-Path $BR "d" }
else            { $BA=Join-Path $Out "build-a"; $BB=Join-Path $Out "build-b"; $BD=Join-Path $Out "build-debug" }

$script:Pass=@(); $script:Fail=@(); $script:Warn=@()
function Log($m){ $l="[{0}] {1}" -f (Get-Date -Format HH:mm:ss),$m; $l; Add-Content "$Out\run.log" $l }
function Ok($m){ $script:Pass+=$m; Log "PASS: $m" }
function Bad($m){ $script:Fail+=$m; Log "FAIL: $m" }
function Warn2($m){ $script:Warn+=$m; Log "WARN: $m" }

Set-Location $Repo
Log ("repo={0} families={1} FullBuild={2}" -f $Repo,$Families,$FullBuild)
Log ("HEAD={0} branch={1}" -f (git rev-parse --short HEAD),(git rev-parse --abbrev-ref HEAD))

if (-not (Select-String -Path cmake\therock_subproject.cmake -Pattern "THEROCK_FPRINT" -Quiet)) {
  Bad "THEROCK_FPRINT machinery not found; aborting"; "# proof`n`nABORTED: THEROCK_FPRINT not found." | Set-Content $Report; exit 1 }
if (Select-String -Path cmake\therock_subproject.cmake -Pattern "_therock_subproject_fprint_paths" -Quiet) {
  $Normalize = $true;  Ok "build-dir normalization present (#10574-style helpers) - L2 independence expected to hold"
} else { $Normalize = $false; Warn2 "build-dir normalization NOT present (#10574 not applied) - L2 fingerprints differ across build dirs BY DESIGN; apply #10574 (or point -Repo at a checkout that has it) to validate independence" }
$cmver = (cmake --version 2>$null | Select-Object -First 1)
Log "cmake: $cmver ($((Get-Command cmake).Source))"
if ($FullBuild -and $cmver -match '(\d+)\.(\d+)\.(\d+)') {
  $v=[version]("{0}.{1}.{2}" -f $Matches[1],$Matches[2],$Matches[3])
  if ($v -lt [version]"3.31.0") { Warn2 "cmake $v < 3.31.0 - FullBuild will fail at amd-llvm; run: pip install -U 'cmake>=3.31'" }
}

function Configure-Only([string]$dir,[string[]]$extra){
  Log "configure $dir"
  $a=@("-B",$dir,"-S",$Repo,"-GNinja","-DCMAKE_BUILD_TYPE=Release","-DTHEROCK_AMDGPU_FAMILIES=$Families","-DTHEROCK_VERBOSE=ON")+($ScopeArgs -split '\s+')+$extra
  & cmake @a *> "$Out\$(Split-Path $dir -Leaf).configure.log"; return $LASTEXITCODE
}
function Fprints([string]$dir){ $ad=Join-Path $dir "artifacts"; if(-not(Test-Path $ad)){return @()}
  Get-ChildItem "$ad\*.fprint" -EA SilentlyContinue | Sort-Object Name | ForEach-Object { "{0} {1}" -f $_.Name,((Get-Content $_ -Raw).Trim()) } }

# Level 1
Log "=== Level 1: unit tests ==="
$L1names = @("therock_fingerprint_audit_9525_test","therock_subproject_fingerprint_test","therock_source_identity_test","therock_subproject_cmake_args_test","therock_subproject_fprint_git_test","therock_subproject_prebuilt_test","therock_subproject_source_deps_test")
$L1files = $L1names | ForEach-Object { "cmake\tests\$_.py" } | Where-Object { Test-Path $_ }
Log ("L1 fingerprint test files: " + ($L1files -join ' '))
& python -m pytest $L1files -v *> "$Out\L1_unit_tests.log"
if ($LASTEXITCODE -eq 0){ Ok "Level 1 unit tests passed" } else { Bad "Level 1 unit tests failed - see L1_unit_tests.log" }

# fetch
Log "=== fetch_sources ==="
& python .\build_tools\fetch_sources.py *> "$Out\fetch_sources.log"
if ($LASTEXITCODE -eq 0){ Ok "fetch_sources completed" } else { Warn2 "fetch_sources non-zero (may already be fetched)" }

# Level 2
Log "=== Level 2: two build dirs (configure only) ==="
if ((Configure-Only $BA @()) -eq 0){ Ok "build-a configured" } else { Bad "build-a configure failed" }
if ((Configure-Only $BB @()) -eq 0){ Ok "build-b configured" } else { Bad "build-b configure failed" }
$fa=Fprints $BA; $fb=Fprints $BB
$fa|Set-Content "$Out\fprints_a.txt"; $fb|Set-Content "$Out\fprints_b.txt"
Log ("valid fprints: a={0} b={1}" -f $fa.Count,$fb.Count)
if ($fa.Count -gt 0 -and -not (Compare-Object $fa $fb)){
  Ok ("build-directory INDEPENDENCE: all {0} artifact fingerprints identical across build-a and build-b" -f $fa.Count)
} elseif ($Normalize) { Bad "fingerprints differ (or none produced) - see fprints_*.txt"; (Compare-Object $fa $fb)|Out-File "$Out\fprints_diff.txt" }
  else { Warn2 "fingerprints differ across build dirs - EXPECTED without #10574 (build dir in hash); see fprints_diff.txt"; (Compare-Object $fa $fb)|Out-File "$Out\fprints_diff.txt" }

# Level 2b
Log "=== Level 2b: which strings differ in _init.cmake ==="
$initA = Get-ChildItem -Path $BA -Recurse -Filter _init.cmake -EA SilentlyContinue | Select-Object -First 1
if ($initA){
  $rel=$initA.FullName.Substring($BA.Length); $initB=Join-Path $BB $rel
  if (Test-Path $initB){
    Compare-Object (Get-Content $initA.FullName) (Get-Content $initB) | Out-File "$Out\init_cmake_diff.txt"
    $leak=(Select-String -Path $initA.FullName -Pattern "BUILD:" -AllMatches).Count
    if ($leak -eq 0){ Ok "generated file keeps REAL paths (no 'BUILD:' leak); differences are build-dir paths (init_cmake_diff.txt)" }
    else { Bad "'BUILD:' token leaked into a real generated file" }
  }
} else { Warn2 "no _init.cmake found - skipping 2b" }

# Level 3a
Log "=== Level 3a: negative control (Debug) ==="
Configure-Only $BD @("-DCMAKE_BUILD_TYPE=Debug") | Out-Null
$fd=Fprints $BD; $fd|Set-Content "$Out\fprints_debug.txt"
if ($fd.Count -gt 0 -and (Compare-Object $fa $fd)){ Ok "negative control: Debug produced DIFFERENT fingerprints (not over-normalized)" }
else { Bad "negative control inconclusive - Debug fingerprints did not differ" }

# Level 3b (opt-in)
if ($FullBuild){
  Log "=== Level 3b: full build + path-leak scan ==="
  & cmake --build $BA --target therock-artifacts *> "$Out\$(Split-Path $BA -Leaf).build.log"; $rba=$LASTEXITCODE
  & cmake --build $BB --target therock-artifacts *> "$Out\$(Split-Path $BB -Leaf).build.log"; $rbb=$LASTEXITCODE
  if ($rba -ne 0 -or $rbb -ne 0){ Bad "full build failed (see build-*.build.log) - likely env (CMake>=3.31). Configure-only results above still stand." }
  else {
    Ok "full build succeeded in both dirs"
    $faF=Fprints $BA; $fbF=Fprints $BB; $faF|Set-Content "$Out\fprints_a_full.txt"; $fbF|Set-Content "$Out\fprints_b_full.txt"
    if (-not (Compare-Object $faF $fbF)){ Ok ("post-build: all {0} fingerprints identical across build dirs" -f $faF.Count) }
    elseif ($Normalize) { Bad "post-build fingerprints differ - see fprints_diff_full.txt"; (Compare-Object $faF $fbF)|Out-File "$Out\fprints_diff_full.txt" }
    else { Warn2 "post-build fingerprints differ - EXPECTED without #10574; see fprints_diff_full.txt"; (Compare-Object $faF $fbF)|Out-File "$Out\fprints_diff_full.txt" }
    $esc=[regex]::Escape($BA)
    $hits = Get-ChildItem $BA -Recurse -File -EA SilentlyContinue |
      Where-Object { $_.FullName -match '\\(dist|stage)\\' -and $_.Extension -notin ".pc",".cmake",".fprint",".log" } |
      Where-Object { Select-String -Path $_.FullName -Pattern $esc -Quiet -EA SilentlyContinue }
    $hits | ForEach-Object { $_.FullName } | Set-Content "$Out\buildpath_leak_hits.txt"
    if (($hits|Measure-Object).Count -eq 0){ Ok "no absolute build path embedded in packaged artifacts (.pc/.cmake relocated separately)" }
    else { Warn2 ("{0} packaged file(s) mention the build path - review buildpath_leak_hits.txt (some may be debug info)" -f ($hits|Measure-Object).Count) }
  }
} else { Log "Level 3b skipped (configure-only). Use -FullBuild for artifact reproducibility evidence." }

# Level 4: fprint coverage census (N-06)
Log "=== Level 4: fprint coverage census ==="
$cen = Join-Path $Out "fprint_census.txt"
$subs = Get-ChildItem -Path $BA -Recurse -Filter _init.cmake -EA SilentlyContinue | ForEach-Object { $_.DirectoryName.Substring($BA.Length) } | Sort-Object -Unique
$fps  = Get-ChildItem -Path (Join-Path $BA "artifacts") -Filter *.fprint -EA SilentlyContinue | Select-Object -ExpandProperty Name | Sort-Object
@("# fprint coverage census (most complete after -FullBuild)","","## subproject build dirs (contain _init.cmake):") + $subs + @("","## artifact fingerprints produced:") + $fps | Set-Content $cen
Log ("subproject build dirs={0}  artifact fingerprints={1}  (see fprint_census.txt)" -f $subs.Count,$fps.Count)
if ($fps.Count -gt 0){ Ok ("fprint census written ({0} subproject dirs, {1} fingerprints) - review fprint_census.txt for N-06" -f $subs.Count,$fps.Count) }
else { Warn2 "no fingerprints found for census - run a configure (or -FullBuild) first" }

# report
$L=@(); $L+="# PR #9060 build-directory fingerprint proof (Windows)"; $L+=""
$L+="- Date: $(Get-Date)"
$L+="- Repo: ``$Repo`` @ $(git rev-parse --short HEAD) (branch $(git rev-parse --abbrev-ref HEAD))"
$L+="- Mode: $(if($FullBuild){'configure + full build'}else{'configure-only'})"
$L+="- cmake: $cmver"
$L+="- Scope: families=``$Families`` ``$ScopeArgs``"
$L+="- Valid fingerprints at configure: a=$($fa.Count) b=$($fb.Count)"; $L+=""
$L+="## Result"; $L+=""
if ($script:Fail.Count -eq 0){ $L+="**ALL CHECKS PASSED - ready to show Scott / merge.**" } else { $L+="**$($script:Fail.Count) CHECK(S) FAILED - see below.**" }
$L+=""; $L+="### Passed"; foreach($p in $script:Pass){ $L+="- [x] $p" }
if ($script:Warn.Count){ $L+=""; $L+="### Warnings"; foreach($w in $script:Warn){ $L+="- $w" } }
if ($script:Fail.Count){ $L+=""; $L+="### Failed"; foreach($f in $script:Fail){ $L+="- [ ] $f" } }
$L | Set-Content $Report
Log "=== DONE ==="; Log "Report: $Report"
Get-Content $Report | Select-Object -First 50
if ($script:Fail.Count -ne 0){ exit 1 }
