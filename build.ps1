$ErrorActionPreference = 'Stop'
$root = 'f:\ai\avx2emu'
$zig  = Join-Path $root '.venv\Scripts\python.exe'
$common = @(
    '-m', 'ziglang', 'cc',
    '-target', 'x86_64-windows-gnu',
    '-march=ivybridge',
    '-O3', '-fomit-frame-pointer',
    '-Wall', '-Wextra'
)

function Invoke-Zig {
    param([string[]]$ArgsList)
    & $zig @ArgsList
    if ($LASTEXITCODE -ne 0) {
        throw "Build command failed with exit code $LASTEXITCODE"
    }
}

Write-Host '[1/7] Building avx2emu.dll (-O3)...'
Invoke-Zig ($common + @(
    '-shared',
    '-o', (Join-Path $root 'avx2emu.dll'),
    "-Wl,--out-implib=$(Join-Path $root 'avx2emu.lib')",
    (Join-Path $root 'src\x86_decode.c'),
    (Join-Path $root 'src\avx2_emu.c'),
    (Join-Path $root 'src\cpuid_patch.c'),
    (Join-Path $root 'src\jit_patch.c'),
    (Join-Path $root 'src\hooks.c'),
    (Join-Path $root 'src\log.c'),
    (Join-Path $root 'src\dllmain.c'),
    '-lkernel32', '-lntdll'
))

Write-Host '[2/7] Building avx2run.exe (-O3 + app.ico)...'
Invoke-Zig @(
    '-m', 'ziglang', 'rc',
    (Join-Path $root 'src\avx2run.rc'),
    (Join-Path $root 'src\avx2run.res')
)
Invoke-Zig ($common + @(
    '-municode',
    '-o', (Join-Path $root 'avx2run.exe'),
    (Join-Path $root 'src\x86_decode.c'),
    (Join-Path $root 'src\avx2run.c'),
    (Join-Path $root 'src\avx2run.res'),
    '-lkernel32'
))

Write-Host '[3/7] Building proxy\version.dll (-O3)...'
Invoke-Zig @(
    '-m', 'ziglang', 'cc',
    '-target', 'x86_64-windows-gnu',
    '-march=ivybridge',
    '-O3', '-fomit-frame-pointer', '-Wall', '-Wextra',
    '-shared',
    '-o', (Join-Path $root 'proxy\version.dll'),
    (Join-Path $root 'src\version_proxy.c'),
    (Join-Path $root 'src\version_proxy.def'),
    (Join-Path $root 'avx2emu.lib'),
    '-lkernel32'
)

Write-Host '[4/7] Building tests\avx2test.exe...'
Invoke-Zig @(
    '-m', 'ziglang', 'cc', '-target', 'x86_64-windows-gnu',
    '-mavx2', '-mfma', '-mbmi', '-mbmi2', '-mmovbe', '-mlzcnt', '-O1',
    '-c', '-o', (Join-Path $root 'tests\avx2test_ops.o'),
    (Join-Path $root 'tests\avx2test_ops.c')
)
Invoke-Zig ($common + @(
    '-o', (Join-Path $root 'tests\avx2test.exe'),
    (Join-Path $root 'tests\avx2test.c'),
    (Join-Path $root 'tests\avx2test_ops.o'),
    '-lkernel32'
))

Write-Host '[5/7] Building tests\avx2bench.exe...'
Invoke-Zig @(
    '-m', 'ziglang', 'cc', '-target', 'x86_64-windows-gnu',
    '-mavx2', '-mfma', '-mbmi', '-mbmi2', '-O2',
    '-c', '-o', (Join-Path $root 'tests\avx2bench_ops.o'),
    (Join-Path $root 'tests\avx2bench_ops.c')
)
Invoke-Zig ($common + @(
    '-o', (Join-Path $root 'tests\avx2bench.exe'),
    (Join-Path $root 'tests\avx2bench.c'),
    (Join-Path $root 'tests\avx2bench_ops.o'),
    '-lkernel32'
))

Write-Host '[6/7] Building self-contained AVX2Launcher.exe (.NET 8 WPF GUI)...'
$publishDir = Join-Path $root 'gui\publish'
dotnet publish (Join-Path $root 'gui\AVX2Launcher.csproj') -c Release -r win-x64 --self-contained true -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -p:EnableCompressionInSingleFile=true -o $publishDir
if ($LASTEXITCODE -ne 0) {
    throw "dotnet publish failed with exit code $LASTEXITCODE"
}
Copy-Item -Force (Join-Path $publishDir 'AVX2Launcher.exe') (Join-Path $root 'AVX2Launcher.exe')

Write-Host '[7/7] Packaging standalone portable distribution into compiled\...'
$compiledDir = Join-Path $root 'compiled'
$compiledProxyDir = Join-Path $compiledDir 'proxy'
New-Item -ItemType Directory -Force -Path $compiledDir | Out-Null
New-Item -ItemType Directory -Force -Path $compiledProxyDir | Out-Null
Copy-Item -Force (Join-Path $root 'AVX2Launcher.exe') (Join-Path $compiledDir 'AVX2Launcher.exe')
Copy-Item -Force (Join-Path $root 'avx2run.exe')      (Join-Path $compiledDir 'avx2run.exe')
Copy-Item -Force (Join-Path $root 'avx2emu.dll')      (Join-Path $compiledDir 'avx2emu.dll')
Copy-Item -Force (Join-Path $root 'proxy\version.dll') (Join-Path $compiledProxyDir 'version.dll')
Copy-Item -Force (Join-Path $root 'gui\app.ico')      (Join-Path $compiledDir 'app.ico')
Copy-Item -Force (Join-Path $root 'README.md')        (Join-Path $compiledDir 'README.md')
if ((Test-Path (Join-Path $root 'profiles.json')) -and -not (Test-Path (Join-Path $compiledDir 'profiles.json'))) {
    Copy-Item -Force (Join-Path $root 'profiles.json') (Join-Path $compiledDir 'profiles.json')
}

Write-Host 'Build complete!'
