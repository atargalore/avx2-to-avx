# avx2emu — AVX2 / FMA3 / BMI1 / BMI2 / LZCNT / MOVBE Translator for Intel 3rd Gen (Ivy Bridge)

Runs 64-bit Windows games and apps that check for or execute AVX2, FMA3, BMI1, BMI2, LZCNT, or MOVBE instructions on Intel 3rd-generation Ivy Bridge CPUs (which natively support AVX1 and SSE4.2).

## Components

| File | Purpose |
| --- | --- |
| `AVX2Launcher.exe` | Native Windows GUI profile manager & launcher — maintain a saved list of games on the left (`profiles.json`), drag-and-drop `.exe` files, configure per-game options, scan binaries, and view runtime logs. |
| `avx2run.exe` | CLI launcher (injects `avx2emu.dll`), static PE scanner (`--scan`), and AVX2→AVX1 translation viewer (`--translate`). |
| `avx2emu.dll` | Runtime Vectored Exception Handler (VEH) + live x64 Ivy Bridge JIT compiler that spoofs `CPUID` & `IsProcessorFeaturePresent` (optional), patches `LZCNT`, and translates/JITs AVX2, FMA3, BMI1, BMI2, and MOVBE using native Ivy Bridge AVX1/SSE4.2/scalar ops. |
| `proxy\version.dll` | Optional drop-in proxy DLL for Steam/Epic/external launchers. Place next to the game EXE along with `avx2emu.dll`. |

## Desktop GUI (`AVX2Launcher.exe`)

Run `f:\ai\avx2emu\AVX2Launcher.exe` to manage multiple games without browsing for `.exe` files each time:

- **Saved Game List (Left Sidebar):**
  - Click **+ Add EXE** (or **drag-and-drop any `.exe`** onto the window) to create a profile with its extracted app icon, auto-imported **Steam AppID** & official game title (`appmanifest_*.acf` / `steam_appid.txt`), automatic `--scan` analysis, and recommended checkbox settings.
  - Click **Scan Folder...** (or **drag-and-drop a Steam Library / Games folder** onto the window) to recursively scan all game subfolders in parallel, automatically adding every 64-bit game `.exe` that uses AVX2/FMA3/BMI/LZCNT instructions, filling in its Steam AppID, saving its scan report, and checking the optimal options for each game.
  - Duplicate, reorder (`Move Up`), or remove profiles.
  - Profiles auto-save to `f:\ai\avx2emu\profiles.json`, and you can **Save List**, **Load...**, or **Export...** custom `.json` profile collections.
- **Per-Profile Options:**
  - **Executable, Arguments & Working Directory** with one-click preset chips (`-nobattleye`, `-noeac`, `-dx11`, `-dx12`, `-windowed`).
  - **Steam AppID Injection** (`SteamAppId` / `SteamGameId` / `SteamOverlayGameId`) for launching Steam games directly (e.g. private-server mode without BattlEye).
  - **Process Priority** (`Normal`, `AboveNormal`, `High`).
  - **Engine Toggles:**
    - **Live x64 JIT Compiler** (`EnableJit`, recommended ON — promotes hot AVX2/FMA3/BMI1/BMI2 instructions into native Ivy Bridge machine code).
    - **Spoof CPUID & Windows Feature Checks** (`SpoofCpuid` — leave **OFF** for games compiled with static `/arch:AVX2` like *Dune: Awakening* so libraries like Oodle/ISPC/D3D12/UCRT naturally pick fast native AVX1/SSE4.2 paths while static AVX2/FMA3/BMI/LZCNT sites are JIT-translated; turn **ON** only for games that refuse to start with an explicit *"AVX2 CPU required"* dialog).
    - **Patch External Non-System DLLs** (`--patch-all`) and **Wait for Game Exit** (`--wait`).
    - **Runtime Log File** toggle + instant **View Log** button.
- **Built-in Tools:**
  - **Scan EXE Instructions** (`--scan`), **Copy Steam Launch Options** (`-- %command%`), **Create Desktop Shortcut** (`.lnk`), **Install/Remove `version.dll` Proxy**, and an interactive **Hex Instruction Translator** (`--translate`).

## Quick Start

### 1. Check whether a game only checks CPUID or actually uses AVX2
```powershell
f:\ai\avx2emu\avx2run.exe --scan "C:\Path\To\Game.exe"
```
This parses the game's PE sections and reports:
- Whether it imports `IsProcessorFeaturePresent`
- Every `CPUID` site
- Counts and sample RVAs of AVX2, FMA3, BMI1, BMI2, and MOVBE instructions

If a game has **0** AVX2/FMA3/BMI/MOVBE instructions and only checks `CPUID` / `IsProcessorFeaturePresent`, it will run at **full native speed** once bypassed.

### 2. Launch a game directly
```powershell
f:\ai\avx2emu\avx2run.exe "C:\Path\To\Game.exe"
```
Useful flags:
- `--log <file>`: Write detailed runtime log (patched CPUID sites, unsupported instructions, emulation counts on exit).
- `--cwd <dir>`: Set working directory for the game (defaults automatically to the target `.exe`'s folder).
- `--keep-cwd`: Keep caller's current working directory instead of switching to the game folder.
- `--wait`: Wait for the game to exit and forward its exit code.
- `--patch-all`: Also patch `CPUID` inside non-Windows DLLs loaded from outside the game's folder.
- `--no-cpuid`: Disable `CPUID` / `IsProcessorFeaturePresent` spoofing (patch `LZCNT` + JIT/emulate instructions only — ideal for Unreal Engine 5 games where middleware has AVX1 fallbacks).
- `--no-jit`: Disable live x64 JIT patching and use the VEH interpreter only.
- `--quiet`: Suppress launcher status output.

### 3. Steam Launch Options
Right-click the game in Steam → **Properties** → **Launch Options**:
```text
"f:\ai\avx2emu\avx2run.exe" --no-cpuid --wait -- %command%
```
*(Omit `--no-cpuid` if the game shows an explicit startup popup refusing to run without AVX2.)*

### 4. Drop-in `version.dll` proxy (no launcher needed)
Copy both files into the same folder as the game's `.exe`:
- `f:\ai\avx2emu\avx2emu.dll`
- `f:\ai\avx2emu\proxy\version.dll`

Windows loads `version.dll` automatically on startup, initializes `avx2emu.dll`, and transparently forwards all 17 `version.dll` calls to `C:\Windows\System32\version.dll`.

### 5. Inspect AVX2 → AVX1 translation for raw instruction bytes
```powershell
f:\ai\avx2emu\avx2run.exe --translate "c5 f5 fe c2"
```

## Notes & Limitations
- **64-bit (x86-64) only.** Does not support 32-bit games.
- **Anti-cheat / kernel DRM:** Games using kernel-level anti-cheat (EAC, BattlEye, Vanguard, etc.) or integrity-checked binaries may block DLL injection, `version.dll` sideloading, or `CPUID` code patching.
- **Performance:** Pure CPUID-check games run at **100% native speed**. Games compiled with `/arch:AVX2` have hot AVX2, FMA3, and BMI1/BMI2 instructions live-compiled on their 1st/2nd execution into native Ivy Bridge machine code (`±1.625 GB` near-module trampolines and in-place AVX1 rewrites), avoiding recurring `#UD` exception overhead.
- **AVX-512 (EVEX)** is detected by `--scan` as a warning but is not emulated.
- **Rebuilding:** Run `powershell -ExecutionPolicy Bypass -File f:\ai\avx2emu\build.ps1`.
