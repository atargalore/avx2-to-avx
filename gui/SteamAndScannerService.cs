using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;

namespace AVX2Launcher;

public sealed record SteamAppInfo(string AppId, string GameName, string InstallRoot);

public sealed class ExeScanResult
{
    public string ExePath { get; init; } = "";
    public string ScannedBinaryPath { get; init; } = "";
    public bool IsValidX64 { get; init; }
    public bool HasIsProcessorFeature { get; init; }
    public long Cpuid { get; init; }
    public long Avx2 { get; init; }
    public long Fma3 { get; init; }
    public long Bmi1 { get; init; }
    public long Bmi2 { get; init; }
    public long Movbe { get; init; }
    public long Lzcnt { get; init; }
    public long Evex { get; init; }
    public string RawReport { get; init; } = "";

    public long TotalAvx2Era => Avx2 + Fma3 + Bmi1 + Bmi2 + Movbe + Lzcnt;
    public bool HasAvx2Instructions => Avx2 > 0 || Fma3 > 0 || Bmi1 > 0 || Bmi2 > 0 || Lzcnt > 0 || Movbe > 0;

    public string FormatShortSummary()
    {
        var parts = new List<string>();
        if (Avx2 > 0) parts.Add($"AVX2: {FormatCount(Avx2)}");
        if (Fma3 > 0) parts.Add($"FMA3: {FormatCount(Fma3)}");
        if (Bmi1 + Bmi2 > 0) parts.Add($"BMI: {FormatCount(Bmi1 + Bmi2)}");
        if (Lzcnt > 0) parts.Add($"LZCNT: {FormatCount(Lzcnt)}");
        if (Movbe > 0) parts.Add($"MOVBE: {FormatCount(Movbe)}");
        if (parts.Count == 0)
        {
            if (Cpuid > 0 || HasIsProcessorFeature)
                return $"CPUID check only ({Cpuid} sites)";
            return "No AVX2 instructions";
        }
        return string.Join(" • ", parts);
    }

    private static string FormatCount(long n)
    {
        if (n >= 1_000_000) return $"{n / 1_000_000.0:0.#}M";
        if (n >= 10_000) return $"{n / 1_000.0:0.#}k";
        return n.ToString("N0");
    }
}

public static class SteamAndScannerService
{
    private static readonly Regex AcfKeyValRegex = new(
        "\"(?<k>[^\"]+)\"\\s+\"(?<v>[^\"]*)\"",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly ConcurrentDictionary<string, Dictionary<string, (string AppId, string Name)>> ManifestCache =
        new(StringComparer.OrdinalIgnoreCase);

    private static readonly HashSet<string> ExcludedDirNames = new(StringComparer.OrdinalIgnoreCase)
    {
        "Redist", "_CommonRedist", "Steamworks Shared", "DirectX", "vcredist", "DotNet",
        "Prerequisites", "PrereqSetup", "BattlEye", "EasyAntiCheat", "GameGuard", "Vanguard",
        "Sentry", "CrashReportClient", "crash", "CrashHandler", "CrashReporter",
        "SteamLinuxRuntime", "SteamLinuxRuntime_soldier", "SteamLinuxRuntime_sniper",
        "downloading", "temp", "shadercache", "compatdata", "workshop"
    };

    /* ==================== 1. Steam AppID & Title Auto-Detection ==================== */

    public static void ClearManifestCache() => ManifestCache.Clear();

    public static SteamAppInfo? TryDetectSteamInfo(string? exePath)
    {
        if (string.IsNullOrWhiteSpace(exePath)) return null;

        string fullExe;
        try { fullExe = Path.GetFullPath(exePath); }
        catch { return null; }

        string? startDir = Path.GetDirectoryName(fullExe);
        if (string.IsNullOrEmpty(startDir)) return null;

        /* Method A: Match <steamapps>\common\<InstallDir>\... against <steamapps>\appmanifest_*.acf */
        var parts = fullExe.Split(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        for (int i = 0; i + 2 < parts.Length; i++)
        {
            if (string.Equals(parts[i], "steamapps", StringComparison.OrdinalIgnoreCase) &&
                string.Equals(parts[i + 1], "common", StringComparison.OrdinalIgnoreCase))
            {
                string steamappsDir = string.Join(Path.DirectorySeparatorChar, parts.Take(i + 1));
                if (steamappsDir.EndsWith(':')) steamappsDir += Path.DirectorySeparatorChar;
                string installDirName = parts[i + 2];
                string installRoot = Path.Combine(steamappsDir, "common", installDirName);

                var map = GetSteamManifestMap(steamappsDir);
                if (map.TryGetValue(installDirName, out var entry))
                {
                    return new SteamAppInfo(entry.AppId, entry.Name, installRoot);
                }

                /* Fallback: check steam_appid.txt inside installRoot even if .acf is missing */
                string? txtId = TryReadSteamAppIdTxt(startDir, stopAtDir: installRoot);
                if (!string.IsNullOrEmpty(txtId))
                {
                    return new SteamAppInfo(txtId, installDirName, installRoot);
                }
                break;
            }
        }

        /* Method B: Walk up to 4 parent directories looking for steam_appid.txt */
        string? fallbackId = TryReadSteamAppIdTxt(startDir, stopAtDir: null);
        if (!string.IsNullOrEmpty(fallbackId))
        {
            return new SteamAppInfo(fallbackId, "", startDir);
        }

        return null;
    }

    private static Dictionary<string, (string AppId, string Name)> GetSteamManifestMap(string steamappsDir)
    {
        return ManifestCache.GetOrAdd(steamappsDir, dir =>
        {
            var dict = new Dictionary<string, (string AppId, string Name)>(StringComparer.OrdinalIgnoreCase);
            if (!Directory.Exists(dir)) return dict;

            try
            {
                foreach (string acf in Directory.EnumerateFiles(dir, "appmanifest_*.acf", SearchOption.TopDirectoryOnly))
                {
                    try
                    {
                        string content = File.ReadAllText(acf, Encoding.UTF8);
                        string? appId = null;
                        string? name = null;
                        string? installDir = null;

                        foreach (Match m in AcfKeyValRegex.Matches(content))
                        {
                            string k = m.Groups["k"].Value;
                            string v = m.Groups["v"].Value;
                            if (appId == null && k.Equals("appid", StringComparison.OrdinalIgnoreCase))
                                appId = v.Trim();
                            else if (name == null && k.Equals("name", StringComparison.OrdinalIgnoreCase))
                                name = v.Trim();
                            else if (installDir == null && k.Equals("installdir", StringComparison.OrdinalIgnoreCase))
                                installDir = v.Trim();

                            if (appId != null && name != null && installDir != null)
                                break;
                        }

                        if (!string.IsNullOrEmpty(appId) && !string.IsNullOrEmpty(installDir))
                        {
                            dict[installDir] = (appId, string.IsNullOrEmpty(name) ? installDir : name);
                        }
                    }
                    catch { }
                }
            }
            catch { }

            return dict;
        });
    }

    private static string? TryReadSteamAppIdTxt(string startDir, string? stopAtDir)
    {
        string? cur = startDir;
        for (int depth = 0; depth < 5 && !string.IsNullOrEmpty(cur); depth++)
        {
            string candidate = Path.Combine(cur, "steam_appid.txt");
            if (File.Exists(candidate))
            {
                try
                {
                    string raw = File.ReadAllText(candidate, Encoding.UTF8).Trim();
                    var digits = new StringBuilder();
                    foreach (char c in raw)
                    {
                        if (char.IsAsciiDigit(c)) digits.Append(c);
                        else if (digits.Length > 0) break;
                    }
                    if (digits.Length > 0) return digits.ToString();
                }
                catch { }
            }

            if (!string.IsNullOrEmpty(stopAtDir) &&
                string.Equals(cur.TrimEnd('\\', '/'), stopAtDir.TrimEnd('\\', '/'), StringComparison.OrdinalIgnoreCase))
            {
                break;
            }
            cur = Path.GetDirectoryName(cur);
        }
        return null;
    }

    /* ==================== 2. Fast Candidate Game EXE Discovery ==================== */

    /// <summary>
    /// If the user selected a tiny (&lt; 5 MB) Unreal Engine root bootstrapper stub (e.g. Windrose.exe or DuneSandbox.exe),
    /// resolves the actual *-Win64-Shipping.exe binary under &lt;Project&gt;\Binaries\Win64\ so avx2emu injects into the real game process.
    /// </summary>
    public static string ResolveRealGameExe(string exePath)
    {
        if (string.IsNullOrWhiteSpace(exePath) || !File.Exists(exePath))
            return exePath;
        if (exePath.EndsWith("-Win64-Shipping.exe", StringComparison.OrdinalIgnoreCase))
            return exePath;

        try
        {
            var fi = new FileInfo(exePath);
            if (fi.Length >= 5 * 1024 * 1024)
                return exePath;

            string? dir = fi.DirectoryName;
            if (string.IsNullOrEmpty(dir) || !Directory.Exists(Path.Combine(dir, "Engine")))
                return exePath;

            var shippingCandidates = DiscoverInsideSingleGameUnit(dir)
                .Where(p => p.EndsWith("-Win64-Shipping.exe", StringComparison.OrdinalIgnoreCase))
                .ToList();

            if (shippingCandidates.Count == 1)
                return shippingCandidates[0];

            string stem = Path.GetFileNameWithoutExtension(exePath);
            var exactMatch = shippingCandidates.FirstOrDefault(p =>
                Path.GetFileName(p).StartsWith(stem + "-", StringComparison.OrdinalIgnoreCase));
            if (exactMatch != null)
                return exactMatch;

            if (shippingCandidates.Count > 0)
                return shippingCandidates[0];
        }
        catch { }

        return exePath;
    }

    public static List<string> DiscoverCandidateGameExes(string selectedFolder)
    {
        ClearManifestCache();
        string root = Path.GetFullPath(selectedFolder);
        if (!Directory.Exists(root)) return new List<string>();

        /* If user pointed at base Steam library (e.g. D:\SteamLibrary or C:\Program Files (x86)\Steam)
         * or at steamapps, narrow directly to steamapps\common to skip Steam client & temp downloads. */
        string steamCommonFromRoot = Path.Combine(root, "steamapps", "common");
        string commonDirect = Path.Combine(root, "common");

        if (Directory.Exists(steamCommonFromRoot))
        {
            return DiscoverAcrossGameUnits(steamCommonFromRoot);
        }
        if (string.Equals(Path.GetFileName(root.TrimEnd('\\', '/')), "steamapps", StringComparison.OrdinalIgnoreCase) &&
            Directory.Exists(commonDirect))
        {
            return DiscoverAcrossGameUnits(commonDirect);
        }
        if (string.Equals(Path.GetFileName(root.TrimEnd('\\', '/')), "common", StringComparison.OrdinalIgnoreCase))
        {
            return DiscoverAcrossGameUnits(root);
        }

        /* Check if any immediate child is a SteamLibrary containing steamapps\common,
         * or treat selectedFolder either as a single game folder or parent of game folders. */
        bool rootHasDirectExe = Directory.EnumerateFiles(root, "*.exe", SearchOption.TopDirectoryOnly).Any() ||
                                Directory.Exists(Path.Combine(root, "Engine")) ||
                                Directory.Exists(Path.Combine(root, "Binaries"));

        if (rootHasDirectExe)
        {
            return DiscoverInsideSingleGameUnit(root);
        }

        var results = new List<string>();
        try
        {
            foreach (string sub in Directory.EnumerateDirectories(root))
            {
                string name = Path.GetFileName(sub);
                if (IsExcludedDirName(name)) continue;

                string nestedSteamCommon = Path.Combine(sub, "steamapps", "common");
                if (Directory.Exists(nestedSteamCommon))
                    results.AddRange(DiscoverAcrossGameUnits(nestedSteamCommon));
                else
                    results.AddRange(DiscoverInsideSingleGameUnit(sub));
            }
        }
        catch { }

        return results
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .OrderBy(p => p, StringComparer.OrdinalIgnoreCase)
            .ToList();
    }

    private static List<string> DiscoverAcrossGameUnits(string commonDir)
    {
        var results = new List<string>();
        try
        {
            foreach (string gameUnitDir in Directory.EnumerateDirectories(commonDir))
            {
                string folderName = Path.GetFileName(gameUnitDir);
                if (IsExcludedDirName(folderName)) continue;
                if (folderName.StartsWith("SteamLinuxRuntime", StringComparison.OrdinalIgnoreCase) ||
                    folderName.StartsWith("Proton ", StringComparison.OrdinalIgnoreCase) ||
                    folderName.Equals("Steam Controller Configs", StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                results.AddRange(DiscoverInsideSingleGameUnit(gameUnitDir));
            }
        }
        catch { }
        return results;
    }

    private static List<string> DiscoverInsideSingleGameUnit(string gameUnitDir)
    {
        bool unitIsDedicatedServer = Path.GetFileName(gameUnitDir)
            .Contains("Server", StringComparison.OrdinalIgnoreCase);

        var candidates = new List<string>();
        var pendingDirs = new Stack<string>();
        pendingDirs.Push(gameUnitDir);

        while (pendingDirs.Count > 0)
        {
            string dir = pendingDirs.Pop();

            IEnumerable<string> files;
            try { files = Directory.EnumerateFiles(dir, "*.exe", SearchOption.TopDirectoryOnly); }
            catch { continue; }

            foreach (string exe in files)
            {
                if (IsHelperOrInstallerExe(exe, gameUnitDir, unitIsDedicatedServer))
                    continue;
                if (!IsPe64Executable(exe))
                    continue;

                candidates.Add(exe);
            }

            IEnumerable<string> subDirs;
            try { subDirs = Directory.EnumerateDirectories(dir); }
            catch { continue; }

            foreach (string sub in subDirs)
            {
                try
                {
                    var attr = File.GetAttributes(sub);
                    if ((attr & FileAttributes.ReparsePoint) != 0) continue;
                }
                catch { continue; }

                string subName = Path.GetFileName(sub);
                if (IsExcludedDirName(subName)) continue;

                string rel = Path.GetRelativePath(gameUnitDir, sub).Replace('/', '\\');
                if (rel.StartsWith(@"Engine\Extras", StringComparison.OrdinalIgnoreCase) ||
                    rel.StartsWith(@"Engine\Binaries", StringComparison.OrdinalIgnoreCase))
                    continue;

                if (!unitIsDedicatedServer &&
                    (rel.Contains(@"Builds\WindowsServer", StringComparison.OrdinalIgnoreCase) ||
                     rel.EndsWith(@"\WindowsServer", StringComparison.OrdinalIgnoreCase)))
                    continue;

                if (rel.StartsWith(@"tools\", StringComparison.OrdinalIgnoreCase) ||
                    rel.Equals("tools", StringComparison.OrdinalIgnoreCase))
                    continue;

                pendingDirs.Push(sub);
            }
        }

        if (candidates.Count <= 1) return candidates;

        /* Rule 1: If Unreal Engine *-Win64-Shipping.exe exists, prefer it over tiny root UE bootstrapper stubs */
        var ueShipping = candidates
            .Where(p => p.EndsWith("-Win64-Shipping.exe", StringComparison.OrdinalIgnoreCase))
            .ToList();

        if (ueShipping.Count > 0)
        {
            if (!unitIsDedicatedServer)
            {
                var nonServer = ueShipping
                    .Where(p => !Path.GetFileNameWithoutExtension(p).EndsWith("Server-Win64-Shipping", StringComparison.OrdinalIgnoreCase))
                    .ToList();
                if (nonServer.Count > 0) return nonServer;
            }
            return ueShipping;
        }

        /* Rule 2: Drop *launcher*.exe when a real non-launcher game .exe exists in the same game folder */
        var nonLaunchers = candidates
            .Where(p => !Path.GetFileNameWithoutExtension(p).Contains("launcher", StringComparison.OrdinalIgnoreCase))
            .ToList();

        if (nonLaunchers.Count > 0)
            candidates = nonLaunchers;

        return candidates;
    }

    private static bool IsExcludedDirName(string dirName)
    {
        if (ExcludedDirNames.Contains(dirName)) return true;
        if (dirName.StartsWith("SteamLinuxRuntime", StringComparison.OrdinalIgnoreCase)) return true;
        return false;
    }

    private static bool IsHelperOrInstallerExe(string exePath, string gameUnitDir, bool unitIsDedicatedServer)
    {
        string fileName = Path.GetFileName(exePath);
        string stem = Path.GetFileNameWithoutExtension(exePath);

        /* Installers / redistributables */
        if (stem.StartsWith("unins", StringComparison.OrdinalIgnoreCase) ||
            stem.StartsWith("setup", StringComparison.OrdinalIgnoreCase) ||
            stem.Contains("prereq", StringComparison.OrdinalIgnoreCase) ||
            stem.StartsWith("vc_redist", StringComparison.OrdinalIgnoreCase) ||
            stem.StartsWith("vcredist", StringComparison.OrdinalIgnoreCase) ||
            stem.Equals("dxsetup", StringComparison.OrdinalIgnoreCase) ||
            stem.StartsWith("ndp4", StringComparison.OrdinalIgnoreCase) ||
            stem.StartsWith("dotnet", StringComparison.OrdinalIgnoreCase) ||
            stem.Equals("oalinst", StringComparison.OrdinalIgnoreCase) ||
            stem.StartsWith("physx", StringComparison.OrdinalIgnoreCase))
            return true;

        /* Crash / bug / telemetry handlers */
        if (stem.StartsWith("crashreport", StringComparison.OrdinalIgnoreCase) ||
            stem.StartsWith("crashpad_handler", StringComparison.OrdinalIgnoreCase) ||
            stem.StartsWith("unitycrashhandler", StringComparison.OrdinalIgnoreCase) ||
            stem.StartsWith("bugreport", StringComparison.OrdinalIgnoreCase) ||
            stem.Contains("errorreporter", StringComparison.OrdinalIgnoreCase) ||
            stem.StartsWith("senddmp", StringComparison.OrdinalIgnoreCase))
            return true;

        /* Anti-cheat wrappers & service daemons */
        if (stem.StartsWith("beservice", StringComparison.OrdinalIgnoreCase) ||
            stem.StartsWith("beclient", StringComparison.OrdinalIgnoreCase) ||
            stem.EndsWith("_be", StringComparison.OrdinalIgnoreCase) ||
            stem.EndsWith("_eac", StringComparison.OrdinalIgnoreCase) ||
            stem.StartsWith("easyanticheat", StringComparison.OrdinalIgnoreCase) ||
            stem.Equals("start_protected_game", StringComparison.OrdinalIgnoreCase))
            return true;

        /* Mod managers / uploaders / bundled tools */
        if (stem.Equals("datacleaner", StringComparison.OrdinalIgnoreCase) ||
            stem.Equals("uploader", StringComparison.OrdinalIgnoreCase) ||
            stem.EndsWith("updater", StringComparison.OrdinalIgnoreCase) ||
            stem.Equals("twmm", StringComparison.OrdinalIgnoreCase) ||
            stem.StartsWith("bagedit", StringComparison.OrdinalIgnoreCase) ||
            stem.Equals("bgeometry", StringComparison.OrdinalIgnoreCase) ||
            stem.Equals("bimage", StringComparison.OrdinalIgnoreCase) ||
            stem.Equals("deviceout", StringComparison.OrdinalIgnoreCase))
            return true;

        /* Skip daemon server helper (e.g. wesnothd.exe) when client game folder is not a server */
        if (!unitIsDedicatedServer &&
            stem.Equals("wesnothd", StringComparison.OrdinalIgnoreCase))
            return true;

        return false;
    }

    public static bool IsPe64Executable(string filePath)
    {
        try
        {
            using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            if (fs.Length < 4096) return false;

            Span<byte> buf = stackalloc byte[64];
            if (fs.Read(buf) < 64) return false;
            if (buf[0] != (byte)'M' || buf[1] != (byte)'Z') return false;

            int lfanew = BitConverter.ToInt32(buf.Slice(0x3C, 4));
            if (lfanew < 64 || lfanew + 6 > fs.Length) return false;

            fs.Seek(lfanew, SeekOrigin.Begin);
            Span<byte> pe = stackalloc byte[6];
            if (fs.Read(pe) < 6) return false;
            if (pe[0] != (byte)'P' || pe[1] != (byte)'E' || pe[2] != 0 || pe[3] != 0)
                return false;

            ushort machine = BitConverter.ToUInt16(pe.Slice(4, 2));
            return machine == 0x8664; /* IMAGE_FILE_MACHINE_AMD64 */
        }
        catch
        {
            return false;
        }
    }

    /* ==================== 3. Parallel avx2run.exe --scan Runner & Parser ==================== */

    public static async Task<ExeScanResult> ScanExecutableAsync(
        string avx2RunPath,
        string exePath,
        CancellationToken ct = default)
    {
        var primary = await RunSingleBinaryScanAsync(avx2RunPath, exePath, exePath, ct);
        if (!primary.IsValidX64 || primary.HasAvx2Instructions)
            return primary;

        /* Unity IL2CPP check: Game.exe is often a 650 KB stub while GameAssembly.dll holds all game code */
        string? dir = Path.GetDirectoryName(exePath);
        if (!string.IsNullOrEmpty(dir))
        {
            string gameAssembly = Path.Combine(dir, "GameAssembly.dll");
            if (File.Exists(gameAssembly) && IsPe64Executable(gameAssembly))
            {
                var dllScan = await RunSingleBinaryScanAsync(avx2RunPath, exePath, gameAssembly, ct);
                if (dllScan.HasAvx2Instructions)
                {
                    return new ExeScanResult
                    {
                        ExePath = exePath,
                        ScannedBinaryPath = gameAssembly,
                        IsValidX64 = true,
                        HasIsProcessorFeature = primary.HasIsProcessorFeature || dllScan.HasIsProcessorFeature,
                        Cpuid = primary.Cpuid + dllScan.Cpuid,
                        Avx2 = dllScan.Avx2,
                        Fma3 = dllScan.Fma3,
                        Bmi1 = dllScan.Bmi1,
                        Bmi2 = dllScan.Bmi2,
                        Movbe = dllScan.Movbe,
                        Lzcnt = primary.Lzcnt + dllScan.Lzcnt,
                        Evex = dllScan.Evex,
                        RawReport = primary.RawReport.TrimEnd() + "\r\n\r\n--- Companion Unity IL2CPP Module ---\r\n" + dllScan.RawReport
                    };
                }
            }
        }

        return primary;
    }

    private static async Task<ExeScanResult> RunSingleBinaryScanAsync(
        string avx2RunPath,
        string ownerExePath,
        string targetBinaryPath,
        CancellationToken ct)
    {
        var psi = new ProcessStartInfo
        {
            FileName = avx2RunPath,
            Arguments = $"--scan \"{targetBinaryPath}\"",
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true
        };

        using var proc = Process.Start(psi);
        if (proc == null)
            return new ExeScanResult { ExePath = ownerExePath, ScannedBinaryPath = targetBinaryPath };

        using var reg = ct.Register(() =>
        {
            try { if (!proc.HasExited) proc.Kill(); } catch { }
        });

        string stdout = await proc.StandardOutput.ReadToEndAsync(ct);
        string stderr = await proc.StandardError.ReadToEndAsync(ct);
        await proc.WaitForExitAsync(ct);

        string combined = stdout + (string.IsNullOrWhiteSpace(stderr) ? "" : "\r\n" + stderr);
        if (proc.ExitCode != 0 || !stdout.Contains("Architecture:", StringComparison.OrdinalIgnoreCase))
        {
            return new ExeScanResult
            {
                ExePath = ownerExePath,
                ScannedBinaryPath = targetBinaryPath,
                IsValidX64 = false,
                RawReport = combined
            };
        }

        bool hasProcFeat = false;
        long cpuid = 0, avx2 = 0, fma3 = 0, bmi1 = 0, bmi2 = 0, movbe = 0, lzcnt = 0, evex = 0;

        foreach (string rawLine in stdout.Split('\n'))
        {
            string line = rawLine.Trim();
            if (line.StartsWith("Imports IsProcessorFeature:", StringComparison.OrdinalIgnoreCase))
                hasProcFeat = line.EndsWith("YES", StringComparison.OrdinalIgnoreCase);
            else if (line.StartsWith("CPUID sites:", StringComparison.OrdinalIgnoreCase))
                cpuid = ParseTrailingLong(line);
            else if (line.StartsWith("AVX2 instructions:", StringComparison.OrdinalIgnoreCase))
                avx2 = ParseTrailingLong(line);
            else if (line.StartsWith("FMA3 instructions:", StringComparison.OrdinalIgnoreCase))
                fma3 = ParseTrailingLong(line);
            else if (line.StartsWith("BMI1 instructions:", StringComparison.OrdinalIgnoreCase))
                bmi1 = ParseTrailingLong(line);
            else if (line.StartsWith("BMI2 instructions:", StringComparison.OrdinalIgnoreCase))
                bmi2 = ParseTrailingLong(line);
            else if (line.StartsWith("MOVBE instructions:", StringComparison.OrdinalIgnoreCase))
                movbe = ParseTrailingLong(line);
            else if (line.StartsWith("LZCNT", StringComparison.OrdinalIgnoreCase))
                lzcnt = ParseTrailingLong(line);
            else if (line.StartsWith("AVX-512", StringComparison.OrdinalIgnoreCase))
                evex = ParseTrailingLong(line);
        }

        return new ExeScanResult
        {
            ExePath = ownerExePath,
            ScannedBinaryPath = targetBinaryPath,
            IsValidX64 = true,
            HasIsProcessorFeature = hasProcFeat,
            Cpuid = cpuid,
            Avx2 = avx2,
            Fma3 = fma3,
            Bmi1 = bmi1,
            Bmi2 = bmi2,
            Movbe = movbe,
            Lzcnt = lzcnt,
            Evex = evex,
            RawReport = combined
        };
    }

    private static long ParseTrailingLong(string line)
    {
        int colon = line.IndexOf(':');
        if (colon < 0) return 0;
        string tail = line[(colon + 1)..].Trim();
        return long.TryParse(tail, out long val) ? val : 0;
    }

    /* ==================== 4. Smart Auto-Configuration of Checkboxes & Fields ==================== */

    public static string ResolveFriendlyGameName(string exePath, SteamAppInfo? steam)
    {
        if (steam != null && !string.IsNullOrWhiteSpace(steam.GameName))
            return steam.GameName;

        string fallback = Path.GetFileNameWithoutExtension(exePath);
        if (fallback.EndsWith("-Win64-Shipping", StringComparison.OrdinalIgnoreCase))
            fallback = fallback[..^"-Win64-Shipping".Length];

        try
        {
            var vi = FileVersionInfo.GetVersionInfo(exePath);
            if (!string.IsNullOrWhiteSpace(vi.ProductName) &&
                !vi.ProductName.Equals("BootstrapPackagedGame", StringComparison.OrdinalIgnoreCase) &&
                !vi.ProductName.Contains("Unreal Engine", StringComparison.OrdinalIgnoreCase))
            {
                return vi.ProductName.Trim();
            }
            if (!string.IsNullOrWhiteSpace(vi.FileDescription) &&
                !vi.FileDescription.Equals("BootstrapPackagedGame", StringComparison.OrdinalIgnoreCase))
            {
                return vi.FileDescription.Trim();
            }
        }
        catch { }

        return fallback;
    }

    public static void ApplyRecommendedSettings(
        GameProfile profile,
        ExeScanResult? scan,
        SteamAppInfo? steam,
        bool overwriteArgumentsAndNotes = true)
    {
        if (steam != null && !string.IsNullOrWhiteSpace(steam.AppId))
        {
            profile.SteamAppId = steam.AppId;
        }

        string exePath = profile.ExePath;
        bool isUeShipping = exePath.EndsWith("-Win64-Shipping.exe", StringComparison.OrdinalIgnoreCase);

        /* Check for BattlEye / EasyAntiCheat presence in game folder or Steam install root */
        string? exeDir = Path.GetDirectoryName(exePath);
        string? gameRoot = steam?.InstallRoot ?? exeDir;

        bool hasBattlEye = (!string.IsNullOrEmpty(exeDir) && Directory.Exists(Path.Combine(exeDir, "BattlEye"))) ||
                           (!string.IsNullOrEmpty(gameRoot) && Directory.Exists(Path.Combine(gameRoot, "BattlEye")));

        bool hasEac = (!string.IsNullOrEmpty(exeDir) && Directory.Exists(Path.Combine(exeDir, "EasyAntiCheat"))) ||
                      (!string.IsNullOrEmpty(gameRoot) && Directory.Exists(Path.Combine(gameRoot, "EasyAntiCheat")));

        if (overwriteArgumentsAndNotes)
        {
            var argList = new List<string>();
            if (!string.IsNullOrWhiteSpace(profile.Arguments))
                argList.Add(profile.Arguments.Trim());

            if (hasBattlEye && !profile.Arguments.Contains("-nobattleye", StringComparison.OrdinalIgnoreCase))
                argList.Add("-nobattleye");
            if (hasEac && !profile.Arguments.Contains("-noeac", StringComparison.OrdinalIgnoreCase))
                argList.Add("-noeac");

            profile.Arguments = string.Join(" ", argList);
        }

        profile.EnableJit = true;
        profile.WaitForExit = true;
        profile.EnableLogging = true;
        profile.KeepCallerCwd = false;

        if (scan != null && scan.IsValidX64)
        {
            /* Multi-ISA / Embree / ISPC / Oodle / UE5 binaries bundle AVX-512 + AVX2 + AVX1/SSE4 paths
             * guarded by CPUID. Leaving SpoofCpuid = false (--no-cpuid) lets runtime-dispatched engines
             * run native Ivy Bridge SSE4.2/AVX1 paths at full speed while live-JIT translates any unguarded
             * static AVX2/FMA3/BMI/LZCNT instructions.
             * Conversely, games with 0-light AVX2 and no AVX-512 multi-ISA bundle get SpoofCpuid = true
             * to bypass artificial 'AVX2 CPU required' startup checks. */
            bool hasMultiIsaDispatch =
                scan.Evex >= 50 ||
                (isUeShipping && scan.TotalAvx2Era >= 500) ||
                (scan.Cpuid >= 10 && scan.TotalAvx2Era >= 1000);

            profile.SpoofCpuid = !hasMultiIsaDispatch;
            profile.PatchAllDlls = !string.Equals(scan.ScannedBinaryPath, exePath, StringComparison.OrdinalIgnoreCase) &&
                                   string.IsNullOrEmpty(gameRoot);
            profile.ProcessPriority = scan.TotalAvx2Era >= 5000 ? "AboveNormal" : "Normal";
            profile.LastScanSummary = scan.FormatShortSummary();
            profile.LastScanReport = scan.RawReport;

            if (overwriteArgumentsAndNotes)
            {
                string modeReason = hasMultiIsaDispatch
                    ? "Multi-ISA/AVX2 binary (--no-cpuid for fast SSE4/AVX1 + Live JIT)"
                    : "CPUID spoof + Live JIT enabled";
                string acNote = hasBattlEye ? " • -nobattleye auto-added" : (hasEac ? " • -noeac auto-added" : "");
                profile.Notes = $"{scan.FormatShortSummary()} | {modeReason}{acNote}";
            }
        }
        else
        {
            profile.SpoofCpuid = !isUeShipping;
        }
    }
}
