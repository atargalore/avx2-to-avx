using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Data;
using System.Windows.Input;

namespace AVX2Launcher;

public partial class MainWindow : Window
{
    private readonly string _baseDir;
    private readonly string _avx2RunPath;
    private readonly string _avx2DllPath;
    private readonly string _proxyDllPath;
    private readonly string _defaultProfilesPath;
    private readonly string _logsDir;

    private readonly ObservableCollection<GameProfile> _profiles = new();
    private readonly ICollectionView _profilesView;
    private GameProfile? _current;
    private CancellationTokenSource? _folderScanCts;

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase
    };

    public MainWindow()
    {
        InitializeComponent();

        _baseDir = ResolveBaseDir();
        _avx2RunPath = Path.Combine(_baseDir, "avx2run.exe");
        _avx2DllPath = Path.Combine(_baseDir, "avx2emu.dll");
        _proxyDllPath = Path.Combine(_baseDir, "proxy", "version.dll");
        _defaultProfilesPath = Path.Combine(_baseDir, "profiles.json");
        _logsDir = Path.Combine(_baseDir, "logs");
        Directory.CreateDirectory(_logsDir);

        _profilesView = CollectionViewSource.GetDefaultView(_profiles);
        _profilesView.Filter = FilterProfile;
        LstProfiles.ItemsSource = _profilesView;

        TxtCorePaths.Text = File.Exists(_avx2RunPath) && File.Exists(_avx2DllPath)
            ? $"Core ready: {_baseDir}"
            : $"Warning: avx2run.exe / avx2emu.dll missing in {_baseDir}";

        LoadProfilesFromFile(_defaultProfilesPath, seedDefaultIfMissing: true);
        ContentRendered += MainWindow_ContentRendered;
    }

    private async void MainWindow_ContentRendered(object? sender, EventArgs e)
    {
        string[] args = Environment.GetCommandLineArgs();
        for (int i = 1; i + 1 < args.Length; i++)
        {
            if (args[i].Equals("--scan-folder", StringComparison.OrdinalIgnoreCase) &&
                Directory.Exists(args[i + 1]))
            {
                await RunRecursiveFolderScanAsync(args[i + 1]);
                break;
            }
        }
    }

    private static string ResolveBaseDir()
    {
        /* Use Environment.ProcessPath first so single-file self-extracting builds
         * always resolve the actual folder containing AVX2Launcher.exe (never %TEMP%\.net). */
        string? procDir = !string.IsNullOrEmpty(Environment.ProcessPath)
            ? Path.GetDirectoryName(Environment.ProcessPath)
            : null;
        if (!string.IsNullOrEmpty(procDir))
        {
            procDir = procDir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
            if (File.Exists(Path.Combine(procDir, "avx2run.exe")))
                return procDir;
        }

        string exeDir = AppContext.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        if (File.Exists(Path.Combine(exeDir, "avx2run.exe")))
            return exeDir;

        return !string.IsNullOrEmpty(procDir) ? procDir : exeDir;
    }

    private bool FilterProfile(object obj)
    {
        if (obj is not GameProfile p) return false;
        string q = TxtFilter.Text?.Trim() ?? "";
        if (string.IsNullOrEmpty(q)) return true;
        return p.Name.Contains(q, StringComparison.OrdinalIgnoreCase) ||
               p.ExePath.Contains(q, StringComparison.OrdinalIgnoreCase) ||
               p.SteamAppId.Contains(q, StringComparison.OrdinalIgnoreCase);
    }

    private void TxtFilter_TextChanged(object sender, TextChangedEventArgs e)
    {
        _profilesView.Refresh();
    }

    /* ==================== Profile Persistence & Seeding ==================== */
    private void LoadProfilesFromFile(string path, bool seedDefaultIfMissing)
    {
        _profiles.Clear();
        string? selectedId = null;

        if (File.Exists(path))
        {
            try
            {
                string json = File.ReadAllText(path, Encoding.UTF8);
                var store = JsonSerializer.Deserialize<ProfileStore>(json, JsonOpts);
                if (store?.Profiles != null)
                {
                    foreach (var p in store.Profiles)
                    {
                        /* Upgrade tiny UE root bootstrapper stubs (e.g. Windrose.exe -> Windrose-Win64-Shipping.exe) */
                        if (File.Exists(p.ExePath))
                        {
                            string resolvedExe = SteamAndScannerService.ResolveRealGameExe(p.ExePath);
                            if (!string.Equals(resolvedExe, p.ExePath, StringComparison.OrdinalIgnoreCase))
                            {
                                p.ExePath = resolvedExe;
                                if (resolvedExe.EndsWith("-Win64-Shipping.exe", StringComparison.OrdinalIgnoreCase))
                                    p.SpoofCpuid = false;
                            }

                            /* Backfill Steam AppID automatically if missing on existing Steam game profiles */
                            if (string.IsNullOrWhiteSpace(p.SteamAppId))
                            {
                                var steam = SteamAndScannerService.TryDetectSteamInfo(p.ExePath);
                                if (steam != null && !string.IsNullOrWhiteSpace(steam.AppId))
                                    p.SteamAppId = steam.AppId;
                            }
                        }
                        _profiles.Add(p);
                    }
                    selectedId = store.SelectedProfileId;
                }
                SetStatus($"Loaded {_profiles.Count} profile(s) from {Path.GetFileName(path)}.");
            }
            catch (Exception ex)
            {
                AppendConsole($"[Error] Failed to read {path}: {ex.Message}");
            }
        }
        else if (seedDefaultIfMissing)
        {
            SeedDefaultProfiles();
            SaveProfilesToFile(_defaultProfilesPath);
        }

        if (_profiles.Count > 0)
        {
            var sel = _profiles.FirstOrDefault(p => p.Id == selectedId) ?? _profiles[0];
            LstProfiles.SelectedItem = sel;
        }
        else
        {
            SelectProfile(null);
        }
    }

    private void SeedDefaultProfiles()
    {
        const string duneExe = @"D:\SteamLibrary\steamapps\common\DuneAwakening\DuneSandbox\Binaries\Win64\DuneSandbox-Win64-Shipping.exe";
        if (File.Exists(duneExe))
        {
            var steam = SteamAndScannerService.TryDetectSteamInfo(duneExe);
            _profiles.Add(new GameProfile
            {
                Name = "Dune: Awakening (Private Server)",
                ExePath = duneExe,
                Arguments = "-nobattleye",
                SteamAppId = steam?.AppId ?? "1172710",
                SpoofCpuid = false,
                EnableJit = true,
                WaitForExit = true,
                EnableLogging = true,
                ProcessPriority = "AboveNormal",
                Notes = "Private server (-nobattleye) with native SSE4.2/AVX1 dispatch + live Ivy Bridge JIT + LZCNT fix"
            });
        }
    }

    private void SaveProfilesToFile(string path)
    {
        try
        {
            var store = new ProfileStore
            {
                Version = 1,
                SelectedProfileId = _current?.Id,
                Profiles = _profiles.ToList()
            };
            string json = JsonSerializer.Serialize(store, JsonOpts);
            File.WriteAllText(path, json, Encoding.UTF8);
            SetStatus($"Saved {_profiles.Count} profile(s) to {path}.");
        }
        catch (Exception ex)
        {
            SetStatus($"Failed to save profiles: {ex.Message}");
        }
    }

    private void SelectProfile(GameProfile? p)
    {
        _current = p;
        RightPane.DataContext = p;
        RightPane.IsEnabled = p != null;
        UpdateProxyButtonState();
        if (p != null && _folderScanCts == null)
        {
            LoadProfileLogIntoConsole(p, silentIfMissing: true);
        }
    }

    private void LstProfiles_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        SelectProfile(LstProfiles.SelectedItem as GameProfile);
    }

    private void LstProfiles_MouseDoubleClick(object sender, MouseButtonEventArgs e)
    {
        if (_current != null && e.ChangedButton == MouseButton.Left)
        {
            BtnLaunch_Click(sender, e);
        }
    }

    private void Window_Closing(object? sender, CancelEventArgs e)
    {
        _folderScanCts?.Cancel();
        SaveProfilesToFile(_defaultProfilesPath);
    }

    /* ==================== Single EXE Add (with Steam AppID + Auto-Scan + Auto-Checkboxes) ==================== */
    private GameProfile? FindExistingProfileByExe(string exePath)
    {
        string norm;
        try { norm = Path.GetFullPath(exePath); }
        catch { norm = exePath; }

        return _profiles.FirstOrDefault(p =>
        {
            if (string.IsNullOrWhiteSpace(p.ExePath)) return false;
            try
            {
                string existingFull = Path.GetFullPath(p.ExePath);
                if (string.Equals(existingFull, norm, StringComparison.OrdinalIgnoreCase))
                    return true;
                string resolvedExisting = SteamAndScannerService.ResolveRealGameExe(existingFull);
                return string.Equals(resolvedExisting, norm, StringComparison.OrdinalIgnoreCase);
            }
            catch
            {
                return string.Equals(p.ExePath, norm, StringComparison.OrdinalIgnoreCase);
            }
        });
    }

    private async Task AddAndAutoConfigureExeAsync(string exePath)
    {
        if (string.IsNullOrWhiteSpace(exePath) || !File.Exists(exePath)) return;

        /* Redirect tiny UE bootstrapper stubs (e.g. Windrose.exe -> Windrose-Win64-Shipping.exe) */
        exePath = SteamAndScannerService.ResolveRealGameExe(exePath);

        var existing = FindExistingProfileByExe(exePath);
        if (existing != null)
        {
            LstProfiles.SelectedItem = existing;
            if (string.IsNullOrWhiteSpace(existing.SteamAppId))
            {
                var steamInfo = SteamAndScannerService.TryDetectSteamInfo(exePath);
                if (steamInfo != null) existing.SteamAppId = steamInfo.AppId;
            }
            SetStatus($"'{existing.Name}' is already in your profile list.");
            return;
        }

        var steam = SteamAndScannerService.TryDetectSteamInfo(exePath);
        string friendlyName = SteamAndScannerService.ResolveFriendlyGameName(exePath, steam);

        var profile = new GameProfile
        {
            Name = friendlyName,
            ExePath = exePath,
            SteamAppId = steam?.AppId ?? "",
            EnableJit = true,
            WaitForExit = true,
            EnableLogging = true
        };

        /* Apply preliminary engine heuristic immediately while background --scan completes */
        SteamAndScannerService.ApplyRecommendedSettings(profile, scan: null, steam, overwriteArgumentsAndNotes: true);

        _profiles.Add(profile);
        LstProfiles.SelectedItem = profile;
        SaveProfilesToFile(_defaultProfilesPath);

        if (File.Exists(_avx2RunPath))
        {
            LblConsoleTitle.Text = $"AUTO-SCANNING & CONFIGURING — {profile.Name}";
            TxtConsole.Text = $"Scanning {exePath} and configuring recommended checkboxes...\r\n";
            SetStatus($"Scanning {profile.Name}...");

            try
            {
                var scan = await SteamAndScannerService.ScanExecutableAsync(_avx2RunPath, exePath);
                SteamAndScannerService.ApplyRecommendedSettings(profile, scan, steam, overwriteArgumentsAndNotes: true);
                SaveProfilesToFile(_defaultProfilesPath);

                if (_current == profile)
                {
                    LblConsoleTitle.Text = $"BINARY SCAN REPORT — {Path.GetFileName(exePath)}";
                    TxtConsole.Text = scan.RawReport;
                }
                string steamMsg = !string.IsNullOrEmpty(profile.SteamAppId) ? $" (Steam AppID {profile.SteamAppId})" : "";
                SetStatus($"Added & auto-configured '{profile.Name}'{steamMsg} — {profile.LastScanSummary}");
            }
            catch (Exception ex)
            {
                SetStatus($"Added '{profile.Name}', scan error: {ex.Message}");
            }
        }
    }

    private async void BtnAddGame_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new Microsoft.Win32.OpenFileDialog
        {
            Title = "Select 64-bit Game Executable (.exe)",
            Filter = "Executables (*.exe)|*.exe|All Files (*.*)|*.*"
        };
        if (dlg.ShowDialog(this) == true)
        {
            await AddAndAutoConfigureExeAsync(dlg.FileName);
        }
    }

    /* ==================== Recursive Folder / Steam Library Scanner ==================== */
    private string SuggestInitialScanFolder()
    {
        /* Prefer Steam library root of current profile if available */
        if (_current != null && !string.IsNullOrWhiteSpace(_current.ExePath))
        {
            var parts = _current.ExePath.Split(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
            int idx = Array.FindIndex(parts, s => s.Equals("steamapps", StringComparison.OrdinalIgnoreCase));
            if (idx > 0)
            {
                string libRoot = string.Join(Path.DirectorySeparatorChar, parts.Take(idx));
                if (libRoot.EndsWith(':')) libRoot += Path.DirectorySeparatorChar;
                if (Directory.Exists(libRoot)) return libRoot;
            }
        }

        string[] commonRoots =
        {
            @"D:\SteamLibrary",
            @"C:\Program Files (x86)\Steam",
            @"F:\Program Files (x86)\Steam",
            @"E:\SteamLibrary",
            @"C:\SteamLibrary"
        };
        foreach (string r in commonRoots)
        {
            if (Directory.Exists(r)) return r;
        }
        return _baseDir;
    }

    private async void BtnScanFolder_Click(object sender, RoutedEventArgs e)
    {
        /* If a scan is currently running, clicking Stop Scan cancels it cleanly */
        if (_folderScanCts != null)
        {
            _folderScanCts.Cancel();
            SetStatus("Stopping folder scan...");
            return;
        }

        var dlg = new Microsoft.Win32.OpenFolderDialog
        {
            Title = "Select Steam Library or Games Folder to Scan Recursively for AVX2 Games",
            InitialDirectory = SuggestInitialScanFolder()
        };

        if (dlg.ShowDialog(this) == true && !string.IsNullOrWhiteSpace(dlg.FolderName))
        {
            await RunRecursiveFolderScanAsync(dlg.FolderName);
        }
    }

    private async Task RunRecursiveFolderScanAsync(string rootFolder)
    {
        if (!File.Exists(_avx2RunPath))
        {
            System.Windows.MessageBox.Show(this,
                $"Cannot find avx2run.exe in {_baseDir}.",
                "Missing Scanner", MessageBoxButton.OK, MessageBoxImage.Error);
            return;
        }

        _folderScanCts = new CancellationTokenSource();
        var ct = _folderScanCts.Token;

        BtnScanFolder.Content = "Stop Scan";
        BtnAddExe.IsEnabled = false;
        LblConsoleTitle.Text = $"FOLDER SCAN — {rootFolder}";
        TxtConsole.Text = $"Discovering 64-bit game executables under: {rootFolder} ...\r\n";
        SetStatus($"Discovering game executables in {rootFolder}...");

        int addedCount = 0;
        int updatedExistingCount = 0;
        int skippedNoAvx2Count = 0;
        GameProfile? firstAdded = null;

        try
        {
            List<string> candidates = await Task.Run(
                () => SteamAndScannerService.DiscoverCandidateGameExes(rootFolder), ct);

            AppendConsole($"Found {candidates.Count} candidate 64-bit game executable(s). Running parallel AVX2 instruction scan...\r\n");

            if (candidates.Count == 0)
            {
                SetStatus($"No 64-bit game executables found in {rootFolder}.");
                return;
            }

            /* Run up to 4 parallel avx2run.exe --scan workers across CPU cores */
            int maxParallel = Math.Clamp(Environment.ProcessorCount / 2, 2, 4);
            using var sem = new SemaphoreSlim(maxParallel, maxParallel);
            int completed = 0;

            var tasks = candidates.Select(async exePath =>
            {
                await sem.WaitAsync(ct);
                try
                {
                    var steam = SteamAndScannerService.TryDetectSteamInfo(exePath);
                    var scan = await SteamAndScannerService.ScanExecutableAsync(_avx2RunPath, exePath, ct);
                    int done = Interlocked.Increment(ref completed);

                    await Dispatcher.InvokeAsync(() =>
                    {
                        string displayName = SteamAndScannerService.ResolveFriendlyGameName(exePath, steam);
                        string appIdTag = steam != null ? $" [Steam AppID {steam.AppId}]" : "";

                        if (!scan.IsValidX64 || !scan.HasAvx2Instructions)
                        {
                            skippedNoAvx2Count++;
                            AppendConsole($"[{done}/{candidates.Count}] SKIP  {displayName}{appIdTag} — 0 AVX2/FMA3/BMI/LZCNT instructions");
                            SetStatus($"Scanning [{done}/{candidates.Count}]: {displayName} (no AVX2 needed)");
                            return;
                        }

                        var existing = FindExistingProfileByExe(exePath);
                        if (existing != null)
                        {
                            bool wasBootstrapper = !string.Equals(
                                Path.GetFullPath(existing.ExePath),
                                Path.GetFullPath(exePath),
                                StringComparison.OrdinalIgnoreCase);

                            if (wasBootstrapper)
                            {
                                existing.ExePath = exePath;
                                SteamAndScannerService.ApplyRecommendedSettings(existing, scan, steam, overwriteArgumentsAndNotes: false);
                            }
                            if (string.IsNullOrWhiteSpace(existing.SteamAppId) && steam != null)
                                existing.SteamAppId = steam.AppId;

                            existing.LastScanSummary = scan.FormatShortSummary();
                            existing.LastScanReport = scan.RawReport;
                            updatedExistingCount++;
                            AppendConsole($"[{done}/{candidates.Count}] KEEP  {existing.Name}{appIdTag} — already in list ({existing.LastScanSummary})");
                            SetStatus($"Scanning [{done}/{candidates.Count}]: updated scan info for {existing.Name}");
                            return;
                        }

                        /* Ensure unique profile display name if two distinct EXEs in one game both use AVX2 */
                        string finalName = displayName;
                        if (_profiles.Any(p => p.Name.Equals(finalName, StringComparison.OrdinalIgnoreCase)))
                        {
                            finalName = $"{displayName} ({Path.GetFileNameWithoutExtension(exePath)})";
                        }

                        var profile = new GameProfile
                        {
                            Name = finalName,
                            ExePath = exePath
                        };
                        SteamAndScannerService.ApplyRecommendedSettings(profile, scan, steam, overwriteArgumentsAndNotes: true);
                        _profiles.Add(profile);
                        firstAdded ??= profile;
                        addedCount++;

                        string spoofMode = profile.SpoofCpuid ? "CPUID Spoof ON" : "Native SSE4/AVX1 (--no-cpuid)";
                        string argsNote = string.IsNullOrWhiteSpace(profile.Arguments) ? "" : $", Args='{profile.Arguments}'";
                        AppendConsole($"[{done}/{candidates.Count}] ADDED {profile.Name}{appIdTag} — {profile.LastScanSummary} -> [{spoofMode}, Live JIT ON{argsNote}]");
                        SetStatus($"Scanning [{done}/{candidates.Count}]: added {profile.Name} ({profile.LastScanSummary})");
                    });
                }
                finally
                {
                    sem.Release();
                }
            }).ToArray();

            await Task.WhenAll(tasks);

            SaveProfilesToFile(_defaultProfilesPath);
            AppendConsole($"\r\n=== Folder Scan Complete ===");
            AppendConsole($"Added new AVX2 profiles: {addedCount} | Already in list: {updatedExistingCount} | Skipped (no AVX2): {skippedNoAvx2Count}");

            if (firstAdded != null && _current == null)
            {
                LstProfiles.SelectedItem = firstAdded;
            }
            SetStatus($"Folder scan finished: auto-added {addedCount} AVX2 game(s), updated {updatedExistingCount}, skipped {skippedNoAvx2Count} non-AVX2.");
        }
        catch (OperationCanceledException)
        {
            SaveProfilesToFile(_defaultProfilesPath);
            AppendConsole("\r\n[Scan stopped by user]");
            SetStatus($"Folder scan stopped ({addedCount} AVX2 game(s) added before stop).");
        }
        catch (Exception ex)
        {
            AppendConsole($"\r\n[Error] Folder scan failed: {ex.Message}");
            SetStatus($"Folder scan error: {ex.Message}");
        }
        finally
        {
            _folderScanCts?.Dispose();
            _folderScanCts = null;
            BtnScanFolder.Content = "Scan Folder...";
            BtnAddExe.IsEnabled = true;
        }
    }

    private void Window_DragOver(object sender, System.Windows.DragEventArgs e)
    {
        if (e.Data.GetDataPresent(System.Windows.DataFormats.FileDrop))
            e.Effects = System.Windows.DragDropEffects.Copy;
        else
            e.Effects = System.Windows.DragDropEffects.None;
        e.Handled = true;
    }

    private async void Window_Drop(object sender, System.Windows.DragEventArgs e)
    {
        if (!e.Data.GetDataPresent(System.Windows.DataFormats.FileDrop)) return;
        if (e.Data.GetData(System.Windows.DataFormats.FileDrop) is string[] items)
        {
            foreach (string item in items)
            {
                if (Directory.Exists(item))
                {
                    if (_folderScanCts == null)
                        await RunRecursiveFolderScanAsync(item);
                }
                else if (item.EndsWith(".exe", StringComparison.OrdinalIgnoreCase) && File.Exists(item))
                {
                    await AddAndAutoConfigureExeAsync(item);
                }
                else if (item.EndsWith(".json", StringComparison.OrdinalIgnoreCase) && File.Exists(item))
                {
                    LoadProfilesFromFile(item, seedDefaultIfMissing: false);
                }
            }
        }
    }

    /* ==================== Profile Item Management ==================== */
    private void BtnDuplicate_Click(object sender, RoutedEventArgs e)
    {
        if (_current == null) return;
        var copy = _current.Clone();
        _profiles.Add(copy);
        LstProfiles.SelectedItem = copy;
        SaveProfilesToFile(_defaultProfilesPath);
    }

    private void BtnMoveUp_Click(object sender, RoutedEventArgs e)
    {
        if (_current == null) return;
        int idx = _profiles.IndexOf(_current);
        if (idx > 0)
        {
            _profiles.Move(idx, idx - 1);
            LstProfiles.SelectedItem = _current;
            SaveProfilesToFile(_defaultProfilesPath);
        }
    }

    private void BtnRemove_Click(object sender, RoutedEventArgs e)
    {
        if (_current == null) return;
        var res = System.Windows.MessageBox.Show(this,
            $"Remove profile '{_current.Name}' from your saved list?\n(No game files on disk will be modified.)",
            "Remove Profile", MessageBoxButton.YesNo, MessageBoxImage.Question);
        if (res != MessageBoxResult.Yes) return;

        int idx = _profiles.IndexOf(_current);
        _profiles.Remove(_current);
        if (_profiles.Count > 0)
            LstProfiles.SelectedItem = _profiles[Math.Clamp(idx, 0, _profiles.Count - 1)];
        else
            SelectProfile(null);
        SaveProfilesToFile(_defaultProfilesPath);
    }

    private void BtnSaveProfiles_Click(object sender, RoutedEventArgs e)
    {
        SaveProfilesToFile(_defaultProfilesPath);
    }

    private void BtnLoadProfiles_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new Microsoft.Win32.OpenFileDialog
        {
            Title = "Load Game Profiles (.json)",
            InitialDirectory = _baseDir,
            Filter = "JSON Profile List (*.json)|*.json|All Files (*.*)|*.*"
        };
        if (dlg.ShowDialog(this) == true)
        {
            LoadProfilesFromFile(dlg.FileName, seedDefaultIfMissing: false);
            SaveProfilesToFile(_defaultProfilesPath);
        }
    }

    private void BtnExportProfiles_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new Microsoft.Win32.SaveFileDialog
        {
            Title = "Export Game Profiles (.json)",
            InitialDirectory = _baseDir,
            FileName = "avx2_profiles_backup.json",
            Filter = "JSON Profile List (*.json)|*.json"
        };
        if (dlg.ShowDialog(this) == true)
        {
            SaveProfilesToFile(dlg.FileName);
        }
    }

    /* ==================== Path, Steam AppID & Argument Helpers ==================== */
    private async void BtnBrowseExe_Click(object sender, RoutedEventArgs e)
    {
        if (_current == null) return;
        var dlg = new Microsoft.Win32.OpenFileDialog
        {
            Title = "Select Game Executable",
            Filter = "Executables (*.exe)|*.exe|All Files (*.*)|*.*"
        };
        if (File.Exists(_current.ExePath))
            dlg.InitialDirectory = Path.GetDirectoryName(_current.ExePath);
        if (dlg.ShowDialog(this) == true)
        {
            string chosenExe = SteamAndScannerService.ResolveRealGameExe(dlg.FileName);
            _current.ExePath = chosenExe;
            var steam = SteamAndScannerService.TryDetectSteamInfo(chosenExe);
            if (steam != null)
            {
                _current.SteamAppId = steam.AppId;
                if (_current.Name == "New Game" || string.IsNullOrWhiteSpace(_current.Name))
                    _current.Name = steam.GameName;
            }
            UpdateProxyButtonState();

            if (File.Exists(_avx2RunPath))
            {
                var scan = await SteamAndScannerService.ScanExecutableAsync(_avx2RunPath, chosenExe);
                SteamAndScannerService.ApplyRecommendedSettings(_current, scan, steam, overwriteArgumentsAndNotes: false);
                LblConsoleTitle.Text = $"BINARY SCAN REPORT — {Path.GetFileName(chosenExe)}";
                TxtConsole.Text = scan.RawReport;
            }
            SaveProfilesToFile(_defaultProfilesPath);
        }
    }

    private void BtnDetectSteamAppId_Click(object sender, RoutedEventArgs e)
    {
        if (_current == null || string.IsNullOrWhiteSpace(_current.ExePath))
        {
            SetStatus("Select a profile with a valid executable path first.");
            return;
        }

        SteamAndScannerService.ClearManifestCache();
        var steam = SteamAndScannerService.TryDetectSteamInfo(_current.ExePath);
        if (steam != null && !string.IsNullOrWhiteSpace(steam.AppId))
        {
            _current.SteamAppId = steam.AppId;
            SaveProfilesToFile(_defaultProfilesPath);
            string titleInfo = !string.IsNullOrWhiteSpace(steam.GameName) ? $" ({steam.GameName})" : "";
            SetStatus($"Imported Steam AppID {steam.AppId}{titleInfo}.");
        }
        else
        {
            SetStatus("No Steam appmanifest_*.acf or steam_appid.txt found for this executable.");
        }
    }

    private void BtnOpenExeFolder_Click(object sender, RoutedEventArgs e)
    {
        if (_current == null || string.IsNullOrWhiteSpace(_current.ExePath)) return;
        string? dir = Path.GetDirectoryName(_current.ExePath);
        if (!string.IsNullOrEmpty(dir) && Directory.Exists(dir))
        {
            Process.Start(new ProcessStartInfo("explorer.exe", $"\"{dir}\"") { UseShellExecute = true });
        }
    }

    private void BtnBrowseCwd_Click(object sender, RoutedEventArgs e)
    {
        if (_current == null) return;
        var dlg = new Microsoft.Win32.OpenFolderDialog
        {
            Title = "Select Working Directory for Game"
        };
        if (!string.IsNullOrWhiteSpace(_current.WorkingDirectory) && Directory.Exists(_current.WorkingDirectory))
            dlg.InitialDirectory = _current.WorkingDirectory;
        else if (File.Exists(_current.ExePath))
            dlg.InitialDirectory = Path.GetDirectoryName(_current.ExePath) ?? _baseDir;

        if (dlg.ShowDialog(this) == true && !string.IsNullOrWhiteSpace(dlg.FolderName))
        {
            _current.WorkingDirectory = dlg.FolderName;
            SaveProfilesToFile(_defaultProfilesPath);
        }
    }

    private void BtnQuickArg_Click(object sender, RoutedEventArgs e)
    {
        if (_current == null || sender is not System.Windows.Controls.Button btn || btn.Tag is not string flag) return;
        string cur = _current.Arguments?.Trim() ?? "";
        if (!cur.Contains(flag, StringComparison.OrdinalIgnoreCase))
        {
            _current.Arguments = string.IsNullOrEmpty(cur) ? flag : $"{cur} {flag}";
            SaveProfilesToFile(_defaultProfilesPath);
        }
    }

    private string GetLogPath(GameProfile p)
    {
        if (!string.IsNullOrWhiteSpace(p.CustomLogPath)) return p.CustomLogPath;
        var sb = new StringBuilder();
        foreach (char ch in p.Name)
            sb.Append(char.IsLetterOrDigit(ch) ? char.ToLowerInvariant(ch) : '_');
        string slug = sb.ToString().Trim('_');
        if (string.IsNullOrEmpty(slug)) slug = p.Id[..8];
        return Path.Combine(_logsDir, $"{slug}.log");
    }

    private string BuildAvx2RunArguments(GameProfile p, bool forSteamLaunchOptions = false)
    {
        var args = new List<string>();
        if (!p.SpoofCpuid) args.Add("--no-cpuid");
        if (!p.EnableJit) args.Add("--no-jit");
        if (p.PatchAllDlls) args.Add("--patch-all");
        if (p.KeepCallerCwd) args.Add("--keep-cwd");
        if (!string.IsNullOrWhiteSpace(p.WorkingDirectory))
        {
            args.Add("--cwd");
            args.Add($"\"{p.WorkingDirectory.Trim()}\"");
        }
        if (p.EnableLogging)
        {
            args.Add("--log");
            args.Add($"\"{GetLogPath(p)}\"");
        }
        if (p.WaitForExit && !forSteamLaunchOptions)
        {
            args.Add("--wait");
        }

        args.Add($"\"{p.ExePath}\"");
        if (!string.IsNullOrWhiteSpace(p.Arguments))
            args.Add(p.Arguments.Trim());

        if (forSteamLaunchOptions)
        {
            args.Add("--");
            args.Add("%command%");
        }
        return string.Join(" ", args);
    }

    /* ==================== Launch Game ==================== */
    private async void BtnLaunch_Click(object sender, RoutedEventArgs e)
    {
        if (_current == null) return;
        if (!File.Exists(_avx2RunPath) || !File.Exists(_avx2DllPath))
        {
            System.Windows.MessageBox.Show(this,
                $"Missing avx2run.exe or avx2emu.dll in:\n{_baseDir}",
                "Missing Core Files", MessageBoxButton.OK, MessageBoxImage.Error);
            return;
        }
        if (!File.Exists(_current.ExePath))
        {
            System.Windows.MessageBox.Show(this,
                $"Game executable not found:\n{_current.ExePath}",
                "Executable Not Found", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        var profile = _current;
        if (string.IsNullOrWhiteSpace(profile.SteamAppId))
        {
            var steam = SteamAndScannerService.TryDetectSteamInfo(profile.ExePath);
            if (steam != null) profile.SteamAppId = steam.AppId;
        }

        profile.LastPlayed = DateTime.Now;
        SaveProfilesToFile(_defaultProfilesPath);

        string cmdArgs = BuildAvx2RunArguments(profile);
        var psi = new ProcessStartInfo
        {
            FileName = _avx2RunPath,
            Arguments = cmdArgs,
            WorkingDirectory = !string.IsNullOrWhiteSpace(profile.WorkingDirectory) && Directory.Exists(profile.WorkingDirectory)
                ? profile.WorkingDirectory
                : (Path.GetDirectoryName(profile.ExePath) ?? _baseDir),
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true
        };

        if (!string.IsNullOrWhiteSpace(profile.SteamAppId))
        {
            string appId = profile.SteamAppId.Trim();
            psi.Environment["SteamAppId"] = appId;
            psi.Environment["SteamGameId"] = appId;
            psi.Environment["SteamOverlayGameId"] = appId;
        }

        LblConsoleTitle.Text = $"CONSOLE — LAUNCHING {profile.Name.ToUpperInvariant()}";
        TxtConsole.Text = $"> \"{_avx2RunPath}\" {cmdArgs}\r\n";
        SetStatus($"Launching {profile.Name}...");
        BtnLaunch.IsEnabled = false;

        try
        {
            using var proc = Process.Start(psi);
            if (proc == null)
            {
                AppendConsole("[Error] Failed to start avx2run.exe process.");
                return;
            }

            ApplyTargetPrioritySoon(profile);

            string stdout = await proc.StandardOutput.ReadToEndAsync();
            string stderr = await proc.StandardError.ReadToEndAsync();
            await proc.WaitForExitAsync();

            if (!string.IsNullOrWhiteSpace(stdout)) AppendConsole(stdout.TrimEnd());
            if (!string.IsNullOrWhiteSpace(stderr)) AppendConsole("[stderr] " + stderr.TrimEnd());

            if (profile.EnableLogging)
            {
                AppendConsole("\r\n--- Runtime Log (" + GetLogPath(profile) + ") ---");
                string logFile = GetLogPath(profile);
                if (File.Exists(logFile))
                    AppendConsole(await File.ReadAllTextAsync(logFile));
            }
            SetStatus($"{profile.Name} finished (exit code {proc.ExitCode}).");
        }
        catch (Exception ex)
        {
            AppendConsole($"[Error] Launch exception: {ex.Message}");
            SetStatus($"Error launching {profile.Name}: {ex.Message}");
        }
        finally
        {
            BtnLaunch.IsEnabled = true;
        }
    }

    private static async void ApplyTargetPrioritySoon(GameProfile profile)
    {
        if (string.Equals(profile.ProcessPriority, "Normal", StringComparison.OrdinalIgnoreCase))
            return;

        await Task.Delay(1500);
        try
        {
            string procName = Path.GetFileNameWithoutExtension(profile.ExePath);
            ProcessPriorityClass prio = profile.ProcessPriority == "High"
                ? ProcessPriorityClass.High
                : ProcessPriorityClass.AboveNormal;
            foreach (var p in Process.GetProcessesByName(procName))
            {
                try { p.PriorityClass = prio; } catch { }
            }
        }
        catch { }
    }

    /* ==================== Single-Profile Binary Scanner & Hex Translator ==================== */
    private async void BtnScan_Click(object sender, RoutedEventArgs e)
    {
        if (_current == null || !File.Exists(_current.ExePath))
        {
            SetStatus("Select a valid game .exe first before scanning.");
            return;
        }
        if (!File.Exists(_avx2RunPath)) return;

        var profile = _current;
        BtnScan.IsEnabled = false;
        string target = profile.ExePath;
        LblConsoleTitle.Text = $"BINARY SCAN REPORT — {Path.GetFileName(target)}";
        TxtConsole.Text = $"Scanning {target} (large 200+ MB binaries take ~2-5 seconds)...\r\n";
        SetStatus($"Scanning {Path.GetFileName(target)}...");

        try
        {
            var steam = SteamAndScannerService.TryDetectSteamInfo(target);
            var scan = await SteamAndScannerService.ScanExecutableAsync(_avx2RunPath, target);
            SteamAndScannerService.ApplyRecommendedSettings(profile, scan, steam, overwriteArgumentsAndNotes: false);
            if (string.IsNullOrWhiteSpace(profile.Notes) && scan.IsValidX64)
            {
                profile.Notes = scan.FormatShortSummary();
            }
            SaveProfilesToFile(_defaultProfilesPath);

            TxtConsole.Text = scan.RawReport;
            string appMsg = !string.IsNullOrEmpty(profile.SteamAppId) ? $" | Steam AppID {profile.SteamAppId}" : "";
            SetStatus($"Scan & auto-config complete for {profile.Name}: {profile.LastScanSummary}{appMsg}");
        }
        catch (Exception ex)
        {
            AppendConsole($"[Error] Scan failed: {ex.Message}");
        }
        finally
        {
            BtnScan.IsEnabled = true;
        }
    }

    private void BtnShowScanReport_Click(object sender, RoutedEventArgs e)
    {
        if (_current == null) return;
        if (!string.IsNullOrWhiteSpace(_current.LastScanReport))
        {
            LblConsoleTitle.Text = $"BINARY SCAN REPORT — {Path.GetFileName(_current.ExePath)}";
            TxtConsole.Text = _current.LastScanReport;
        }
        else
        {
            BtnScan_Click(sender, e);
        }
    }

    private async void BtnTranslateHex_Click(object sender, RoutedEventArgs e)
    {
        string hex = TxtHexBytes.Text?.Trim() ?? "";
        if (string.IsNullOrEmpty(hex) || !File.Exists(_avx2RunPath)) return;

        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = _avx2RunPath,
                Arguments = $"--translate \"{hex}\"",
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            };
            using var proc = Process.Start(psi);
            if (proc != null)
            {
                string outText = await proc.StandardOutput.ReadToEndAsync();
                string errText = await proc.StandardError.ReadToEndAsync();
                await proc.WaitForExitAsync();
                LblConsoleTitle.Text = "INSTRUCTION TRANSLATION (AVX2 → IVY BRIDGE AVX1/SSE)";
                TxtConsole.Text = outText + errText;
            }
        }
        catch (Exception ex)
        {
            AppendConsole($"[Error] Translate failed: {ex.Message}");
        }
    }

    /* ==================== Steam Options, Desktop Shortcut & Proxy DLL ==================== */
    private void BtnCopySteam_Click(object sender, RoutedEventArgs e)
    {
        if (_current == null) return;
        string steamCmd = $"\"{_avx2RunPath}\" {BuildAvx2RunArguments(_current, forSteamLaunchOptions: true)}";
        System.Windows.Clipboard.SetText(steamCmd);
        LblConsoleTitle.Text = "COPIED STEAM LAUNCH OPTIONS TO CLIPBOARD";
        TxtConsole.Text = "Paste this into Steam -> Right-click Game -> Properties -> Launch Options:\r\n\r\n" + steamCmd;
        SetStatus("Copied Steam Launch Options to clipboard!");
    }

    private void BtnDesktopShortcut_Click(object sender, RoutedEventArgs e)
    {
        if (_current == null || !File.Exists(_current.ExePath)) return;
        try
        {
            string desktop = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
            var safe = new StringBuilder();
            foreach (char c in _current.Name)
                if (!Path.GetInvalidFileNameChars().Contains(c)) safe.Append(c);
            string lnkPath = Path.Combine(desktop, $"{safe.ToString().Trim()} (AVX2).lnk");

            Type? shellType = Type.GetTypeFromProgID("WScript.Shell");
            if (shellType == null) throw new InvalidOperationException("WScript.Shell COM unavailable.");
            dynamic shell = Activator.CreateInstance(shellType)!;
            dynamic shortcut = shell.CreateShortcut(lnkPath);
            shortcut.TargetPath = _avx2RunPath;
            shortcut.Arguments = BuildAvx2RunArguments(_current, forSteamLaunchOptions: false);
            shortcut.WorkingDirectory = Path.GetDirectoryName(_current.ExePath) ?? _baseDir;
            shortcut.IconLocation = $"{_current.ExePath},0";
            shortcut.Description = $"Launch {_current.Name} via AVX2 Translator";
            shortcut.Save();

            SetStatus($"Created Desktop shortcut: {lnkPath}");
            System.Windows.MessageBox.Show(this,
                $"Desktop shortcut created:\n{lnkPath}",
                "Shortcut Created", MessageBoxButton.OK, MessageBoxImage.Information);
        }
        catch (Exception ex)
        {
            System.Windows.MessageBox.Show(this,
                $"Failed to create shortcut: {ex.Message}",
                "Shortcut Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private bool IsProxyInstalled(GameProfile? p)
    {
        if (p == null || !File.Exists(p.ExePath)) return false;
        string? dir = Path.GetDirectoryName(p.ExePath);
        if (string.IsNullOrEmpty(dir)) return false;
        return File.Exists(Path.Combine(dir, "version.dll")) &&
               File.Exists(Path.Combine(dir, "avx2emu.dll"));
    }

    private void UpdateProxyButtonState()
    {
        if (IsProxyInstalled(_current))
        {
            BtnToggleProxy.Content = "Remove Drop-in version.dll Proxy";
            BtnToggleProxy.Foreground = new System.Windows.Media.SolidColorBrush(
                (System.Windows.Media.Color)System.Windows.Media.ColorConverter.ConvertFromString("#FCA5A5"));
        }
        else
        {
            BtnToggleProxy.Content = "Install Drop-in version.dll Proxy";
            BtnToggleProxy.Foreground = new System.Windows.Media.SolidColorBrush(
                (System.Windows.Media.Color)System.Windows.Media.ColorConverter.ConvertFromString("#F1F5F9"));
        }
    }

    private void BtnToggleProxy_Click(object sender, RoutedEventArgs e)
    {
        if (_current == null || !File.Exists(_current.ExePath)) return;
        string? dir = Path.GetDirectoryName(_current.ExePath);
        if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir)) return;

        string dstVer = Path.Combine(dir, "version.dll");
        string dstEmu = Path.Combine(dir, "avx2emu.dll");

        if (IsProxyInstalled(_current))
        {
            try
            {
                if (File.Exists(dstVer)) File.Delete(dstVer);
                if (File.Exists(dstEmu)) File.Delete(dstEmu);
                UpdateProxyButtonState();
                SetStatus($"Removed drop-in version.dll + avx2emu.dll from {dir}");
            }
            catch (Exception ex)
            {
                System.Windows.MessageBox.Show(this, $"Could not remove proxy DLLs: {ex.Message}",
                    "Error", MessageBoxButton.OK, MessageBoxImage.Error);
            }
            return;
        }

        if (!File.Exists(_proxyDllPath) || !File.Exists(_avx2DllPath))
        {
            System.Windows.MessageBox.Show(this, "Missing proxy\\version.dll or avx2emu.dll.",
                "Missing Files", MessageBoxButton.OK, MessageBoxImage.Error);
            return;
        }

        bool hasAc = Directory.Exists(Path.Combine(dir, "BattlEye")) ||
                     Directory.Exists(Path.Combine(dir, "EasyAntiCheat"));
        if (hasAc)
        {
            var warn = System.Windows.MessageBox.Show(this,
                "Warning: A BattlEye or EasyAntiCheat folder was detected next to this executable!\n\n" +
                "Do NOT install drop-in proxy DLLs if you ever launch with anti-cheat active. " +
                "For private-server play (-nobattleye), using the green 'LAUNCH GAME' button (avx2run.exe) is safer because it leaves the game folder untouched.\n\n" +
                "Install version.dll + avx2emu.dll into the game folder anyway?",
                "Anti-Cheat Warning", MessageBoxButton.YesNo, MessageBoxImage.Warning);
            if (warn != MessageBoxResult.Yes) return;
        }

        try
        {
            File.Copy(_proxyDllPath, dstVer, overwrite: true);
            File.Copy(_avx2DllPath, dstEmu, overwrite: true);
            UpdateProxyButtonState();
            SetStatus($"Installed version.dll + avx2emu.dll into {dir}");
        }
        catch (Exception ex)
        {
            System.Windows.MessageBox.Show(this, $"Failed to copy proxy DLLs: {ex.Message}",
                "Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    /* ==================== Log & Scan Console Helpers ==================== */
    private void LoadProfileLogIntoConsole(GameProfile p, bool silentIfMissing)
    {
        string logPath = GetLogPath(p);
        if (!File.Exists(logPath) && p.Name.Contains("Dune", StringComparison.OrdinalIgnoreCase))
        {
            string legacy = Path.Combine(_baseDir, "dune_private.log");
            if (File.Exists(legacy)) logPath = legacy;
        }

        if (File.Exists(logPath))
        {
            try
            {
                LblConsoleTitle.Text = $"RUNTIME LOG — {Path.GetFileName(logPath)}";
                using var fs = new FileStream(logPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
                using var sr = new StreamReader(fs, Encoding.UTF8);
                TxtConsole.Text = sr.ReadToEnd();
                TxtConsole.ScrollToEnd();
            }
            catch (Exception ex)
            {
                TxtConsole.Text = $"[Could not read log: {ex.Message}]";
            }
        }
        else if (!string.IsNullOrWhiteSpace(p.LastScanReport))
        {
            LblConsoleTitle.Text = $"BINARY SCAN REPORT — {Path.GetFileName(p.ExePath)}";
            TxtConsole.Text = p.LastScanReport;
        }
        else if (!silentIfMissing)
        {
            TxtConsole.Text = $"No log file yet at {logPath}. Launch the game to generate runtime stats.";
        }
        else
        {
            LblConsoleTitle.Text = "CONSOLE — RUNTIME LOG & BINARY SCANNER";
            TxtConsole.Text = $"Profile: {p.Name}\r\nExecutable: {p.ExePath}\r\nMode: {p.ModeSummary}\r\n\r\nClick '▶ LAUNCH GAME' to start, or 'Scan & Auto-Config' to inspect its CPU instructions.";
        }
    }

    private void BtnRefreshLog_Click(object sender, RoutedEventArgs e)
    {
        if (_current != null) LoadProfileLogIntoConsole(_current, silentIfMissing: false);
    }

    private void BtnOpenLogFile_Click(object sender, RoutedEventArgs e)
    {
        if (_current == null) return;
        string logPath = GetLogPath(_current);
        if (!File.Exists(logPath))
        {
            string legacy = Path.Combine(_baseDir, "dune_private.log");
            if (File.Exists(legacy)) logPath = legacy;
        }
        if (File.Exists(logPath))
        {
            Process.Start(new ProcessStartInfo("notepad.exe", $"\"{logPath}\"") { UseShellExecute = true });
        }
        else
        {
            SetStatus($"Log file does not exist yet: {logPath}");
        }
    }

    private void BtnClearConsole_Click(object sender, RoutedEventArgs e)
    {
        TxtConsole.Clear();
    }

    private void AppendConsole(string text)
    {
        TxtConsole.AppendText(text + "\r\n");
        TxtConsole.ScrollToEnd();
    }

    private void SetStatus(string msg)
    {
        TxtStatus.Text = msg;
    }
}
