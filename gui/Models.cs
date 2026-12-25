using System.ComponentModel;
using System.IO;
using System.Runtime.CompilerServices;
using System.Text.Json.Serialization;
using System.Windows;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace AVX2Launcher;

public class GameProfile : INotifyPropertyChanged
{
    private string _id = Guid.NewGuid().ToString("N");
    private string _name = "New Game";
    private string _exePath = "";
    private string _arguments = "";
    private string _workingDirectory = "";
    private string _steamAppId = "";
    private bool _spoofCpuid = true;
    private bool _enableJit = true;
    private bool _patchAllDlls = false;
    private bool _keepCallerCwd = false;
    private bool _waitForExit = true;
    private bool _enableLogging = true;
    private string _customLogPath = "";
    private string _processPriority = "Normal";
    private string _notes = "";
    private string _lastScanSummary = "";
    private string _lastScanReport = "";
    private DateTime? _lastPlayed;

    [JsonIgnore]
    private ImageSource? _cachedIcon;

    public string Id { get => _id; set { _id = value; OnPropertyChanged(); } }

    public string Name
    {
        get => _name;
        set { _name = value; OnPropertyChanged(); }
    }

    public string ExePath
    {
        get => _exePath;
        set
        {
            if (_exePath != value)
            {
                _exePath = value;
                _cachedIcon = null;
                OnPropertyChanged();
                OnPropertyChanged(nameof(IconSource));
                OnPropertyChanged(nameof(ExeExists));
                OnPropertyChanged(nameof(ModeSummary));
            }
        }
    }

    public string Arguments
    {
        get => _arguments;
        set { _arguments = value; OnPropertyChanged(); OnPropertyChanged(nameof(ModeSummary)); }
    }

    public string WorkingDirectory
    {
        get => _workingDirectory;
        set { _workingDirectory = value; OnPropertyChanged(); }
    }

    public string SteamAppId
    {
        get => _steamAppId;
        set
        {
            _steamAppId = value;
            OnPropertyChanged();
            OnPropertyChanged(nameof(HasSteamAppId));
            OnPropertyChanged(nameof(SteamBadgeText));
            OnPropertyChanged(nameof(ModeSummary));
        }
    }

    public bool SpoofCpuid
    {
        get => _spoofCpuid;
        set { _spoofCpuid = value; OnPropertyChanged(); OnPropertyChanged(nameof(ModeSummary)); }
    }

    public bool EnableJit
    {
        get => _enableJit;
        set { _enableJit = value; OnPropertyChanged(); OnPropertyChanged(nameof(ModeSummary)); }
    }

    public bool PatchAllDlls
    {
        get => _patchAllDlls;
        set { _patchAllDlls = value; OnPropertyChanged(); }
    }

    public bool KeepCallerCwd
    {
        get => _keepCallerCwd;
        set { _keepCallerCwd = value; OnPropertyChanged(); }
    }

    public bool WaitForExit
    {
        get => _waitForExit;
        set { _waitForExit = value; OnPropertyChanged(); }
    }

    public bool EnableLogging
    {
        get => _enableLogging;
        set { _enableLogging = value; OnPropertyChanged(); }
    }

    public string CustomLogPath
    {
        get => _customLogPath;
        set { _customLogPath = value; OnPropertyChanged(); }
    }

    public string ProcessPriority
    {
        get => _processPriority;
        set { _processPriority = value; OnPropertyChanged(); }
    }

    public string Notes
    {
        get => _notes;
        set { _notes = value; OnPropertyChanged(); }
    }

    public string LastScanSummary
    {
        get => _lastScanSummary;
        set
        {
            _lastScanSummary = value;
            OnPropertyChanged();
            OnPropertyChanged(nameof(ModeSummary));
        }
    }

    public string LastScanReport
    {
        get => _lastScanReport;
        set { _lastScanReport = value; OnPropertyChanged(); }
    }

    public DateTime? LastPlayed
    {
        get => _lastPlayed;
        set { _lastPlayed = value; OnPropertyChanged(); OnPropertyChanged(nameof(LastPlayedText)); }
    }

    [JsonIgnore]
    public bool ExeExists => !string.IsNullOrWhiteSpace(ExePath) && File.Exists(ExePath);

    [JsonIgnore]
    public bool HasSteamAppId => !string.IsNullOrWhiteSpace(SteamAppId);

    [JsonIgnore]
    public string SteamBadgeText => HasSteamAppId ? $"Steam #{SteamAppId.Trim()}" : "";

    [JsonIgnore]
    public string ModeSummary
    {
        get
        {
            string cpu = SpoofCpuid ? "CPUID Spoof" : "Native SSE4/AVX1";
            string jit = EnableJit ? "Live JIT" : "VEH Only";
            string baseMode = HasSteamAppId ? $"AppID {SteamAppId.Trim()} • {cpu}" : $"{cpu} • {jit}";
            if (!string.IsNullOrWhiteSpace(LastScanSummary))
                return $"{baseMode} • {LastScanSummary}";
            return baseMode;
        }
    }

    [JsonIgnore]
    public string LastPlayedText => LastPlayed.HasValue
        ? $"Last launched: {LastPlayed.Value:g}"
        : "Never launched";

    [JsonIgnore]
    public ImageSource? IconSource
    {
        get
        {
            if (_cachedIcon != null) return _cachedIcon;
            if (!ExeExists) return null;
            try
            {
                using var ico = System.Drawing.Icon.ExtractAssociatedIcon(ExePath);
                if (ico != null)
                {
                    var bmp = Imaging.CreateBitmapSourceFromHIcon(
                        ico.Handle,
                        Int32Rect.Empty,
                        BitmapSizeOptions.FromEmptyOptions());
                    bmp.Freeze();
                    _cachedIcon = bmp;
                }
            }
            catch
            {
                _cachedIcon = null;
            }
            return _cachedIcon;
        }
    }

    public GameProfile Clone()
    {
        return new GameProfile
        {
            Id = Guid.NewGuid().ToString("N"),
            Name = Name + " (Copy)",
            ExePath = ExePath,
            Arguments = Arguments,
            WorkingDirectory = WorkingDirectory,
            SteamAppId = SteamAppId,
            SpoofCpuid = SpoofCpuid,
            EnableJit = EnableJit,
            PatchAllDlls = PatchAllDlls,
            KeepCallerCwd = KeepCallerCwd,
            WaitForExit = WaitForExit,
            EnableLogging = EnableLogging,
            CustomLogPath = "",
            ProcessPriority = ProcessPriority,
            Notes = Notes,
            LastScanSummary = LastScanSummary,
            LastScanReport = LastScanReport
        };
    }

    public event PropertyChangedEventHandler? PropertyChanged;
    protected void OnPropertyChanged([CallerMemberName] string? prop = null)
        => PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(prop));
}

public class ProfileStore
{
    public int Version { get; set; } = 1;
    public string? SelectedProfileId { get; set; }
    public List<GameProfile> Profiles { get; set; } = new();
}
