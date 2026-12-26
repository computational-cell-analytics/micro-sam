// The Windows installer of μSAM2. 'build.py' compiles it with the C# compiler that is part of Windows (C# 5).
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("μSAM2 Setup")]
[assembly: AssemblyProduct("μSAM2")]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: TargetFramework(".NETFramework,Version=v4.7.2")]

class SetupException : Exception
{
    public SetupException(string message) : base(message) { }
}

class Options
{
    public bool Silent, Uninstall, ForceCpu, Relaunched;
    public string Root;

    public Options(string[] args)
    {
        string appData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        Root = Path.Combine(appData, "uSAM2");
        foreach (string arg in args)
        {
            string key = arg.ToUpperInvariant();
            if (key == "/S") Silent = true;
            else if (key == "/CPU") ForceCpu = true;
            else if (key == "/UNINSTALL") Uninstall = true;
            else if (key == "/RELAUNCHED") Relaunched = true;
            else if (key.StartsWith("/D=")) Root = Path.GetFullPath(arg.Substring(3).Trim('"'));
            else throw new SetupException("Unknown option: " + arg);
        }
    }
}

class Installer
{
    const string UninstallKey = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\uSAM2";
    const int Attempts = 3;

    public Action<string> OnStatus = delegate { };
    public Action<double> OnProgress = delegate { };

    readonly Options options;
    readonly string root;
    readonly object logLock = new object();
    readonly Dictionary<string, string> settings = ReadSettings();
    StreamWriter log;
    Process current;
    volatile bool cancelled;

    public Installer(Options options)
    {
        this.options = options;
        root = options.Root;
    }

    public string LogPath { get { return Path.Combine(root, "install.log"); } }
    string Cache { get { return Path.Combine(root, "cache"); } }
    string Launcher { get { return Path.Combine(root, "usam2_launcher.py"); } }

    string EnvironmentPath(string name) { return Path.Combine(root, ".pixi", "envs", name); }

    static string[] ShortcutPaths()
    {
        return new[] {
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), "μSAM2.lnk"),
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), "μSAM2.lnk"),
        };
    }

    public static bool HasNvidiaGpu()
    {
        string system = Environment.GetFolderPath(Environment.SpecialFolder.System);
        string smi = Path.Combine(system, "nvidia-smi.exe");
        if (!File.Exists(smi)) return false;
        try
        {
            var info = new ProcessStartInfo(smi) {
                UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true
            };
            using (Process process = Process.Start(info))
            {
                string output = process.StandardOutput.ReadToEnd();
                process.WaitForExit();
                // The table header contains the newest CUDA version that the driver supports.
                Match match = Regex.Match(output, @"CUDA[^:|]*Version\s*:\s*(\d+)");
                return process.ExitCode == 0 && match.Success && int.Parse(match.Groups[1].Value) >= 12;
            }
        }
        catch (Exception)
        {
            return false;
        }
    }

    void Log(string line)
    {
        lock (logLock)
        {
            if (log != null) log.WriteLine(line);
            if (options.Silent) Console.WriteLine(line);
        }
    }

    void Status(string text)
    {
        if (cancelled) throw new OperationCanceledException();
        Log("[" + DateTime.Now.ToString("HH:mm:ss") + "] " + text);
        OnStatus(text);
    }

    public void Cancel()
    {
        cancelled = true;
        Process process = current;
        try { if (process != null) process.Kill(); } catch (Exception) { }
    }

    public void Install()
    {
        bool gpu = !options.ForceCpu && HasNvidiaGpu();
        CheckComputer(gpu);
        CheckNotRunning();

        Directory.CreateDirectory(root);
        log = new StreamWriter(LogPath, false, new UTF8Encoding(false)) { AutoFlush = true };
        try
        {
            Log("Installing μSAM2 in " + root + " on " + Environment.OSVersion);
            foreach (string old in Directory.GetDirectories(root, "trash-*")) DeleteFolder(old);
            ExtractPayload();
            string pixi = DownloadPixi();

            string environment = gpu ? "gpu" : "default";
            if (gpu && !TryInstallEnvironment(pixi, "gpu"))
            {
                Log("The version for NVIDIA GPUs could not be installed, continue with the CPU version.");
                environment = "default";
                gpu = false;
            }
            if (!gpu && !TryInstallEnvironment(pixi, "default"))
                throw new SetupException("The download failed. Check your internet connection and try again.");

            string python = Path.Combine(EnvironmentPath(environment), "python.exe");
            Status("Step 2 of 3: Install");
            OnProgress(0.75);
            string wheel = Path.Combine(root, settings["wheel"]);
            string pipArguments = "-I -m pip install --isolated --no-deps --no-index --force-reinstall "
                + "--disable-pip-version-check --no-warn-script-location " + Quote(wheel);
            if (Run(python, pipArguments) != 0) throw new SetupException("micro-sam could not be installed.");

            Status("Step 3 of 3: Check (this can take a few minutes)");
            OnProgress(0.8);
            if (Run(python, "-I -X utf8 " + Quote(Launcher) + " --check") != 0)
                throw new SetupException("μSAM2 was installed, but it does not start.");

            CreateShortcuts(Path.Combine(EnvironmentPath(environment), "pythonw.exe"));
            RegisterUninstaller();
            DiscardFolder(EnvironmentPath(environment == "gpu" ? "default" : "gpu"));
            DiscardFolder(Cache);
            OnProgress(1);
            Status("Done");
        }
        catch (Exception exception)
        {
            Log(cancelled ? "The installation was cancelled." : exception.ToString());
            if (cancelled) throw new OperationCanceledException();
            throw;
        }
        finally
        {
            lock (logLock) { log.Dispose(); log = null; }
        }
    }

    void CheckComputer(bool gpu)
    {
        if (!Environment.Is64BitOperatingSystem) throw new SetupException("μSAM2 needs a 64-bit version of Windows.");
        string drive = Path.GetPathRoot(root);
        if (drive.StartsWith(@"\\")) return;
        double needed = gpu ? 18 : 7;
        double free = new DriveInfo(drive).AvailableFreeSpace / 1e9;
        // An update needs less space. pip creates this command once the environment is complete.
        string command = Path.Combine(EnvironmentPath(gpu ? "gpu" : "default"), "Scripts", "micro_sam.exe");
        if (File.Exists(command)) needed /= 2;
        if (free < needed)
            throw new SetupException(string.Format(
                "μSAM2 needs {0:0} GB of free disk space on drive {1}, but only {2:0.0} GB are free.", needed, drive, free
            ));
    }

    void CheckNotRunning()
    {
        string prefix = Path.Combine(root, ".pixi") + @"\";
        foreach (Process process in Process.GetProcesses())
        {
            string path;
            try { path = process.MainModule.FileName; } catch (Exception) { continue; }
            if (path.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                throw new SetupException("μSAM2 is running. Please close it and try again.");
        }
    }

    void ExtractPayload()
    {
        foreach (string old in Directory.GetFiles(root, "micro_sam-*.whl")) File.Delete(old);
        using (ZipArchive archive = OpenPayload())
        {
            foreach (ZipArchiveEntry entry in archive.Entries)
                entry.ExtractToFile(Path.Combine(root, entry.FullName), true);
        }
    }

    static ZipArchive OpenPayload()
    {
        return new ZipArchive(Assembly.GetExecutingAssembly().GetManifestResourceStream("payload.zip"));
    }

    static string[] ReadPayload(string name)
    {
        using (ZipArchive archive = OpenPayload())
        using (var reader = new StreamReader(archive.GetEntry(name).Open()))
            return reader.ReadToEnd().Split(new[] { '\n' }, StringSplitOptions.RemoveEmptyEntries);
    }

    static Dictionary<string, string> ReadSettings()
    {
        return ReadPayload("settings.txt").Select(line => line.Split(new[] { '=' }, 2))
            .ToDictionary(x => x[0], x => x[1]);
    }

    // The size of the packages in an environment.
    static Dictionary<string, long> ReadPackages(string environment)
    {
        return ReadPayload("packages.txt").Select(line => line.Split(' '))
            .Where(x => x[0] == environment + "_win-64").ToDictionary(x => x[1], x => long.Parse(x[2]));
    }

    public static long GetDownloadSize(string environment) { return ReadPackages(environment).Values.Sum(); }

    static string Sha256(string path)
    {
        using (var sha = SHA256.Create())
        using (Stream stream = File.OpenRead(path))
            return string.Concat(sha.ComputeHash(stream).Select(b => b.ToString("x2")));
    }

    string DownloadPixi()
    {
        Status("Step 1 of 3: Download");
        string tools = Path.Combine(root, "tools");
        string archive = Path.Combine(tools, "pixi.zip");
        string pixi = Path.Combine(tools, "pixi.exe");
        Directory.CreateDirectory(tools);
        string hash = settings["pixi_sha256_win-64"];
        for (int attempt = 1; !File.Exists(archive) || Sha256(archive) != hash; attempt++)
        {
            if (cancelled) throw new OperationCanceledException();
            if (attempt > Attempts)
                throw new SetupException("The download failed. Check your internet connection and try again.");
            try
            {
                ServicePointManager.SecurityProtocol |= SecurityProtocolType.Tls12;
                using (var client = new WebClient())
                {
                    client.Proxy.Credentials = CredentialCache.DefaultCredentials;
                    client.DownloadFile(settings["pixi_url_win-64"], archive);
                }
            }
            catch (WebException exception)
            {
                Log("Attempt " + attempt + " failed: " + exception.Message);
                Thread.Sleep(2000 * attempt);
            }
        }
        File.Delete(pixi);
        ZipFile.ExtractToDirectory(archive, tools);
        return pixi;
    }

    bool TryInstallEnvironment(string pixi, string name)
    {
        Status("Step 1 of 3: Download");
        string arguments = "install --frozen --no-config --no-progress --environment " + name
            + " --manifest-path " + Quote(Path.Combine(root, "pixi.toml"));
        Dictionary<string, long> packages = ReadPackages(name);
        using (var stopped = new ManualResetEvent(false))
        {
            var timer = new System.Threading.Timer(x => ShowProgress(name, packages), null, 1000, 1000);
            try
            {
                int attempt = 0;
                int before = FindFinished(name, packages).Count;
                while (attempt < Attempts)
                {
                    if (Run(pixi, arguments) == 0) return true;
                    if (cancelled) throw new OperationCanceledException();
                    // The next attempt continues with the packages that are finished.
                    int after = FindFinished(name, packages).Count;
                    attempt = after > before ? 1 : attempt + 1;
                    before = after;
                    Thread.Sleep(2000 * attempt);
                }
                return false;
            }
            finally
            {
                timer.Dispose(stopped);
                stopped.WaitOne();
            }
        }
    }

    // pixi unpacks a package in a temporary folder and renames it when the package is complete.
    List<string> FindFinished(string environment, Dictionary<string, long> packages)
    {
        string cache = Path.Combine(Cache, "pkgs");
        string installed = Path.Combine(EnvironmentPath(environment), "conda-meta");
        var finished = new HashSet<string>();
        if (Directory.Exists(cache))
            finished.UnionWith(Directory.EnumerateDirectories(cache).Select(Path.GetFileName));
        if (Directory.Exists(installed))
            finished.UnionWith(Directory.EnumerateFiles(installed, "*.json").Select(Path.GetFileNameWithoutExtension));
        return packages.Keys.Where(finished.Contains).ToList();
    }

    void ShowProgress(string environment, Dictionary<string, long> packages)
    {
        if (cancelled) return;
        try
        {
            List<string> finished = FindFinished(environment, packages);
            double done = finished.Sum(x => packages[x]) / 1e6, total = packages.Values.Sum() / 1e6;
            OnStatus(finished.Count < packages.Count
                ? string.Format("Step 1 of 3: Download ({0:0} of {1:0} MB)", done, total) : "Step 2 of 3: Install");
            OnProgress(0.7 * done / total);
        }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
    }

    static string Quote(string argument) { return "\"" + argument + "\""; }

    int Run(string program, string arguments)
    {
        if (cancelled) throw new OperationCanceledException();
        Log("> " + program + " " + arguments);
        var info = new ProcessStartInfo(program, arguments) {
            UseShellExecute = false, CreateNoWindow = true, WorkingDirectory = root,
            RedirectStandardOutput = true, RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8,
        };
        // Settings of other python installations must not change this one.
        foreach (string name in info.EnvironmentVariables.Keys.Cast<string>().ToArray())
        {
            if (Regex.IsMatch(name, "^(PYTHON|PIP_|CONDA|MAMBA|PIXI|RATTLER|QT_)", RegexOptions.IgnoreCase))
                info.EnvironmentVariables.Remove(name);
        }
        info.EnvironmentVariables["PIXI_HOME"] = Path.Combine(root, "tools");
        info.EnvironmentVariables["PIXI_CACHE_DIR"] = Cache;
        info.EnvironmentVariables["RATTLER_CACHE_DIR"] = Cache;
        info.EnvironmentVariables["PYTHONUTF8"] = "1";
        using (var process = new Process { StartInfo = info })
        {
            DataReceivedEventHandler write = (sender, e) => { if (e.Data != null) Log(e.Data); };
            process.OutputDataReceived += write;
            process.ErrorDataReceived += write;
            process.Start();
            current = process;
            if (cancelled) Cancel();
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
            process.WaitForExit();
            current = null;
            Log("Exit code: " + process.ExitCode);
            return process.ExitCode;
        }
    }

    void CreateShortcuts(string pythonw)
    {
        foreach (string path in ShortcutPaths())
        {
            var link = (IShellLinkW)new ShellLink();
            link.SetPath(pythonw);
            link.SetArguments("-I -X utf8 " + Quote(Launcher));
            link.SetWorkingDirectory(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile));
            link.SetIconLocation(Path.Combine(root, "logo.ico"), 0);
            link.SetDescription("Segment Anything for Microscopy");
            SetAppId((IPropertyStore)link, "uSAM2");
            ((IPersistFile)link).Save(path, true);
        }
    }

    // The launcher uses the same ID. The taskbar shows the name and icon of the shortcut with the ID of the app.
    static void SetAppId(IPropertyStore store, string id)
    {
        var key = new PropertyKey { Format = new Guid("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3"), Id = 5 };
        var value = new PropertyValue { Type = 31, Text = Marshal.StringToCoTaskMemUni(id) };
        try
        {
            store.SetValue(ref key, ref value);
            store.Commit();
        }
        finally
        {
            Marshal.FreeCoTaskMem(value.Text);
        }
    }

    void RegisterUninstaller()
    {
        string uninstaller = Path.Combine(root, "uninstall.exe");
        string self = Assembly.GetExecutingAssembly().Location;
        if (!string.Equals(self, uninstaller, StringComparison.OrdinalIgnoreCase)) File.Copy(self, uninstaller, true);
        using (RegistryKey key = Registry.CurrentUser.CreateSubKey(UninstallKey))
        {
            key.SetValue("DisplayName", "μSAM2");
            key.SetValue("DisplayVersion", settings["version"]);
            key.SetValue("Publisher", "computational-cell-analytics");
            key.SetValue("DisplayIcon", Path.Combine(root, "logo.ico"));
            key.SetValue("InstallLocation", root);
            string command = Quote(uninstaller) + " /uninstall " + Quote("/D=" + root);
            key.SetValue("UninstallString", command);
            key.SetValue("QuietUninstallString", command + " /S");
            key.SetValue("NoModify", 1);
            key.SetValue("NoRepair", 1);
        }
    }

    public void CheckUninstall()
    {
        if (!File.Exists(Launcher)) throw new SetupException("μSAM2 is not installed in " + root + ".");
        CheckNotRunning();
    }

    public void Uninstall()
    {
        CheckUninstall();
        foreach (string path in ShortcutPaths()) File.Delete(path);
        Registry.CurrentUser.DeleteSubKeyTree(UninstallKey, false);

        // Only delete what the installer created, in case the folder contains other files.
        foreach (string folder in new[] { ".pixi", "cache", "tools" }) DeleteFolder(Path.Combine(root, folder));
        foreach (string folder in Directory.GetDirectories(root, "trash-*")) DeleteFolder(folder);
        foreach (string file in Directory.GetFiles(root, "micro_sam-*.whl")) File.Delete(file);
        string[] files = {
            "install.log", "logo.ico", "logo.png", "packages.txt", "pixi.lock", "pixi.toml", "settings.txt",
            "uninstall.exe", "uSAM2.log", "usam2_launcher.py", "usam2_splash.py", "hippo.json"
        };
        foreach (string file in files) File.Delete(Path.Combine(root, file));
        if (!Directory.EnumerateFileSystemEntries(root).Any()) Directory.Delete(root);
    }

    static Process StartDeletion(string path)
    {
        // The prefix allows paths with more than 260 characters.
        return Process.Start(new ProcessStartInfo("cmd.exe", "/c rmdir /s /q " + Quote(@"\\?\" + path)) {
            UseShellExecute = false, CreateNoWindow = true, WorkingDirectory = Path.GetTempPath()
        });
    }

    void DeleteFolder(string path)
    {
        for (int attempt = 0; Directory.Exists(path) && attempt < 10; attempt++)
        {
            using (Process process = StartDeletion(path)) process.WaitForExit();
            if (Directory.Exists(path)) Thread.Sleep(1000);
        }
        if (Directory.Exists(path)) Log("Could not delete " + path);
    }

    // Delete a folder in the background, because this can take a minute.
    void DiscardFolder(string path)
    {
        if (!Directory.Exists(path)) return;
        string trash = Path.Combine(root, "trash-" + Guid.NewGuid().ToString("N"));
        try
        {
            Directory.Move(path, trash);
            StartDeletion(trash).Dispose();
        }
        catch (IOException exception)
        {
            Log("Could not delete " + path + ": " + exception.Message);
        }
    }

    [ComImport, Guid("00021401-0000-0000-C000-000000000046")]
    class ShellLink { }

    [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("000214F9-0000-0000-C000-000000000046")]
    interface IShellLinkW
    {
        void GetPath(IntPtr file, int size, IntPtr data, uint flags);
        void GetIDList(out IntPtr idList);
        void SetIDList(IntPtr idList);
        void GetDescription(IntPtr name, int size);
        void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string name);
        void GetWorkingDirectory(IntPtr folder, int size);
        void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string folder);
        void GetArguments(IntPtr arguments, int size);
        void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string arguments);
        void GetHotkey(out short hotkey);
        void SetHotkey(short hotkey);
        void GetShowCmd(out int command);
        void SetShowCmd(int command);
        void GetIconLocation(IntPtr path, int size, out int index);
        void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string path, int index);
        void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string path, uint reserved);
        void Resolve(IntPtr window, uint flags);
        void SetPath([MarshalAs(UnmanagedType.LPWStr)] string file);
    }

    [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("0000010b-0000-0000-C000-000000000046")]
    interface IPersistFile
    {
        void GetClassID(out Guid classId);
        [PreserveSig] int IsDirty();
        void Load([MarshalAs(UnmanagedType.LPWStr)] string file, uint mode);
        void Save([MarshalAs(UnmanagedType.LPWStr)] string file, [MarshalAs(UnmanagedType.Bool)] bool remember);
        void SaveCompleted([MarshalAs(UnmanagedType.LPWStr)] string file);
        void GetCurFile([MarshalAs(UnmanagedType.LPWStr)] out string file);
    }

    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    struct PropertyKey { public Guid Format; public uint Id; }

    // PROPVARIANT with a string.
    [StructLayout(LayoutKind.Sequential)]
    struct PropertyValue { public ushort Type, Reserved1, Reserved2, Reserved3; public IntPtr Text, Unused; }

    [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99")]
    interface IPropertyStore
    {
        void GetCount(out uint count);
        void GetAt(uint index, out PropertyKey key);
        void GetValue(ref PropertyKey key, out PropertyValue value);
        void SetValue(ref PropertyKey key, ref PropertyValue value);
        void Commit();
    }
}

class SetupForm : Form
{
    readonly Installer installer;
    readonly Label status = new Label();
    readonly ProgressBar progress = new ProgressBar();
    readonly Button action = new Button();
    bool installing;

    public SetupForm(Options options)
    {
        installer = new Installer(options);
        installer.OnStatus = value => Post(() => status.Text = value);
        installer.OnProgress = value => Post(() => {
            progress.Value = Math.Max(progress.Value, (int)(progress.Maximum * value));
        });

        Text = "μSAM2 Setup";
        Icon = Icon.ExtractAssociatedIcon(Assembly.GetExecutingAssembly().Location);
        Font = new Font("Segoe UI", 10F);
        BackColor = Color.White;
        AutoScaleDimensions = new SizeF(96F, 96F);
        AutoScaleMode = AutoScaleMode.Dpi;
        ClientSize = new Size(560, 250);
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;

        var logo = new PictureBox { Bounds = new Rectangle(20, 20, 130, 120), SizeMode = PictureBoxSizeMode.Zoom };
        logo.Image = Image.FromStream(Assembly.GetExecutingAssembly().GetManifestResourceStream("logo.png"));
        var title = new Label {
            Bounds = new Rectangle(170, 18, 370, 40), Text = "Install μSAM2", Font = new Font("Segoe UI", 18F)
        };
        bool gpu = !options.ForceCpu && Installer.HasNvidiaGpu();
        double size = Installer.GetDownloadSize(gpu ? "gpu" : "default") / 1e9;
        string text = "Segment Anything for Microscopy\nVersion for {0}\nDownload size: {1:0.0} GB";
        var description = new Label {
            Bounds = new Rectangle(172, 62, 370, 80), Text = string.Format(text, gpu ? "NVIDIA GPUs" : "CPUs", size)
        };
        status.Bounds = new Rectangle(20, 150, 520, 24);
        status.AutoEllipsis = true;
        progress.Bounds = new Rectangle(20, 176, 520, 16);
        progress.Maximum = 1000;
        action.Bounds = new Rectangle(420, 206, 120, 32);
        action.Text = "Install";
        action.Click += (sender, e) => Start();
        AcceptButton = action;
        Controls.AddRange(new Control[] { logo, title, description, status, progress, action });
        FormClosing += Closing_;
    }

    void Post(Action update)
    {
        try { if (IsHandleCreated) BeginInvoke(update); } catch (InvalidOperationException) { }
    }

    void Start()
    {
        installing = true;
        action.Enabled = false;
        progress.Value = 0;
        var thread = new Thread(() => {
            Exception error = null;
            try { installer.Install(); } catch (Exception exception) { error = exception; }
            Post(() => Finish(error));
        });
        thread.SetApartmentState(ApartmentState.STA);
        thread.Start();
    }

    void Finish(Exception error)
    {
        installing = false;
        if (error is OperationCanceledException)
        {
            Close();
            return;
        }
        if (error == null)
        {
            string message = "μSAM2 is installed. Start it from your desktop.";
            MessageBox.Show(this, message, Text, MessageBoxButtons.OK, MessageBoxIcon.Information);
            Close();
            return;
        }
        status.Text = "The installation failed.";
        action.Text = "Try again";
        action.Enabled = true;
        string details = error is SetupException ? error.Message : error.GetType().Name + ": " + error.Message;
        if (File.Exists(installer.LogPath)) details += "\n\nThe details are in the file " + installer.LogPath;
        MessageBox.Show(this, details, Text, MessageBoxButtons.OK, MessageBoxIcon.Error);
    }

    void Closing_(object sender, FormClosingEventArgs e)
    {
        if (!installing) return;
        e.Cancel = true;
        string question = "Do you want to cancel the installation?";
        if (MessageBox.Show(this, question, Text, MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes)
            return;
        if (!installing)
        {
            Close();
            return;
        }
        status.Text = "Cancelling ...";
        installer.Cancel();
    }
}

static class Program
{
    [DllImport("user32.dll")]
    static extern bool SetProcessDPIAware();

    [DllImport("kernel32.dll")]
    static extern bool AttachConsole(int processId);

    [STAThread]
    static int Main(string[] args)
    {
        SetProcessDPIAware();
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Options options = null;
        try
        {
            options = new Options(args);
            if (options.Silent)
            {
                if (!Console.IsOutputRedirected) AttachConsole(-1);
                try { Console.OutputEncoding = new UTF8Encoding(false); } catch (IOException) { }
            }
            if (options.Uninstall) return Uninstall(options);
            if (!options.Silent)
            {
                Application.Run(new SetupForm(options));
                return 0;
            }
            new Installer(options).Install();
            return 0;
        }
        catch (Exception exception)
        {
            if (options != null && options.Silent) Console.Error.WriteLine(exception.Message);
            else MessageBox.Show(exception.Message, "μSAM2", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }

    static int Uninstall(Options options)
    {
        if (!options.Relaunched)
        {
            new Installer(options).CheckUninstall();
            // A running program cannot delete itself, so a copy outside of the installation does the work.
            string copy = Path.Combine(Path.GetTempPath(), "uSAM2-uninstall.exe");
            File.Copy(Assembly.GetExecutingAssembly().Location, copy, true);
            string arguments = "/uninstall /relaunched \"/D=" + options.Root + "\"" + (options.Silent ? " /S" : "");
            var info = new ProcessStartInfo(copy, arguments) {
                UseShellExecute = false, WorkingDirectory = Path.GetTempPath()
            };
            Process.Start(info).Dispose();
            return 0;
        }
        // Wait until the program that started this copy has closed.
        Thread.Sleep(1000);
        if (!options.Silent)
        {
            string question = "Do you want to remove μSAM2 from this computer?";
            DialogResult answer = MessageBox.Show(
                question, "μSAM2", MessageBoxButtons.YesNo, MessageBoxIcon.Question
            );
            if (answer != DialogResult.Yes) return 0;
        }
        new Installer(options).Uninstall();
        if (!options.Silent)
            MessageBox.Show("μSAM2 was removed.", "μSAM2", MessageBoxButtons.OK, MessageBoxIcon.Information);
        return 0;
    }
}
