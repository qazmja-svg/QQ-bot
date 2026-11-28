using System;
using System.Diagnostics;
using System.IO;
using System.Text;

class Program
{
    static string FindPythonw(string baseDir)
    {
        string bundled = Path.Combine(baseDir, "runtime", "pythonw.exe");
        if (File.Exists(bundled)) return bundled;

        string windows = Environment.GetFolderPath(Environment.SpecialFolder.Windows);
        string pyw = Path.Combine(windows, "pyw.exe");
        if (File.Exists(pyw)) return pyw;

        string path = Environment.GetEnvironmentVariable("PATH") ?? "";
        foreach (string dir in path.Split(new[] { ';' }, StringSplitOptions.RemoveEmptyEntries))
        {
            try
            {
                string candidate = Path.Combine(dir.Trim('"'), "pythonw.exe");
                if (File.Exists(candidate)) return candidate;
            }
            catch { }
        }

        string local = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "Programs", "Python");
        string found = NewestPythonw(local);
        if (found != null) return found;

        foreach (string root in new[] {
            Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),
            Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86),
            "C:\\"
        })
        {
            found = NewestPythonw(root);
            if (found != null) return found;
        }
        return null;
    }

    static string NewestPythonw(string root)
    {
        try
        {
            if (!Directory.Exists(root)) return null;
            string[] dirs = Directory.GetDirectories(root, "Python3*");
            Array.Sort(dirs);
            Array.Reverse(dirs);
            foreach (string dir in dirs)
            {
                string candidate = Path.Combine(dir, "pythonw.exe");
                if (File.Exists(candidate)) return candidate;
            }
        }
        catch { }
        return null;
    }

    static void Main()
    {
        string baseDir = AppDomain.CurrentDomain.BaseDirectory;
        string script = Path.Combine(baseDir, "launch_app.py");
        string python = FindPythonw(baseDir);

        string logPath = Environment.GetEnvironmentVariable("AI_BOT_LAUNCH_LOG");
        if (!String.IsNullOrEmpty(logPath))
        {
            try
            {
                File.WriteAllText(
                    logPath,
                    "base=" + baseDir + "\r\npython=" + (python ?? "none") + "\r\n",
                    Encoding.UTF8
                );
            }
            catch { }
        }

        if (python == null)
        {
            System.Windows.Forms.MessageBox.Show(
                "找不到 Python。\r\n\r\n请先安装 Python 3.11 或更新版本，" +
                "安装时勾选 Add Python to PATH。",
                "AI BOT",
                System.Windows.Forms.MessageBoxButtons.OK,
                System.Windows.Forms.MessageBoxIcon.Warning
            );
            return;
        }

        string args = Path.GetFileName(python).ToLower() == "pyw.exe"
            ? "-3 \"" + script + "\""
            : "\"" + script + "\"";

        ProcessStartInfo info = new ProcessStartInfo(python, args);
        info.WorkingDirectory = baseDir;
        info.UseShellExecute = false;
        info.CreateNoWindow = true;
        Process.Start(info);
    }
}
