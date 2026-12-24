namespace PackHunters.Tests;

/// <summary>Enforces the studio's rules for source files.</summary>
public static class StandardsChecks
{
    private const int MaxLines = 250;

    /// <summary>Scans every C# file of the project.</summary>
    /// <param name="root">Folder of the project.</param>
    public static void Run(string root)
    {
        string[] files = Directory.GetFiles(root, "*.cs", SearchOption.AllDirectories)
            .Where(path => !path.Split(Path.DirectorySeparatorChar, '/').Any(part => part is "obj" or "bin" or "Library"))
            .ToArray();
        Check.That(files.Length >= 20, $"only {files.Length} files found below {root}");
        foreach (string file in files)
        {
            string[] lines = File.ReadAllLines(file);
            string name = Path.GetFileName(file);
            Check.That(lines.Length <= MaxLines, $"{name} has {lines.Length} lines");
            Check.That(!lines.Any(HasInlineComment), $"{name} contains an inline comment");
            Check.That(
                !file.Replace('\\', '/').Contains("/Core/") || !lines.Any(line => line.Contains("using UnityEngine")),
                $"{name} uses Unity inside the core");
        }
    }

    private static bool HasInlineComment(string line)
    {
        int start = line.IndexOf("/" + "/", StringComparison.Ordinal);
        bool documentation = line.TrimStart().StartsWith("//" + "/", StringComparison.Ordinal);
        bool insideText = start > 0 && line[..start].Count(c => c == '"') % 2 == 1;
        return start >= 0 && !documentation && !insideText;
    }
}
