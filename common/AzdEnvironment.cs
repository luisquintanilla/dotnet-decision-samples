using System.Runtime.CompilerServices;
using System.Text.Json;

/// <summary>
/// After azd provision, reads the endpoint and deployment names from .azure/&lt;env&gt;/.env so you
/// don't have to export them. Variables you set yourself win.
/// </summary>
static class AzdEnvironment
{
#pragma warning disable CA2255 // Runs before the sample's top-level code, which reads the variables.
    [ModuleInitializer]
#pragma warning restore CA2255
    internal static void Load()
    {
        string? root = FindRoot(AppContext.GetData("EntryPointFileDirectoryPath") as string ?? Environment.CurrentDirectory);
        string config = Path.Combine(root ?? "", ".azure", "config.json");
        if (root is null || !File.Exists(config))
        {
            return;
        }

        string? environment = JsonDocument.Parse(File.ReadAllText(config))
            .RootElement.TryGetProperty("defaultEnvironment", out var name) ? name.GetString() : null;
        string dotenv = Path.Combine(root, ".azure", environment ?? "", ".env");
        if (environment is null || !File.Exists(dotenv))
        {
            return;
        }

        foreach (string line in File.ReadAllLines(dotenv))
        {
            int equals = line.IndexOf('=');
            if (equals <= 0)
            {
                continue;
            }

            string key = line[..equals].Trim();
            if (key.StartsWith("AZURE_OPENAI_") && string.IsNullOrEmpty(Environment.GetEnvironmentVariable(key)))
            {
                Environment.SetEnvironmentVariable(key, line[(equals + 1)..].Trim().Trim('"'));
            }
        }
    }

    // The repository root is the folder with global.json.
    static string? FindRoot(string start)
    {
        for (var directory = new DirectoryInfo(start); directory is not null; directory = directory.Parent)
        {
            if (File.Exists(Path.Combine(directory.FullName, "global.json")))
            {
                return directory.FullName;
            }
        }

        return null;
    }
}