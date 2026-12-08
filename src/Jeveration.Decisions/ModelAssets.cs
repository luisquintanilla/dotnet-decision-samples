using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace Jeveration.Decisions;

public static class ModelAssets
{
    public const string Revision = "687b4fe9993ade3525b54056708406152333bd27";
    public const string Repository = "linoyts/Jeveration-int8-ONNX";

    public static string DefaultDirectory => Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "Jeveration", Revision);

    public static async Task PrepareAsync(string directory, Action<string>? log = null,
        CancellationToken cancellationToken = default)
    {
        Directory.CreateDirectory(directory);
        // A separate lock prevents concurrent processes from publishing a partial cache.
        using var cacheLock = new FileStream(Path.Combine(directory, ".prepare.lock"),
            FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
        using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(30) };
        using var tree = JsonDocument.Parse(await http.GetStringAsync(
            $"https://huggingface.co/api/models/{Repository}/tree/{Revision}?recursive=true&expand=false",
            cancellationToken));
        var files = tree.RootElement.EnumerateArray()
            .Where(e => e.GetProperty("type").GetString() == "file")
            .ToDictionary(e => e.GetProperty("path").GetString()!, e => e.Clone());
        string[] required = [
            "README.md", "assets/codebook_std.bin", "assets/mask_emb.bin",
            "assets/sampling.json", "assets/prompt_template.json", "backbone_int8/manifest.json",
            "tokenizer/qwen/tokenizer.json", "tokenizer/qwen/tokenizer_config.json",
            "tokenizer/clip/tokenizer.json", "tokenizer/clip/tokenizer_config.json",
            .. Graphs.SelectMany(g => new[] { g, g + "_data" })
        ];
        foreach (string relative in required)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var entry = files[relative];
            long size = entry.GetProperty("size").GetInt64();
            bool lfs = entry.TryGetProperty("lfs", out var lfsEntry);
            string hash = lfs ? lfsEntry.GetProperty("oid").GetString()! : entry.GetProperty("oid").GetString()!;
            string path = Path.Combine(directory, relative.Replace('/', Path.DirectorySeparatorChar));
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            if (await IsValidAsync(path, size, hash, lfs, cancellationToken))
                continue;
            File.Delete(Path.Combine(directory, "revision.txt"));
            log?.Invoke($"Preparing {relative} ({size:N0} bytes)");
            string partial = path + ".partial";
            using (var response = await http.GetAsync(
                $"https://huggingface.co/{Repository}/resolve/{Revision}/{relative}?download=true",
                HttpCompletionOption.ResponseHeadersRead, cancellationToken))
            {
                response.EnsureSuccessStatusCode();
                await using var target = File.Create(partial);
                await response.Content.CopyToAsync(target, cancellationToken);
            }
            if (!await IsValidAsync(partial, size, hash, lfs, cancellationToken))
                throw new InvalidDataException($"Asset integrity check failed: {relative}");
            File.Move(partial, path, overwrite: true);
        }
        await File.WriteAllTextAsync(Path.Combine(directory, "revision.txt"), Revision, cancellationToken);
    }

    public static IReadOnlyList<string> Graphs { get; } = [
        "embed_tokens_q4f16.onnx", "decision_embed_fp16.onnx",
        .. Enumerable.Range(0, 8).Select(i => $"backbone_int8/chunk_{i}.onnx"),
        "head_fp16.onnx", "clip_text_fp16.onnx", "decoder_fp16.onnx"
    ];

    private static async Task<bool> IsValidAsync(string path, long size, string expected,
        bool lfs, CancellationToken cancellationToken)
    {
        if (!File.Exists(path) || new FileInfo(path).Length != size)
            return false;
        using var hash = IncrementalHash.CreateHash(lfs ? HashAlgorithmName.SHA256 : HashAlgorithmName.SHA1);
        if (!lfs)
            hash.AppendData(Encoding.UTF8.GetBytes($"blob {size}\0"));
        await using var stream = File.OpenRead(path);
        byte[] buffer = new byte[128 * 1024];
        int read;
        while ((read = await stream.ReadAsync(buffer, cancellationToken)) > 0)
            hash.AppendData(buffer.AsSpan(0, read));
        return Convert.ToHexString(hash.GetHashAndReset()).Equals(expected, StringComparison.OrdinalIgnoreCase);
    }
}
