// Prompt assembly follows linoyts/Jeveration-WebGPU/jeveration.js (Apache-2.0).
using System.Text.RegularExpressions;
using System.Text.Json;
using Tokenizers.HuggingFace.Tokenizer;

namespace Jeveration.Decisions;

public sealed class PromptTokenizer : IDisposable
{
    private readonly Tokenizer qwen;
    private readonly Tokenizer clip;
    private static readonly long[] Head = [248045, 846, 198, 30097, 449, 2099, 25, 220];
    private static readonly long[] Tail = [248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271];

    public PromptTokenizer(string directory)
    {
        using var template = JsonDocument.Parse(File.ReadAllText(Path.Combine(directory, "assets", "prompt_template.json")));
        var root = template.RootElement;
        if (!root.GetProperty("head_ids").EnumerateArray().Select(e => e.GetInt64()).SequenceEqual(Head) ||
            !root.GetProperty("tail_ids").EnumerateArray().Select(e => e.GetInt64()).SequenceEqual(Tail) ||
            root.GetProperty("max_prompt_tokens").GetInt32() != 128 || root.GetProperty("pad_id").GetInt32() != 248044)
            throw new InvalidDataException("Unsupported prompt template.");
        qwen = Tokenizer.FromFile(Path.Combine(directory, "tokenizer", "qwen", "tokenizer.json"));
        try { clip = Tokenizer.FromFile(Path.Combine(directory, "tokenizer", "clip", "tokenizer.json")); }
        catch { qwen.Dispose(); throw; }
    }

    public long[] QwenBody(string prompt) => qwen.Encode(prompt, false).First().Ids.Select(id => (long)id).ToArray();

    public long[] PromptIds(string prompt)
    {
        var body = QwenBody(prompt);
        if (body.Length > 128)
            throw new ArgumentException("Prompt exceeds 128 Qwen tokens; shorten it explicitly.", nameof(prompt));
        return [.. Head, .. body, .. Tail];
    }

    public long[] ClipIds(string prompt)
    {
        string normalized = Regex.Replace(prompt.ToLowerInvariant().Trim(), @"\s+", " ");
        var ids = clip.Encode(normalized, true).First().Ids;
        long[] result = new long[77];
        for (int i = 0; i < Math.Min(ids.Count, 77); i++)
            result[i] = ids[i];
        if (ids.Count >= 77)
            result[76] = ids[^1];
        if (result[0] != 49406 || !result.Contains(49407))
            throw new InvalidDataException("CLIP tokenizer did not supply the expected BOS/EOS.");
        return result;
    }

    public void Dispose() { clip.Dispose(); qwen.Dispose(); }
}
