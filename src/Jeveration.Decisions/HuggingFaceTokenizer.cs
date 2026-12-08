using System.Buffers;
using System.Text;
using Microsoft.ML.Tokenizers;
using HF = Tokenizers.HuggingFace.Tokenizer;

namespace Jeveration.Decisions;

/// <summary>
/// Exposes a Hugging Face <c>tokenizer.json</c> (via the Tokenizers.HuggingFace binding) through the
/// <see cref="Microsoft.ML.Tokenizers.Tokenizer"/> abstraction. Normalization, pre-tokenization and the post-processor
/// all run inside the binding, so they cannot be disabled per call. Whether the post-processor adds special tokens is
/// fixed at construction. Offsets are UTF-16 ranges into the original text; <c>NormalizedText</c> is always null.
/// </summary>
public sealed class HuggingFaceTokenizer : Microsoft.ML.Tokenizers.Tokenizer, IDisposable
{
    private readonly HF.Tokenizer tokenizer;
    private bool disposed;

    public HuggingFaceTokenizer(string tokenizerJsonPath, bool addSpecialTokens)
    {
        tokenizer = HF.Tokenizer.FromFile(tokenizerJsonPath);
        AddSpecialTokens = addSpecialTokens;
    }

    public bool AddSpecialTokens { get; }

    protected override EncodeResults<EncodedToken> EncodeToTokens(string? text, ReadOnlySpan<char> textSpan, EncodeSettings settings)
    {
        string input = Validate(text, textSpan, settings);
        var encoding = Encode(input, offsets: true);
        var (starts, ends) = Utf8ToUtf16(input);
        var tokens = new EncodedToken[encoding.Ids.Count];
        for (int i = 0; i < tokens.Length; i++)
        {
            var offset = encoding.Offsets[i];
            tokens[i] = new EncodedToken(checked((int)encoding.Ids[i]), encoding.Tokens[i],
                new Range(starts[checked((int)offset.Start)], ends[checked((int)offset.End)]));
        }
        int count = PrefixLength(tokens, settings.MaxTokenCount);
        return new EncodeResults<EncodedToken>
        {
            Tokens = count == tokens.Length ? tokens : tokens[..count],
            NormalizedText = null,
            CharsConsumed = Consumed(tokens, count, input.Length)
        };
    }

    protected override EncodeResults<int> EncodeToIds(string? text, ReadOnlySpan<char> textSpan, EncodeSettings settings)
    {
        string input = Validate(text, textSpan, settings);
        if (settings.MaxTokenCount != int.MaxValue)
        {
            var tokens = EncodeToTokens(input, input.AsSpan(), settings);
            return new EncodeResults<int>
            {
                Tokens = tokens.Tokens.Select(t => t.Id).ToArray(),
                NormalizedText = null,
                CharsConsumed = tokens.CharsConsumed
            };
        }
        // Fast path: no truncation, so token strings and offsets are not marshalled.
        var ids = Encode(input, offsets: false).Ids;
        var result = new int[ids.Count];
        for (int i = 0; i < result.Length; i++)
            result[i] = checked((int)ids[i]);
        return new EncodeResults<int> { Tokens = result, NormalizedText = null, CharsConsumed = input.Length };
    }

    protected override int CountTokens(string? text, ReadOnlySpan<char> textSpan, EncodeSettings settings) =>
        EncodeToIds(text, textSpan, settings).Tokens.Count;

    protected override int GetIndexByTokenCount(string? text, ReadOnlySpan<char> textSpan, EncodeSettings settings,
        bool fromEnd, out string? normalizedText, out int tokenCount)
    {
        normalizedText = null;
        int max = settings.MaxTokenCount;
        if (max <= 0) throw new ArgumentOutOfRangeException(nameof(settings), "MaxTokenCount must be positive.");
        var all = new EncodeSettings
        {
            ConsiderNormalization = settings.ConsiderNormalization,
            ConsiderPreTokenization = settings.ConsiderPreTokenization,
            MaxTokenCount = int.MaxValue
        };
        string input = Validate(text, textSpan, all);
        var tokens = EncodeToTokens(input, input.AsSpan(), all).Tokens;
        if (!fromEnd)
        {
            tokenCount = PrefixLength(tokens, max);
            return Consumed(tokens, tokenCount, input.Length);
        }
        // Keep the last tokens without splitting one character across the boundary.
        int start = Math.Max(0, tokens.Count - max);
        while (start > 0 && start < tokens.Count && SharesCharacters(tokens, start)) start++;
        tokenCount = tokens.Count - start;
        return tokenCount == tokens.Count ? 0 : tokens.Skip(start).Where(t => !IsEmpty(t)).Select(t => t.Offset.Start.Value)
            .DefaultIfEmpty(input.Length).Min();
    }

    public override string Decode(IEnumerable<int> ids)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        return tokenizer.Decode(ids.Select(ToUInt32), false);
    }

    public override OperationStatus Decode(IEnumerable<int> ids, Span<char> destination, out int idsConsumed, out int charsWritten)
    {
        int[] all = ids.ToArray();
        string full = Decode(all);
        if (full.Length <= destination.Length)
        {
            full.CopyTo(destination);
            (idsConsumed, charsWritten) = (all.Length, full.Length);
            return OperationStatus.Done;
        }
        // Longest id prefix whose decoding fits and is an exact prefix of the full text (never a partial character).
        (idsConsumed, charsWritten) = (0, 0);
        for (int count = 1; count < all.Length; count++)
        {
            string prefix = Decode(all.Take(count));
            if (prefix.Length > destination.Length) break;
            if (full.StartsWith(prefix, StringComparison.Ordinal))
                (idsConsumed, charsWritten) = (count, prefix.Length);
        }
        full.AsSpan(0, charsWritten).CopyTo(destination);
        return OperationStatus.DestinationTooSmall;
    }

    public void Dispose()
    {
        if (disposed) return;
        disposed = true;
        tokenizer.Dispose();
    }

    private HF.Encoding Encode(string input, bool offsets)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        return tokenizer.Encode(input, AddSpecialTokens, includeTokens: offsets, includeOffsets: offsets).Single();
    }

    private static string Validate(string? text, ReadOnlySpan<char> textSpan, EncodeSettings settings)
    {
        if (!settings.ConsiderNormalization || !settings.ConsiderPreTokenization)
            throw new NotSupportedException("The Hugging Face pipeline always applies its normalizer and pre-tokenizer.");
        if (settings.MaxTokenCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(settings), "MaxTokenCount must be positive.");
        return text ?? textSpan.ToString();
    }

    private static uint ToUInt32(int id) =>
        id >= 0 ? (uint)id : throw new ArgumentOutOfRangeException(nameof(id), "Token ids are non-negative.");

    // The binding reports UTF-8 byte offsets; map them to UTF-16 indices, widening any offset inside a scalar to the
    // whole scalar (starts round down, ends round up). Invalid UTF-16 is marshalled as U+FFFD, which Rune decoding mirrors.
    private static (int[] Starts, int[] Ends) Utf8ToUtf16(string text)
    {
        int total = Encoding.UTF8.GetByteCount(text);
        int[] starts = new int[total + 1], ends = new int[total + 1];
        int bytes = 0;
        for (int chars = 0; chars < text.Length;)
        {
            Rune.DecodeFromUtf16(text.AsSpan(chars), out Rune rune, out int width);
            int length = rune.Utf8SequenceLength;
            starts[bytes] = ends[bytes] = chars;
            for (int i = 1; i < length; i++) (starts[bytes + i], ends[bytes + i]) = (chars, chars + width);
            bytes += length;
            chars += width;
        }
        if (bytes != total) throw new InvalidOperationException("UTF-8 length mismatch while mapping offsets.");
        starts[total] = ends[total] = text.Length;
        return (starts, ends);
    }

    private static bool IsEmpty(EncodedToken token) => token.Offset.Start.Value == token.Offset.End.Value;

    // Byte-level BPE can split one character over several tokens; those tokens overlap and must stay together.
    private static bool SharesCharacters(IReadOnlyList<EncodedToken> tokens, int index) =>
        !IsEmpty(tokens[index]) && !IsEmpty(tokens[index - 1]) &&
        tokens[index].Offset.Start.Value < tokens[index - 1].Offset.End.Value;

    private static int PrefixLength(IReadOnlyList<EncodedToken> tokens, int max)
    {
        int count = Math.Min(max, tokens.Count);
        while (count > 0 && count < tokens.Count && SharesCharacters(tokens, count)) count--;
        return count;
    }

    private static int Consumed(IReadOnlyList<EncodedToken> tokens, int count, int length) =>
        count == tokens.Count ? length : tokens.Take(count).Select(t => t.Offset.End.Value).DefaultIfEmpty(0).Max();
}
