using System.Buffers;
using Microsoft.ML.Tokenizers;
using Xunit;

namespace Jeveration.Decisions.Tests;

public sealed class HuggingFaceTokenizerTests
{
    private const string Mixed = "Caf\u00e9 \U0001F600  ok \u00f1";

    private static HuggingFaceTokenizer Qwen() =>
        new(Path.Combine(ModelAssets.DefaultDirectory, "tokenizer", "qwen", "tokenizer.json"), addSpecialTokens: false);

    private static HuggingFaceTokenizer Clip() =>
        new(Path.Combine(ModelAssets.DefaultDirectory, "tokenizer", "clip", "tokenizer.json"), addSpecialTokens: true);

    [ModelAssetFact]
    public void IdsAndCountsMatchFixturesThroughTheTokenizerAbstraction()
    {
        using var qwen = Qwen();
        using var clip = Clip();
        Tokenizer q = qwen, c = clip;
        Assert.Equal(new[] { 32, 2438, 37550, 303, 264, 86684, 13245, 13 }, q.EncodeToIds("A red fox in a snowy forest."));
        Assert.Equal(8, q.CountTokens("A red fox in a snowy forest."));
        Assert.Equal(new[] { 49406, 3306, 1002, 256, 49407 }, c.EncodeToIds("hello world!"));
        Assert.Equal(5, c.CountTokens("hello world!"));
        Assert.Equal(q.EncodeToIds(Mixed), q.EncodeToTokens(Mixed, out _).Select(t => t.Id));
    }

    [ModelAssetFact]
    public void OffsetsAreUtf16RangesIntoTheOriginalText()
    {
        using var qwen = Qwen();
        var tokens = qwen.EncodeToTokens(Mixed, out string? normalized);
        Assert.Null(normalized);
        Assert.Equal(new[] { "C", "af", "\u00e9", " \U0001F600", " ", " ok", " \u00f1", "\u00f1" },
            tokens.Select(t => Mixed[t.Offset]));

        using var clip = Clip();
        const string padded = "  HELLO   world!  ";
        var clipTokens = clip.EncodeToTokens(padded, out _);
        Assert.Equal(new[] { "", "HELLO", "world", "!", "" }, clipTokens.Select(t => padded[t.Offset]));
    }

    [ModelAssetFact]
    public void TokenLimitsNeverSplitACharacter()
    {
        using var qwen = Qwen();
        // " ñ" is two byte-level tokens; a limit of seven keeps neither.
        Assert.Equal(6, qwen.EncodeToIds(Mixed, 7, out _, out int consumed).Count);
        Assert.Equal(11, consumed);
        Assert.Equal(11, qwen.GetIndexByTokenCount(Mixed, 7, out _, out int count));
        Assert.Equal(6, count);
        Assert.Equal(Mixed.Length, qwen.GetIndexByTokenCountFromEnd(Mixed, 1, out _, out count));
        Assert.Equal(0, count);
        Assert.Equal(8, qwen.EncodeToIds(Mixed, 100, out _, out consumed).Count);
        Assert.Equal(Mixed.Length, consumed);

        using var clip = Clip();
        // "你" becomes two CLIP byte tokens after BOS, so a limit of two keeps only BOS.
        Assert.Equal(new[] { 49406 }, clip.EncodeToIds("\u4f60\u597d", 2, out _, out consumed));
        Assert.Equal(0, consumed);
    }

    [ModelAssetFact]
    public void DecodeRoundTripsAndSpanDecodeStopsAtWholeTokens()
    {
        using var qwen = Qwen();
        var ids = qwen.EncodeToIds(Mixed);
        Assert.Equal(Mixed, qwen.Decode(ids));

        var buffer = new char[5];
        Assert.Equal(OperationStatus.DestinationTooSmall, qwen.Decode(ids, buffer, out int used, out int written));
        Assert.Equal((3, "Caf\u00e9"), (used, new string(buffer, 0, written)));
        buffer = new char[Mixed.Length];
        Assert.Equal(OperationStatus.Done, qwen.Decode(ids, buffer, out used, out written));
        Assert.Equal((ids.Count, Mixed), (used, new string(buffer, 0, written)));
    }

    [ModelAssetFact]
    public void DisablingTheBuiltInPipelineIsRejected()
    {
        using var qwen = Qwen();
        Assert.Throws<NotSupportedException>(() => qwen.EncodeToIds("fox", considerPreTokenization: false));
        Assert.Throws<NotSupportedException>(() => qwen.EncodeToIds("fox", considerNormalization: false));
        Assert.Throws<NotSupportedException>(() => qwen.CountTokens("fox", considerNormalization: false));
    }
}
