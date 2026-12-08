using System.Buffers.Binary;
using System.IO.Compression;
using Jeveration.Decisions;
using Xunit;

namespace Jeveration.Decisions.Tests;

public sealed class PipelineTests
{
    [Fact]
    public void RandomStreamMatchesPublishedJavascriptReference()
    {
        uint[] expected = [2837322924,544945897,479756282,3500138142,339756180,113173290,65323186,1112262688,
            3782522214,1395801302,787581093,2038421698,4161304501,4042942491,3318109410,3426010765];
        var rng = new ReferenceRandom(42);
        Assert.Equal(expected, Enumerable.Range(0, expected.Length).Select(_ => rng.NextUInt32()));
        Assert.Equal(new ReferenceRandom(0).NextUInt32(), new ReferenceRandom(1).NextUInt32());
    }

    [Fact]
    public void JointSamplerUsesEveryPositionAndRejectsNonfiniteLogits()
    {
        float[] logits = new float[128 * 8192], noise = new float[logits.Length];
        for (int i = 0; i < 128; i++) logits[i * 8192 + 8191 - i] = 10;
        Assert.Equal(Enumerable.Range(0, 128).Select(i => 8191L - i), ReferenceRandom.Sample(logits, noise));
        logits[^1] = float.NaN;
        Assert.Throws<InvalidDataException>(() => ReferenceRandom.Sample(logits, noise));
        Assert.Throws<InvalidDataException>(() => ReferenceRandom.Sample([], []));
    }

    [Fact]
    public void PngIsRgbInterleavedClampedAndJsRounded()
    {
        float[] image = new float[3 * 512 * 512];
        image[0] = -1; image[512 * 512] = 0.5f; image[2 * 512 * 512] = 2;
        image[1] = 1; image[512 * 512 + 1] = 0; image[2 * 512 * 512 + 1] = 0.25f;
        byte[] png = PngEncoder.Encode(image);
        Assert.Equal(new byte[] {137,80,78,71,13,10,26,10}, png[..8]);
        Assert.Equal(512, BinaryPrimitives.ReadInt32BigEndian(png.AsSpan(16)));
        Assert.Equal(512, BinaryPrimitives.ReadInt32BigEndian(png.AsSpan(20)));
        int length = BinaryPrimitives.ReadInt32BigEndian(png.AsSpan(33));
        using var compressed = new MemoryStream(png, 41, length);
        using var zlib = new ZLibStream(compressed, CompressionMode.Decompress);
        using var rows = new MemoryStream();
        zlib.CopyTo(rows);
        Assert.Equal(512 * (1 + 512 * 3), rows.Length);
        Assert.Equal(new byte[] {0, 0, 128, 255, 255, 0, 64}, rows.ToArray()[..7]);
        image[0] = float.PositiveInfinity;
        Assert.Throws<InvalidDataException>(() => PngEncoder.Encode(image));
    }

    [ModelAssetFact]
    public void TokenizersMatchIndependentHuggingFaceJsFixtures()
    {
        using var tokenizer = new PromptTokenizer(ModelAssets.DefaultDirectory);
        Assert.Equal(new long[] {32,2438,37550,303,264,86684,13245,13},
            tokenizer.QwenBody("A red fox in a snowy forest."));
        Assert.Equal(new long[] {49406,320,736,3240,530,320,14191,4167,269,49407},
            tokenizer.ClipIds("A red fox in a snowy forest.")[..10]);
        Assert.Equal(new long[] {220,36410,1537,256,1814,0,256},
            tokenizer.QwenBody("  HELLO   world!  "));
        Assert.Equal(new long[] {49406,3306,1002,256,49407},
            tokenizer.ClipIds("  HELLO   world!  ")[..5]);
        Assert.Equal(new long[] {34,2492,933,11,6105,12515,594,11456,13},
            tokenizer.QwenBody("Caf\u00e9, blue sky & snow."));
        Assert.Equal(new long[] {49406,15304,267,1746,2390,261,2583,269,49407},
            tokenizer.ClipIds("Caf\u00e9, blue sky & snow.")[..9]);
        Assert.All(tokenizer.ClipIds("fox")[3..], id => Assert.Equal(0, id));
        Assert.Equal(49407, tokenizer.ClipIds(string.Concat(Enumerable.Repeat("fox ", 130)))[76]);
        Assert.Equal(145, tokenizer.PromptIds(string.Join(" ", Enumerable.Repeat("fox", 128))).Length);
        Assert.Throws<ArgumentException>(() => tokenizer.PromptIds(string.Join(" ", Enumerable.Repeat("fox", 129))));
    }

    private sealed class ModelAssetFactAttribute : FactAttribute
    {
        public ModelAssetFactAttribute()
        {
            if (!File.Exists(Path.Combine(ModelAssets.DefaultDirectory, "revision.txt")))
                Skip = "Requires the pinned model cache; run the sample or probe to acquire it.";
        }
    }
}
