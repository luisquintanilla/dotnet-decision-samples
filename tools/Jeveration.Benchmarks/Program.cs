using BenchmarkDotNet.Attributes;
using BenchmarkDotNet.Engines;
using BenchmarkDotNet.Running;
using Jeveration.Decisions;
using HF = Tokenizers.HuggingFace.Tokenizer;

// Maintainer-only: dotnet run -c Release --project tools/Jeveration.Benchmarks -- --filter "*"
// Asset-dependent benchmarks run only when the pinned model cache exists (run the sample once to acquire it).
bool assets = File.Exists(Path.Combine(ModelAssets.DefaultDirectory, "revision.txt"));
Type[] types = assets
    ? [typeof(SamplerBenchmarks), typeof(PngBenchmarks), typeof(CopyBenchmarks), typeof(TokenizerBenchmarks), typeof(EndToEndBenchmarks)]
    : [typeof(SamplerBenchmarks), typeof(PngBenchmarks), typeof(CopyBenchmarks)];
if (!assets)
    Console.WriteLine("Pinned model cache not found; skipping tokenizer and end-to-end benchmarks.");
BenchmarkSwitcher.FromTypes(types).Run(args);

[MemoryDiagnoser]
public class SamplerBenchmarks
{
    private float[] logits = [], noise = [];

    [GlobalSetup]
    public void Setup()
    {
        var rng = new ReferenceRandom(11);
        logits = new float[128 * 8192];
        noise = new float[logits.Length];
        for (int i = 0; i < logits.Length; i++)
        {
            logits[i] = (float)(rng.Normal() * 4);
            noise[i] = (float)-Math.Log(-Math.Log(rng.Uniform()));
        }
        if (!Scalar().SequenceEqual(TensorPrimitivesCandidate()))
            throw new InvalidOperationException("Candidate sampler disagrees with the shipped sampler.");
    }

    // Shipped scalar loop (double-precision sum, first strict maximum).
    [Benchmark(Baseline = true)]
    public long[] Scalar() => ReferenceRandom.Sample(logits, noise);

    // Evaluated and rejected: 6-12% faster on 128 x 8192 (0.1-0.2 ms of a ~17 s generation) at the cost of a dependency,
    // extra buffers and a -0/+0 tie fix, because IndexOfMax ranks +0 above -0 while the reference keeps the first zero.
    [Benchmark]
    public long[] TensorPrimitivesCandidate()
    {
        if (!System.Numerics.Tensors.TensorPrimitives.IsFiniteAll<float>(logits) ||
            !System.Numerics.Tensors.TensorPrimitives.IsFiniteAll<float>(noise))
            throw new InvalidDataException("Non-finite sampling input.");
        var codes = new long[128];
        double[] sum = new double[8192], widened = new double[8192];
        for (int i = 0; i < 128; i++)
        {
            System.Numerics.Tensors.TensorPrimitives.ConvertChecked<float, double>(logits.AsSpan(i * 8192, 8192), sum);
            System.Numerics.Tensors.TensorPrimitives.ConvertChecked<float, double>(noise.AsSpan(i * 8192, 8192), widened);
            System.Numerics.Tensors.TensorPrimitives.Add(sum, widened, sum);
            int best = System.Numerics.Tensors.TensorPrimitives.IndexOfMax<double>(sum);
            if (sum[best] == 0) best = Array.IndexOf(sum, 0.0);
            codes[i] = best;
        }
        return codes;
    }
}

[MemoryDiagnoser, ShortRunJob]
public class PngBenchmarks
{
    private float[] image = [];

    [GlobalSetup]
    public void Setup()
    {
        var rng = new ReferenceRandom(3);
        image = new float[3 * 512 * 512];
        for (int i = 0; i < image.Length; i++) image[i] = (float)rng.Uniform();
    }

    [Benchmark]
    public byte[] Encode512() => PngEncoder.Encode(image);
}

// Upper bound for removing managed copies between graphs: the same number and size of copies that one generation
// performs (embeddings + tail concat, eight hidden-state outputs, head logits, CLIP guidance and decoder image).
[MemoryDiagnoser, ShortRunJob]
public class CopyBenchmarks
{
    private const int Length = 145; // 17 prompt tokens + 128 decision positions
    private readonly float[] hidden = new float[Length * 2560];
    private readonly float[] embed = new float[(Length - 128) * 2560], tail = new float[128 * 2560];
    private readonly float[] logits = new float[128 * 8192], guidance = new float[77 * 768], image = new float[3 * 512 * 512];

    [Benchmark]
    public int GenerationCopies()
    {
        int total = 0;
        total += embed.ToArray().Length + tail.ToArray().Length;
        float[] concat = [.. embed, .. tail];
        total += concat.Length;
        for (int i = 0; i < 8; i++) total += hidden.ToArray().Length;
        total += logits.ToArray().Length + guidance.ToArray().Length + image.ToArray().Length;
        return total;
    }
}

[MemoryDiagnoser]
public class TokenizerBenchmarks
{
    private const string Prompt = "A watercolor painting of a lighthouse on a rocky coast at sunset, gentle waves, soft light.";
    private HF.Tokenizer directQwen = null!, directClip = null!;
    private HuggingFaceTokenizer wrappedQwen = null!, wrappedClip = null!;

    [GlobalSetup]
    public void Setup()
    {
        string qwen = Path.Combine(ModelAssets.DefaultDirectory, "tokenizer", "qwen", "tokenizer.json");
        string clip = Path.Combine(ModelAssets.DefaultDirectory, "tokenizer", "clip", "tokenizer.json");
        directQwen = HF.Tokenizer.FromFile(qwen);
        directClip = HF.Tokenizer.FromFile(clip);
        wrappedQwen = new HuggingFaceTokenizer(qwen, addSpecialTokens: false);
        wrappedClip = new HuggingFaceTokenizer(clip, addSpecialTokens: true);
        if (!QwenDirect().SequenceEqual(QwenWrapper()) || !ClipDirect().SequenceEqual(ClipWrapper()))
            throw new InvalidOperationException("Wrapper and direct token IDs differ.");
    }

    [GlobalCleanup]
    public void Cleanup()
    {
        directQwen.Dispose(); directClip.Dispose(); wrappedQwen.Dispose(); wrappedClip.Dispose();
    }

    [Benchmark(Baseline = true)]
    public int[] QwenDirect() => directQwen.Encode(Prompt, false).First().Ids.Select(id => (int)id).ToArray();

    [Benchmark]
    public int[] QwenWrapper() => [.. wrappedQwen.EncodeToIds(Prompt)];

    [Benchmark]
    public int[] QwenWrapperTokensWithOffsets() => wrappedQwen.EncodeToTokens(Prompt, out _).Select(t => t.Id).ToArray();

    [Benchmark]
    public int[] ClipDirect() => directClip.Encode(Prompt.ToLowerInvariant(), true).First().Ids.Select(id => (int)id).ToArray();

    [Benchmark]
    public int[] ClipWrapper() => [.. wrappedClip.EncodeToIds(Prompt.ToLowerInvariant())];
}

// Long-running (each generation takes tens of seconds and ~8 GB on CPU): one warmup and three measured runs.
[MemoryDiagnoser, SimpleJob(RunStrategy.Monitoring, launchCount: 1, warmupCount: 1, iterationCount: 3)]
public class EndToEndBenchmarks
{
    private const string Prompt = "A watercolor painting of a lighthouse on a rocky coast at sunset.";
    private JeverationRuntime runtime = null!;
    private long[] codes = [];

    [GlobalSetup]
    public void Setup()
    {
        runtime = new JeverationRuntime(ModelAssets.DefaultDirectory);
        codes = runtime.SampleAsync(Prompt, 42).GetAwaiter().GetResult();
    }

    [GlobalCleanup]
    public void Cleanup() => runtime.Dispose();

    [Benchmark]
    public long[] SampleCodes() => runtime.SampleAsync(Prompt, 42).GetAwaiter().GetResult();

    [Benchmark]
    public byte[] DecodePng() => runtime.DecodeAsync(codes, Prompt).GetAwaiter().GetResult();
}
