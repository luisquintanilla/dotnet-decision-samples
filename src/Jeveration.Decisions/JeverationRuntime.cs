using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

// Pipeline orchestration adapted from linoyts/Jeveration-WebGPU/jeveration.js (Apache-2.0).
namespace Jeveration.Decisions;

public sealed class JeverationRuntime : IDisposable
{
    private readonly Dictionary<string, InferenceSession> sessions = [];
    private readonly SemaphoreSlim gate = new(1, 1);
    private readonly PromptTokenizer tokenizer;
    private readonly float[] codebook, mask;
    private readonly Action<string>? log;
    private bool disposed;
    private static readonly Lazy<OrtEnv> Environment = new(() =>
    {
        using var threads = new OrtThreadingOptions
        { GlobalIntraOpNumThreads = 4, GlobalInterOpNumThreads = 1, GlobalSpinControl = false };
        var creation = new EnvironmentCreationOptions { threadOptions = threads };
        return OrtEnv.CreateInstanceWithOptions(ref creation);
    });

    public JeverationRuntime(string directory, Action<string>? log = null, string device = "cpu",
        CancellationToken cancellationToken = default)
    {
        this.log = log;
        if (File.ReadAllText(Path.Combine(directory, "revision.txt")) != ModelAssets.Revision)
            throw new InvalidDataException("Model cache has a different or incomplete revision.");
        ValidateConfiguration(directory);
        codebook = ReadFloats(Path.Combine(directory, "assets", "codebook_std.bin"));
        mask = ReadFloats(Path.Combine(directory, "assets", "mask_emb.bin"));
        tokenizer = new PromptTokenizer(directory);
        try
        {
            _ = Environment.Value;
            using var options = new SessionOptions
            {
                ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
                EnableCpuMemArena = false,
                LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR
            };
            options.DisablePerSessionThreads();
            if (device == "cuda")
            {
                if (!OrtEnv.Instance().GetAvailableProviders().Contains("CUDAExecutionProvider"))
                    throw new NotSupportedException("CUDA requested but unavailable. Build with UseCuda=true and install compatible NVIDIA dependencies.");
                options.AppendExecutionProvider_CUDA(0);
                // Strict placement: fail instead of silently running unsupported nodes on CPU.
                options.AddSessionConfigEntry("session.disable_cpu_ep_fallback", "1");
            }
            else if (device != "cpu")
                throw new NotSupportedException("Supported devices are cpu and explicitly configured cuda.");
            foreach (string graph in ModelAssets.Graphs)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var watch = Stopwatch.StartNew();
                log?.Invoke($"Loading {graph}");
                sessions.Add(graph, new InferenceSession(Path.Combine(directory, graph), options));
                log?.Invoke($"Loaded in {watch.Elapsed.TotalSeconds:F2}s");
            }
            log?.Invoke($"Model ready ({device}, shared four-thread intra-op pool, sequential execution); resident working set: {Process.GetCurrentProcess().WorkingSet64 / 1048576:N0} MiB.");
        }
        catch
        {
            foreach (var session in sessions.Values) session.Dispose();
            tokenizer.Dispose();
            throw;
        }
    }

    public Task<long[]> SampleAsync(string prompt, uint seed, CancellationToken cancellationToken = default) =>
        SerializedAsync(() => Sample(prompt, seed, cancellationToken), cancellationToken);

    public Task<byte[]> DecodeAsync(long[] codes, string prompt, CancellationToken cancellationToken = default) =>
        SerializedAsync(() => Decode(codes, prompt, cancellationToken), cancellationToken);

    private async Task<T> SerializedAsync<T>(Func<T> operation, CancellationToken cancellationToken)
    {
        await gate.WaitAsync(cancellationToken);
        try
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            return await Task.Run(operation, cancellationToken);
        }
        finally { gate.Release(); }
    }

    // Validation-only hook: logits for externally frozen random inputs (e.g. captured from the official PyTorch run).
    internal Task<float[]> LogitsForFrozenInputsAsync(string prompt, float[] state, float t,
        CancellationToken cancellationToken = default)
    {
        if (state.Length != 128 * 64 || !float.IsFinite(t) || t is < 0 or > 1)
            throw new ArgumentException("Expected a 128 x 64 state and t in [0,1].");
        return SerializedAsync(() => Logits(tokenizer.PromptIds(prompt), state, [t], cancellationToken), cancellationToken);
    }

    private long[] Sample(string prompt, uint seed, CancellationToken ct)
    {
        var watch = Stopwatch.StartNew();
        ct.ThrowIfCancellationRequested();
        long[] ids = tokenizer.PromptIds(prompt);
        var (state, time, noise) = new ReferenceRandom(seed).Draw(codebook, mask);
        float[] logits = Logits(ids, state, time, ct);
        long[] result = ReferenceRandom.Sample(logits, noise);
        log?.Invoke($"Sampling complete: {watch.Elapsed.TotalSeconds:F2}s");
        return result;
    }

    private float[] Logits(long[] ids, float[] state, float[] time, CancellationToken ct)
    {
        log?.Invoke("Sampling: one joint backbone evaluation for 128 codes.");
        float[] tail = Run("decision_embed_fp16.onnx", "tail", ct,
            Float("state", state, 1, 128, 64), Float("t", time, 1));
        float[] embed = Run("embed_tokens_q4f16.onnx", "inputs_embeds", ct, Int("input_ids", ids, 1, ids.Length));
        int length = ids.Length + 128;
        float[] hidden = [.. embed, .. tail];
        long[] positions = Enumerable.Range(0, 3).SelectMany(_ => Enumerable.Range(0, length).Select(i => (long)i)).ToArray();
        for (int i = 0; i < 8; i++)
        {
            var chunkWatch = Stopwatch.StartNew();
            hidden = Run($"backbone_int8/chunk_{i}.onnx", i == 7 ? "hidden" : "hidden_out", ct,
                Float("hidden_in", hidden, 1, length, 2560), Int("position_ids", positions, 3, 1, length));
            log?.Invoke($"Backbone partition {i + 1}/8: {chunkWatch.Elapsed.TotalSeconds:F2}s");
        }
        if (hidden.Length != 128 * 2560)
            throw new InvalidDataException("Final backbone output must contain exactly 128 decision positions.");
        return Run("head_fp16.onnx", "logits", ct,
            Float("hidden", hidden, 1, 128, 2560), Float("state", state, 1, 128, 64), Float("t", time, 1));
    }

    private byte[] Decode(long[] codes, string prompt, CancellationToken ct)
    {
        if (codes.Length != 128 || codes.Any(c => c is < 0 or >= 8192))
            throw new ArgumentException("Expected exactly 128 code IDs in [0,8191].", nameof(codes));
        var watch = Stopwatch.StartNew();
        log?.Invoke("Decoding selected codes with original prompt.");
        float[] guidance = Run("clip_text_fp16.onnx", "text_guidance", ct,
            Int("clip_ids", tokenizer.ClipIds(prompt), 1, 77));
        float[] image = Run("decoder_fp16.onnx", "image", ct,
            Int("codes", codes, 1, 128), Float("text_guidance", guidance, 1, 77, 768));
        ct.ThrowIfCancellationRequested();
        byte[] png = PngEncoder.Encode(image);
        log?.Invoke($"Decoding complete: {watch.Elapsed.TotalSeconds:F2}s");
        return png;
    }

    private float[] Run(string graph, string output, CancellationToken ct, params NamedOnnxValue[] inputs)
    {
        ct.ThrowIfCancellationRequested();
        using var options = new RunOptions();
        using var registration = ct.Register(() => options.Terminate = true);
        try
        {
            using var results = sessions[graph].Run(inputs, [output], options);
            ct.ThrowIfCancellationRequested();
            return results.Single().AsTensor<float>().ToArray();
        }
        catch (OnnxRuntimeException) when (ct.IsCancellationRequested)
        {
            throw new OperationCanceledException(ct);
        }
    }

    private static NamedOnnxValue Float(string name, float[] values, params int[] shape) =>
        NamedOnnxValue.CreateFromTensor(name, new DenseTensor<float>(values, shape));
    private static NamedOnnxValue Int(string name, long[] values, params int[] shape) =>
        NamedOnnxValue.CreateFromTensor(name, new DenseTensor<long>(values, shape));
    private static float[] ReadFloats(string path) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(path)).ToArray();

    private static void ValidateConfiguration(string directory)
    {
        using var manifest = JsonDocument.Parse(File.ReadAllText(Path.Combine(directory, "backbone_int8", "manifest.json")));
        var files = manifest.RootElement.GetProperty("files").EnumerateArray().Select(e => e.GetString()).ToArray();
        if (!files.SequenceEqual(Enumerable.Range(0, 8).Select(i => $"backbone_int8/chunk_{i}.onnx")))
            throw new InvalidDataException("Unexpected backbone partition ordering.");
        var layers = manifest.RootElement.GetProperty("layers").EnumerateArray()
            .Select(e => e.EnumerateArray().Select(v => v.GetInt32()).ToArray()).ToArray();
        if (layers.Length != 8 || layers.Where((layer, i) => !layer.SequenceEqual(new[] { i * 4, i * 4 + 4 })).Any())
            throw new InvalidDataException("Backbone partitions must cover all 32 layers exactly once.");
        using var sampling = JsonDocument.Parse(File.ReadAllText(Path.Combine(directory, "assets", "sampling.json")));
        foreach (var (key, value) in new (string, double)[] {
            ("num_codes", 128), ("code_dim", 64), ("codebook_size", 8192), ("mask_prob", 0.6), ("state_noise", 0.1) })
            if (sampling.RootElement.GetProperty(key).GetDouble() != value)
                throw new InvalidDataException($"Unsupported sampling configuration: {key}");
    }

    public void Dispose()
    {
        gate.Wait();
        try
        {
            if (disposed) return;
            disposed = true;
            foreach (var session in sessions.Values) session.Dispose();
            tokenizer.Dispose();
        }
        finally { gate.Release(); }
    }
}
