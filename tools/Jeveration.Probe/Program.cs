using Jeveration.Decisions;
using Tokenizers.HuggingFace.Tokenizer;
using System.Diagnostics;
using System.Buffers.Binary;
using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Text.Json;

string directory = ModelAssets.DefaultDirectory;
await ModelAssets.PrepareAsync(directory, Console.WriteLine);
foreach (string name in new[] { "qwen", "clip" })
{
    using var tokenizer = Tokenizer.FromFile(Path.Combine(directory, "tokenizer", name, "tokenizer.json"));
    var tokens = tokenizer.Encode("A red fox in a snowy forest.", name == "clip").First();
    Console.WriteLine($"{name}: {string.Join(",", tokens.Ids)}");
}
var watch = Stopwatch.StartNew();
using var runtime = new JeverationRuntime(directory, Console.WriteLine);
long[] codes = await runtime.SampleAsync("A red fox in a snowy forest.", 42);
byte[] png = await runtime.DecodeAsync(codes, "A red fox in a snowy forest.");
string output = Path.Combine(directory, "probe.png");
await File.WriteAllBytesAsync(output, png);
Console.WriteLine($"Codes: {string.Join(",", codes)}");
Console.WriteLine($"PNG: {png.Length} bytes; elapsed {watch.Elapsed.TotalSeconds:F2}s; peak working set {Process.GetCurrentProcess().PeakWorkingSet64 / 1048576} MiB");
if (args.Length == 1)
{
    string reference = args[0];
    long[] expectedCodes = JsonSerializer.Deserialize<long[]>(await File.ReadAllTextAsync(
        Path.Combine(reference, "reference-codes.json")))!;
    if (!codes.SequenceEqual(expectedCodes))
        throw new InvalidDataException("C# code IDs differ from the JS reference.");
    float[] Floats(string file) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(file)).ToArray();
    var (state, _, gumbel) = new ReferenceRandom(42).Draw(
        Floats(Path.Combine(directory, "assets", "codebook_std.bin")),
        Floats(Path.Combine(directory, "assets", "mask_emb.bin")));
    double Difference(float[] actual, string file)
    {
        float[] expected = Floats(Path.Combine(reference, file));
        if (actual.Length != expected.Length) throw new InvalidDataException("Fixture shape mismatch.");
        return actual.Zip(expected).Max(pair => Math.Abs((double)pair.First - pair.Second));
    }
    double stateDifference = Difference(state, "reference-state.bin");
    double gumbelDifference = Difference(gumbel, "reference-gumbel.bin");
    if (stateDifference > 1e-6 || gumbelDifference > 1e-6)
        throw new InvalidDataException("Random tensor fixture mismatch.");
    int dataLength = BinaryPrimitives.ReadInt32BigEndian(png.AsSpan(33));
    using var compressed = new MemoryStream(png, 41, dataLength);
    using var zlib = new ZLibStream(compressed, CompressionMode.Decompress);
    byte[] rows = new byte[512 * (1 + 512 * 3)];
    zlib.ReadExactly(rows);
    byte[] rgb = await File.ReadAllBytesAsync(Path.Combine(reference, "reference-rgb.bin"));
    if (rgb.Length != 512 * 512 * 3) throw new InvalidDataException("Reference image shape mismatch.");
    int maxPixelDifference = 0;
    for (int y = 0; y < 512; y++)
        for (int i = 0; i < 512 * 3; i++)
            maxPixelDifference = Math.Max(maxPixelDifference, Math.Abs(rows[y * (512 * 3 + 1) + 1 + i] - rgb[y * 512 * 3 + i]));
    if (maxPixelDifference > 1) throw new InvalidDataException("Decoded pixels differ by more than one RGB level.");
    Console.WriteLine($"Independent JS parity: 128/128 codes; max state delta {stateDifference:G4}; max Gumbel delta {gumbelDifference:G4}; max pixel delta {maxPixelDifference}/255.");
}
using var cancelled = new CancellationTokenSource(TimeSpan.FromMilliseconds(100));
try
{
    await runtime.SampleAsync("A red fox in a snowy forest.", 42, cancelled.Token);
    throw new InvalidOperationException("The native run was expected to cancel.");
}
catch (OperationCanceledException) when (cancelled.IsCancellationRequested)
{
    Console.WriteLine("Cancellation propagated during real sampling.");
}
await runtime.DecodeAsync(codes, "A red fox in a snowy forest.");
Console.WriteLine("Shared runtime remains usable after cancellation; all sessions are disposed at probe exit.");
