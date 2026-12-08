// Opt-in, maintainer-only comparison against fixtures captured from the official PyTorch implementation
// (see reference/pytorch_reference.py). Reports agreement; it never adjusts inputs to make numbers match.
using Jeveration.Decisions;
using System.Buffers.Binary;
using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Text.Json;

if (args.Length != 1)
{
    Console.Error.WriteLine("Usage: Jeveration.PyTorchCompare <fixture-directory>");
    return 2;
}
string fixtures = args[0];
string directory = ModelAssets.DefaultDirectory;
await ModelAssets.PrepareAsync(directory, _ => { });
float[] Floats(string file) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(file)).ToArray();
(double Max, double Mean) Diff(float[] a, float[] b)
{
    if (a.Length != b.Length) throw new InvalidDataException("Shape mismatch.");
    double max = 0, sum = 0;
    for (int i = 0; i < a.Length; i++) { double d = Math.Abs((double)a[i] - b[i]); max = Math.Max(max, d); sum += d; }
    return (max, sum / a.Length);
}

var codebook = Diff(Floats(Path.Combine(directory, "assets", "codebook_std.bin")), Floats(Path.Combine(fixtures, "pt-codebook_std.bin")));
var mask = Diff(Floats(Path.Combine(directory, "assets", "mask_emb.bin")), Floats(Path.Combine(fixtures, "pt-mask_emb.bin")));
Console.WriteLine($"Assets: codebook_std max {codebook.Max:G4} mean {codebook.Mean:G4}; mask_emb max {mask.Max:G4} mean {mask.Mean:G4}");

using var tokenizer = new PromptTokenizer(directory);
using var runtime = new JeverationRuntime(directory);
string[] cases = JsonSerializer.Deserialize<string[]>(File.ReadAllText(Path.Combine(fixtures, "manifest.json")))!;
Console.WriteLine("| case | Qwen ids | CLIP ids | logits max/mean abs | top-1 | shared Gumbel | rank of PT multinomial code under C# / PT logits (median, in top-10) | C# decode of PT codes PSNR / max / mean | seeded: code overlap, PSNR vs PT |");
Console.WriteLine("|---|---|---|---|---|---|---|---|---|");
foreach (string name in cases)
{
    string folder = Path.Combine(fixtures, name);
    using var meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(folder, "meta.json")));
    var root = meta.RootElement;
    string prompt = root.GetProperty("prompt").GetString()!;
    long[] Longs(string p) => root.GetProperty(p).EnumerateArray().Select(e => e.GetInt64()).ToArray();
    bool qwen = tokenizer.PromptIds(prompt).SequenceEqual(Longs("qwen_ids"));
    bool clip = tokenizer.ClipIds(prompt).SequenceEqual(Longs("clip_ids"));

    float[] ptLogits = Floats(Path.Combine(folder, "logits.bin"));
    float[] gumbel = Floats(Path.Combine(folder, "gumbel.bin"));
    float[] csLogits = await runtime.LogitsForFrozenInputsAsync(prompt, Floats(Path.Combine(folder, "state.bin")),
        (float)root.GetProperty("t").GetDouble());
    var logits = Diff(csLogits, ptLogits);
    long[] csArgmax = ReferenceRandom.Sample(csLogits, new float[csLogits.Length]);
    long[] csGumbel = ReferenceRandom.Sample(csLogits, gumbel);
    int top1 = csArgmax.Zip(Longs("codes_argmax")).Count(p => p.First == p.Second);
    int shared = csGumbel.Zip(Longs("codes_gumbel")).Count(p => p.First == p.Second);
    long[] ptCodes = Longs("codes_multinomial");
    int[] Ranks(float[] l) => ptCodes.Select((code, i) =>
    {
        float value = l[i * 8192 + code];
        int rank = 1;
        for (int k = 0; k < 8192; k++) if (l[i * 8192 + k] > value) rank++;
        return rank;
    }).Order().ToArray();
    int[] ranks = Ranks(csLogits), ptRanks = Ranks(ptLogits);

    byte[] ptRgb = File.ReadAllBytes(Path.Combine(folder, "image.rgb"));
    byte[] csDecode = Rgb(await runtime.DecodeAsync(ptCodes, prompt));
    byte[] csGumbelImage = Rgb(await runtime.DecodeAsync(csGumbel, prompt));
    long[] seededCodes = await runtime.SampleAsync(prompt, (uint)root.GetProperty("seed").GetInt32());
    byte[] seeded = Rgb(await runtime.DecodeAsync(seededCodes, prompt));
    File.WriteAllBytes(Path.Combine(folder, "cs-decode-pt-codes.rgb"), csDecode);
    File.WriteAllBytes(Path.Combine(folder, "cs-gumbel-codes.rgb"), csGumbelImage);
    File.WriteAllBytes(Path.Combine(folder, "cs-seeded.rgb"), seeded);
    var pixels = Pixels(csDecode, ptRgb);
    int seededOverlap = seededCodes.Zip(ptCodes).Count(p => p.First == p.Second);
    Console.WriteLine($"| {name} | {(qwen ? "equal" : "DIFFER")} | {(clip ? "equal" : "DIFFER")} | {logits.Max:F4} / {logits.Mean:F4} | {top1}/128 | {shared}/128 | C# {ranks[63]}, {ranks.Count(r => r <= 10)}/128; PT {ptRanks[63]}, {ptRanks.Count(r => r <= 10)}/128 | {pixels.Psnr:F2} dB / {pixels.Max} / {pixels.Mean:F2} | {seededOverlap}/128, {Pixels(seeded, ptRgb).Psnr:F2} dB |");
}
return 0;

static (double Psnr, int Max, double Mean) Pixels(byte[] a, byte[] b)
{
    if (a.Length != b.Length) throw new InvalidDataException("Image shape mismatch.");
    double squared = 0, sum = 0; int max = 0;
    for (int i = 0; i < a.Length; i++) { int d = Math.Abs(a[i] - b[i]); max = Math.Max(max, d); sum += d; squared += d * d; }
    double mse = squared / a.Length;
    return (mse == 0 ? double.PositiveInfinity : 10 * Math.Log10(255.0 * 255.0 / mse), max, sum / a.Length);
}

// Reads back the sample's own PNG (single IDAT, filter 0 rows, 512x512 RGB).
static byte[] Rgb(byte[] png)
{
    int length = BinaryPrimitives.ReadInt32BigEndian(png.AsSpan(33));
    using var zlib = new ZLibStream(new MemoryStream(png, 41, length), CompressionMode.Decompress);
    byte[] rows = new byte[512 * (1 + 512 * 3)];
    zlib.ReadExactly(rows);
    byte[] rgb = new byte[512 * 512 * 3];
    for (int y = 0; y < 512; y++)
    {
        if (rows[y * (512 * 3 + 1)] != 0) throw new InvalidDataException("Unexpected PNG filter.");
        Array.Copy(rows, y * (512 * 3 + 1) + 1, rgb, y * 512 * 3, 512 * 3);
    }
    return rgb;
}
