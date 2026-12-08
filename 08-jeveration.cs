#!/usr/bin/env dotnet
// One joint set of image-code decisions, followed by prompt-conditioned decoding.
// Direct: dotnet run 08-jeveration.cs
// Aspire: aspire run --apphost apphost.cs
#:project src/Jeveration.Decisions/Jeveration.Decisions.csproj
#:property PublishAot=false
#:property NoWarn=$(NoWarn);MEAI001

using System.Diagnostics;
using System.Globalization;
using Jeveration.Decisions;
using Microsoft.Extensions.AI;

string prompt = Environment.GetEnvironmentVariable("JEVERATION_PROMPT") ?? "A red fox in a snowy forest.";
string seedText = Environment.GetEnvironmentVariable("JEVERATION_SEED") ?? "42";
if (!uint.TryParse(seedText, NumberStyles.None, CultureInfo.InvariantCulture, out uint seed))
    throw new ArgumentException("JEVERATION_SEED must be a uint32 decimal integer.");
string device = Environment.GetEnvironmentVariable("JEVERATION_DEVICE") ?? "cpu";
if (device is not ("cpu" or "cuda"))
    throw new NotSupportedException("JEVERATION_DEVICE must be cpu or explicitly configured cuda.");
string cache = Environment.GetEnvironmentVariable("JEVERATION_CACHE") ?? ModelAssets.DefaultDirectory;
string output = Environment.GetEnvironmentVariable("JEVERATION_OUTPUT") ??
    Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Jeveration", "output", "jeveration.png");

using var cancellation = new CancellationTokenSource();
Console.CancelKeyPress += (_, e) => { e.Cancel = true; cancellation.Cancel(); };
var total = Stopwatch.StartNew();
Console.WriteLine("Preparing pinned model assets (first run downloads approximately 6 GiB).");
await ModelAssets.PrepareAsync(cache, Console.WriteLine, cancellation.Token);
using var runtime = new JeverationRuntime(cache, Console.WriteLine, device, cancellation.Token);
using IDecisionClient decisions = new JeverationDecisionClient(runtime.SampleAsync);
using IDecisionClient observed = new InspectingDecisionClient(decisions);
using IImageGenerator generator = new JeverationImageGenerator(observed, runtime.DecodeAsync);
ImageGenerationResponse response = await generator.GenerateAsync(new(prompt), new()
{
    Count = 1,
    MediaType = "image/png",
    ResponseFormat = ImageGenerationResponseFormat.Data,
    AdditionalProperties = new() { [JeverationSchema.SeedKey] = seed }
}, cancellation.Token);
var png = (DataContent)response.Contents.Single();
Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(output))!);
await File.WriteAllBytesAsync(output, png.Data.ToArray(), cancellation.Token);
Console.WriteLine($"Saved 512 x 512 PNG ({png.Data.Length:N0} bytes). Output is configured by JEVERATION_OUTPUT.");
Console.WriteLine($"Total including preparation: {total.Elapsed.TotalSeconds:F2}s; peak working set: {Process.GetCurrentProcess().PeakWorkingSet64 / 1048576:N0} MiB.");

file sealed class InspectingDecisionClient(IDecisionClient inner) : IDecisionClient
{
    public async Task<DecisionResponse> GetDecisionAsync(DecisionRequest request,
        DecisionOptions? options = null, CancellationToken cancellationToken = default)
    {
        DecisionResponse response = await inner.GetDecisionAsync(request, options, cancellationToken);
        long[] codes = JeverationSchema.ExtractCodes(response);
        Console.WriteLine($"Actual decision answers: {response.Answers.Count}; first eight codes: {string.Join(", ", codes.Take(8))}");
        return response;
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => inner.GetService(serviceType, serviceKey);
    public void Dispose() { } // The sample owns inner separately.
}
