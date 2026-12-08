#:sdk Aspire.AppHost.Sdk@17.0.0
#:property AspireUseCliBundle=true

using Aspire.Hosting;

var builder = DistributedApplication.CreateBuilder(args);

string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
builder.AddCSharpApp("jeveration", "08-jeveration.cs")
    .WithEnvironment("UseCuda", Environment.GetEnvironmentVariable("UseCuda") ?? "false")
    .WithEnvironment("JEVERATION_DEVICE", Environment.GetEnvironmentVariable("JEVERATION_DEVICE") ?? "cpu")
    .WithEnvironment("JEVERATION_CACHE", Environment.GetEnvironmentVariable("JEVERATION_CACHE") ??
        Path.Combine(local, "Jeveration", "687b4fe9993ade3525b54056708406152333bd27"))
    .WithEnvironment("JEVERATION_OUTPUT", Environment.GetEnvironmentVariable("JEVERATION_OUTPUT") ??
        Path.Combine(local, "Jeveration", "output", "jeveration.png"))
    .WithEnvironment("JEVERATION_PROMPT", Environment.GetEnvironmentVariable("JEVERATION_PROMPT") ?? "A red fox in a snowy forest.")
    .WithEnvironment("JEVERATION_SEED", Environment.GetEnvironmentVariable("JEVERATION_SEED") ?? "42")
    .WithEnvironment("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "false");

builder.Build().Run();
