using System.ClientModel;
using Microsoft.Extensions.AI;
// Not "using Minos;": Minos has its own IDecisionClient, DecisionRequest and DecisionResponse, which clash with
// Microsoft.Extensions.AI's.
using Minos.Extensions.AI.Decisions;
using Minos.SystemOne;
using OpenAI;

/// <summary>
/// Creates the clients the System One samples use. The decision client is the only line that differs from the
/// samples in the repository root, and SYSTEMONE_CLIENT picks which one:
/// <list type="bullet">
/// <item><c>minos</c> (default): Minos.NET.SystemOne's <see cref="SystemOneDecisionClient"/>, adapted to
/// <see cref="IDecisionClient"/> by the Minos.NET.Extensions.AI.Decisions bridge.</item>
/// <item><c>llama</c>: <see cref="LlamaDecisionClient"/>, the baseline.</item>
/// </list>
/// Both call the same System One server (llama.cpp or the Llama app serving a LiquidAI d1 model).
/// </summary>
static class SystemOne
{
    public static string ClientName { get; } = (Env("SYSTEMONE_CLIENT") ?? "minos").ToLowerInvariant();

    // The server root, without /v1. The Llama app's default port is 9931.
    static Uri Endpoint => new((Env("SYSTEMONE_ENDPOINT") ?? "http://localhost:9931").TrimEnd('/') + "/");

    static string Model => Env("SYSTEMONE_MODEL") ?? "LiquidAI/d1-3B-GGUF:Q4_K_M";

    public static IDecisionClient CreateDecisionClient()
    {
        IDecisionClient client = ClientName switch
        {
            "minos" => new SystemOneDecisionClient(new SystemOneDecisionClientOptions
            {
                Provider = SystemOneProvider.Custom,
                BaseAddress = Endpoint, // Requests go to {BaseAddress}v1/systemone.
                Model = Model,
                // The Custom preset doesn't send images. MINOS_IMAGES=true opts in, to show what the server does with them.
                Capabilities = new Minos.DecisionCapabilities { SupportsImages = Env("MINOS_IMAGES") == "true" ? true : null },
            }).AsUpstreamDecisionClient(),
            "llama" => new LlamaDecisionClient(new Uri(Endpoint, "v1"), Model),
            _ => throw new InvalidOperationException($"SYSTEMONE_CLIENT must be 'minos' or 'llama', not '{ClientName}'."),
        };

        Console.WriteLine($"[decisions] {ClientName}: {client.GetType().Name}, model {Model}");
        return client;
    }

    /// <summary>A local chat model, for the samples that need one (02 and 04), served by Ollama's OpenAI-compatible API.</summary>
    public static IChatClient CreateChatClient(string? model = null) =>
        new OpenAIClient(
            new ApiKeyCredential("ollama"),
            new OpenAIClientOptions { Endpoint = new Uri(Env("SYSTEMONE_CHAT_ENDPOINT") ?? "http://localhost:11434/v1") })
        .GetChatClient(model ?? Env("SYSTEMONE_CHAT_MODEL") ?? "qwen2.5:7b")
        .AsIChatClient()
        .AsBuilder()
        // Repeatable chat output, so runs with each decision client can be compared.
        .ConfigureOptions(o => { o.Temperature ??= 0; o.Seed ??= 42; })
        .Build();

    static string? Env(string name) => Environment.GetEnvironmentVariable(name) is { Length: > 0 } value ? value : null;
}
