using System.ClientModel;
using Microsoft.Extensions.AI;
using OpenAI;

/// <summary>
/// Creates the clients the samples in this folder use. By default, both talk to Ollama on this machine:
/// the d1 decision model for decisions, and a Granite 4 chat model for the samples that need one (02, 03 and 04).
/// Set DECISION_SERVER to llama to get decisions from the Llama app on Windows instead.
/// </summary>
static class LocalModels
{
    // The decision client is the only line that differs from the samples in the repository root.
    public static IDecisionClient CreateDecisionClient()
    {
        bool llamaApp = string.Equals(Env("DECISION_SERVER"), "llama", StringComparison.OrdinalIgnoreCase);
        var endpoint = new Uri(Env("DECISION_ENDPOINT") ?? (llamaApp ? "http://localhost:9931/v1" : "http://localhost:11434/v1"));
        // The Llama app serves the model you launched, so the samples don't name one.
        string? model = Env("DECISION_MODEL") ?? (llamaApp ? null : "d1");

        Console.WriteLine($"[decisions] {model ?? "the loaded model"} at {endpoint}");
        return new LlamaDecisionClient(endpoint, model) { SendMediaAsBase64 = !llamaApp };
    }

    /// <summary>A chat model, served through Ollama's OpenAI-compatible API.</summary>
    public static IChatClient CreateChatClient(string? model = null) =>
        new OpenAIClient(
            new ApiKeyCredential("ollama"),
            new OpenAIClientOptions
            {
                Endpoint = new Uri(Env("CHAT_ENDPOINT") ?? "http://localhost:11434/v1"),
                // Long answers on a CPU can take longer than the default 100 seconds.
                NetworkTimeout = TimeSpan.FromMinutes(10),
            })
        .GetChatClient(model ?? Env("CHAT_MODEL") ?? "granite4:tiny-h")
        .AsIChatClient()
        .AsBuilder()
        // Repeatable chat output from run to run.
        .ConfigureOptions(o => { o.Temperature ??= 0; o.Seed ??= 42; })
        .Build();

    static string? Env(string name) => Environment.GetEnvironmentVariable(name) is { Length: > 0 } value ? value : null;
}
