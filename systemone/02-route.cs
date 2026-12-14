#!/usr/bin/env dotnet
// 02: Route chat requests with a decision.
// Two local chat models. A decision model reads each request and RoutingChatClient sends easy
// ones to the small model and hard ones to the large model.
// System One variant of ../02-route.cs. Local models have no reasoning effort setting, so the two
// routes are two Ollama models instead of one model at two efforts. The routing code is unchanged.
//   dotnet run systemone/02-route.cs
//   dotnet run systemone/02-route.cs -- "What is the capital of Australia?" "Plan a zero-downtime migration..."
#:package Microsoft.Extensions.AI
#:package Microsoft.Extensions.AI.OpenAI
#:package Minos.NET.Extensions.AI.Decisions
#:package Minos.NET.SystemOne
#:include common/SystemOne.cs
#:include LlamaDecisions/LlamaDecisionClient.cs
#:property PublishAot=false
#:property NoWarn=$(NoWarn);MEAI001;OPENAI001

using Microsoft.Extensions.AI;

using IDecisionClient decisions = SystemOne.CreateDecisionClient();

// Two routes: a small, fast model and a larger one.
using IChatClient fast = SystemOne.CreateChatClient("qwen2.5:3b");
using IChatClient deep = SystemOne.CreateChatClient("qwen2.5:7b");

var routeDefinition = DecisionDefinition<RouteDecision>.Create(builder =>
    builder.BinaryProbability(result => result.DeepProbability,
        "Does answering this request need careful, multi-step reasoning, such as math, planning, code, or weighing tradeoffs?"));

using IChatClient router = RoutingChatClient.Create(async (context, cancellationToken) =>
{
    string? text = context.Messages.LastOrDefault(m => m.Role == ChatRole.User)?.Text;
    if (string.IsNullOrWhiteSpace(text))
    {
        Console.WriteLine("[route] deep: no text to judge");
        return deep; // Nothing to judge, such as an image-only request. Prefer quality.
    }

    try
    {
        DecisionResponse<RouteDecision> decision =
            await decisions.GetDecisionAsync(text, routeDefinition, cancellationToken: cancellationToken);
        IChatClient selected = decision.Result.DeepProbability >= 0.5 ? deep : fast;

        // The routed response doesn't say which route ran, so record it here.
        Console.WriteLine($"[route] {(selected == deep ? "deep" : "fast")}: P(deep) {decision.Result.DeepProbability:P0}");
        return selected;
    }
    catch (DecisionUnansweredException)
    {
        Console.WriteLine("[route] deep: the decision model declined");
        return deep; // The decision model declined. Prefer quality.
    }
});

string[] prompts = args.Length > 0 ? args :
[
    "What is the capital of Australia?",
    "Plan a zero-downtime migration that renames a column in a 2 TB PostgreSQL table used by a live API.",
];

foreach (string prompt in prompts)
{
    ChatResponse response = await router.GetResponseAsync(prompt);
    Console.WriteLine($"> {prompt}");
    Console.WriteLine($"{response.Text}");
    Console.WriteLine($"({response.ModelId})\n");
}

public sealed record RouteDecision(double DeepProbability);
