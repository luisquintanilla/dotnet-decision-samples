#!/usr/bin/env dotnet
// 02: Route chat requests with a decision.
// One chat model, two reasoning effort settings. A decision model reads each request and
// RoutingChatClient sends easy ones to low effort and hard ones to high effort.
//   dotnet run 02-route.cs
//   dotnet run 02-route.cs -- "What is the capital of Australia?" "Plan a zero-downtime migration..."
#:package Microsoft.Extensions.AI
#:package Microsoft.Extensions.AI.OpenAI
#:package Azure.Identity
#:include common/AzdEnvironment.cs
#:property PublishAot=false
#:property NoWarn=$(NoWarn);MEAI001;OPENAI001

using System.ClientModel.Primitives;
using Azure.Identity;
using Microsoft.Extensions.AI;
using OpenAI;

var endpoint = new Uri(Environment.GetEnvironmentVariable("AZURE_OPENAI_ENDPOINT")!);
OpenAIClient openAI = new(
    new BearerTokenPolicy(new DefaultAzureCredential(), "https://ai.azure.com/.default"),
    new OpenAIClientOptions { Endpoint = new Uri(endpoint, "/openai/v1") });

using IDecisionClient decisions = openAI.GetDecisionsClient()
    .AsIDecisionClient(Environment.GetEnvironmentVariable("AZURE_OPENAI_DECISION_DEPLOYMENT")!);

// One chat model, two routes that differ only in reasoning effort.
using IChatClient chatModel = openAI.GetResponsesClient()
    .AsIChatClient(Environment.GetEnvironmentVariable("AZURE_OPENAI_CHAT_DEPLOYMENT")!);
IChatClient fast = chatModel.AsBuilder()
    .ConfigureOptions(o => o.Reasoning = new ReasoningOptions { Effort = ReasoningEffort.Low })
    .Build();
IChatClient deep = chatModel.AsBuilder()
    .ConfigureOptions(o => o.Reasoning = new ReasoningOptions { Effort = ReasoningEffort.High })
    .Build();

var routeDefinition = DecisionDefinition<RouteDecision>.Create(builder =>
    builder.BinaryProbability(result => result.DeepProbability,
        "Does answering this request need careful, multi-step reasoning, such as math, planning, code, or weighing tradeoffs?"));

using IChatClient router = RoutingChatClient.Create(async (context, cancellationToken) =>
{
    string? text = context.Messages.LastOrDefault(m => m.Role == ChatRole.User)?.Text;
    if (string.IsNullOrWhiteSpace(text))
    {
        Console.WriteLine("[route] high effort: no text to judge");
        return deep; // Nothing to judge, such as an image-only request. Prefer quality.
    }

    try
    {
        DecisionResponse<RouteDecision> decision =
            await decisions.GetDecisionAsync(text, routeDefinition, cancellationToken: cancellationToken);
        IChatClient selected = decision.Result.DeepProbability >= 0.5 ? deep : fast;

        // The routed response doesn't say which route ran, so record it here.
        Console.WriteLine($"[route] {(selected == deep ? "high" : "low")} effort: P(deep) {decision.Result.DeepProbability:P0}");
        return selected;
    }
    catch (DecisionUnansweredException)
    {
        Console.WriteLine("[route] high effort: the decision model declined");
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
    Console.WriteLine($"({response.Usage?.ReasoningTokenCount ?? 0} reasoning tokens)\n");
}

public sealed record RouteDecision(double DeepProbability);
