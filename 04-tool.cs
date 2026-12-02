#!/usr/bin/env dotnet
// 04: Use a decision as a tool.
// AsAIFunction turns a decision definition into an AIFunction that a chat model can call.
// The first request offers one decision tool; the second offers two, each with its own name.
//   dotnet run 04-tool.cs
#:package Microsoft.Extensions.AI
#:package Microsoft.Extensions.AI.OpenAI
#:package Azure.Identity
#:include common/AzdEnvironment.cs
#:property PublishAot=false
#:property NoWarn=$(NoWarn);MEAI001;OPENAI001

using System.ClientModel.Primitives;
using System.ComponentModel;
using System.Text.Json;
using Azure.Identity;
using Microsoft.Extensions.AI;
using OpenAI;

var endpoint = new Uri(Environment.GetEnvironmentVariable("AZURE_OPENAI_ENDPOINT")!);
var decisionDeployment = Environment.GetEnvironmentVariable("AZURE_OPENAI_DECISION_DEPLOYMENT")!;
var chatDeployment = Environment.GetEnvironmentVariable("AZURE_OPENAI_CHAT_DEPLOYMENT")!;

OpenAIClient openAI = new(
    new BearerTokenPolicy(new DefaultAzureCredential(), "https://ai.azure.com/.default"),
    new OpenAIClientOptions { Endpoint = new Uri(endpoint, "/openai/v1") });

using IDecisionClient decisionClient = openAI.GetDecisionsClient().AsIDecisionClient(decisionDeployment);

var definition = DecisionDefinition<TicketDecision>.Create(builder =>
{
    builder.Choice(result => result.Category);
    builder.BinaryProbability(result => result.RefundProbability, "Is the customer asking for a refund?");
    builder.ExpectedScore(result => result.Urgency,
    [
        new("low", "Can wait for normal processing."),
        new("medium", "Should be handled today."),
        new("high", "Needs immediate attention."),
    ]);
});

var escalation = DecisionDefinition<EscalationDecision>.Create(builder =>
{
    builder.BinaryProbability(result => result.ManagerProbability, "Should a support manager take over this ticket?");
    builder.Choice(result => result.Channel);
});

AIFunction triage = definition.AsAIFunction<SupportTicket>(decisionClient, new() { Name = "TriageTicket" });
AIFunction assess = escalation.AsAIFunction<SupportTicket>(decisionClient, new() { Name = "AssessEscalation" });

// Azure OpenAI rejects function tools for reasoning models on chat completions, so use the Responses API.
using IChatClient chat = openAI.GetResponsesClient().AsIChatClient(chatDeployment)
    .AsBuilder()
    .UseFunctionInvocation()
    .Build();

const string customerMessage =
    "I was charged twice for my annual plan. Refund one of the charges today, this is the third time I've written.";

// The chat model writes the tool's input, so ask it to pass the customer's words through unchanged.
ChatMessage system = new(ChatRole.System,
    "You are a customer support assistant. Before you reply, triage the customer's message with the available tools. " +
    "Pass the customer's message as the ticket text, word for word.");

JsonSerializerOptions compact = new(AIJsonUtilities.DefaultOptions) { WriteIndented = false };

Console.WriteLine("== One decision tool");
await AskAsync([triage]);

Console.WriteLine("\n== Two decision tools");
await AskAsync([triage, assess]);

async Task AskAsync(IList<AITool> tools)
{
    ChatResponse reply = await chat.GetResponseAsync([system, new ChatMessage(ChatRole.User, customerMessage)], new() { Tools = tools });

    foreach (AIContent content in reply.Messages.SelectMany(m => m.Contents))
    {
        if (content is FunctionCallContent call)
        {
            Console.WriteLine($"call   {call.Name}({JsonSerializer.Serialize(call.Arguments, compact)})");
        }
        else if (content is FunctionResultContent result)
        {
            Console.WriteLine(result.Exception is { } ex
                ? $"error  {ex.GetType().Name}: {ex.Message}"
                : $"result {JsonSerializer.Serialize(result.Result, compact)}");
        }
    }

    Console.WriteLine($"reply  {reply.Text}");
}

public sealed record SupportTicket(string Id, string Text);

public sealed record TicketDecision(
    [Description("Classify the customer's main concern.")] TicketCategory Category,
    double RefundProbability,
    double Urgency);

public sealed record EscalationDecision(
    double ManagerProbability,
    [Description("The best channel for the next reply.")] ReplyChannel Channel);

public enum TicketCategory
{
    [Description("Payment, invoice, or charge concerns.")] Billing,
    [Description("Product defects, errors, or outages.")] Technical,
    [Description("Sign-in, profile, or account access.")] Account,
}

public enum ReplyChannel
{
    [Description("Reply by email.")] Email,
    [Description("Call the customer.")] Phone,
}
