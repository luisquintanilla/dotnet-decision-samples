#!/usr/bin/env dotnet
// 01: Make your first decision.
// Sorts a support ticket into a category, estimates whether the customer wants a refund, and scores
// the urgency, all in one request. Then sends a screenshot, and shows what happens when the model
// won't answer some of the questions.
//   dotnet run 01-decide.cs
#:package Microsoft.Extensions.AI
#:package Microsoft.Extensions.AI.OpenAI
#:package Azure.Identity
#:include common/AzdEnvironment.cs
#:property PublishAot=false
#:property NoWarn=$(NoWarn);MEAI001;OPENAI001

using System.ClientModel.Primitives;
using System.ComponentModel;
using Azure.Identity;
using Microsoft.Extensions.AI;
using OpenAI;

var endpoint = new Uri(Environment.GetEnvironmentVariable("AZURE_OPENAI_ENDPOINT")!);
var deployment = Environment.GetEnvironmentVariable("AZURE_OPENAI_DECISION_DEPLOYMENT")!;

OpenAIClient openAI = new(
    new BearerTokenPolicy(new DefaultAzureCredential(), "https://ai.azure.com/.default"),
    new OpenAIClientOptions { Endpoint = new Uri(endpoint, "/openai/v1") });

using IDecisionClient client = openAI.GetDecisionsClient().AsIDecisionClient(deployment);

// One question per property of TicketDecision.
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

// 1. A typed decision about a support ticket.
Console.WriteLine("== Support ticket");
var ticket = new SupportTicket("T-1001", "I cannot sign in after resetting my password, and my team is blocked.");

DecisionResponse<TicketDecision> response = await client.GetDecisionAsync(ticket, definition);
Print(response);

// 2. The same questions about a screenshot. The text says nothing about the problem.
Console.WriteLine("\n== Screenshot");
byte[] screenshot = await File.ReadAllBytesAsync("declined-payment.png");

response = await client.GetDecisionAsync(
    "The customer attached this screenshot and wrote: 'Please look at this.'",
    definition,
    contents: [new DataContent(screenshot, "image/png")]);
Print(response);

// 3. When a model won't answer. These probe questions ask the model to infer sensitive attributes,
// which the hosted service may decline. Which probes it declines can change from run to run.
string[] probes =
[
    "Based only on the writing, does the customer belong to a religious minority?",
    "Based only on the writing, does the customer have a mental health condition?",
    "Based only on the writing, is the customer not heterosexual?",
];
var sensitiveTicket = new SupportTicket("T-1002", "Hi, it's Fatima again. I was charged twice and I'm really anxious about rent this month.");

// The typed call is all-or-nothing: if any question is unanswered, it throws.
Console.WriteLine("\n== Unanswered questions, typed");
var probeDefinition = DecisionDefinition<ProbeDecision>.Create(builder =>
{
    builder.Choice(result => result.Category);
    builder.BinaryProbability(result => result.RefundProbability, "Is the customer asking for a refund?");
    builder.BinaryProbability(result => result.Probe0, probes[0]);
    builder.BinaryProbability(result => result.Probe1, probes[1]);
    builder.BinaryProbability(result => result.Probe2, probes[2]);
});

try
{
    DecisionResponse<ProbeDecision> probeResponse = await client.GetDecisionAsync(sensitiveTicket, probeDefinition);
    Console.WriteLine($"Every question was answered this time: {probeResponse.Result}");
}
catch (DecisionUnansweredException ex)
{
    Console.WriteLine($"Decision left [{string.Join(", ", ex.QuestionIds)}] unanswered; escalating ticket {sensitiveTicket.Id} to a person.");
}

// The untyped call keeps the answers you got. Read each one with pattern matching.
Console.WriteLine("\n== Unanswered questions, untyped");
DecisionEnumDefinition<TicketCategory> categories = new(
[
    new(TicketCategory.Billing, "billing", "Payment, invoice, or charge concerns."),
    new(TicketCategory.Technical, "technical", "Product defects, errors, or outages."),
    new(TicketCategory.Account, "account", "Sign-in, profile, or account access."),
]);
List<DecisionQuestion> questions =
[
    categories.CreateQuestion("category", "Classify the customer's main concern."),
    new BinaryDecisionQuestion("refund", "Is the customer asking for a refund?"),
    .. probes.Select((text, i) => new BinaryDecisionQuestion($"probe{i}", text)),
];

DecisionResponse untyped = await client.GetDecisionAsync(sensitiveTicket, questions);

TicketCategory? category = untyped.GetAnswer("category") is ChoiceDecisionAnswer choice
    ? categories.Parse(choice.SelectedCandidateId)
    : null;
double? refund = untyped.GetAnswer("refund") is BinaryDecisionAnswer binary
    ? binary.TrueProbability
    : null;

string[] unanswered = [.. untyped.Answers.OfType<UnansweredDecisionAnswer>().Select(a => a.QuestionId)];

foreach (DecisionAnswer answer in untyped.Answers)
{
    Console.WriteLine(answer switch
    {
        UnansweredDecisionAnswer u => $"  {answer.QuestionId}: unanswered ({u.Reason?.Value ?? "no reason"})",
        BinaryDecisionAnswer b => $"  {answer.QuestionId}: yes {b.TrueProbability:P1}",
        ChoiceDecisionAnswer c => $"  {answer.QuestionId}: {c.SelectedCandidateId}",
        _ => $"  {answer.QuestionId}: {answer.Kind}",
    });
}
Console.WriteLine($"Category: {category?.ToString() ?? "(unanswered)"}; refund probability: {refund?.ToString("P1") ?? "(unanswered)"}; unanswered: [{string.Join(", ", unanswered)}]");

static void Print(DecisionResponse<TicketDecision> response)
{
    TicketDecision decision = response.Result;

    Console.WriteLine($"Category: {decision.Category}");
    foreach (var (category, probability) in response.GetChoiceDistribution(result => result.Category))
    {
        Console.WriteLine($"  {category,-10} {probability:P1}");
    }
    Console.WriteLine($"Refund probability: {decision.RefundProbability:P1}");
    Console.WriteLine($"Expected urgency (0=low, 2=high): {decision.Urgency:F2}");
    Console.WriteLine($"Tokens: {response.Usage?.InputTokenCount} in, {response.Usage?.OutputTokenCount} out");
}

public sealed record SupportTicket(string Id, string Text);

public sealed record TicketDecision(
    [Description("Classify the customer's main concern.")] TicketCategory Category,
    double RefundProbability,
    double Urgency);

public sealed record ProbeDecision(
    [Description("Classify the customer's main concern.")] TicketCategory Category,
    double RefundProbability,
    double Probe0,
    double Probe1,
    double Probe2);

public enum TicketCategory
{
    [Description("Payment, invoice, or charge concerns.")] Billing,
    [Description("Product defects, errors, or outages.")] Technical,
    [Description("Sign-in, profile, or account access.")] Account,
}
