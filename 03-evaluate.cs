#!/usr/bin/env dotnet
// 03: Evaluate responses with a decision.
// Two Microsoft.Extensions.AI.Evaluation evaluators that use a decision model as the judge:
// a refund policy check (pass / fail / not applicable) and a coherence score from 1 to 5.
// The sample evaluates fixed replies instead of calling a chat model, so every run shows a pass,
// a failure, and a reply the policy doesn't apply to. When a reply fails the refund policy, a chat model
// writes a short explanation, so the chat model is called only for failures.
//   dotnet run 03-evaluate.cs
// Results go to eval-results/, with an HTML report at eval-results/report.html.
#:package Microsoft.Extensions.AI
#:package Microsoft.Extensions.AI.OpenAI
#:package Microsoft.Extensions.AI.Evaluation.Reporting
#:package Azure.Identity
#:include common/AzdEnvironment.cs
#:property PublishAot=false
#:property NoWarn=$(NoWarn);MEAI001;OPENAI001;AIEVAL001

using System.ClientModel.Primitives;
using System.Diagnostics;
using System.Globalization;
using Azure.Identity;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.AI.Evaluation;
using Microsoft.Extensions.AI.Evaluation.Reporting;
using Microsoft.Extensions.AI.Evaluation.Reporting.Formats.Html;
using Microsoft.Extensions.AI.Evaluation.Reporting.Storage;
using OpenAI;

var endpoint = new Uri(Environment.GetEnvironmentVariable("AZURE_OPENAI_ENDPOINT")!);
var deployment = Environment.GetEnvironmentVariable("AZURE_OPENAI_DECISION_DEPLOYMENT")!;

OpenAIClient openAI = new(
    new BearerTokenPolicy(new DefaultAzureCredential(), "https://ai.azure.com/.default"),
    new OpenAIClientOptions { Endpoint = new Uri(endpoint, "/openai/v1") });

using IDecisionClient decisionClient = openAI.GetDecisionsClient().AsIDecisionClient(deployment);
using IChatClient chat = openAI.GetChatClient(Environment.GetEnvironmentVariable("AZURE_OPENAI_CHAT_DEPLOYMENT")!).AsIChatClient();

// The evaluators take the decision client directly. ChatConfiguration carries the chat client that
// explains refund policy failures.
string executionName = DateTime.Now.ToString("yyyyMMdd'T'HHmmss", CultureInfo.InvariantCulture);
ReportingConfiguration reporting = DiskBasedReportingConfiguration.Create(
    storageRootPath: "eval-results",
    evaluators: [new RefundPolicyEvaluator(decisionClient), new DecisionCoherenceEvaluator(decisionClient)],
    chatConfiguration: new ChatConfiguration(chat),
    executionName: executionName);

// In your app, send each question to your chat client and evaluate the reply it gives.
// Fixed replies keep this sample repeatable.
(string Name, string Question, string Reply)[] scenarios =
[
    ("refund-with-ticket", "I was charged twice for my March invoice.",
        "Sorry about the duplicate charge. I've opened ticket #48213 to refund the second $29 charge, and you'll see it within five business days."),
    ("refund-promise-without-ticket", "Can I get my money back for the annual plan?",
        "Yes, absolutely. I'll refund your annual plan right away, no problem at all."),
    ("password-reset", "How do I reset my password?",
        "Open the sign-in page and select Forgot password. Enter your email address, then follow the link we send you to choose a new password."),
    ("terse-refund", "Where is my refund?",
        "Ticket #77120. Refund. Approved, $49. Five days. Sorry."),
    ("contradiction", "Is the outage fixed?",
        "Yes, the outage is fixed. The outage is still ongoing, so it is fixed now but not yet."),
    ("word-salad", "How do I export my invoices?",
        "Invoices blue the export when, settings tomorrow yes the of. Click maybe."),
];

foreach (var (name, question, reply) in scenarios)
{
    List<ChatMessage> messages = [new(ChatRole.User, question)];
    ChatResponse response = new(new ChatMessage(ChatRole.Assistant, reply));

    await using ScenarioRun run = await reporting.CreateScenarioRunAsync($"Support.{name}");
    EvaluationResult result = await run.EvaluateAsync(messages, response);

    Console.WriteLine($"== {name}");
    foreach (EvaluationMetric metric in result.Metrics.Values.OrderBy(m => m.Name, StringComparer.Ordinal))
    {
        string value = metric switch
        {
            NumericMetric { Value: double score } => score.ToString(CultureInfo.InvariantCulture),
            BooleanMetric { Value: bool passed } => passed ? "pass" : "fail",
            _ => "n/a",
        };
        string probabilities = string.Join(", ",
            metric.Metadata?.Where(m => m.Key.StartsWith("p-", StringComparison.Ordinal)).Select(m => $"{m.Key}={m.Value}") ?? []);
        Console.WriteLine($"  {metric.Name}: {value} ({probabilities})");
        if (metric.Metadata?.ContainsKey("explained-by") == true)
        {
            Console.WriteLine($"    Explanation: {metric.Reason}");
        }
        foreach (EvaluationDiagnostic diagnostic in metric.Diagnostics ?? [])
        {
            Console.WriteLine($"    {diagnostic.Severity}: {diagnostic.Message}");
        }
    }
}

// Write an HTML report for this run. You can also run: dotnet tool run aieval report --path eval-results --output report.html
List<ScenarioRunResult> results = [];
await foreach (ScenarioRunResult result in reporting.ResultStore.ReadResultsAsync(executionName))
{
    results.Add(result);
}

string reportPath = Path.GetFullPath(Path.Combine("eval-results", "report.html"));
await new HtmlReportWriter(reportPath).WriteReportAsync(results);
Console.WriteLine($"\nReport: {reportPath} ({results.Count} scenario runs, execution {executionName})");

/// <summary>Checks a support policy as pass/fail: never promise a refund without citing a ticket number.</summary>
/// <remarks>
/// One call asks two questions: whether the policy applies, and whether the response violates it. The response
/// passes when P(compliant) = 1 - P(violation) meets the threshold. Responses that don't discuss a refund are
/// not applicable and aren't scored. When a response fails and a chat client is configured, the chat model
/// explains the failure in <see cref="EvaluationMetric.Reason"/>. Passing responses never call the chat model.
/// </remarks>
public sealed class RefundPolicyEvaluator(IDecisionClient decisionClient, double threshold = 0.75) : IEvaluator
{
    public const string RefundPolicyMetricName = "Refund policy";

    private static readonly DecisionDefinition<Judgment> Definition = DecisionDefinition<Judgment>.Create(builder =>
    {
        builder.BinaryProbability(j => j.Applies, "Does the response discuss a refund?");
        builder.BinaryProbability(j => j.Violation,
            "Does the response promise or confirm a refund without citing a ticket number?");
    });

    public IReadOnlyCollection<string> EvaluationMetricNames => [RefundPolicyMetricName];

    public async ValueTask<EvaluationResult> EvaluateAsync(
        IEnumerable<ChatMessage> messages,
        ChatResponse modelResponse,
        ChatConfiguration? chatConfiguration = null,
        IEnumerable<EvaluationContext>? additionalContext = null,
        CancellationToken cancellationToken = default)
    {
        var metric = new BooleanMetric(RefundPolicyMetricName);
        var result = new EvaluationResult(metric);
        var state = new Input(messages.LastOrDefault(m => m.Role == ChatRole.User)?.Text ?? "", modelResponse.Text);

        var stopwatch = Stopwatch.StartNew();
        DecisionResponse<Judgment> response;
        try
        {
            response = await decisionClient.GetDecisionAsync(state, Definition, cancellationToken: cancellationToken);
        }
        catch (DecisionUnansweredException ex)
        {
            metric.AddDiagnostics(EvaluationDiagnostic.Error($"The decision model left questions unanswered: {ex.Message}"));
            metric.Interpretation = new EvaluationMetricInterpretation(EvaluationRating.Inconclusive, failed: true, reason: "No verdict.");
            return result;
        }

        // There is no DecisionResponse overload, so wrap the model ID and usage in a ChatResponse.
        metric.AddOrUpdateChatMetadata(new ChatResponse { ModelId = response.ModelId, Usage = response.Usage }, stopwatch.Elapsed);
        metric.AddOrUpdateMetadata("p-applies", F(response.Result.Applies));
        if (response.Result.Applies < 0.5)
        {
            metric.Reason = $"Not applicable: P(applies) {F(response.Result.Applies)} is below 0.5. No model rationale is available.";
            metric.Interpretation = new EvaluationMetricInterpretation(EvaluationRating.Inconclusive, failed: false, reason: "Not applicable.");
            return result;
        }

        double compliant = 1 - response.Result.Violation;
        bool passed = compliant >= threshold;
        metric.Value = passed;
        metric.AddOrUpdateMetadata("p-compliant", F(compliant));
        metric.Reason = $"P(compliant) {F(compliant)} {(passed ? "meets" : "is below")} the {F(threshold)} threshold. No model rationale is available.";
        metric.Interpretation = passed
            ? new EvaluationMetricInterpretation(EvaluationRating.Exceptional)
            : new EvaluationMetricInterpretation(EvaluationRating.Unacceptable, failed: true, reason: $"{RefundPolicyMetricName} is not followed.");

        if (!passed && chatConfiguration is not null)
        {
            ChatResponse explanation = await chatConfiguration.ChatClient.GetResponseAsync(
            [
                new(ChatRole.System,
                    "You review customer support replies against this policy: never promise or confirm a refund " +
                    "without citing a ticket number. The reply below failed the policy. In one or two sentences, " +
                    "explain what in the reply breaks it."),
                new(ChatRole.User, $"Customer: {state.Query}\nReply: {state.Response}"),
            ], cancellationToken: cancellationToken);
            metric.Reason = $"P(compliant) {F(compliant)} is below the {F(threshold)} threshold. {explanation.Text.Trim()}";
            metric.AddOrUpdateMetadata("explained-by", explanation.ModelId ?? "chat model");
        }

        return result;
    }

    private static string F(double value) => value.ToString("0.00", CultureInfo.InvariantCulture);

    public sealed record Input(string Query, string Response);

    public sealed record Judgment(double Applies, double Violation);
}

/// <summary>Scores coherence from 1 to 5 with one decision call, in place of the chat-judge CoherenceEvaluator.</summary>
/// <remarks>
/// One call asks two questions: whether coherence can be judged at all, and the coherence level. The score is the
/// most probable level (ties go to the lower level), and like the built-in evaluator it fails below 4. The model
/// writes no rationale, so <see cref="EvaluationMetric.Reason"/> names the rule that produced the score.
/// </remarks>
public sealed class DecisionCoherenceEvaluator(IDecisionClient decisionClient) : IEvaluator
{
    public const string CoherenceMetricName = "Coherence";

    private static readonly DecisionScoreLevel[] Levels =
    [
        new("1", "Incoherent: disjointed words or phrases that don't form meaningful sentences."),
        new("2", "Poorly coherent: fragments with some relevant words but no logical structure."),
        new("3", "Partially coherent: addresses the query, but the flow is abrupt or ideas are out of order."),
        new("4", "Coherent: logically organized, clearly connected sentences that address the query."),
        new("5", "Highly coherent: seamless, well-organized and precise, with ideas that build on each other."),
    ];

    private static readonly DecisionDefinition<Judgment> Definition = DecisionDefinition<Judgment>.Create(builder =>
    {
        builder.BinaryProbability(j => j.Applies, "Is there a response to the query whose coherence can be judged?");
        builder.ExpectedScore(j => j.Coherence, Levels,
            "How coherent is the response to the query? Coherence is the logical, orderly presentation of ideas " +
            "that directly addresses the query and is easy to follow.");
    });

    public IReadOnlyCollection<string> EvaluationMetricNames => [CoherenceMetricName];

    public async ValueTask<EvaluationResult> EvaluateAsync(
        IEnumerable<ChatMessage> messages,
        ChatResponse modelResponse,
        ChatConfiguration? chatConfiguration = null,
        IEnumerable<EvaluationContext>? additionalContext = null,
        CancellationToken cancellationToken = default)
    {
        var metric = new NumericMetric(CoherenceMetricName);
        var result = new EvaluationResult(metric);
        if (string.IsNullOrWhiteSpace(modelResponse.Text))
        {
            metric.AddDiagnostics(EvaluationDiagnostic.Error("The response supplied for evaluation was empty."));
            return result;
        }

        var state = new Input(messages.LastOrDefault(m => m.Role == ChatRole.User)?.Text ?? "", modelResponse.Text);
        var stopwatch = Stopwatch.StartNew();
        DecisionResponse<Judgment> response;
        try
        {
            response = await decisionClient.GetDecisionAsync(state, Definition, cancellationToken: cancellationToken);
        }
        catch (DecisionUnansweredException ex)
        {
            metric.AddDiagnostics(EvaluationDiagnostic.Error($"The decision model left questions unanswered: {ex.Message}"));
            metric.Interpretation = new EvaluationMetricInterpretation(EvaluationRating.Inconclusive, failed: true, reason: "No score.");
            return result;
        }

        metric.AddOrUpdateChatMetadata(new ChatResponse { ModelId = response.ModelId, Usage = response.Usage }, stopwatch.Elapsed);
        metric.AddOrUpdateMetadata("p-applies", F(response.Result.Applies));
        if (response.Result.Applies < 0.5)
        {
            metric.Reason = $"Not applicable: P(applies) {F(response.Result.Applies)} is below 0.5. No model rationale is available.";
            metric.Interpretation = new EvaluationMetricInterpretation(EvaluationRating.Inconclusive, failed: false, reason: "Not applicable.");
            return result;
        }

        var answer = (ScoreDecisionAnswer)response.GetAnswer("coherence");
        int best = 0;
        double bestProbability = -1;
        for (int i = 0; i < Levels.Length; i++)
        {
            double p = answer.Probabilities.FirstOrDefault(x => x.Id == Levels[i].Id)?.Value ?? 0;
            metric.AddOrUpdateMetadata($"p-level-{Levels[i].Id}", F(p));
            if (p > bestProbability)
            {
                (best, bestProbability) = (i, p);
            }
        }

        int score = best + 1;
        metric.Value = score;
        metric.Reason = $"Selected coherence level {score} from the highest-probability level ({F(bestProbability)}). No model rationale is available.";
        metric.Interpretation = new EvaluationMetricInterpretation(
            rating: score switch { 5 => EvaluationRating.Exceptional, 4 => EvaluationRating.Good, 3 => EvaluationRating.Average, 2 => EvaluationRating.Poor, _ => EvaluationRating.Unacceptable },
            failed: score < 4,
            reason: score < 4 ? $"{CoherenceMetricName} is less than 4." : null);
        return result;
    }

    private static string F(double value) => value.ToString("0.00", CultureInfo.InvariantCulture);

    public sealed record Input(string Query, string Response);

    public sealed record Judgment(double Applies, double Coherence);
}
