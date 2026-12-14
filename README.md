# Decisions in .NET: samples

Small, runnable C# file-based apps that show `IDecisionClient`, the experimental decision API in
[`Microsoft.Extensions.AI`](https://www.nuget.org/packages/Microsoft.Extensions.AI).

A decision model reads an input and answers a fixed set of questions about it. You list every
allowed answer up front: yes or no, one option from a list, or a level on a scale. The model
returns a probability for each answer, so there's nothing to parse and you can see how sure it
is. You describe the questions with a C# record, send any .NET object (and images) as input, and
get your record back, filled in with the model's answers.

> [!NOTE]
> These APIs shipped in `Microsoft.Extensions.AI` 11.1.0 and are experimental (`MEAI001`).
> Expect the API to change.

## Start with an open model

You don't need an Azure account to try decisions. LiquidAI's d1 is a small, open decision model that
runs on a CPU, and [`local/`](local/README.md) runs all four samples against it in
[Ollama](https://ollama.com), with local chat models too. Only the line that creates each client changes.

The quickest start is a Codespace. It installs .NET and Ollama and pulls the models, so there's nothing
to set up:

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/luisquintanilla/dotnet-decision-samples)

When it's ready, run the first sample from the terminal:

```bash
dotnet run local/01-decide.cs
```

To run the samples on your own machine with Ollama, or with the [Llama app](https://llama.app/docs/decision-models)
on Windows, see [`local/README.md`](local/README.md).

## Run the samples with Azure

### What you need

- [.NET 11 SDK](https://dotnet.microsoft.com/download/dotnet/11.0)
- The [Azure Developer CLI](https://learn.microsoft.com/azure/developer/azure-developer-cli/install-azd)
  or the [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli) to sign in. The samples
  use `DefaultAzureCredential` and Microsoft Entra ID, so there are no keys.
- A Microsoft Foundry resource with a decision model deployment. `02-route.cs` and `04-tool.cs`
  also need a chat model deployment; for `02-route.cs` it must support reasoning effort.

The Codespace has .NET and the Azure Developer CLI, so you can run these samples there too.

#### Create the resources with azd

With the Azure Developer CLI, one command creates everything:

```powershell
azd auth login
azd provision
```

`azd provision` asks for a subscription, a region, and a resource group. It then creates a
Foundry resource with key access turned off, deploys `gpt-6-luna` for decisions and
`gpt-6.1-sol` for chat, and gives you the **Foundry User** role on the resource. The samples read
the endpoint and deployment names from the `.azure` folder azd creates, so you can go straight to
`dotnet run`. The template only offers regions where the Decisions API is available.

The deployments are pay-as-you-go. When you're done, delete everything with:

```powershell
azd down --purge
```

#### Use a resource you already have

Sign in with `az login` or `azd auth login`, using an account that has a role on the resource that can call its deployments,
such as **Foundry User** or **Cognitive Services OpenAI User**. Then set these environment
variables. They take precedence over any values from azd.

| Variable | Used by | Value |
|---|---|---|
| `AZURE_OPENAI_ENDPOINT` | All | `https://<your-resource>.cognitiveservices.azure.com/` |
| `AZURE_OPENAI_DECISION_DEPLOYMENT` | All | Your decision model deployment |
| `AZURE_OPENAI_CHAT_DEPLOYMENT` | `02-route.cs`, `04-tool.cs` | A chat model deployment |

```powershell
$env:AZURE_OPENAI_ENDPOINT = "https://<your-resource>.cognitiveservices.azure.com/"
$env:AZURE_OPENAI_DECISION_DEPLOYMENT = "<your decision deployment>"
$env:AZURE_OPENAI_CHAT_DEPLOYMENT = "<your chat deployment>"
```

## Samples

Run each one from the repo root with `dotnet run <file>`.

| Sample | What it shows |
|---|---|
| [`01-decide.cs`](01-decide.cs) | A typed decision on a support ticket: category, refund probability, and urgency in one request. Then the same questions about a [screenshot](declined-payment.png), and what happens when the model won't answer some questions. |
| [`02-route.cs`](02-route.cs) | Route chat requests with a decision: one chat model, low or high reasoning effort, chosen per request by `RoutingChatClient`. Pass your own prompts after `--`. |
| [`03-evaluate.cs`](03-evaluate.cs) | Use a decision model as the judge in [Microsoft.Extensions.AI.Evaluation](https://learn.microsoft.com/dotnet/ai/evaluation/libraries): a refund policy check and a coherence score, written to an HTML report. A chat model explains only the replies that fail the policy. |
| [`04-tool.cs`](04-tool.cs) | Turn a decision into a tool with `AsAIFunction`, so a chat model can call it. |

### Evaluate responses

`03-evaluate.cs` evaluates fixed replies, so every run shows a pass, a failure, and a reply the
policy doesn't apply to. It writes the results to `eval-results/` and an HTML report to
`eval-results/report.html`. You can also build the report with the `aieval` tool:

```powershell
dotnet tool install Microsoft.Extensions.AI.Evaluation.Console --create-manifest-if-needed
dotnet tool run aieval report --path eval-results --output report.html
```

![The evaluation report: refund policy and coherence for six replies](docs/images/evaluation-report.png)

Select a scenario to see the decision model, its token usage, and the probabilities behind each
verdict:

![One scenario in the report: the refund policy failed with p-compliant 0.00](docs/images/evaluation-report-case.png)

## Add decisions to your app

The samples create a client and use it directly. In an ASP.NET Core app or a worker service,
register it once, the same way you register an `IChatClient`, and inject `IDecisionClient` where
you need it:

```csharp
builder.Services.AddDecisionClient(services =>
        new OpenAIClient(
                new BearerTokenPolicy(new DefaultAzureCredential(), "https://ai.azure.com/.default"),
                new OpenAIClientOptions { Endpoint = new Uri(endpoint, "/openai/v1") })
            .GetDecisionsClient()
            .AsIDecisionClient(deployment))
    .UseLogging();
```

`UseLogging` adds logging middleware to the pipeline. To write your own middleware, derive from
`DelegatingDecisionClient` and add it with `Use`.

## Packages

Package versions for all samples are in [`Directory.Packages.props`](Directory.Packages.props),
so the `#:package` directives in the samples don't repeat them. The samples use
`Microsoft.Extensions.AI`, `Microsoft.Extensions.AI.OpenAI`, and
`Microsoft.Extensions.AI.Evaluation.Reporting` 11.1.0 from nuget.org.

## The APIs

- `IDecisionClient` and the decision request and response types are in
  `Microsoft.Extensions.AI.Abstractions` ([dotnet/extensions#7795](https://github.com/dotnet/extensions/pull/7795)).
- `DecisionDefinition<T>`, the typed `GetDecisionAsync`, and `AsAIFunction` are in
  `Microsoft.Extensions.AI` ([dotnet/extensions#7796](https://github.com/dotnet/extensions/pull/7796)).
- `AddDecisionClient`, `DecisionClientBuilder`, and the logging and `ConfigureOptions` middleware
  are in `Microsoft.Extensions.AI`
  ([dotnet/extensions#7999](https://github.com/dotnet/extensions/pull/7999)).
- The OpenAI and Azure OpenAI provider is in `Microsoft.Extensions.AI.OpenAI`
  ([dotnet/extensions#7957](https://github.com/dotnet/extensions/pull/7957)).

All four shipped in [dotnet/extensions v11.1.0](https://github.com/dotnet/extensions/releases/tag/v11.1.0).

Tell us what you'd use decisions for, and where the API gets in your way, in
[dotnet/extensions](https://github.com/dotnet/extensions/issues).

## License

[MIT](LICENSE)
