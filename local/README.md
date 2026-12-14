# Run the samples with an open model

The four samples in the repository root, with [LiquidAI's d1](https://ollama.com/library/d1) decision
model running on your machine instead of a model in Azure. There's nothing to sign up for and no keys.
The chat models for `02-route.cs` and `04-tool.cs` run locally too.

Only the line that creates each client differs from the root samples. The decision client is
`LlamaDecisionClient`, a small `IDecisionClient` for servers that speak the System One API. It's a copy
of the one in [luisquintanilla/llama-windows-dotnet](https://github.com/luisquintanilla/llama-windows-dotnet),
with one addition so it also works with Ollama. Both clients are created in
[`common/LocalModels.cs`](common/LocalModels.cs).

## Open it in a Codespace

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/luisquintanilla/dotnet-decision-samples)

The Codespace installs .NET 11 and [Ollama](https://ollama.com), and pulls three models, about 10 GB
in all. The first start takes a few minutes. When it's ready, run a sample from the terminal:

```bash
dotnet run local/01-decide.cs
```

## Run it on your machine

You need the [.NET 11 SDK](https://dotnet.microsoft.com/download/dotnet/11.0) and
[Ollama](https://ollama.com) 0.40.4 or later. Pull the models, then run any sample from the repository root:

```bash
ollama pull d1               # the decision model
ollama pull granite4:micro   # chat model for 02 (fast route)
ollama pull granite4:tiny-h  # chat model for 02 (deep route) and 04

dotnet run local/01-decide.cs
```

Everything runs on the CPU, so no GPU is needed.

### Use the Llama app on Windows

The [Llama app](https://llama.app/docs/decision-models) serves d1 with llama.cpp. Launch d1-3B the same
way you launch a chat model, and Llama serves it on port 9931. Then point the samples at it:

```powershell
$env:DECISION_SERVER = "llama"
dotnet run local/01-decide.cs
```

The chat models still come from Ollama. For more Llama samples, including images and audio with d1-Omni,
see [luisquintanilla/llama-windows-dotnet](https://github.com/luisquintanilla/llama-windows-dotnet).

## Samples

| Sample | What changes from the root sample |
|---|---|
| [`01-decide.cs`](01-decide.cs) | Nothing besides the client. |
| [`02-route.cs`](02-route.cs) | Routes between two models, `granite4:micro` (fast) and `granite4:tiny-h` (deep), instead of one model at two reasoning efforts. |
| [`03-evaluate.cs`](03-evaluate.cs) | Writes results to `eval-results/local`. |
| [`04-tool.cs`](04-tool.cs) | Uses `granite4:tiny-h`, which passes the ticket to the tool more reliably than `granite4:micro`. |

## Settings

| Variable | Default |
|---|---|
| `DECISION_SERVER` | Ollama. Set it to `llama` for the Llama app. |
| `DECISION_ENDPOINT` | `http://localhost:11434/v1`, or `http://localhost:9931/v1` for the Llama app |
| `DECISION_MODEL` | `d1`. The Llama app uses the model you launched. |
| `CHAT_ENDPOINT` | `http://localhost:11434/v1` |
| `CHAT_MODEL` | `granite4:tiny-h`, for `04-tool.cs` |

## Differences between servers

Ollama and llama.cpp take images in different forms. Ollama wants plain base64, and llama.cpp wants a
data URL. `LlamaDecisionClient` sends data URLs unless you set `SendMediaAsBase64`, which
`LocalModels.cs` does for Ollama.

Small chat models are less reliable at calling tools than the models in Azure. `granite4:tiny-h` calls
the decision tools in `04-tool.cs` with the right arguments, but like other small models it usually
calls one tool per turn, even when two are offered. `granite4:micro` sometimes sends the ticket as a
string instead of an object, which fails. Its replies can also change from run to run.
