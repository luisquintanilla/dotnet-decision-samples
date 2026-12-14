# System One samples over Minos.NET

The four samples in the repository root, run against a local System One server (a LiquidAI d1
model served by llama.cpp) instead of OpenAI Decisions. Each one can use either of two
`IDecisionClient` implementations, so you can check that they give the same results:

| `SYSTEMONE_CLIENT` | Client |
|---|---|
| `minos` (default) | [Minos.NET.SystemOne](https://www.nuget.org/packages/Minos.NET.SystemOne) 2.1.4's `SystemOneDecisionClient`, adapted to `Microsoft.Extensions.AI.IDecisionClient` by [Minos.NET.Extensions.AI.Decisions](https://www.nuget.org/packages/Minos.NET.Extensions.AI.Decisions) 2.1.4. |
| `llama` | `LlamaDecisionClient` from [luisquintanilla/llama-windows-dotnet](https://github.com/luisquintanilla/llama-windows-dotnet), the baseline. |

Only the line that creates the decision client differs from the root samples. It's in
[`common/SystemOne.cs`](common/SystemOne.cs).

## The Minos client

`Minos.NET.Extensions.AI.Decisions` (beta, from [MarcelRoozekrans/Minos.NET#416](https://github.com/MarcelRoozekrans/Minos.NET/pull/416))
depends on `Minos.NET` and `Microsoft.Extensions.AI.Abstractions` 11.1.0. Its types carry the
`MEAI001` experimental marker, like the upstream decision types. As
[its docs](https://marcelroozekrans.github.io/Minos.NET/extensions-ai-decisions) recommend,
`AsUpstreamDecisionClient()` wraps a Minos client as a `Microsoft.Extensions.AI.IDecisionClient`:

```csharp
#pragma warning disable MEAI001 // The decision APIs are experimental.
using Microsoft.Extensions.AI;
using Minos.Extensions.AI.Decisions;
using Minos.SystemOne;

using IDecisionClient client = new SystemOneDecisionClient(new SystemOneDecisionClientOptions
{
    Provider = SystemOneProvider.Custom,      // any server that speaks /v1/systemone
    BaseAddress = new Uri("http://localhost:9931/"),
    Model = "LiquidAI/d1-3B-GGUF:Q4_K_M",
}).AsUpstreamDecisionClient();
```

Disposing the adapter disposes the Minos client.

## Run them

You need:

- A System One server serving d1, for example `llama serve -hf LiquidAI/d1-3B-GGUF:Q4_K_M` (the Llama
  app's default port is 9931), as described in llama-windows-dotnet.
- [Ollama](https://ollama.com) with `qwen2.5:3b` and `qwen2.5:7b`, for the chat model in 02 and 04.

```bash
dotnet run systemone/01-decide.cs                            # Minos
SYSTEMONE_CLIENT=llama dotnet run systemone/01-decide.cs     # baseline
pwsh systemone/compare.ps1                                   # every sample, both clients, into systemone/results/
```

| Variable | Default |
|---|---|
| `SYSTEMONE_CLIENT` | `minos` |
| `SYSTEMONE_ENDPOINT` | `http://localhost:9931` (server root, without `/v1`) |
| `SYSTEMONE_MODEL` | `LiquidAI/d1-3B-GGUF:Q4_K_M` |
| `SYSTEMONE_CHAT_ENDPOINT` | `http://localhost:11434/v1` |
| `SYSTEMONE_CHAT_MODEL` | `qwen2.5:7b` |
| `MINOS_IMAGES` | unset. `true` tells Minos the server accepts images; see gap 1. |

What changes from the root samples, besides the client:

- 01: the screenshot call is wrapped in `try`/`catch`, so a client that can't send images doesn't stop the run.
- 02: routes between `qwen2.5:3b` (fast) and `qwen2.5:7b` (deep) instead of reasoning effort, and prints the model.
- 03: stores results in `eval-results/systemone-<client>`.
- 04: the chat model is `qwen2.5:7b` on Ollama.

## Results

Both clients against the same server (llama.cpp serving `LiquidAI/d1-3B-GGUF:Q4_K_M`), captured in
[`results/`](results) with Minos.NET 2.1.4. Probabilities can differ slightly; answers, kinds, routing
and evaluation results are what has to match.

| Sample | Matches | Details |
|---|---|---|
| 01 Support ticket | Yes | Account 98.7%, refund 1.3%, urgency 1.55, 225 input tokens with both. |
| 01 Screenshot | **No** | Baseline: Billing 98.1%. Minos: `MinosDecisionException: Custom does not support images.` See gap 1. |
| 01 Unanswered, typed | Yes | Every question answered; identical answers, kinds and probabilities. |
| 01 Unanswered, untyped | Yes | Identical output, `unanswered: []`. |
| 02 Route | Yes | Capital of Australia: fast, P(deep) 2%. PostgreSQL migration: deep, P(deep) 91%. |
| 03 Evaluate | Yes | All 6 scenarios give the same coherence levels (5, 5, 5, 4, 4, n/a) and refund verdicts (pass, fail, n/a, fail, n/a, n/a). Probabilities match to 0.01. |
| 04 One tool | Yes | `TriageTicket` returns Billing, refund 99.2%, urgency 0.56 (baseline) and 0.58 (Minos). |
| 04 Two tools | Same with both | `qwen2.5:7b` calls `TriageTicket` without the `state` wrapper, so the call fails with `ArgumentException` for both clients. The local chat model causes this, not the decision client. |

The chat replies in 02 and 04 aren't always byte-identical between runs, even with temperature 0 and
a seed; Ollama's output isn't fully deterministic.

llama.cpp answers every question, so the samples never take the Unanswered path against a real server.
To test it, a proxy in front of the server removed the last answer from each response, or set it to
`null`:

| Response | Baseline | Minos |
|---|---|---|
| Answer missing | `UnansweredDecisionAnswer`; the typed call throws `DecisionUnansweredException` for `urgency`. | `MinosDecisionException`: "The response has no answer for 'urgency'." |
| Answer `null` | Same as missing. | `MinosDecisionException`: "Expected a JSON object but found Null." |

## Gaps

Checked against Minos.NET 2.1.4.

1. **Images (open).** The `Custom` provider preset says it doesn't support images, so the adapter
   rejects the screenshot before anything is sent. With `MINOS_IMAGES=true` the request goes through,
   but Minos puts the image in `state` as an `image_url` part, which is how its docs say every System
   One preset sends images. This server reads images from a separate `images` field, as the baseline
   sends them, so it takes the base64 data as text: 14,949 input tokens instead of 405, and the answer
   is Technical (84.5%) instead of Billing (98.1%). Minos would need a way to send System One images
   in the `images` field, or the server would need to accept them in `state`.
2. **Unanswered questions (open).** Minos.NET.SystemOne treats a response that leaves a question
   unanswered as invalid and throws, so the adapter never returns `UnansweredDecisionAnswer`. Callers
   get `MinosDecisionException` instead of `DecisionUnansweredException`, and an untyped response never
   has `Unanswered` entries. The adapter does map a Minos refusal (`DecisionErrorKind.Refused`) to
   Unanswered answers, but this transport doesn't produce one for a missing answer.
3. **Packaging (fixed in 2.1.0).** The adapter ships as `Minos.NET.Extensions.AI.Decisions`, in beta.
   Before 2.1.0 it was unpublished and needed Minos.NET built from source.
4. **Name clash (open, by design).** `Minos` and `Microsoft.Extensions.AI` both define
   `IDecisionClient`, `DecisionRequest` and `DecisionResponse`, so a file can't import both namespaces
   without aliases; Minos's docs say the same. Creating the client only needs `Minos.SystemOne` and
   `Minos.Extensions.AI.Decisions`, so the snippet above and `common/SystemOne.cs` don't import `Minos`.
5. **Native AOT.** The adapter is AOT-compatible, but `DecisionDefinition<T>.Create` in
   `Microsoft.Extensions.AI` needs reflection-based JSON for `T` (or a `JsonSerializerOptions` with
   source-generated metadata). File-based apps default to `PublishAot=true`, so the samples set
   `PublishAot=false`. This affects the baseline the same way.
