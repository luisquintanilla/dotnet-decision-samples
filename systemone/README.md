# System One samples over Minos.NET

The four samples in the repository root, run against a local System One server (a LiquidAI d1
model served by llama.cpp) instead of OpenAI Decisions. Each one can use either of two
`IDecisionClient` implementations, so you can check that they give the same results:

| `SYSTEMONE_CLIENT` | Client |
|---|---|
| `minos` (default) | [Minos.NET.SystemOne](https://www.nuget.org/packages/Minos.NET.SystemOne) 2.0.0's `SystemOneDecisionClient`, adapted to `Microsoft.Extensions.AI.IDecisionClient` by `Minos.NET.Extensions.AI.Decisions` from [MarcelRoozekrans/Minos.NET#416](https://github.com/MarcelRoozekrans/Minos.NET/pull/416). |
| `llama` | `LlamaDecisionClient` from [luisquintanilla/llama-windows-dotnet](https://github.com/luisquintanilla/llama-windows-dotnet), the baseline. |

Only the line that creates the decision client differs from the root samples. It's in
[`common/SystemOne.cs`](common/SystemOne.cs).

## Where the Minos bridge comes from

No published package contains the bridge yet. Minos.NET 2.0.0 (2026-11-25) predates #416, the
bridge project is `IsPackable=false`, and it uses Minos.NET internals through an
`InternalsVisibleTo` that was added after 2.0.0. So this folder builds it from source:

- [`external/Minos.NET`](../external) is a git submodule pinned to `397bdff`, the commit that merged #416.
- [`MinosDecisions/MinosDecisions.csproj`](MinosDecisions/MinosDecisions.csproj) compiles the bridge's
  sources from the submodule and references the submodule's `Minos.NET` project. Upstream compiles the
  bridge against a locally built `Microsoft.Extensions.AI.Abstractions.dll` (dotnet/extensions
  `8cd9df35`). Its `Microsoft.Extensions.AI.Abstractions` sources are identical to the 11.1.0 release,
  so this project uses the 11.1.0 package instead, and the bridge compiles unchanged.
- `Minos.NET.SystemOne` 2.0.0 comes from NuGet. Its `Minos.NET` dependency resolves to the submodule
  project.

When a Minos.NET release includes the bridge, the submodule and the project can be replaced with
package references.

## Run them

You need:

- The submodule: `git submodule update --init`.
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
[`results/`](results). Probabilities can differ slightly; answers, kinds, routing and evaluation
results are what has to match.

| Sample | Matches | Details |
|---|---|---|
| 01 Support ticket | Yes | Account 98.7%, refund 1.3%, urgency 1.55, 225 input tokens with both. |
| 01 Screenshot | **No** | Baseline: Billing 98.2%. Minos: `MinosDecisionException: Custom does not support images.` See gap 1. |
| 01 Unanswered, typed | Yes | Every question answered; same answers and kinds. Probe probabilities differ by up to 0.4 points (Probe1 53.1% vs 53.5%). |
| 01 Unanswered, untyped | Yes | Identical output, `unanswered: []`. |
| 02 Route | Yes | Capital of Australia: fast, P(deep) 2%. PostgreSQL migration: deep, P(deep) 91%. |
| 03 Evaluate | Yes | All 6 scenarios give the same coherence levels (5, 5, 5, 4, 4, n/a) and refund verdicts (pass, fail, n/a, fail, n/a, n/a). Probabilities match to 0.01. |
| 04 One tool | Yes | `TriageTicket` returns Billing, refund 99.2%, urgency 0.56 (baseline) and 0.58 (Minos). |
| 04 Two tools | Same with both | `qwen2.5:7b` calls `TriageTicket` without the `state` wrapper, so the call fails with `ArgumentException` for both clients. The local chat model causes this, not the decision client. |

The chat replies in 02 and 04 aren't byte-identical between runs, even with temperature 0 and a seed;
Ollama's output isn't fully deterministic.

llama.cpp answers every question, so the samples never take the Unanswered path against a real server.
To test it, a proxy in front of the server removed the last answer from each response, or set it to
`null`:

| Response | Baseline | Minos |
|---|---|---|
| Answer missing | `UnansweredDecisionAnswer`; the typed call throws `DecisionUnansweredException` for `urgency`. | `MinosDecisionException`: "The response has no answer for 'urgency'." |
| Answer `null` | Same as missing. | `MinosDecisionException`: "Expected a JSON object but found Null." |

## Gaps

1. **Images.** The `Custom` provider preset says it doesn't support images, so the bridge rejects
   the screenshot before anything is sent. With `MINOS_IMAGES=true` the request goes through, but Minos
   puts the image in `state` as an inline content part. This server reads images from a separate
   `images` field, as the baseline sends them, so it takes the base64 data as text: 14,949 input tokens
   instead of 405, and the answer is Technical (84.2%) instead of Billing (98.2%). Minos would need
   a way to send System One images in the `images` field, or the server would need to accept them in
   `state`.
2. **Unanswered questions.** Minos.NET.SystemOne treats a response that leaves a question unanswered
   as invalid and throws, so the bridge never returns `UnansweredDecisionAnswer`. Callers get
   `MinosDecisionException` instead of `DecisionUnansweredException`, and an untyped response never
   has `Unanswered` entries. The bridge does map a Minos refusal (`DecisionErrorKind.Refused`) to
   Unanswered answers, but this transport doesn't produce one for a missing answer.
3. **Packaging.** The bridge isn't on NuGet and needs Minos.NET built from source (see above).
4. **Name clash.** `Minos` and `Microsoft.Extensions.AI` both define `IDecisionClient`,
   `DecisionRequest` and `DecisionResponse`, so a file can't import both namespaces. `common/SystemOne.cs`
   imports `Minos.SystemOne` and `Minos.Extensions.AI.Decisions`, not `Minos`.
5. **Small probability differences.** The two clients write slightly different requests, and some
   probabilities differ by under half a point. No answer changed.
