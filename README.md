# Decisions in .NET: samples

Small, runnable C# file-based apps that show `IDecisionClient`, the experimental decision API in
[`Microsoft.Extensions.AI`](https://www.nuget.org/packages/Microsoft.Extensions.AI).

A decision model reads an input and answers a fixed set of questions about it. You list every
allowed answer up front: yes or no, one option from a list, or a level on a scale. The model
returns a probability for each answer, so there's nothing to parse and you can see how sure it
is. You describe the questions with a C# record, send any .NET object (and images) as input, and
get your record back, filled in with the model's answers.

> [!NOTE]
> These APIs are experimental (`MEAI001`) and the packages aren't on nuget.org yet. See
> [Packages](#packages). Expect the API to change.

## What you need

- [.NET 11 SDK](https://dotnet.microsoft.com/download/dotnet/11.0)
- For samples 01-04, the [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli). They sign in
  with `DefaultAzureCredential` and Microsoft Entra ID, so there are no keys.
- For samples 01-04, a Microsoft Foundry resource with a decision model deployment. `02-route.cs` and `04-tool.cs`
  also need a chat model deployment; for `02-route.cs` it must support reasoning effort.

### Create the resources with azd

With the [Azure Developer CLI](https://learn.microsoft.com/azure/developer/azure-developer-cli/install-azd),
one command creates everything:

```powershell
az login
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

### Use a resource you already have

Run `az login` with an account that has a role on the resource that can call its deployments,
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
| [`03-evaluate.cs`](03-evaluate.cs) | Use a decision model as the judge in [Microsoft.Extensions.AI.Evaluation](https://learn.microsoft.com/dotnet/ai/evaluation/libraries): a refund policy check and a coherence score, written to an HTML report. |
| [`04-tool.cs`](04-tool.cs) | Turn a decision into a tool with `AsAIFunction`, so a chat model can call it. |
| [`05-jeveration.cs`](05-jeveration.cs) | Local text-to-image: `IImageGenerator` consumes 128 real fixed-schema `IDecisionClient` answers, then decodes them with the original prompt to one PNG. No Azure resource or model server. |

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

> [!NOTE]
> `AddDecisionClient` and the decision middleware ([dotnet/extensions#7999](https://github.com/dotnet/extensions/pull/7999))
> aren't in the `11.0.0-decisions.4` packages these samples use, so this snippet isn't one of the
> samples yet.

## Run decisions locally

LiquidAI's d1 models are small decision models that run on your machine with llama.cpp. See
[luisquintanilla/llama-windows-dotnet](https://github.com/luisquintanilla/llama-windows-dotnet)
for a sample `IDecisionClient` that talks to a local llama.cpp server. To switch, change the line
that creates the client; the rest of the code stays the same.

## Jeveration: decisions that generate an image

> For a shareable walkthrough (model primer, architecture, code tour and a generated image), see
> [docs/jeveration/README.md](docs/jeveration/README.md).

The [official Jeveration release](https://github.com/Carol-lyh/Jeveration) is available.
This sample uses the **community quantized ONNX derivative**, not the unchanged official
weights: [linoyts/Jeveration-int8-ONNX](https://huggingface.co/linoyts/Jeveration-int8-ONNX),
pinned to `687b4fe9993ade3525b54056708406152333bd27`.

```text
05-jeveration.cs (file-based C# sample, in-process)
  IImageGenerator
    -> injected IDecisionClient -> embeddings + eight backbone partitions + head
    <- 128 selected code IDs
    -> CLIP(original prompt) + decoder(selected codes, text guidance)
    <- DataContent(image/png), one 512 x 512 image
```

The eight partitions cover the 32 backbone layers **once**, not eight generation rounds.
All code positions share one seeded random state and are sampled jointly. Decoding also
requires the exact original prompt. There is no refinement loop, Python runtime, custom
native host, Ollama dependency, hosted inference, or extra inference server.

### Run

Use the .NET 11 SDK and the local preview packages described below. Windows x64 CPU is the
verified configuration. ONNX Runtime and the Hugging Face tokenizer binding include prebuilt
native libraries; no C++ compiler, Python, Node, or model server is needed.

```powershell
dotnet run 05-jeveration.cs
```

The sample runs once in-process, logs lifecycle stages and timings, saves the image, and exits.
Configure it with these environment variables:

| Environment variable | Default / behavior |
|---|---|
| `JEVERATION_PROMPT` | Benign fox-in-a-snowy-forest example. Not printed in application logs. |
| `JEVERATION_SEED` | `42`, parsed as an explicit unsigned 32-bit integer. |
| `JEVERATION_DEVICE` | `cpu`; unsupported values fail. |
| `JEVERATION_CACHE` | `%LOCALAPPDATA%\Jeveration\<pinned-revision>` |
| `JEVERATION_OUTPUT` | `%LOCALAPPDATA%\Jeveration\output\jeveration.png`; persists after process exit. |

First startup downloads approximately **6.25 GB (5.82 GiB)** of model/tokenizer assets
sequentially using .NET HTTP streaming. Keep the cache outside Git. Every required graph,
adjacent external-data file, tokenizer, and sampling asset is checked against the pinned
repository's SHA-256 LFS hash or Git blob hash before the cache is marked complete.
An interrupted file remains `.partial`, is never treated as ready, and is retried on the next
run. Startup currently needs internet for public revision metadata even with cached weights.
No Hugging Face token or CLI is required.

### The intentionally fixed decision contract

`JeverationSchema.CreateRequest(prompt)` creates a JSON **string** state and exactly
128 choice questions (`code-000` through `code-127`). Each declares canonical candidates
`"0"` through `"8191"` with opaque descriptions. Candidate objects are shared within a request;
the million-plus references stay local and never become prompt tokens or a transport payload.
There is no enormous enum or generated `DecisionDefinition<T>`.

This is **not** a general-purpose business-decision model. `SupportedKinds = Choice` only
describes the answer kind. The adapter rejects incomplete or altered schemas, binary/score
questions, altered instructions/candidates, extra content, other model IDs, and unknown
options **before inference**. A complete schema can be reordered; answers preserve request
order and position identity. Responses contain actual sampled IDs, **empty probability
lists**, and no fabricated usage or image-quality confidence.

As an alternative to `IImageGenerator.GenerateAsync`, the low-level path is:

```csharp
using IDecisionClient client = new JeverationDecisionClient(runtime.SampleAsync);
DecisionRequest request = JeverationSchema.CreateRequest(prompt);
DecisionResponse decisions = await client.GetDecisionAsync(request, JeverationSchema.Options(42));
long[] codes = JeverationSchema.ExtractCodes(decisions);
byte[] png = await runtime.DecodeAsync(codes, prompt);
```

The image adapter performs this composition internally, using its **injected** decision
client's answers, not a bypass or an image hidden in decision metadata. The runnable sample
observes the returned decision answers without running inference a second time.
One image, 512 x 512, in-memory PNG only: editing, other counts/sizes/formats/response types,
streaming options, raw provider factories, and extra options fail explicitly.

Qwen prompts exceeding 128 body tokens are rejected, not silently truncated. The supplied
chat template is validated. CLIP follows the reference's lowercase/whitespace normalization,
77-token limit retaining EOS, and **zero** padding. The prebuilt Rust tokenizer binding reads
the supplied `tokenizer.json` files; the companion configurations are retained in the cache.
`HuggingFaceTokenizer` exposes that binding as a `Microsoft.ML.Tokenizers.Tokenizer` (special
tokens fixed per instance, UTF-16 offsets into the original text, token limits that never split a
character), so prompt assembly consumes the standard abstraction with unchanged token IDs.
Both token streams were checked against the independent Hugging Face JavaScript tokenizer.

The xoshiro128** stream matches the ONNX JavaScript reference, including mask/code/noise draw
order and fixed Gumbel samples. Seed zero aliases seed one, as in that reference. An equal
numeric seed does **not** promise the same image as PyTorch, other providers, or other hardware.

One shared runtime owns the sessions and is disposed by the application, not by adapters
borrowing it. Generation is serialized; RNG state is request-local. Sessions use one shared
four-thread intra-op pool with spinning disabled, not eight competing thread pools.
Create this runtime before other ONNX Runtime consumers initialize the process-global
environment. Cancellation is checked between stages and signals native `RunOptions.Terminate`;
an executing native kernel is not guaranteed to stop immediately.

### Observed CPU results

On Windows x64, an 8-core/16-logical-processor host, four inference threads, ONNX Runtime
1.31.0, Tokenizers.HuggingFace 3.23.1, the example prompt and seed 42:

| Measurement | Observed |
|---|---|
| Joint sampling | 15.40 seconds |
| CLIP/decoding/PNG | 3.12 seconds |
| App preparation + loading + generation, cached assets | 39.52 seconds |
| Loaded resident working set | 3,618 MiB |
| Peak working set during generation | Approximately 7,820 MiB |
| Output | 128 valid code IDs; independently decodable 512 x 512 PNG, 704,290 bytes |

These are observations, not minimum RAM or speed guarantees. Resident working set is not
total committed/virtual memory. Allow substantial headroom beyond the peak and asset sizes,
especially on a shared host; check free memory/disk before starting. CPU figures are unrelated
to the authors' H200 benchmarks.

The published JS CPU reference (onnxruntime-node 1.31.1) produced **128/128 identical codes**,
identical float32 random-state/Gumbel tensors, and identical decoded 8-bit RGB pixels for this
fixture. That is one fixture, not benchmark reproduction or cross-platform determinism.

### Validation and optional CUDA configuration

```powershell
dotnet test test\Jeveration.Decisions.Tests
dotnet run --project tools\Jeveration.Probe
```

The focused tests cover contract rejection/reordering, injected answer-to-decoder composition,
invalid answers, cancellation/error propagation, tokenizer boundaries/fixtures, random draws,
finite sampling, RGB conversion, and revision rejection. Tokenizer fixture tests skip explicitly
if the pinned cache has not been prepared. The opt-in probe loads every actual graph, performs
CPU sampling/decoding, and exercises native cancellation and subsequent runtime reuse.

`tools\Jeveration.Probe`, `tools\Jeveration.PyTorchCompare` and `tools\Jeveration.Benchmarks` are
**maintainer-only, opt-in** reproducibility tools. Normal use of the sample needs none of them.

For an independent numerical comparison, copy `tools\Jeveration.Probe\reference` to an external
scratch directory, run `npm install` there, then `node verify.mjs <external-fixture-directory>`.
Pass that fixture directory as the sole argument after `--` to `dotnet run --project
tools\Jeveration.Probe`. It requires exact code agreement and tolerates at most `1e-6` random
tensor error and one RGB level. Node is **maintainer-only reference tooling**, not a runtime
prerequisite for the sample. The reference source revision and hash are pinned.

A second, optional functional comparison targets the **official PyTorch implementation**
(Carol-lyh/Jeveration `cf74be36`, official weights `48c66dce`, CPU float32).
`tools\Jeveration.PyTorchCompare\reference\pytorch_reference.py capture` runs the unmodified
`JeverationPipeline.text_to_image` from an external Python environment and records its actual random
state, logits, multinomial codes and image. `dotnet run --project tools\Jeveration.PyTorchCompare --
<external-fixture-directory>` then feeds that frozen state into the C# ONNX graphs. It reports the
following, without pass/fail tuning:

- Logits error.
- Top-1 agreement.
- Agreement under one shared Gumbel tensor.
- C# decoding of PyTorch's codes (PSNR).
- A normal seeded C# run.

`compose` draws a side-by-side sheet. Python is maintainer-only tooling: it is **not** required
to run the sample, its tests, or the library, and the sample never invokes it.

On four benign prompts, tokens and the codebook/mask assets matched exactly. Top-1 agreement was
119–124 of 128 codes, and shared-noise agreement was 118–127 of 128. The differences come from
int8/fp16 quantization of the ONNX export: maximum logit difference was about 1.15 and mean about 0.06–0.14.
Decoding PyTorch's codes in C# reached 62.5–64.1 dB PSNR, with a maximum difference of 3 RGB levels.

**The same seed does not give the same image in C# and PyTorch.** PyTorch draws with its CPU
generator and samples codes with `torch.multinomial`. The sample uses the WebGPU reference's
xoshiro128\*\* stream with Gumbel-max. Seeded runs share only 2–13 of 128 codes: different but
equally valid samples of the same prompt.

### Benchmarks

```powershell
dotnet run -c Release --project tools\Jeveration.Benchmarks -- --filter "*"
```

The BenchmarkDotNet tool measures the sampler, PNG encoding, inter-graph managed copies, the
tokenizer wrapper and, when the pinned cache exists, end-to-end sampling and decoding (one warmup
and three measured runs, since each generation is long and uses several GB). Without the cache,
the asset-dependent benchmarks are skipped. Results depend on the machine; these came from the
same 8-core CPU host as above (.NET 10, Release, `MemoryDiagnoser`):

| Benchmark | Mean | Allocated |
|---|---:|---:|
| End-to-end joint sampling (128 codes) | 13.70 s | 23.4 MB |
| End-to-end CLIP + decoder + PNG | 3.06 s | 9.0 MB |
| PNG encode, 512 x 512 | 44.3 ms | 6.9 MB |
| Managed copies between graphs, upper bound per generation | 5.0 ms | 21.4 MB |
| Joint sampler, scalar (shipped) | 1.70 ms | 1 KB |
| Joint sampler, `TensorPrimitives` candidate | 1.49–1.58 ms | 129 KB |
| Qwen prompt, direct binding vs `HuggingFaceTokenizer` | 35.9 µs vs 38.2 µs | 1.2 KB vs 1.3 KB |
| CLIP prompt, direct binding vs `HuggingFaceTokenizer` | 60.5 µs vs 61.9 µs | 1.4 KB vs 1.5 KB |

Inference dominates. Three candidate optimizations were measured and **not adopted** because
none would change a generation by even 0.1%:

- A `TensorPrimitives` sampler. It was exact only after a -0/+0 tie fix.
- Removing inter-graph copies with `OrtValue`/IOBinding.
- Vectorizing PNG quantization.

The tokenizer wrapper is kept for the standard abstraction, not speed; its overhead is microseconds.

**CUDA is an unverified, strict opt-in experiment, not a claimed GPU-supported model path.**
The project selects exactly one native package: CPU `Microsoft.ML.OnnxRuntime` by default, or
`Microsoft.ML.OnnxRuntime.Gpu.Windows` 1.31.0 when the MSBuild property `UseCuda=true`.
Never add both native packages to a consuming app. Set `JEVERATION_DEVICE=cuda` only with that
build and the matching NVIDIA driver/CUDA/cuDNN dependencies from the
[ONNX Runtime compatibility requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).
Current default GPU builds use the CUDA 13 family and cuDNN 9, not arbitrary installed CUDA.

```powershell
$env:JEVERATION_DEVICE = "cuda"
dotnet run 05-jeveration.cs -p:UseCuda=true
```

Missing CUDA registration/dependencies fail; CPU fallback is disabled for requested CUDA.
Session construction therefore also rejects graphs whose placement requires CPU operators.
CUDA operator compatibility, placement, memory, and output parity have **not** been validated.
To return to CPU, remove `UseCuda`/`JEVERATION_DEVICE` overrides and restore/rebuild normally.

No private prompts or raw environment/diagnostic exports belong in published evidence.
Application logs omit prompt text and model-cache/output paths.
See [third-party notices](THIRD-PARTY-NOTICES.txt) and the bundled
[Apache-2.0 license](licenses/Apache-2.0.txt); downloaded models and dependencies retain their
own licenses. Do not redistribute weights without the upstream licenses and notices.

## Packages

Package versions for all samples are in [`Directory.Packages.props`](Directory.Packages.props),
so the `#:package` directives in the samples don't repeat them.

The decision APIs aren't on nuget.org yet. Until preview packages ship:

1. Pack `Microsoft.Extensions.AI`, `Microsoft.Extensions.AI.Abstractions`, and
   `Microsoft.Extensions.AI.OpenAI` from [dotnet/extensions](https://github.com/dotnet/extensions)
   with the decision changes.
2. Copy the three `.nupkg` files into [`local-feed/`](local-feed/).
3. Set `DecisionsVersion` in `Directory.Packages.props` to their version.

[`NuGet.config`](NuGet.config) restores those three packages from `local-feed/` and everything
else from nuget.org. When the previews publish, we'll update the versions here and remove the
local feed.

## The APIs

- `IDecisionClient` and the decision request and response types are in
  `Microsoft.Extensions.AI.Abstractions` ([dotnet/extensions#7795](https://github.com/dotnet/extensions/pull/7795)).
- `DecisionDefinition<T>`, the typed `GetDecisionAsync`, and `AsAIFunction` are in
  `Microsoft.Extensions.AI` ([dotnet/extensions#7796](https://github.com/dotnet/extensions/pull/7796)).
- The OpenAI and Azure OpenAI provider is in `Microsoft.Extensions.AI.OpenAI`
  ([dotnet/extensions#7957](https://github.com/dotnet/extensions/pull/7957)).

Tell us what you'd use decisions for, and where the API gets in your way, in
[dotnet/extensions](https://github.com/dotnet/extensions/issues).

## License

[MIT](LICENSE)
