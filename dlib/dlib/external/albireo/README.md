# Albireo

Albireo runs language models on the computer where it is installed. It is a Windows 11
program built on dlib and Dlib-Transformer-extensions: an inference engine for quantized GGUF
models, a Windows service that serves it on a local HTTPS address with an interface compatible
with the OpenAI one, a web application served by that service, an icon in the notification area
to manage it, and an installer. The conversations, the documents and the models stay on the
machine, and nothing asks for an account.

![A question about a chart in the web application of Albireo, answered by the model that comes with it](docs/images/chat.png)

Its name is that of a double star of the constellation Cygnus, one gold and one blue, which its
icon draws. This version is the Community Edition: the installer, the About windows of the icon
and of the web application, the description of the interface and the list of the programs of
Windows name it "Albireo Community Edition". They carry the copyright of Cydral Technology,
France, with its website, https://www.cydral-technology.eu, where the versions are published, and
the address to write to, contact@cydral-technology.eu; they name no author and no publisher.

The website presents the program on
[its product page](https://cydral-technology.eu/en/products/albireo/), with a
[product sheet](https://cydral-technology.eu/files/docs/albireo-product-sheet-en.pdf) in PDF and
the models of the catalog with their official sources, and offers the installers of the current
version on its [downloads page](https://cydral-technology.eu/en/downloads/).

## Contents

- [What it does](#what-it-does)
- [Screenshots](#screenshots)
- [How it is built](#how-it-is-built)
- [Source tree](#source-tree)
- [Building on Windows](#building-on-windows)
- [Building on Linux](#building-on-linux)
- [Tests](#tests)
- [Installation](#installation)
- [Settings](#settings)
- [Interfaces](#interfaces)
- [Web access](#web-access)
- [Relay to an external engine](#relay-to-an-external-engine)
- [Models](#models)
- [Models that come with Albireo](#models-that-come-with-albireo)
- [Computers without network](#computers-without-network)
- [Publishing a version](#publishing-a-version)
- [Security](#security)
- [Data folders](#data-folders)

## What it does

- **Chat** in the web application, with the discussions kept in the browser (IndexedDB), an
  incognito mode that keeps them in memory only, a search over the discussions, and the reasoning
  of the models that reason shown while they think, then folded once the answer starts. Each
  question and each answer keeps its time, shown beside its buttons ("3 hours ago" during a day,
  then the short date with its hours and minutes); a past question can be asked again at the end
  of the discussion, and a question edited restarts the discussion from it, what followed it
  deleted. The buttons of an answer act once the answer is written, a regenerated answer
  included, and the Stop button pulses while it is prepared and written. An answer goes on while
  another discussion is shown or a new one starts; the side panel marks its discussion with a
  blinking dot, which turns blue once the answer is written and stays until the discussion is
  opened, and an incognito discussion stops its answer when it is left. While the user scrolls a
  discussion longer than the window, two buttons over its bottom right corner go at once to its
  start and to its end. The model that comes with Albireo names each discussion in
  the language of its first question, the first words standing for the title until it arrives,
  and keeps a memory of the user, written in the language of the interface whatever the language
  of the discussions. The application asks the browser to keep its database, and its settings
  show whether the browser does and the room used, with the advice of a regular export otherwise.
  It keeps a second copy of the discussions, of the projects, of the settings and of the images
  outside of that database, and a banner tells when the browser closed, deleted or does not open
  the database, with the actions that save the discussions of the open tab again or restore the
  copy. Every ten days without an export, another banner reminds the user to export them to a
  file.
- **Documents** attached to a message or to a project: Word, Excel, PowerPoint, OpenDocument,
  PDF, RTF, HTML, text, CSV, Markdown and source code. The browser extracts the text of every page
  of a document, of every sheet of a workbook in the order of its tabs, and of every slide of a
  presentation in the order of the show. Each file appears as a thumbnail with its format, which
  can be removed before sending, and the edition of a question keeps, removes or adds its files.
  The name of a document, attached to a question or in the knowledge of a project, opens the text
  read from it, as the model receives it: its first 300 words, the count of the others, its format,
  its size, its words, and the pages of a PDF with those that hold no readable text.
- **Images** given to the models that read them: a question carries PNG or JPEG images (the
  browser converts the other formats it shows), attached, pasted or dropped, shown as thumbnails
  that open whole in a viewer, ten at most in the context of a discussion, the images of the
  exchanges that a compression summarized leaving the context with them. The knowledge of a project
  holds 100 items at most, documents and images together, of which ten images, which the model that
  comes with Albireo describes in the background; their descriptions are searched with its
  documents, and a question that finds one receives the image, four at most.
  A model that reads text only receives the names of the images.
- **Reading aloud**: each answer has a button that reads it aloud, in English, French, German,
  Italian or Spanish as its words show, with the speech synthesis that comes with Albireo, which
  needs no network and no voice of Windows (see [Service](#service)).
- **Projects**: discussions grouped with instructions and documents that form their shared
  context, read whole when they fit, searched otherwise by meaning and by words, the search and
  its index running in the browser (see [Documents and context](#documents-and-context)).
- **Three functions**, general, code and security, each served by a language model of the
  catalog, chosen in the Models window or by the service when a model arrives, and an embedding
  model for the search in documents, which the service installs in every case.
- **Models that come with Albireo**: the complete installer carries Qwen3-VL-4B-Instruct-albireo,
  which reads images and text, answers directly and serves the three functions as soon as Albireo
  is installed, and Qwen3-Embedding-0.6B-albireo for the search, both retrieved and checked by the
  build (see
  [Models that come with Albireo](#models-that-come-with-albireo)).
- **Agent mode**: the model calls tools that run in the page (calculator, JavaScript in a
  sandboxed frame, outline, reading and search of the documents, search of the other
  discussions, date, files to download), up to 100 steps per answer, the context fitted before
  each step. Small models go round in circles when the results lack what they look for, so some
  calls are not run: a call that repeats an earlier call of the answer whose result the model
  still reads whole (a failed call runs once more, and a call written twice in a step once), a
  search whose words are those of two earlier searches with words added or taken away (common
  words, elisions and placeholders such as `CVE-2026-XXXX` aside) and a search beyond eight of a
  tool; a search that changes a word, as the same question about another city, another year or
  another vitamin, runs. The result of a call not run asks the model to answer with the results
  it has and to take its identifiers, names and dates from them, as a small model otherwise
  invents some. A search beyond eight, a second call not run or the last step stops the tools:
  the next step keeps them, so that the engine reuses the prompt it has read, but runs none of
  its calls, and a last step without tools follows when the model only calls them. The help next
  to its button describes the tools; each step of an answer shows its tool, its arguments, its
  result, its state and its duration. The calculator reads the percentages ("17,5 % de 2 340"),
  the decimal commas and the thousands written with spaces.
- **Web access**: the Web button of the composer, off in each new discussion as the deep
  reasoning and the agent are, gives the model a search of Wikipedia and the reading of the pages and PDF files of public addresses, which the
  service fetches; the model reads only the addresses that the discussion holds (see
  [Web access](#web-access)).
- **Several conversations at once**: the requests of every client are computed together, one
  forward pass serving the next token of each, and the keys and values of a finished request stay
  cached so that the next turn of a conversation starts where the previous one ended; once an
  answer ends, the engine reads its history in the background as the next question renders it,
  without the reasoning of the earlier turns, so that the next question computes its own tokens
  only.
- **An interface for other programs**: `/v1/chat/completions`, `/v1/completions`,
  `/v1/embeddings`, `/v1/audio/speech` and `/v1/models` follow the OpenAI interface, streaming
  and images included, with its documentation as a Swagger page at `/docs/`.
- **Engines for each kind of processor**: portable, AVX2, AVX-VNNI, Intel NPU and integrated
  GPU through OpenVINO, NVIDIA GPU through CUDA, behind a single C interface. The automatic choice
  runs the accelerator of the computer, the processor computing what its device does not take, and
  the Accelerator menu of the icon chooses it, the processor alone, or a device by its name, and
  measures the engines on the machine.
- **Models from a signed catalog**, downloaded in parallel parts from their official addresses
  on the Hugging Face hub, and from nowhere else, checked against their hashes, or imported from a
  disk or a memory card.
- **Updates** announced by a signed feed on the website of Cydral Technology, their installers
  published beside it, downloaded in the background and installed when the service restarts.
- **An offline mode** for the computers without network: the service opens no connection, and
  the catalog, the models and the updates come from an offline bundle brought on a disk.
- **Five languages** in every window: English, French, German, Italian and Spanish, the language
  of Windows by default.

## Screenshots

The web application served by the service, the windows of the icon and the installer, in version
1.0.25, with the model Qwen3-VL-4B-Instruct-albireo on a processor of two cores.

| | |
|---|---|
| ![The page of a project](docs/images/project.png) | ![A discussion of the project](docs/images/project-chat.png) |
| A project: its instructions, its documents and its images with their descriptions | A discussion of the project, which cites the policy and the scan given as an image |
| ![Code in the dark theme](docs/images/code-dark.png) | ![The memory of the discussions](docs/images/memory.png) |
| Code, in the dark theme | The memory of the discussions, written in the background |
| ![The Models window](docs/images/models.png) | ![The About tab](docs/images/about.png) |
| The Models window of the icon | Version, engine, processor and use of the service |
| ![The installer](docs/images/setup.png) | ![The documentation of the interface](docs/images/api.png) |
| The installer | The documentation of the interface, at `/docs/` |

## How it is built

### Engines

An engine is a library (`engines\albireo-engine-<variant>.dll`) that exports the functions of
[`common/engine_api.h`](common/engine_api.h): describe, create, load and unload a model, submit a
request whose tokens come back as events, cancel it, and answer queries (statistics, tokens,
models). Every variant is built from the same sources:

| Variant       | Products with the weights                                             | Built with                   |
|---------------|-----------------------------------------------------------------------|------------------------------|
| `cpu`         | quantized kernels, every x86-64 processor                             | the main build tree          |
| `cpu-avx2`    | quantized kernels, AVX2, FMA and F16C (Intel Haswell, AMD Zen and later) | the main build tree       |
| `cpu-avxvnni` | `cpu-avx2` with the dot products of AVX-VNNI (Intel Core from Alder Lake on, Intel Xeon from Sapphire Rapids on, AMD Zen 5) | the main build tree |
| `openvino`    | NPU and integrated GPU of Intel processors, kernels of `cpu-avx2`     | `ALBIREO_ENGINE_OPENVINO=ON` |
| `openvino-avxvnni` | `openvino` with the kernels of `cpu-avxvnni`                     | `ALBIREO_ENGINE_OPENVINO=ON` |
| `cuda`        | NVIDIA graphics processors, AVX2 kernels                              | `ALBIREO_ENGINE_CUDA=ON`     |

A processor with AVX-512 and without AVX-VNNI (Intel Core Ice Lake, Tiger Lake and Rocket Lake,
Intel Xeon of Cascade Lake and Ice Lake, AMD Zen 4) runs `cpu-avx2`.

The half precision conversions of F16C belong to `cpu-avx2`: every processor with AVX2 has them,
and the scales of the keys and values of the attention, and these keys and values themselves when
the settings keep them in half precision, go through them. The variants
differ in their quantized kernels only ([`engine/qkernels.cpp`](engine/qkernels.cpp)), compiled for
the instructions of each variant (`/arch:AVX2` and the macro `ALBIREO_AVX_VNNI` with Visual Studio;
`-mavxvnni` with GCC and Clang) while the rest of the library stays at AVX2: the description of a
library runs on any processor with AVX2 and reports the instructions the processor lacks, so that the
service passes to the next variant. VNNI adds up four products of bytes, or two products of 16-bit
integers, in one instruction (`vpdpbusd`, `vpdpwssd`): the kernels of Q4_0 and Q8_0 take the offsets
of their weights from the sums of the activations, and those of Q4_K, Q5_K and Q6_K apply their
scales with `vpdpwssd`. The AVX-VNNI intrinsics need Visual Studio 2022 (GCC 11, Clang 12); an older
compiler builds the other variants.

Every file of an engine other than `cpu` is compiled for AVX2, FMA and F16C, the files of dlib
included: the device engines (`cuda`, `openvino`) link the tensor tools of dlib, and the build
turns the option `USE_AVX2_INSTRUCTIONS` of dlib on in every tree that builds one, where it prints
"Enabling AVX2 instructions". Until version 1.0.27 these trees compiled dlib for the instructions
of every x86-64 processor, SSE2, while the files of the engines were already compiled for AVX2.
The tree of the programs compiles none of the files of dlib that compute, and `cpu`, the service,
the tray and the installer stay at the instructions of every x86-64 processor.

The products the NPU or the graphics processor does not take, and every product the routing of
dlib leaves to the processor, run on the quantized kernels of the engine. The OpenVINO engine is
therefore built once per family of kernels, so that a processor with AVX-VNNI keeps its kernels
when the NPU or the GPU serves the models. The service describes the OpenVINO engine of the
richest family the processor runs and offers its devices (`openvino:npu`, `openvino:gpu`,
`openvino:both`); the setting `"engine": "openvino"` names that engine. A library whose kernels
need instructions the processor lacks is reported as such without being loaded, since the runtime
of a device takes seconds to start.

The OpenVINO engines can also compute a whole model as one graph of OpenVINO
([`engine/ov_graph.h`](engine/ov_graph.h)), on the processor (`openvino:cpu`, accelerator `cpu`, the
plugin of the processor of OpenVINO being installed beside the engines) or on the graphics processor
of Intel (`openvino:gpu`, `openvino:both`), rather than send the products of the processor runtime
one by one to the device, when the setting `graph` asks for it. It is `off` by default; `auto` takes
the graph for each model it computes, the processor runtime keeping the mixtures of experts and the
models whose graph cannot be compiled, and offers the choice `openvino:cpu`; `on` requires it, and
leaves out the choices `openvino:npu` and `openvino:both`, the NPU computing no graph. The settings
written before version 1.0.21 with `auto`, the default of their version, read `off`, unless their
accelerator is `cpu`, the graph on the processor chosen in the Accelerator menu; with `off`, the
accelerator `cpu` gives the models to the processor engine. The NPU alone keeps the products, its
compiler taking graphs of fixed shapes. The graph holds the normalizations, the products, the rotary
positions, the attention and the feed-forward blocks of every layer, and the logits of the rows a
pass asks for; the host computes the embeddings of the tokens and the cosines and sines of their
positions, whatever the frequency adjustments and the multimodal positions of the model (Qwen3-VL
and its DeepStack slices included). The keys and values of each sequence live in the variables of an
inference request of its own, which the plugin of the processor fuses with the attention of each
layer, the graph giving it the index of the beams before the cache of each layer, the identity for
the single sequence of a request. The graphs that take the causal mask as an input, those of the
graphics processor, read their cache directly: the plugin of the graphics processor turns that index
into a table of beams of its own, which `query_state()` does not list, so that `set_state()` could
not give it to a request that takes the positions of another one, and the copies of the sequences
failed. A sequence cut or copied reads its variables and writes the part kept back, so that the
drafts of the answers are off with the graph, and its passes take 2048 tokens, the plugin attending
one token at a time to a pass that follows another. Answers written together run one inference each,
each reading all the weights, where the processor runtime computes their tokens in one pass that
reads the weights once. The weights become constants the plugins multiply in their compact form:
Q4_0, Q8_0 and Q5_0 keep their exact values in 4-bit or 8-bit integers by groups of 32 with a scale
in half precision; Q4_K and Q4_1 keep their 4-bit values and their minimums, the values and their
scales forming one product and the minimums a second one, small, over the sums of the inputs by
groups of 32 (the minimums of Q4_K as their 6-bit integers by blocks of 8 groups, which keeps those
sums in single precision), Q4_1 exactly and Q4_K with the scale of each group, the product of the
scale of its block and of its 6-bit integer, rounded to half precision, a relative error below
2^-11; Q5_K, Q6_K, Q5_1, Q2_K, Q3_K and IQ4_NL are rounded again to 8-bit integers by groups of 32,
which adds to their own rounding an error of about a quarter of it for Q6_K, an eighth for Q5_K and
Q5_1, and less for the formats of fewer bits. The products of Q, K and V, and those of the gate and
up projections, run as one product when their matrices share a format. Once built, the graph is
written to `engine-cache\graphs` and read back by the reader of graph files of OpenVINO,
`openvino_ir_frontend`, installed beside the engines, with its weights mapped from their file, which
the system can drop once the plugin has copied them into its own layout; the file goes when the
model leaves, at once on Linux, or when the graph fails. A folder that cannot take a graph, or a
runtime without that reader, fails before the weights are converted, as does a graphics processor
OpenVINO does not find, and leaves the model to the processor runtime rather than hold its weights
twice. The keys and values stay in half precision unless `kv_type` is `q8` on the processor: the
8-bit format of its plugin, by position and head, departs from the logits of the processor runtime
ten times more than the groups of 32 values of the processor runtime. On the graphics processor they
stay in half precision: its plugin keeps them in 8 bits by default on the graphics processors
without systolic arrays, and then refuses to read and write the states of the cache, which the cuts
and the copies of the sequences use. The plugin of the processor grows the buffers of the cache of a
sequence to twice its positions when a pass fills them, and keeps the tensor of a state it is given:
the budget of the keys and values and the guard of the memory count these buffers, the old ones
beside the new ones while the plugin copies them, the context a memory allows counts two of their
positions for each position (`kv_bytes_per_token`), and on the processor, with the versions of
OpenVINO from 2025.0 to 2026.4, whose plugin copies a state at once, the positions a cut or a copy
keeps reach the plugin through a buffer the runtime frees once they are written.

The tables below compare the graph with the processor runtime and its kernels of AVX-VNNI
(`tests/test_ov_graph.cpp`: a prompt of 512 tokens read by two passes of 256, the second following
the first, then 32 steps), in tokens per second, the graph first. On a Core Ultra 9 275HX (8
performance and 16 efficient cores, AVX2 and AVX-VNNI, Windows, OpenVINO 2026.4.1), with Qwen3-VL 4B
Q4_K_M, the graph reads the first pass of a prompt faster, but the passes that follow another one,
which each turn of a conversation reads after its history, at about half the speed of the processor
runtime, and writes the answers more slowly as the threads grow:

| Threads | First pass    | Later passes  | Steps         |
|---------|---------------|---------------|---------------|
| 24      | 260.1 / 216.0 | 111.6 / 198.3 | 13.45 / 19.48 |
| 8       | 190.8 / 137.7 | 62.0 / 126.0  | 12.60 / 15.25 |
| 4       | 120.7 / 84.3  | 40.5 / 77.9   | 9.51 / 10.87  |
| 2       | 52.1 / 45.4   | 19.6 / 41.2   | 6.65 / 6.70   |

The engine takes every physical core by default (`threads`), the efficient cores with the
performance cores: on that processor, the processor runtime reads and writes faster on its 24 cores
than on 8 threads at each stage of the table (19.48 tokens per second against 15.25 for the steps).
A processor whose efficient cores are slower may write faster on its performance cores alone, which
`threads` sets and `bench_runtime model.gguf --threads 8,24` measures.

Windows infers the quality of service of a thread that asks for none. Its documentation gives the
threads of a background service the level it names Utility, which on battery takes the most
efficient processor frequency and the efficient cores; a program whose window is hidden gets the
same treatment, and one whose window is visible out of focus a level between that one and the high
one. The service therefore asks for the high quality of service for its process when it starts
(`SetProcessInformation()`, a line of its log tells it), and the worker threads of the engines ask
for it themselves in any program that loads them (`SetThreadInformation()`), as `bench_runtime`
does for its process. The environment variable `ALBIREO_THREAD_QOS=system` leaves the choice to
Windows, to measure what it changes or to favour the battery.

On 24 threads of that machine, Qwen3 0.6B Q4_K_M read its first pass at 1172 to 1290 tokens per
second with the graph against 1304 to 1354, its later passes at 317 to 428 against 1063 to 1088, and
wrote at 38.9 to 43.3 against 80.6 to 87.7; three answers of Qwen3-VL 4B written at once came at
4.81 tokens per second each with the graph and at 15.39 with the processor runtime. The plugin
holds the weights in its own layout: the process committed 3.7 GB more with the graph of Qwen3-VL
4B, of 2.7 GB of weights, where the processor runtime reads them from the mapping of their file, and
the graph took 9 to 16 seconds to build at each load. On the graphics processor of that machine,
Qwen3 0.6B read its passes faster with the graph (1614 and 1408 against 1376 and 1075) and wrote at
less than half the speed of the processor runtime (36.4 against 81.6).

The plugin of the graphics processors rounds the inputs in half precision of its products to 8 bits
(dynamic quantization) unless a graph sets `dynamic_quantization_group_size` to 0, by default on the
Core Ultra processors since OpenVINO 2024.5. In its version 2026.4.1, the graphics processors with
systolic arrays (XMX) get one scale per token, from a pass of the plugin that quantizes the inputs
of the products of compressed weights whose width is a multiple of 32, in the passes of more than 64
tokens, with groups of 128 values for 8-bit weights from Xe2 on. The others get one scale per group
of 32 values, from the kernel of the 4-bit products of an integrated graphics processor, which
quantizes its inputs in the passes of more than 240 tokens, the steps and the shorter passes keeping
theirs (`execution_config.cpp`, `transformations_pipeline.cpp`,
`fully_connected_kernel_bf_tiled.cpp`). On the graphics processor of that machine, Qwen3-VL 4B
departed from the processor runtime at the last token of the first pass of 256 tokens of the test,
where the processor runtime gave its most probable token at 0.999 and the graph another at 0.756,
while its steps agreed, as did every row in single precision.

A replay of that pass with numpy, the sums of that kernel in half precision as the plugin computes
them, measures it against single precision. With the quantization by groups of 32 values, the hidden
state of the median row after the last layer leaves its value by 2.6% of its norm and that of the
last row by 11% to 25%, over four runs whose embeddings a relative noise of 1e-4 separates; three of
them keep the prediction of that row within a divergence of 0.006 and one gives another token
(divergence 1.1). Without the quantization, the same four runs leave these values by 1.3% and by 6%
to 13%, and keep that prediction within 0.002. With one scale per token for the inputs of every
product, replayed in single precision, half of the rows leave their value by a quarter of their norm
and more, and that row takes another token (divergence above 10). The graph multiplies the unsigned
4-bit values of Q4_K and adds the product of the negated minimums with the sums of the inputs; the
first is about twice the whole product (median over the products of that model), and the rounding of
its inputs is not cancelled by the second. The graph sets `dynamic_quantization_group_size` to 0 on
these devices, and `test_ov_graph` leaves the plugin its default with `-dq`, to measure what it
changes.

The measures of version 1.0.20 came from a Xeon whose AVX-512, AVX512-FP16 and AMX the plugin of
OpenVINO used, the processor runtime keeping to AVX2 and AVX-VNNI: on two of its cores, Qwen3-VL 4B
Thinking Q4_K_M read its first pass at 51.2 tokens per second with the graph against 26.7, its later
passes at 41.4 against 25.3, and wrote at 4.02 against 4.19. With OpenVINO limited there to AVX2 and
AVX-VNNI (`ONEDNN_MAX_CPU_ISA=AVX2_VNNI`), on two cores:

| Model                       | First pass    | Later passes  | Steps         |
|-----------------------------|---------------|---------------|---------------|
| Qwen3 0.6B Q4_K_M           | 227.9 / 200.4 | 158.7 / 175.1 | 20.27 / 21.68 |
| Qwen3-VL 2B Q4_K_M          | 86.1 / 62.5   | 74.6 / 58.7   | 8.02 / 8.40   |
| Qwen3-VL 4B Thinking Q4_K_M | 32.3 / 25.9   | 28.8 / 26.0   | 3.69 / 4.01   |
| SmolLM2 135M Q8_0           | 896 / 501     | 500 / 466     | 65.4 / 60.6   |
| SmolLM2 135M Q5_K_M         | 897 / 521     | 517 / 443     | 67.4 / 30.6   |
| SmolLM2 135M Q4_0           | 783 / 494     | 489 / 457     | 84.1 / 64.9   |
| Qwen3 Embedding 0.6B Q8_0   | 209 / 130     | 156 / 116     | 23.9 / 20.0   |

There the graph reads the prompts faster and writes the answers of the models in Q4_K_M a little
slower, the Q6_K matrices it holds in 8 bits, the output matrix among them, and the minimums of Q4_K
adding to the bytes a step reads; it writes faster where the kernels of the processor runtime are
slower, Q5_K above all. Its memory weighs on the small configurations: the graph of Qwen3-VL 2B took
1.5 GB more in the process, that of Qwen3-VL 4B 3.4 GB more.

The measure of the engines (tray, Accelerator, Measure the engines) gives each choice a typical
request of 1500 tokens read and 300 written, from the reading of a prompt of about a thousand tokens
and the writing of answers of 64, one at a time, which orders the engines of the processor, and the
graph of the processor among them when the setting `graph` is not `off`.

The forward pass ([`engine/cpu_runtime.cpp`](engine/cpu_runtime.cpp)) keeps the weights in the
memory mapping of the GGUF file, in their quantized form, and multiplies them with kernels that
quantize the activations to 8 bits per block, so that a generated token reads each weight once. When
several answers are written together, the Q4_K and Q6_K kernels of AVX2 and AVX-VNNI compute two to
four tokens for each weight they unpack, each token with the arithmetic it would get alone: with
four answers at once, a step takes 32 to 40 % less time (Qwen3 0.6B and 1.7B, two cores). A pass of
eight tokens or more computes on 8-bit integers for the weights in Q4_0, Q4_K, Q5_K and Q6_K, and in
Q8_0 with VNNI (`integer_prompt`): the weights keep their exact values in panels whose lanes of 32
bits each hold four bytes of one group of 32 weights, the activations are rounded to 8 bits by
groups of 32 values, and an instruction of VNNI computes 32 products where a vector of floats
computes 8. On two cores, Qwen3 0.6B read a prompt of 512 tokens at 230 tokens per second with
AVX-VNNI against 126 on floats, and at 154 against 125 with AVX2; a prompt of 2,048 tokens at 164
against 102, and at 121 against 98. On 24 threads, Qwen3-VL 4B read a prompt of 2,048 tokens at 141
tokens per second with AVX-VNNI against 95 on floats, and at 132 against 94 with AVX2, the attention
of the prompt taking a larger share of its time.
Product by product on two cores, best of two runs (matrices of 1,024 to 9,728 rows and columns in
Q4_K and Q6_K, AVX-VNNI and AVX2), the panels take less time than the integer kernels of the
generation from five tokens on, 7 to 27 % less at eight tokens and 29 to 53 % less at 64, and the
products of floats take 1.2 to 2.8 times as long as the panels from five to 64 tokens; the widest
matrix in Q6_K, with AVX-VNNI, stays level with the integer kernels from five to eight tokens. The
threshold stays at eight tokens, which leaves the answers of a pass seven tokens with their drafts
(below): at five, a draft would hold three tokens at most, under its four by default.
On the same cores and sizes, the passes of Q8_0 compute on floats without VNNI, as do those of a
matrix whose width is no multiple of 256: with AVX2, the products of floats of Q8_0 take up to 26 %
more time than the integer kernels at eight tokens, stay within a tenth of them at nine and ten
tokens, and take less time from twelve tokens on, 22 to 38 % less at 64. In the portable engine,
built by GCC, where every pass of eight tokens or more computes on floats, these products take at
eight tokens less than a third of the time of the integer kernels of Q6_K, and stay within 6 % of
those of Q4_K and within 19 % of those of Q8_0.
The rounding of the activations in the panels moved the logits of
a text of 47 tokens from those of the reference by a mean divergence of 2.4e-3 (KL), the order of
the integer kernels of the generation, against 5e-7 on floats, and the answers to 162 prompts of 50
to 400 tokens drawn from this file began with the same token as on floats; each token of a pass gets
the results it gets in any other pass. The other formats compute in single precision, with a packed
matrix product from 256 tokens; the weights of Q6_K are expanded by a vector kernel of their own,
bit for bit with dlib; the work buffers lie on lines of 64 bytes.
These paths keep each result within the tolerances of the tests, and the numbers of a pass
depend on its size: at temperature 0, the first answer to a prompt, whose last token is read
within the whole prompt, may differ from the next ones, which take the prompt from the cache.
The numbers also follow the compiler of a build, which chooses where a product and its sum fuse into
one instruction: GCC and Clang fuse them by default on the processors that have it, Visual Studio
2022 under `/fp:contract` or `/fp:fast`, which the build of Albireo does not set, so that the builds
of an engine by two compilers agree within these tolerances, the last bits of their numbers apart.
The keys and values live in pages of 256 positions, one sequence per request, in 8 bits by default
(`kv_type`): groups of 32 values that share a scale in half precision, 34 bytes against 64 in half
precision ([`engine/kv_cache.h`](engine/kv_cache.h)). The keys are rotated before their rounding,
the signs of a fixed pattern then the normalized Walsh-Hadamard transform, and the queries alike,
which keeps their products: a few channels of the keys of Qwen3 hold values ten times larger than
the others, which the groups would round with a coarse step, and the rotation spreads them over the
row. Against half precision, the 8-bit keys and values gave the same next token on the 210
positions of a text with Qwen3-VL 4B, with a mean divergence of 6.5e-5 (KL), twenty-five times
below the differences of the integer products of the generation; without the rotation, the keys
alone gave 1.1e-2 with Qwen3 0.6B, and 7e-4 with it. The conversations that start with the same
text share the full pages of that text, and a sequence copies a shared page before writing in it.
The attention of the processor runs by tiles: up to 64 rows of queries, the
heads that share one key/value head for consecutive tokens of a prompt, read the pages one after
the other with a running maximum and sum, as FlashAttention does, so that each key and value
taken from memory serves the whole tile instead of a single row. On two cores, the 2,900 tokens
of a question that a project adds to a discussion of 3,200 tokens took 80 s instead of 228 s with
Qwen3 0.6B. While a single answer is generated, the positions of each tile are split into ranges
of 256 positions at least, each read by one task for all the heads of its group, and the partial
sums of the ranges are merged (the split of FlashDecoding): every thread takes part, and the keys
and values of a long context are read once per token instead of once per head. On two cores, a
step of Qwen3 0.6B after 8,192 positions took 102 ms with the 8-bit keys and values, against
116 ms in half precision. The sums of the ranges come in another order than in a single task, so
that the logits of a step differ by the rounding of the floats from one number of threads to
another.

An answer writes several tokens per step when its context foretells them (`draft_tokens`, 4 by
default): the engine looks for the latest earlier occurrence of the last two to four tokens of the
context, prompt and answer together, and computes in the same pass, after the next token, the tokens
that followed that occurrence, up to four. The model keeps those it would have drawn itself, in
their order, and the first one it refuses gives way to the token it draws in its place: a token of
the draft is kept with the probability the sampling gives it, and the token drawn in its place comes
from the other candidates, so that the tokens of the answer keep the distribution of the sampling
(speculative sampling). The answers of a pass hold seven tokens at most with their drafts, so that
the integer kernels of the generation compute each token as a step of its own does, within the
attention of the devices; the scores of each key come out of a pass of several tokens as out of a
step of one, and at temperature 0 the answers of 48 tokens to 30 prompts drawn from this file
matched those of the steps one token at a time. When a step splits the positions of a long context
among more threads than the model has heads of keys and values, the longer pass cuts other ranges,
which moves its logits by the rounding of the floats. A draft takes the memory the pool has left
once every answer holds the place of its next token, and an answer whose last two drafts kept
nothing proposes none for 4 steps, then 8, up to 64. On two cores, Qwen3 0.6B rewrote a function of
eight lines at 25.5 tokens per second against 19.7, keeping 16 of the 33 tokens of its drafts, and
wrote prose at the speed of the steps one token at a time; on 24 threads, Qwen3-VL 4B rewrote it at
26.3 tokens per second against 23.6. On the card of the CUDA engine, where the products of a pass
of eight tokens took four to six times those of one token, the same drafts left the speed of
Qwen3-VL 4B unchanged, 56.9 tokens per second against 56.8: the kernels of dlib now copy the
activations of a pass to the shared memory of each block of rows, as the description of the devices
below gives.

The context of a model is the one it was trained for, which the engine brings down only when the
keys and values of a full context exceed the memory the system can commit, its physical memory and
its paging file or swap together, less a reserve left to the system (an eighth of the physical
memory, 1 GB at least) and the weights of the model, which a generation reads at every token; the
setting `context` chooses another one. The pages are allocated as the sequences grow, within a
budget of two full contexts in that memory, and beyond the pages of the first 4,096 positions a
guard refuses a new page once the memory the system can still commit comes down to the reserve left
to the system and to the weights the processor reads, those whose products a card does not compute
from its copies, the request then waiting or ending as when the budget runs out. Windows charges the
copies of a card to the commit of the engine too, as the backing of allocations it may move to the
memory of the host, though they take none of it while the card holds them: the engine measures it on
its first copy of 64 MB or more (`commit_charged_bytes` in the statistics of the device), and the
guard then counts these copies as room as long as the commit left keeps the reserve of the system
and the card keeps half of its own reserve free (see the copies below). The first refusal of the
guard writes its figures in the log: the commit left, the physical memory available, the reserve and
the weights the processor reads. The memory of the keys and values follows the text actually held:
the 262,144 positions of Qwen3-VL 4B take 20.5 GB in 8 bits (38.6 GB in half precision), which only
a conversation of that length reaches, the paging file or the swap holding what the physical memory
does not. The keys and values stay in the memory of the computer with every engine; the engines of
CUDA also keep copies of the pages that the steps of the generation read on the card, which attends
these steps itself (see below), and V²RAM extends the memory of the card for the weights. The web
application gives a discussion that context whatever the speed of the computer, and sizes its own
choices within it (see the prompt of a question below). The scheduler
([`engine/engine.cpp`](engine/engine.cpp)) builds each pass from the next token of every request
being generated and a slice of the prompts being read, and draws the next tokens of the pass in
parallel. When the pages run out, a prompt being read gives its pages back to the answers being
written and is read again once there is room; the context of a model never exceeds the positions its
pages can hold, so a prompt the engine accepts can always be read to its end.

The processor engines take no BLAS: their products start from the quantized weights of the mapped
file, and the packed kernel of the prompt passes reaches 66 to 77 % of the peak of the AVX2 units
of two cores. Measured there, oneMKL 2026.2 bounded to AVX2 and called per tile of expanded rows
read a prompt of 2,182 tokens 1 to 6 % faster with Qwen3 0.6B and 7 to 11 % faster with
Qwen3-VL 4B, for 283 MB of libraries in the installation. The engines of CUDA multiply on the card
with cuBLAS, whose libraries the installers carry.

The engines of the devices add a `matmul_offload` ([`engine/offload.h`](engine/offload.h)) that
receives each product with the way to compute it on the processor
([`engine/tensor_backend.cpp`](engine/tensor_backend.cpp)). The product goes to the device through
the tensors of dlib, with a copy of the weight matrix kept while the copies of all the models fit
in a budget:

- with OpenVINO, the copies hold floats in single precision, and the routing of the NPU module of
  dlib times the processor kernels against the NPU and the GPU, shape by shape, and keeps the
  faster;
- with CUDA, a copy holds the blocks of the GGUF format of its matrix as the file holds them, for
  F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, Q4_K, Q5_K and Q6_K, and floats in single
  precision for the other formats. The kernels of dlib
  ([`dlib/cuda/cuda_gguf.cu`](../../cuda/cuda_gguf.cu)) read the blocks in place for a product of
  fewer than 64 tokens, a warp per row decoding each group of 32 weights once for up to eight
  tokens, and expand them from 64 tokens on by tiles of 64 MB that cuBLAS multiplies
  (`tt::gguf_gemm()`), each tile writing its columns of the result in place. The card computes
  these products in the arithmetic it runs fastest among those it has: single precision, the single
  precision of the tensor cores (TF32, from the compute capability 8.0 on), or weights and
  activations in half precision with sums in single precision (from 7.0 on). The first pass of 64
  tokens or more times them with 256 rows of zeros on the quantized matrix of most weights of its
  first layer, a first product settling the kernels of cuBLAS and the shortest of three others
  counting, and the log gives the times: timed on the first matrix a pass met, a square matrix of
  1,536 columns, two arithmetics came out equal at the hundredth of a millisecond while the prompts
  of that model ran half as fast again with one of them. `gemm_precision` imposes one (`single`,
  `tf32`, `half`). The halves serve the layers of the dense models alone: a pass that holds a value
  beyond them (65504) is computed again by the processor, and the passes of that model that follow
  leave the halves. A pass that differs from the processor at the start of a model gives up one
  arithmetic at a time, the halves then the one of the tensor cores, and is compared again; what a
  model gives up stays its own, the other models keeping the arithmetics the card runs fastest.
  A block of
  eight warps copies the activations of up to eight tokens to its shared memory by chunks of 1,024
  columns, which its warps read 16 bytes at a time without conflicts of banks: each lane read its
  own group of 32 activations from the caches before, 128 bytes away from those of the next lanes,
  and the products of eight tokens took four to six times those of one token on a GeForce RTX 5070
  Ti Laptop GPU (78 against 18 us for a matrix of 2,048 by 2,048 in Q4_K, 131 GB/s for one token on
  a card of 896 GB/s). The matrices in Q4_K and Q6_K, which hold most of the weights of the models
  in Q4_K_M, the matrix of the logits among them, take a kernel of their own
  (`gguf_matvec_k_kernel`): the 32 lanes of a warp read a super-block of 256 values in a few
  contiguous accesses, a word of 4 bytes of nibbles each in Q4_K and a byte of each quarter in Q6_K,
  where a lane of the first kernel reads its group of 32 values byte after byte; the values of the
  lanes are those `gguf_blocks::lane_products()` gives, which `test_device_ops` checks on the
  processor against the processor kernels before it times the products. A token adds the products of
  each group in the same order in any pass; the attention of the card splits the positions of a long
  context by the tokens and heads of the pass, so that a pass of several tokens moves the logits of
  its tokens by the rounding of the floats, as on the processor. Before a new copy serves, its first
  64 rows multiply probe activations and are expanded on the card, against the same work of the
  processor: a format whose results differ keeps its matrices in single precision. The engine
  measures the products of each shape on two matrices and on the processor, and checks its choice at
  growing intervals. The blocks cross the bus from the mapping of the file, without an image in the
  memory of the host, and the copies stay within the memory of the card that the extended device
  memory of dlib (V²RAM) manages, less 1 GiB (a quarter of it on a smaller card) for the hidden
  states of the passes, the tiles and cuBLAS. A matrix left out of the copies is computed by the
  processor from its quantized weights for a product of fewer than 128 tokens, a generated token
  among them, and crosses the bus in its format for that product alone from 128 tokens on. A size
  given to the file of V²RAM (`v2ram_max_mb`) lets the copies go beyond the card into it, the blocks
  that do not fit moving to the memory of the host or to that file and coming back ahead of their
  use; once the copies exceed the memory of the card, the products of fewer than eight tokens stay
  on the processor. Only the rows of a product cross the bus.

With CUDA, the layers of a dense model run on the card as a whole (`layer_pass`): the hidden states
of a pass stay on the card from the first layer to the last, and the card computes the
normalizations, the seven products, the SwiGLU gate and the residual sums of each layer, the sum
that ends a block in the same launch as the normalization that follows it
(`tt::add_rms_norm_rows()`). The card also computes the biases, the normalizations of queries and
keys, the rotary positions, those of the queries and of the keys in one launch, and the attention
([`dlib/cuda/kv_pages.h`](../../cuda/kv_pages.h), `tt::paged_kv_store()`, `tt::paged_attention()`
and `tt::paged_attention_rows()`): it keeps copies of the pages of keys and values in their format
and writes the keys and values of the tokens of the pass into them. For a pass of fewer than 64
tokens, the matrices of one format and one width that multiply the same rows go to the card
together, up to three in a launch whose blocks each compute a matrix (`tt::gguf_matvec_group()`):
the queries, keys and values of a layer, and the nine inputs of the attention of a hybrid layer in
three launches. The two products of the feed-forward block of a token and their gate take one
launch, a warp reading the row of both matrices (`tt::gguf_matvec_swiglu()`). The launch of a
group adds the biases of its matrices, which took a launch each for the queries, keys and values of
a model that has them. A layer of a generated token is 9 launches, where it was 13, or 10 when its
values keep another format than its queries and keys, as in half the layers of a Q4_K_M file. On a
GeForce RTX 5070 Ti Laptop GPU under Windows, a launch chained to the others took 6.8
microseconds, and a block of the size of Qwen3 4B 274 microseconds in 9 launches against 302 in
13.

Under Windows the driver of the card queues the launches of a program and hands them to the
system in batches, so that the time of a launch adds to the time of its kernel instead of hiding
behind it. A graph of the device is one submission whatever the kernels it holds. For a single
token, the layer pass therefore records the launches of a layer before its attention and those
after it as two graphs (`tt::gguf_launch_graphs`) and replays them at the next tokens; the
attention, which reads one more position at every token, is launched between them on the same
stream. A graph is recorded again when a tensor it uses changes its address on the card.

The products of a single token may also multiply in whole numbers. Before the products of a row, the
card rounds it to 8 bits (`tt::gguf_quantize_rows()`): each group of 32 values keeps a scale, its
largest magnitude over 127, the whole numbers of its values, and the sums of the whole numbers of
its two halves, which the minimums and offsets of the formats take. The products then read a quarter
of the bytes of the floats, decode no weight to a float and multiply four bytes at a time with
`__dp4a` (compute capability 6.1 and later; a loop of the same products before): a warp takes a row,
its lanes a group each in the formats of 32 values (`gguf_matvec_q8_kernel`), or the words of a
super-block together in Q4_K and Q6_K (`gguf_matvec_q8_k_kernel`,
`gguf_blocks::lane_integer_products()`). The formats Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K and
Q6_K have them, IQ4_NL and the floating formats keep their floats. A format whose products in whole
numbers differ on the card from the same whole numbers multiplied by the processor
(`cpu::gguf_matvec_quantized()`) keeps its floats on that card. The product of the logits of a token
follows the layers.

The first tokens of the answers of a model try these ways: the products in whole numbers then in
floats, each way timed on 12 tokens after 3, the time of a token running from the start of the one
before it to its own start, logits and sampling included, within one answer; then the launches one
by one against the graphs. The products in whole numbers are kept when their median token takes
under 97 % of the one of the floats, and the graphs unless the launches one by one take under 97 %
of theirs; the log gives the ways kept with their times. Before them, the passes that compare the
card with the processor take a probe of single tokens, each one a pass as the generation makes it,
the processor multiplying its floats meanwhile: tokens that differ give up the products in whole
numbers, then the graphs, before the processor takes the attention back. Rounded to 8 bits in every
product, the logits of a token lie farther from those of the processor than the rounding of floats
leaves them: their probe tells a defect, whose logits lie anywhere, from that rounding.
`ALBIREO_INTEGER_PRODUCTS=off` keeps the floats, and `ALBIREO_LAUNCH_GRAPHS=off` the launches one by
one; `on` keeps a way without timing it. `test_device_ops` prints the time of a block launched one
by one, replayed as two graphs around its attention and as one graph, and in whole numbers, with the
products of each shape in whole numbers beside those of floats. For a pass of up to 8 tokens, as a
step of the generation, a block of the card attends each token and key/value head, the positions of
a token split among the blocks of the card when its heads alone would leave most of it idle, the
partial sums being merged afterwards (the split of FlashDecoding). For a longer pass, as a chunk of
a prompt, the card attends all the tokens together, with matrix products: it expands the keys and
the values of the positions the pass attends to floats, head after head, then takes the tokens by
runs, the scores of a run being one batched product of its queries with the keys, their softmax one
launch with a block per row, and the outputs one batched product of the weights with the values. The
work of that attention keeps within 384 MB, the tokens of a pass going in as many runs as it takes;
a pass whose keys and values alone exceed it, beyond some 46,000 positions for 8 key/value heads of
128 values, and a pass that holds the tokens of several sequences leave their attention to the
processor. The layers of a pass the card attends exchange nothing with the processor: the tokens go
to the card at the start of the pass, and the hidden state of the next token comes back at its end
with the keys and values of the pass, which go into the pages of the processor, where the layers of
a step of a model of 36 layers crossed the bus 72 times. A page that a pass reads and the card
lacks, or whose rows the processor wrote since, crosses whole before the pass. The copies take room
in the budget of the device and grow with the conversations; the page of the block least recently
read goes to another block, an idle model gives its copies back with its matrices, and a pass whose
pages do not fit is attended by the processor. For a pass the processor attends, it keeps the
attention over its pages, the biases, the normalizations of queries and keys and the rotary
positions: a layer crosses the bus once each way, the queries, keys and values of its tokens to the
processor and the outputs of their attention back, through pinned memory and asynchronous copies,
where the products alone crossed it twice per product. Until version 1.0.28 every pass of more than
8 tokens went that way.

Before their first use, the layers of the card pass probes against the processor alone, with the
keys and values of the probe tokens in half precision in a pool of their own: in 8 bits, the keys
of the two passes would turn the small differences of their products into whole steps of their
rounding. A pass over 8 probe tokens attended by the card, whose products read the blocks in place,
and a pass over 64, whose products go through the tiles and which the card attends over its tokens
together, must give the logits of the processor within 1 %, the most likely token differing for
one of the 8 probe tokens and four of the 64 at most; with keys and values in 8 bits, a pass over
8 probe tokens and a pass over 16, each attended by the card its own way over keys and values in 8
bits, must stay within 5 %, the most likely token differing for one of the 8 and two of the 16 at
most. An attention of the card that differs leaves that attention to
the processor and the layers to the card, the attention of the longer passes apart from that of
the steps; one whose copies find no room is probed again 64 passes later, then twice as late each
time. A pass over 64 tokens that still differs with the attention of the processor returns the
products of the card to single precision when they ran in another arithmetic, and is compared
once more, attended by the card again, since that arithmetic may have been alone to differ;
products that differ in single precision leave the layers with the products. The
copies of the keys and values keep within the memory of the card, beyond which the passes of a few
tokens stay on the processor. A check that the keys and values or the card put off is made again
64 passes later. A failure of the card brings the pass back to the processor, which computes
it again; a check of dlib that fails in the code of the card (`DLIB_CASSERT`) is such a failure
each time it happens, the trees of Albireo being compiled with `DLIB_NO_ABORT_ON_2ND_FATAL_ERROR`,
without which dlib ends the process at the second one. A model with a mixture of experts, and the
passes that add the DeepStack slices of an
image, keep the products; a model whose attention grows with the positions (`attn_temp_scale`)
keeps its attention on the processor. The layers of a hybrid decoder have a pass of their own on
the card ([Hybrid decoders](#hybrid-decoders)).

Once the probes agree, the runtime times the layers of the card against the processor, single
tokens that follow one another then a pass of 64 tokens, and keeps for the card the passes of at
most 8 tokens and the longer ones only where the card was the faster of the two
([Hybrid decoders](#hybrid-decoders) gives the measure); a card that keeps the longer passes alone
leaves the attention of the short ones to the processor with them and frees its copies of the
keys and values.

With OpenVINO, the products of a single token often stay on the processor, which serves them from
the compact weights; the products of the prompts go to the device. The image encoder of a model sends its
products to the device of the engine too, its copies leaving the device for the decoder between
two images.

The models loaded together share the budget of the device (`device_mb`, automatic by default:
80 % of the free memory of the card without V²RAM, the memory of the card V²RAM manages less its
reserve with it, and its file too when `v2ram_max_mb` gives it a size, a quarter of the memory of
the host with OpenVINO). A model with requests in progress or waiting keeps its
copies. When it needs room, the models without requests give theirs, the least recently used model
first, each giving the room asked and keeping its other copies; those copies come back when their
model answers again. The embedding model takes part like the language models: while no document is
being indexed or searched, its room goes to the models that answer. When every model has requests
and the budget is full, a matrix without room is computed by the processor, or crosses the bus for
a product of 128 tokens or more (CUDA), so that the requests of all the models go on together. The statistics of the device
count the copies that left (`evictions`, `evicted_bytes`), the passes the card attended
(`attention_passes`) and the bytes of its copies of keys and values (`kv_bytes`).

The budget is set when the engine starts, and the memory of the card changes after it: the other
programs, the libraries and the buffers of the passes take some of it, and the driver of Windows
then moves allocations of the card to the memory of the host, where the card reads them over the bus
more slowly than the processor computes their products. With CUDA, a copy is therefore made only
while the driver reports 1 GiB free beside it, and the engine reads the free memory of the card
every quarter of a second while a model computes: below half of that reserve, the copies that make
up the memory the card lacks leave it, those of the models without requests first, then those of the
model computing, the last made first, the next reading giving back more if the driver still reports
the card short; the matrices refused come back once the card has the reserve free beside the
smallest of them. Mistral Small 3.2 24B on a GeForce RTX 5070 Ti Laptop GPU of 12 GB held 8.7 GB of
copies while the driver reported no memory free on the card: a product of one token took 39 ms on
the card for a matrix of 32,768 by 5,120 in Q4_K, where the larger matrix of 151,936 by 2,560 of
Qwen3-VL 4B took 1.2 ms, and the routing kept most products on the processor. The statistics of the
device count these releases (`card_releases`, `card_released_bytes`).

After a release, the copies keep to the bytes that stayed on the card (`card_cap_bytes` in the
statistics of the device, null while the budget alone bounds them). Without that ceiling, the
driver of Windows reported the memory of the copies free again, the copies were made again in the
next passes and the card lacked the memory a moment later: the same Mistral Small 3.2 24B gave back
about 1.1 GB 184 times while it answered a prompt of 6,888 tokens, 203 GB crossing the bus again in
190 seconds. Once the readings of the card have found the reserve free beside 256 MB more during 30
seconds and a copy waits for it, the ceiling rises by half the least room these readings found
beside the reserve, 256 MB at least, the buffers the pool of V²RAM keeps counting as room up to
half the reserve; the first reading after a pause of the models, taken before the buffers of its
pass are made, ends no such period. The ceiling is lifted when it reaches the budget or when the
last copies leave with their model, and a new release sets it again.

The readings, taken between the passes, miss what the passes and the driver take during them: with
version 1.0.19, the same Mistral Small 3.2 24B gave its copies back four times in the 100 seconds of
its prompt of 6,888 tokens, each rise aiming at 8.2 to 8.3 GB of copies where the card lacked memory
again from 7.95 to 8.04 GB, about 2 GB below what the readings foresaw. Since version 1.0.21, a
release within the period of the last rise bounds the next rises: the ceiling stays 256 MB below the
copies the card lacked memory with (`card_short_bytes` in the statistics, null while none), is not
lifted while that bound holds, and the period of the rises doubles once per rise (`card_raise_ms`),
up to 10 minutes. After 30 minutes without a release, the bound and the period go, so that the
ceiling follows a card that other programs left. The message of a release gives the copies the card
lacked memory with and what V²RAM then held on it: its tensors, the copies among them, its
workspaces and its pool.

A model replaced or deactivated in the Models window leaves the engine once its requests are served
(`engine_host::unload_model`): from that moment the service routes no new request to it, the
requests in progress and waiting end normally, possibly computed together with those of the other
models, and the model is unloaded after the last one (the requests still running after 30 minutes
end with the unloading). The window shows it as unloading meanwhile; activated again before it
leaves, the model stays loaded. A model deleted while it answers is deleted the same way, once its
requests are served, and is shown as being deleted until then.

### Hybrid decoders

Beside the decoders whose layers are an attention and a feed-forward block, dense or a mixture of
experts, the engines serve the hybrid decoders of the architecture `olala`, that of Olala 1.0 mini
7A1B of OVHai LLM. The GGUF file of such a model names the mixer of each layer
(`olala.layer_types`, `M` for a Mamba-3 layer and `V` for an attention, 29 and 7 of the 36 layers
of Olala mini), and the processor runtime computes these layers on a path of its own
([`engine/cpu_runtime.cpp`](engine/cpu_runtime.cpp), `run_hybrid()`), written after the module
`modeling_olala.py` its authors publish with the weights:

| Part of a layer | Computation |
|-----------------|-------------|
| Hidden states | no position encoding and no normalization of the hidden states: the embedding of a token is brought to the unit sphere, and each layer turns the state on its sphere towards the output of its mixer, then towards the output of its experts, by an angle bounded at pi/4 that the layer scales, shifts and divides by its rank among the layers (`geodesic_update()`) |
| Mamba-3 layer (`M`) | one matrix gives each head its gate, its inputs, its step, its decay and its trapezoid weight, another the rows of B and C, which the layer normalizes, shifts by a bias of each head and turns by angles it adds up from token to token; the state of each channel then takes the inputs of the token and those of the token before it (trapezoid rule), through several inputs and outputs per channel, 4 for Olala mini (`mamba3_mixer()`, kernel `qk_state_step()`) |
| Attention (`V`) | queries from one matrix, each key and each value as the mean of products of two factors (Tensor Product Attention, 4 products for Olala mini), then leaned on the key and the value of the token before; queries and keys normalized, the queries scaled by the logarithm of the positions they see; scores bounded by `150 tanh(s / 150)` (`qk_softcap()`); each key head serves a group of query heads, the last of which reads the noise that the others give up in a proportion the token chooses (differential attention), and a gate of the token opens the result (`differential_attention()`) |
| Experts | a sigmoid router takes 6 of 256 experts for a token; the experts work in a latent space of 384 values that one matrix enters and one leaves, beside a shared expert that reads the hidden state (`latent_experts()`) |

The logits read the hidden state of the last layer as it stands, without a final normalization.
[`tests/reference_forward.py`](tests/reference_forward.py) computes the same model with numpy on
the weights the gguf package dequantizes. On the Q5_K_M file of the authors and 20 tokens, the
logits of the runtime, the largest of which is 22.7, stay within 0.0076 of that reference with the
products on floats (mean divergence 2.5e-7, the same most probable token at the 20 positions), and
within a mean divergence of 0.004 with the products of the prompts on 8-bit integers.

A Mamba-3 layer keeps of a sequence a state of fixed size: the angles of its rotations, the state
of its channels, and the rows of B and the inputs of the last token, which the trapezoid rule reads
at the next one. A layer of Olala mini (48 heads of 64 channels, 128 values per channel) keeps 1.69
MB, a sequence 49 MB for its 29 layers, at any length. The attention layers keep their keys and
values in the pool of the engine, which counts these 7 layers only: 43 KB per token in half
precision, 1.41 GB for the 32,768 positions of their window. The file declares a context of
100,000 tokens beside that window, and the engine serves the model with the window as its context.

Such a state has no positions to cut, as keys and values have. The runtime saves it at the end of
the passes that read several tokens of a prompt, the state of a chunk replacing that of the chunk
before it, and keeps the states of the last two prompts (`saved_states`, 147 MB per sequence with
the current state for Olala mini). The engine reads the last token of a prompt in a pass of its own:
the state saved for a prompt is then the one before its last token, which a request with the same
prompt goes back to, since one token of a prompt is always left to compute.
`restorable_length()` gives the scheduler the longest length a sequence goes back to within the
tokens two prompts share, and the engine reads the tokens after it again. With the file above, a
request that repeated its prompt of 302 tokens took 301 of them from the saved state. A
conversation whose next prompt repeats every token of its sequence, its last answer included, goes
on from its current state: a prompt of 395 tokens took 370 of them from it. So does each step of a
loop of tool calls, whose prompt keeps the reasoning of the steps before it (the chat format of the
model, below): the step that gave the result of a call took 1,099 of its 1,139 tokens from the
current state. A prompt that departs from these tokens, as the question that follows a reasoned
answer does, since that reasoning leaves the prompt, sends the sequence back to the state saved for
the prompt before, and the answer is read again with the new question: a prompt of 943 tokens took
688 of them from that state. The engine reads that answer ahead, as the next question will render
it, while the user reads it: a question that comes after this reading takes the answer from the
current state as well (1,891 of the 1,906 tokens of the question that followed a prompt of 1,762
tokens and its answer). A new conversation reads its whole prompt, the instructions it shares with
the others included. For the same reason, the engine writes the answers of a hybrid decoder
without drafts, whose refused tokens a sequence could not give back, and keeps 4 idle sequences of
such a model at most.
Its keys and values stay in half precision unless `kv_type` asks for 8 bits: an attention of this
kind subtracts the output of a head from those of the others, and the rounding of the keys weighs
more on the result (mean divergence 0.007 with 8-bit keys on the 20 tokens above, where the other
models of the catalog stay below 0.005).

The three quantized files of the authors were measured on the two cores of a virtual machine (Xeon
at 2.1 GHz, 8 GB of memory) with a prompt of 845 tokens and an answer of 128 tokens, by the engines
`cpu-avx2` then `cpu-avxvnni`:

| File of the authors   | Size    | Prompt, tokens per second | Answer, tokens per second |
|-----------------------|---------|---------------------------|---------------------------|
| Q5_K_M                | 5.99 GB | 55, then 58               | 9.0, then 8.9             |
| Q6_K                  | 6.31 GB | 47 to 50, then 58 to 60   | 8.2 to 8.6, then 8.8      |
| Q8_0 (`q8_0-safe2`)   | 6.88 GB | 28 to 35                  | 5.7 to 5.9, then 6.0      |

The 8-bit file keeps in BF16 the output projection of each mixer and the down projection of each
shared expert, 276 million weights that a token reads through products of floats: the AVX2 kernel
of the BF16 weights, eight of them per instruction, brought its answers from 4.6 to 5.9 tokens per
second. Its prompts are slowed here by the memory of the machine, which the file exceeds with the
rest of the system. The OpenVINO engines serve a hybrid decoder through the same path, whose
products go to the device as those of a mixture of experts do; the graph of OpenVINO, built for
decoders made of attentions, is not offered to it (`graph` set to `on` is refused for such a
model). The `cuda` engine computes the layers of such a model on the card (below).

A token of Olala mini goes through 770 products: 20 in a Mamba-3 layer (the two projections of its
mixer and its output, the router, the entry and the exit of the latent space, the two matrices of
the shared expert, and two per expert, twelve in all), 27 in an attention layer, and the logits.
Most of them cover a few hundred rows. Each product used to open a section of the thread pool,
which costs the hand-over of every thread: on 24 threads, a product of 12 rows took 13
microseconds, as long as the 768 rows of an expert. In the passes of fewer than 8 tokens, the steps
of a generation among them, the products of a layer that read nothing of one another now share
their sections (`qk_matmul_group()`, [`engine/qkernels.cpp`](engine/qkernels.cpp)): the two
projections of the mixer, the nine products of an attention that read the hidden states, the router
with the entry of the latent space and the first matrix of the shared expert, the first products
of the six experts, their second ones, and the exit of the latent space with the second matrix of
the shared expert. A Mamba-3 layer then opens 7 sections instead of 21, and a token about 260
instead of 800, for the same results bit for bit. The mixtures of experts of the other
architectures group the products of their experts the same way, 3 sections per layer instead of 25
for 8 experts, and the layers of a dense model the products of Q, K and V, then those of the gate
and up projections. The products of a group that read the same rows share their activations
rounded to 8 bits. The `cuda` engine groups the products whose shapes its routing leaves to the
processor; the OpenVINO engines, whose routing measures each product, hand them over one by one.

A section of the thread pool ([`engine/thread_pool.h`](engine/thread_pool.h)) ends with its tasks.
The threads take the tasks one by one from a counter, the thread that opened the section among
them, and that thread leaves once the tasks the others took are done: a thread that finds no task
left writes nothing the others read, where every thread signed in and out of every section. The
kernels size their tasks by their work, 32,768 weights times tokens at least (`qk_task_weights`)
and eight tasks a thread at most: a product of a few tens of thousands of weights runs whole on the
thread that asks for it, without a section, and a larger one feeds the threads its rows can
occupy. The threads wait 2 ms for the next section before they sleep (`--spin` of `engine_chat`
gives another time).

Version 1.0.26, with a section per product, was measured on a laptop (Core Ultra 9 275HX, 24
cores, GeForce RTX 5070 Ti Laptop GPU) with the Q6_K file of the authors: answers at 33 tokens per
second through the service under the `cuda` engine, 400 tokens after a prompt taken from its saved
state. The card computed none of them. Its routing measured the 16 shapes of the products of one
token on both places and left them all to the processor, which was 2.5 to 80 times faster on each
(0.013 to 0.36 ms against 0.066 to 1.5 ms, and 2.7 ms against 14 for the logits), a product of one
token crossing the bus both ways: 307,907 products ran on the processor, 89% of the time of these
tokens, and 93 on the card, which its measures took. Under Linux on the same computer (WSL, 20
threads), the `cpu-avx2` engine read a prompt of 674 tokens at 148 tokens per second and wrote at
39 with the Q6_K file made from Olala-v1.0-summarise, whose tensors have the same formats. On the
two cores above, where a section costs little, the common sections bring the answers of the file of
the authors from 8.6 to 8.9 tokens per second with the `cpu-avxvnni` engine (means of four runs),
its prompts unchanged.

The engines with a section per product and those with the common sections were then measured on
that laptop one after the other, twice each, in tokens per second. The computer ran every engine
at about half its speed of the day before, for a cause the measures do not tell:

| Engine and system                   | A section per product | Common sections |
|-------------------------------------|-----------------------|-----------------|
| `cpu-avx2`, Linux (WSL), 20 threads | 17.7 and 18.5         | 28.1 and 28.3   |
| `cpu-avx2`, Windows                 | 19.4 and 19.3         | 29.5 and 29.9   |
| `cpu-avxvnni`, Windows              | 19.1 and 19.5         | 31.1 and 31.3   |

The answers held 522 tokens with the file made from Olala-v1.0-summarise under Linux and 300 with
the file of the authors under Windows; the prompts kept their speeds, 80 to 117 tokens per second
under Linux and 94 to 102 under Windows. These measures precede the sections that end with their
tasks. With them, in version 1.0.27, the same laptop wrote on 21 November 2026 at 43.0 and 43.4
tokens per second with `cpu-avx2` and at 44.6 and 45.2 with `cpu-avxvnni` under Windows, where the
engines of the day before gave 39.8 to 41.3 in the same runs, and at 49.2 and 47.7 with `cpu-avx2`
under Linux; 24 threads under Windows wrote faster than 16 (36.0) or 8 (28.6).

The `cuda` engine computes the layers of a hybrid decoder on the card
([`engine/tensor_backend.cpp`](engine/tensor_backend.cpp), `tensor_hybrid_pass`) once the copies
of all its matrices fit there in their GGUF formats, 6.3 GB for the Q6_K file of Olala mini. The
hidden states of a pass stay on the card from the embeddings to the logits. A Mamba-3 layer runs
there whole: its two projections, the step of its states over the tokens of each sequence of the
pass, in their order and in one launch (`tt::mamba3_step()`), its output projection and the turn of
the hidden states (`tt::geodesic_update()`). So do the
experts of every layer: the router and the choice of the experts of each token
(`tt::expert_routes()`), the two products of the chosen experts, read in place among the 256
matrices of the layer (`tt::gguf_matvec_picked()`), their activation (`tt::squared_relu()`), their
weighted sum (`tt::mix_rows()`), the latent space and the shared expert. An attention layer keeps
its attention on the processor, over the keys and values of the pool of the engine: the card
computes the nine products that read the hidden states and hands them over in one copy, the
processor attends, and the gated output goes back to the card for the output projection, one
exchange per attention layer, 7 per pass for Olala mini. The matrix of the logits takes a copy as
well when the budget of the device holds it, and the logits come back with the hidden states of
their tokens in one copy; the processor computes them otherwise.

The states of the Mamba-3 layers of a sequence stay on the card between the passes, 49 MB for
Olala mini, beside a copy of what they were before the pass under way. The processor takes them
back when it needs them: to save the state of a prompt at the end of a chunk, to copy or cut a
sequence, to compute a pass itself, and when the model goes idle or gives its memory back. A pass
the card fails returns to the processor, which starts again from the copy made before the pass;
states the card can no longer give end the request under way with an error, and their sequence
serves again from a state saved on the processor or from its first token. A lack of memory on the
card leaves the pass to the processor and keeps the layers for the next ones.

Before their first use, these layers pass two probes against the processor alone, over 8 tokens
then over the 64 tokens from which the products go through tiles: the logits must agree within 1 %
and name the same most likely token for all but one of the 8 tokens and four of the 64. A probe
that differs runs once more on other tokens, since two experts of close scores may change places
for a token; a second difference leaves the layers to the processor, whose products the routing
then hands over one by one. On the host code of dlib, the tiny model of the tests and a random
model of four layers with the sizes of Olala mini give through these layers the logits of the
exact products within 2e-5. `test_device_ops` checks each of these operations on the card against
the processor code of dlib, then prints the time of the 18 operations of a token in a block of
Olala mini, one by one and chained, and the time of the step of a Mamba-3 layer over 64 tokens.

Version 1.0.27 kept these layers on the card once the probes agreed, whatever their speed. On the
laptop above (Windows, file of the authors, answers of 300 tokens, 21 November 2026), its `cuda`
engine wrote at 22.6 tokens per second with the layers on the card and at 43.2 with the layers on
the processor, and read its prompts at 124 tokens per second against 270. `test_device_ops` gave
the cause: of the 1,075 microseconds of the 18 chained operations of a token in a block, each of
the two turns of the hidden states took 362 alone and the step of the Mamba-3 layer 250, the
fifteen others 19 to 36 each. A turn ran as one thread of the card per row, over its 1,536 values
in double precision; a step ran as four launches whose threads each computed the cosines of the
angles and the scales of the rows of their head again. Since version 1.0.28 a block of 256 threads
turns a row, its three sums added in the shared memory of the block, and one launch steps a layer:
a block per head, a thread per channel, the rows of the head computed once per token in the shared
memory of the block, and the tokens of a prompt taken one after the other in that launch.

Since version 1.0.28 the runtime also times the layers of a device against the processor, after
the probes and for every decoder, dense or hybrid
([`engine/cpu_runtime.cpp`](engine/cpu_runtime.cpp), `time_passes()`). Eight single tokens follow
one another in a sequence of their own, as a generation, the shortest of the last six counting;
then a pass of 64 tokens, as a part of a prompt, taken once more when the two times lie within 30 %
of each other. The passes of at most 8 tokens and the longer ones each stay on the device only
when the device computed its measure in less time than the processor; the processor serves the
others, with the products its routing hands over one by one, and the log gives the four times. A
device that loses both measures gives the layers up. The states of the Mamba-3 layers follow the
passes: the processor takes them back before a pass of its own, and the device then drops its
copy, which a later pass of the device would otherwise read as current; version 1.0.27 kept that
copy, and a card that took the prompts while the processor wrote the answers, as when the copies
of the weights exceed its memory, could continue a sequence from the states it held before those
answers. The key
`timed_passes` of the configuration of the device, false, and the routing `device` keep on the
device every pass it computes right. The first passes of a model on a device hold these probes and
these measures, a second or more for a model of 4 billion parameters on the laptop above: a figure
of a first prompt holds them, and `bench_offload` runs each of its tests once unmeasured for that
reason.

The same computation exists in dlib for the programs that load a GGUF file without Albireo:
`tt::geodesic_update()` and `tt::mamba3_step()`
([`dlib/cuda/tensor_tools.h`](../../cuda/tensor_tools.h)), with their kernels for the processor and
for CUDA, and the hybrid path of `dlib::runtime_transformer`
([`dlib/dnn/runtime_transformer.h`](../../dnn/runtime_transformer.h)), which `test_gguf` of the
tests of dlib checks on a small model against the logits of the numpy reference. The operations of
the experts (`tt::expert_routes()`, `tt::gguf_matvec_picked()`, `tt::squared_relu()` and
`tt::mix_rows()`) stand beside them, checked by the same tests against their definitions and, with
CUDA, against their processor versions.

[`slm_safetensors_to_gguf.py`](../../../examples/slm_tools/slm_safetensors_to_gguf.py) of the
examples of dlib writes the GGUF files of such a model from the weights its authors publish in
safetensors, in F32, F16, BF16, Q8_0, Q6_K, Q5_K_M and Q4_K_M; a file it wrote is imported through
the Models window as any GGUF file. It converts the same way the models that the authors
fine-tuned from Olala 1.0 mini and publish as weights alone, Olala-v1.0-summarise and
Olala-v1.0-translate, whose checkpoints store in BF16 the tensors a file keeps in single
precision.

The scales of a quantized format are numbers in half precision, which round to zero for values
under about 1e-4. The latent down projections of five layers of these models (7, 8, 9, 10 and 14)
hold values near 2e-5, as the other tensors of the routed experts of these layers do: the part of
these experts in the output of their block stays under 2e-18 of that of the shared expert, where it
is about 1.7 times that part in layer 6. The 6-bit file of the authors reads the five projections
as zeros, which changes no answer. The converter measures each tensor it writes and keeps in BF16
a tensor its format leaves beyond the distance `verify` accepts, these five in a 6-bit file.

The Q6_K file it wrote from the weights of Olala-v1.0-summarise (989 tensors, 6.31 GB) follows them
tensor by tensor (`verify`: largest relative distance 0.0492 in 6 bits, 0.0085 in 8 bits). The
service imports it with the capabilities of its format and the window of 65,536 tokens its
configuration declares, where the card of its authors gives 32K tokens for the input and the
output. Asked to summarize a text in five points, a prompt of 1,762 tokens, it reasoned, then
wrote them at 8.5 tokens per second on the two cores above; the engines give the same tokens with
a file that reads the five projections as zeros.

### Qwen4

The engines serve the architecture `qwen4exp` of the GGUF files of llama.cpp, that of Qwen4-35B-A3B,
on a path of the processor runtime of its own ([`engine/cpu_qwen4.cpp`](engine/cpu_qwen4.cpp),
`run_qwen4()`), written after the module `modeling_qwen4_moe.py` of its authors:

| Part of the model | Computation |
|-------------------|-------------|
| Residual stream | four copies of the hidden state of a token (hyper-connections); each block reads them normalized one by one, through a mix whose weights come from a projection of 256 values, and adds its output to each copy with a weight of its own; the last read gives the hidden state of the logits (`hyper_read()`, `hyper_write()`) |
| Gated delta net (30 of the 40 layers) | the queries and keys of 16 heads and the values of 32 heads after a causal convolution of 4 taps, the queries and keys on the unit sphere; each value head keeps a matrix of 128 by 128 values that decays, then takes the value of the token for its key at a rate the token gives, and that the query reads; the output is normalized and gated by sigmoids (`gated_delta_net()`) |
| Attention (10 layers) | 16 query heads and 2 key and value heads of 256 values, normalized, rotary positions on the first 64 values in the interleaved sections of the multimodal positions, an output gated by sigmoids; a query reads every position up to 2,050; beyond, an indexer of 4 heads scores the groups of 4 positions of the sequence from their compressed keys, and the query reads the 512 best groups and the positions of the group not complete yet (`indexed_attention()`, `sparse_attention()`) |
| Per-layer embeddings (layer 1) | the n-grams of 2 and 3 tokens, cut by an end of text, hashed into 16 heads of a table of 160 million rows of 128 values; their projections give a value and a key for each copy of the stream, which a gate of the copy weighs, then a convolution of 4 taps 3 positions apart (`ngram_embedding()`) |
| Experts | a softmax router takes 8 of 256 experts beside a shared expert that a sigmoid weighs (`moe_ffn()`, `shared_expert()`) |

[`tests/reference_qwen4.py`](tests/reference_qwen4.py) computes the same model with numpy and a GGUF
reader of its own, the value heads of the gated delta nets taken back to the order of the authors.
On the tiny model of [`tests/tiny_gguf.h`](tests/tiny_gguf.h) (`build_qwen4()`, four layers, a
budget of 16 positions for its indexers) and 48 tokens, two of which end a text, the logits of the
runtime, the largest of which is 7.86, stay within 0.0041 of that reference with the products on
floats (mean divergence 5.5e-8), the positions beyond the budget included
(`tests/data/qwen4.golden`).

A sequence keeps for each gated delta net the inputs of the convolution of the last 3 tokens and the
matrices of its value heads, 2.1 MB per layer, 63 MB for the 30 layers; the layer of the per-layer
embeddings keeps the last 9 inputs of its convolution and the last 2 tokens. These states are saved
and restored as those of the hybrid decoders above: the engine reads the last token of a prompt in a
pass of its own, writes the answers without drafts and keeps 4 idle sequences at most. The
attention layers keep their keys and values in the pool of the engine, 20 KB per token in half
precision, and their indexers the compressed keys of the groups of positions, 1.3 KB per token,
which follow the length of the sequence.

The files of llama.cpp split this model into three parts. The catalog lists them in their order,
with the SHA-256 of the file they make, and the service writes them one after the other into one
file; the engine reads the parts of such a file, and the parts that lie in files of their own beside
the first one (`name-00001-of-00003.gguf`, `name-00002-of-00003.gguf`...), whose first part the
runtime library opens. An import reads a model in parts from one file that holds them in their
order (`copy /b` on Windows), and refuses a part alone with the reason. A model that llama.cpp
merged from its parts back into one file keeps the keys of the parts with `split.count` at 0, as
Qwen2.5 Coder 7B of the catalog does, and opens as a model in one piece. The table of the per-layer
embeddings holds 20.5 billion of the 55.5 billion parameters of the file; the active parameters of
the catalog count of it the few rows a token reads. The projector of the images and the multi-token
prediction layer that the authors publish in files of their own are not read.

The chat format of the model (`qwen4`, below) names the reasoning effort in a first system turn:
the efforts low, medium and high of a request become `low`, `high` and `xhigh`, and a request
without reasoning sets it to `off` and closes the reasoning at once.

### Measures of the engines

"Measure the engines", in the Accelerator menu (`POST /albireo/v1/engines/benchmark`), measures each
engine the computer runs, each device of an engine that has several, in a process of its own
(`--bench-engine`) with the general model, or the smallest installed one: a first request of 16
tokens reads the model from the disk, lets a device compile its graphs and make its copies, and
lets the routing of the products settle; two requests of 64 tokens follow, and the faster of the
two gives the measure, in tokens generated per second. The engine of the service computes nothing
meanwhile: each measure waits until it serves no request, two minutes at most, and is made again
once when the service received a request during it, so that a discussion, an indexing of documents
or the work in the background does not share the processor with the engine measured. The automatic
choice then gives the processor engine the place of an accelerator measured slower than it, and
the service restarts when its choice changes. The Accelerator menu and the window of the computer
give the measures in the language of the interface ("23.5 tokens/s", "23,5 jetons/s").

The CUDA engine keeps the weights on the card in their GGUF formats and computes there the layers of
a dense model, the card attending the generated tokens from its copies of the keys and values: a
generated token reads 1.1 GB of weights on the card for Qwen3-VL 2B in Q4_K_M, where it read them in
single precision, six times as many bytes, and crossed the bus twice for each of the 197 products of
its pass. With version 1.0.13, Qwen3-VL 4B in Q4_K_M generated 56.8 tokens per second on a GeForce
RTX 5070 Ti Laptop GPU, against 23.6 on the 24 threads of its processor. The products the card lacks
room for run on the processor from their quantized weights.

The conversation formats are written natively ([`engine/chat_format.cpp`](engine/chat_format.cpp)),
the chat template of a model naming its format: ChatML (Qwen2.5, Qwen3, Qwen3-VL, EuroLLM, with the
reasoning between `<think>` and `</think>`), Mistral (Ministral 3, Devstral Small 2, Mistral Small
3.2), Llama 3, Granite 3, Granite 4.2 (ChatML with the tool calls in the XML form `<function=...>`),
Qwen4 (ChatML with a first system turn that names the reasoning effort and holds the tools, the
reasoning of every earlier answer kept, the tool calls in the XML form and their results in turns of
the tool role, as the encoder of its authors writes them), the channels of Olala (see below),
Phi-4-mini, the format of DeepSeek-R1 Distill Llama 8B, whose
control tokens `<｜User｜>` and `<｜Assistant｜>` open the turns in the vocabulary of Llama 3.1, the
system message at the head of the prompt and the earlier answers without their reasoning, the
format of Foundation-Sec-8B-Reasoning
and that of Foundation-Sec 1.1 8B Instruct, whose role markers `<|system|>`, `<|user|>` and
`<|assistant|>` are plain text of its vocabulary: its GGUF files carry no template, the engine takes
the one of the repository of the model, and these markers end its answer as its end of text token
does. The instructions of the tools of Qwen2.5 keep the doubled braces of the example of its
template, and CyberSecQwen 4B receives a system message in the turn of the user, as the template of
its training writes it. The tests compare the prompts with those of the reference templates rendered
by Jinja, byte for byte, as the libraries that apply chat templates render them, the line break
after each tag and the spaces before it removed: the template of Foundation-Sec-8B-Reasoning,
written over several lines, gives its turns one after the other, the answer right after
`<|assistant|>`. The tokenizer of dlib reads the byte-level BPE vocabularies, with the
pre-tokenizers of GPT-2, Llama 3, Qwen2, Qwen 3.5 and Qwen4, tekken and GPT-4o (Phi-4-mini)
among others, and the
SentencePiece ones (EuroLLM), whose leading space it puts after each control token as the reference
tokenizers do; the token identifiers of the tests are those of llama.cpp.

Olala 1.0 mini writes the turns of ChatML with their content in named channels, each between
`<|channel_start|>name<|content|>` and `<|channel_end|>`: an answer holds its reasoning in the
`analysis` channel, its text in the `final` channel and its calls in the `tools` channel, as
`<call>` elements with a name and arguments in JSON. The system turn of every prompt holds
instructions that the template of the model writes itself, with a reasoning effort and a
description of the tools channel that depends on the tools of the request; the engine reads them
from the template of the file (`dlib::channel_instructions()` of
[`dlib/tokenizer/chat_template.h`](../../tokenizer/chat_template.h)) and gives them the effort of
the request (`reasoning_effort`, also read among `chat_template_kwargs`, where the card of the
model gives it): `low`, `medium` or `high`, `medium` for a reasoning asked without an effort, and
`disabled` for a request without reasoning, whose prompt closes the analysis channel at once. The
system message of the request and its tools, one JSON object per line, go to
a developer turn, the result of a call to a tool turn with the name and the identifier of the
call.

The authors publish this template twice: inside their files (`chat_template.jinja` of the model),
and beside their GGUF files (`Olala-v1.0-mini-7A1B-chat-template.jinja`), for the engines that keep
the state of a conversation. The two differ on two points, and the engine follows the second one
on both, whichever of them a file holds. The analysis of an answer stays in the prompt as long as
no user turn follows it, where the first template keeps that of the last message alone: along a
loop of tool calls the model reads its own reasoning, and the prompt of each step extends the one
before it, which lets a sequence go on from the state of its recurrent layers; a new user turn
drops the analyses before it. The instructions of the tools channel leave out the rule that asks
to batch independent calls. The argument `preserve_thinking` of the template, which keeps every
analysis, is not offered. An answer is complete once its final channel is closed, or its tools
channel when the request offers tools; with tools, a channel other than the calls that opens after
the final one completes the answer as well. The tools channel of an answer to a request without
tools is dropped, as are the channels of other names. The prompts of eight conversations (with and
without reasoning, a system message, the efforts, a loop of two tool calls, the question that
follows such a loop, two calls in one answer) equal those Jinja renders from the template published
beside the GGUF files, byte for byte, for a file that holds either template.

A model whose template opens the reasoning of every answer, the Thinking variants of Qwen3 and
Qwen3-VL, Foundation-Sec-8B-Reasoning and DeepSeek-R1 Distill Llama 8B, was trained to reason before
each answer, and its prompt opens that reasoning whatever the request asks. When the request asks
for no reasoning, the engine ends it at once by writing in place of the model the sentence the
authors of Qwen3 give for the budget of a reasoning ("Considering the limited time by the user, I
have to give the solution based on the thinking directly now.") and the marker `</think>`; the model
then answers directly, the prompt staying within what it learned, where a reasoning closed empty
before it starts led its answer to take up the corrections and returns of a reasoning, which could
loop. With the effort `low`, the engine ends the reasoning after 512 tokens, 256 for the work in the
background, and `reasoning_budget` sets that limit for any request, -1 or null lifting it. Without
it, the reasoning takes half of the tokens of the answer at most (`max_tokens`, or the room the
context leaves after the prompt), 32,768 at most, the length of answer the authors of Qwen3 advise
for most questions, unless the effort is `high`: a reasoning that goes on, as the small Thinking
models do at times, ends then and the model answers in the room left. The end the engine writes
counts among the tokens of the answer and stays out of the `reasoning_content` the client receives;
the answer of a request that asked for no reasoning receives its `max_tokens` once the reasoning
ends, and its stop sequences apply to that answer alone. The prompt of Foundation-Sec-8B-Reasoning
opens its reasoning with `<think>`, as the current template of the model does; the template of its
GGUF file, an earlier one, leaves that marker to the model.

The engine watches the repetitions of the reasoning and of the answer apart: a part loops when nine
tenths of its last 384 tokens end a passage of 16 tokens that it wrote twice before. A reasoning
that loops ends as a reasoning that reached its budget, and the model answers; an answer that loops
ends with the reason `length` and the field `repetition`, and the web application says that the
model repeated itself. A passage written again once, a code shown before and after its correction,
does not count; nor do the passages of the prompt, so that an answer that takes up a document or
code given to it goes on, nor those of the reasoning for the answer, which may take up its draft.

### Images

A model reads images when its decoder takes the tokens of an image encoder, the projector: a
second GGUF file (`mmproj`, architecture `clip`) that the catalog downloads with the decoder and
that the engine loads with it (option `projector` of the model). The engine reads three families
([`engine/vision_encoder.cpp`](engine/vision_encoder.cpp)):

- Qwen3-VL (projector `qwen3vl_merger`): the image, resized to multiples of 32 pixels, is cut into
  patches of 16 pixels, merged by squares of four into the tokens of the decoder; the learned
  positions are interpolated to the grid of the patches, and each head of the attention rotates
  its pairs by the row and the column of its patch. The decoder places these tokens by
  multimodal rotary positions (time, row, column) and adds the outputs of three DeepStack mergers
  to its hidden states after its first layers. The detail of an image gives the tokens it takes
  at most: 256 (`low`), 576 (`auto`) or 1024 (`high`).
- LLaVA-NeXT (projector `mlp` with pinpoints, EuroVLM): a SigLIP encoder reads the whole image
  resized to 384 pixels square, then the tiles of 384 pixels of the image resized into the
  resolution of the pinpoints that keeps the most of it, its aspect ratio kept; the tokens are
  those of the whole image, then the grid of the tiles without its black bands, each row ended by
  a newline embedding. The detail of an image gives the tiles it takes at most, and its tokens: 1
  tile and 1,485 tokens (`low`), 2 and 2,241 (`auto`) or 4 and 3,753 (`high`).
- Pixtral (projector `pixtral`, Ministral 3, Devstral Small 2 and Mistral Small 3.2): the image, its
  longest edge brought within 1,540 pixels and its sides rounded up to multiples of 28 pixels, is
  cut into patches of 14 pixels; each head of the attention rotates its pairs of consecutive
  dimensions by the row and the column of its patch, the blocks normalize by their root mean square
  and use a SiLU gate, and the projector merges the squares of four patches into the tokens of the
  decoder, each row of tokens followed by the `[IMG_BREAK]` embedding and the image by the token
  `[IMG_END]`. The detail of an image gives the merged tokens it takes at most: 256 (`low`), 576
  (`auto`) or 1024 (`high`). A message of one text and one image puts the image first, as
  mistral-common, the reference encoding of these models, does, and as the chat templates of
  Ministral 3 and Devstral Small 2 do. The projectors stored in bfloat16 are converted to half
  precision when they load, which keeps their values.

The service reads nothing from the network or the disk for a request: an image comes as a data URL
of a PNG or JPEG file (20 MB, 8,192 pixels on a side and 40 megapixels at most), decoded by the
libpng and libjpeg copies of dlib, its EXIF orientation applied and its transparency composited
onto white, then resized as the reference preprocessing does (the bicubic filter of Pillow for
Qwen3-VL and Pixtral, its bilinear filter for LLaVA-NeXT, in fixed point). A request carries 16
images at most. The encoding of an image runs between the passes of the other requests, one block
of the encoder at a time, so that the answers being written go on after each block (a few seconds
at most for a large image on two cores), and is kept by the digest of its pixels
(256 MB of encodings per model): the next turns of a discussion read the image without encoding it
again, and the tokens of the image enter the cache of the prompts under keys made of that digest,
so that a conversation that repeats its images takes their keys and values from the cache. On two
cores, Qwen3-VL-2B encodes an image of 576 tokens in 9.4 s (llama.cpp: 9.1 s) and describes it as
llama.cpp does at temperature 0; Ministral 3 3B encodes an image of 414 merged tokens in 16.7 s
(llama.cpp: 14.4 s) and reads its shapes, their colors and its word as llama.cpp does.

### Service

`albireo-service.exe` runs as the Windows service `Albireo` (LocalSystem, delayed automatic start)
and, for development, in a console with `--console`. It:

- reads the answers aloud with `albireo-speech.exe`, a program that holds the SVOX Pico
  synthesizer and nothing else, and its voices of six languages (the `speech` folder of the
  installation, 6.5 MB). The service starts it for each reading in the `speech` folder, without
  console, with a token of low integrity and without privileges, in a job bounded to 256 MB that
  refuses it any child process, so that a fault of the synthesizer never reaches the service;
  the program loads no library of the windows of Windows, which a process of low integrity
  started by a service could not initialize. The text it reads keeps the letters, the digits
  and the usual punctuation alone, so that no markup of the synthesizer reaches it, and two such
  programs run at a time;
- describes each engine library in a child process (`--probe-engine`), so that a library that
  cannot load leaves the service running, and measures them the same way (`--bench-engine`, see
  [Measures of the engines](#measures-of-the-engines)); a
  description takes 60 seconds at most, and its log line gives the devices each engine found and,
  for those its runtime left out, the reason that runtime gives (the message of each plugin of
  OpenVINO, for instance);
- starts the chosen engine and the active models, and serves `https://localhost:<port>/` with
  cpp-httplib and Mbed TLS, with a certificate issued by its own authority, which it adds to the
  trusted roots of the machine when the installation chose so (see [Security](#security));
- keeps its settings in `settings.json`, the models, the downloads and the usage in an SQLite
  database, and its log in `logs\service.log`;
- restarts itself when a setting requires it, in a new process once the engine of a device has
  run, since that library stays loaded with the threads of its runtime. A process that loaded the
  engine of a device, the child processes of the descriptions and of the measures included, ends
  without unloading it: Windows unloads a library under its loader lock, where the plugins of
  OpenVINO would wait forever for threads of their runtime.

The server answers as soon as its port is open: the engines are described and the chosen one
starts in the background, then the active models load. Until then `/albireo/v1/status` gives the state
`starting` with the step in progress (`engines`, then `models`), the requests for a model answer
503 with the code `starting` or `model_loading` and a `Retry-After` header, and the web application
says that the service is starting. A request whose images the engine cannot hold yet, those already
queued for its model holding the memory kept for them (1 GiB of decoded pixels), answers 503 with
the code `engine_busy` and a `Retry-After` of 5 seconds. A slow computer, after an installation or at the start of the
session, thus shows a start in progress instead of a failure.

### Tray, installer and web application

`albireo-tray.exe` places the icon in the notification area and opens the windows of the models, of
the computer (processor, engine, extended memory with its usage, models folder, port, language,
proxy) and of the product. While the service does not answer, the icon reads its state in the
Service Control Manager: a service starting, or a delayed automatic start that has not come yet at
the opening of the session, shows the icon of a start in progress, and the icon warns that the
service does not answer, once per episode, only after a grace period adapted to that state: 10
minutes for a service in its start, 5 minutes for a running service that has not answered yet, 15
minutes for a delayed automatic start during the first 15 minutes after the boot, 2 minutes for a
service that stops, 30 seconds for a service that answered before, one minute for a stopped service.

The icon draws the two stars of Albireo on a rounded square of the night blue of the icon of the
programs, which stands out on the light and the dark taskbars; it turns gray while the service does
not answer, and carries an orange mark with its arrow while an update waits for the restart of the
service (`resources/art/tray*.svg`, rendered by `tools/make_images.py tray`). While the service
works, an answer being written, a model that loads, a download or its start, the icon blinks between
its frame at rest and its lit frame, whose stars sparkle, every 0.6 second; with the animations of
Windows turned off (Settings, Accessibility, Visual effects), the lit frame stays without blinking.
The icon reads the service every two seconds while something changes and every five seconds
otherwise. Its tooltip always starts with the product and its version, "Albireo 1.1.9", then gives
the engine of the inference that runs, with the device it computes on, its state and its speed
("engine CUDA · ready"), and an update ready. The names of the models stay in the windows, which
take them from the catalog: the engine knows a model by the name written in its file. Every change
of the icon gives the shell its tooltip again with the flag of the standard tooltip (`NIF_SHOWTIP`):
for an icon of the version 4 of the notification icons, a change without that flag hides the
standard tooltip, which Windows 11 showed as an empty bubble.

The Service management submenu gives the start of the service with Windows, automatic, from the icon
alone or disabled by an administrator, restarts it while it answers, stops it and starts it: Stop,
which asks for a confirmation, turns its start with Windows off, so that it stays stopped after a
restart of the computer until Start, from the icon, turns that start back on and starts it; both go
through `albireo-setup /service stop` and `/service start` with the rights of an administrator,
which Windows asks for. A service stopped so shows its state in the tooltip of the icon, without
warning. The application opened from the icon during a start opens once the service answers. The
service gives its errors with a code and its values ([`host/user_error.h`](host/user_error.h)), and
the engines the reasons for which they cannot run (`reason_code`), which the windows explain in the
language of the interface; a default model that could not be downloaded shows its download in error,
with the reason, in the Models window. The settings of the extended memory apply to the CUDA engine
and are grayed without it. The Accelerator menu always offers the automatic choice and the processor
alone, then one entry per device the engines found, named after it and its runtime ("GPU NVIDIA
GeForce RTX 5070 Ti Laptop GPU (CUDA)", "GPU Intel(R) Graphics (OpenVINO)", "NPU Intel(R) AI Boost
(OpenVINO)", "NPU + GPU Intel (OpenVINO)"), which sets the engine and the accelerator of the
settings; a device engine that cannot run here, or a device its runtime left out, shows grayed with
its reason, as the window of the computer does. The Models window gives for each model its name, the
company that made it, its functions, what it reads, the size of its files (a projector included) and
its state; a click on the title of a column sorts the list by it, an arrow showing the order, which
a second click reverses and which the next start keeps (`HKCU\Software\Albireo`), the models ranked
alike staying in the order of the catalog. At its opening, the window selects the first model of the
list and gives it the focus, its details and its actions shown; the rows of the models that suit the
hardware of this computer are written whole in bold and in light blue, the model that comes with
Albireo included, and the details of a model say how it suits it (see [Models that suit this
computer](#models-that-suit-this-computer)). The window of the computer, the Models window and the
menu update their lists in place, without flicker, and the tray keeps its connection to the service
between two polls. A window laid out again at a refresh moves and paints only the controls whose
place changed ([`windows/ui.cpp`](windows/ui.cpp)), the lists to choose from included, which show
the height of their field while the height they are given goes to their list: a list opened on the
page of the relay stays open while the Models window refreshes, every five seconds, every second
during a download. A button disabled while its request runs takes back the focus it held once it is
enabled again. `albireo-setup.exe` carries the programs as a ZIP payload, installs them with a
wizard or silently, registers the service and the entry of Apps & Features, and removes them. The
web application ([`web/`](web)) is plain ES modules with its libraries in
[`web/vendor`](web/vendor), served by the service with a content security policy that allows no
other origin. The browser checks every file of the application at each load (`Cache-Control:
no-cache`, answered by 304 while the file is unchanged), so that the pages and the scripts of an
update show at once. The application runs without any network: it loads nothing from another origin,
its fonts, styles, scripts, the character maps of pdf.js and the page of the interface (`/docs/`)
included, and an image that the markdown of an answer would take from another site is shown as a
link. The answer being written is drawn ten times a second at most, block by block: the blocks and
the steps of the agent already written stay as they are, a code block is highlighted once its fence
closes, the reasoning receives its new text in place, and the animations of the page change only the
opacity and the position of their elements, which the compositor of the browser draws without
painting the page again. The thread keeps its last lines above the composer whatever the height of
the composer. Each discussion keeps its own draft in the composer, its text and the documents and
images waiting to be sent, while another discussion is shown, and "New chat" keeps its own until its
first question creates the discussion: the texts stay across a reload of the page in the database
of the browser (a record per discussion among the settings, removed once its question is sent or
the discussion deleted, which the other tabs read again), the files for the tab, and an incognito
discussion keeps none. The texts that versions before 1.1.5 kept in `localStorage`, which a browser
shares on disk between all the sites, move into the database at the next start of the application,
so that they leave with its data.

The discussions, the projects, the passages of their documents, the images and the preferences are
kept by the browser, in its IndexedDB database for the address of the service
(`https://localhost:8443` by default, [`web/js/store.js`](web/js/store.js)); the service keeps none
of them. Another browser, another profile, or another address of the same service (`127.0.0.1`,
another port) has a database of its own, and the Data tab of the settings names the address. A
browser deletes the database of an address whole when the user clears the data of the site, and
when the disk runs short while the browser does not keep the database (the Data tab tells whether
it does). Chromium, the engine of Chrome and of Edge, also does when it finds one of the files of
the database damaged (64 bytes changed, a cut log or a removed file in the checks of this
application), and starts again with an empty database, without an error. A connection the browser
closed during a visit refuses every change until the database is opened again. The application
therefore:

- keeps a second copy of the discussions, of the projects, of the settings and of the images in the
  cache storage of the same address ([`web/js/backup.js`](web/js/backup.js)), which the browser
  keeps in other files than the database: a record saved is copied, a record deleted leaves the
  copy with its images, the deletion of everything empties it, and an incognito discussion never
  reaches it;
- marks with a setting the database the copy follows, once that database holds every discussion
  and every project of the copy, with their images that the browser reads there: a start brings
  the copy in line with a database that carries the mark, where a copy without its record is a
  deletion the copy missed, while the database the browser creates in place of a deleted one
  carries none and leaves the copy as it is, whatever it holds;
- shows a banner at its start when the copy holds discussions or projects that such a new database
  lacks, or holds in a later state, with their number and the time of the latest: one button
  restores them, with their images and the settings, another exports the copy and a third deletes
  it; they stay offered at each start until the user decides, an earlier state saved or imported
  meanwhile leaving them as they are, while a later state of one of them saved in the new database
  takes its place and a deletion by the user removes it; the restoration tells the copies it could
  not read, which stay in the copy, and a new database that lacks settings or images alone takes
  them back from the copy;
- opens the database again when the browser closed it during a visit, and compares it with what
  the tab holds: when discussions or projects are missing, a banner offers to save them again from
  the tab, their images from the copy, or to export them with those images, and the tab keeps,
  shows and edits them from its memory through the changes of the other tabs; when the database
  does not open again, the banner says so with the error of the browser, and the export holds what
  the tab keeps;
- says in a banner, with the error of the browser and the address, when the database does not
  open or cannot be read at its start, where the lists stay empty, exports the copy, and refuses
  the deletion of everything, which could not reach the database;
- keeps in the lists of the tab a discussion whose save the browser refused, saves it again after
  a delay that grows up to five minutes, and has the browser ask before the page is left while
  discussions live in the tab only.

The copy guards against the loss of the database alone: the data of the site cleared by the user,
by a rule of an organization (the policies `BrowsingDataLifetime` and `ClearBrowsingDataOnExitList`
of Chrome and of Edge, for instance) or by the browser when the disk runs short leave with the
database, the copy included. The copy takes about as much room again as the discussions, the
projects and the images in the storage the browser grants the address. The export of the Data tab
is the copy that leaves the browser, and the application asks for it: a banner reminds the user to
export once discussions or projects changed since the last export and that export is ten days old,
or, without any export yet, once the oldest of them is; "Export now" writes the file and "Later"
postpones the reminder by a day. An imported file that holds every stored discussion and project
counts as the export it is, the deletion of everything forgets the last export, and the Data tab
tells the time of the last export. A question that a suggestion of the home screen wrote, sent
unchanged, carries `"origin": "suggestion"` in the export, so that the tools that read an export can
leave these questions out without comparing their texts to the suggestions of a version.

The fields where the user writes for the model, the composer, a question being edited, the global
instructions of the settings, the instructions of a project and the memory, draw their markdown as
it is written, as the answers draw it ([`web/js/mdfield.js`](web/js/mdfield.js)): bold, italic,
struck and highlighted text (`==text==`, which the answers show highlighted too), code, headings,
lists with their bullets and their indentation, quotes, code blocks and links, their marks shown
faint, while the text stays the markdown the user writes and reaches the model as it is; the
questions of the thread show as the composer drew them. A field is an element whose text can be
edited, drawn again from its text after each change with the selection on the same characters,
and it keeps its own history of edits (Ctrl+Z, Ctrl+Y or Ctrl+Shift+Z); Enter in a list item
starts the next item, numbered after it, and ends the list after an empty item, Tab and Shift+Tab
indent the items of the selection, Ctrl+B and Ctrl+I put the marks of bold and italic around the
selection or take them away, a paste inserts plain text, and a selection dragged within the field
moves there. Beyond 4,000 characters the field draws its marks again once the typing pauses, the
browser showing the characters typed meanwhile, and a text beyond 30,000 characters is drawn
without its marks, so that typing stays immediate. The global instructions, which the
settings called personal instructions, come after the instructions of the project in the system
message of each discussion.

### Documents and context

The text of a document is extracted in the browser ([`web/js/documents.js`](web/js/documents.js)):
the Office and OpenDocument formats are ZIP archives of XML, read with the decompression of the
browser within 256 MiB of extracted XML per document (an entry that expands more than 200 times
is refused), and PDF goes through pdf.js. The text marks each page, slide and sheet with a line that
starts with `## `, which names the passages of the search and lets the tools of the agent read a
document part by part. Nothing leaves the browser but the text placed in the messages.

A click on the name of a document, in a question, in the composer or in the knowledge of a
project, shows the text its reading gave, which the model receives: the first 300 words, within
3000 characters, in a dialog that names the words left out ("… 12 345 more words") rather than
showing them, with the format, the size, the count of the words, the pages of a PDF and those
without readable text, and whether the model reads the document whole or receives the passages
closest to each question. The dialog shows the text as text, never as HTML; the images keep their
viewer.

PDF files are read by the legacy build of pdf.js, which runs in Edge and Chrome 125 and later,
with the character maps of Adobe for the fonts of Chinese, Japanese and Korean that the files do
not embed ([`web/vendor/pdfjs`](web/vendor/pdfjs)). A file encrypted with an empty password reads
like any other; a file protected by a password, or damaged, is refused with a message. A PDF made
of images only, such as a scan, has no text to extract: for a model that reads images, the
application offers to attach its pages as images, within the places the discussion has left; for
another model, a dialog says that its text cannot be read. A PDF where some pages hold images only
is added with a notice of the number of these pages, whose text is missing. The same rules apply
to the files attached to a question and to the knowledge of a project. A document of more than
100 MB and an image of more than 15 MB, attached to a question or added to a project, are refused
before they are read, with a message that names the file and the limit. The knowledge of a project
takes 100 items at most, documents and images together: its card shows their count, its button
turns off once they are there, and the files of a choice or of a drop beyond them are left out with
a message that counts them and names the first ones. A project of an earlier version that holds
more keeps them, and takes no other until it holds fewer than 100. The additions of a page apply
one after the other, each to the project as the previous one left it.

The images of a question ([`web/js/images.js`](web/js/images.js)) are reduced in the browser to
1,536 pixels on their longest side at most and kept in its database; the message gives them before
its text. A discussion keeps ten images at most in its context: the composer shows the places left,
and the images of the exchanges that a compression summarized leave the context with them and
free their places. The images of a project, ten at most, are described by the background model as
they arrive, their kind and subject in a sentence, then the text they show; these descriptions
are searched with the documents, and a question whose excerpts come from an image receives the
image itself, four at most, when its model reads images. A model that reads text only receives
the names of the images.

The search ([`web/js/rag.js`](web/js/rag.js)) cuts the documents into passages of 1,200
characters overlapping by 240, named after their document and their part. The embedding model of
the service computes the vector of each passage once, through `/v1/embeddings`, and the passages
are kept with their vectors in the database of the browser (IndexedDB), or in memory for an
incognito discussion. A heading starts a passage of its own, without the overlap of the previous
one, and names the section of the passages that follow; a short line that does not fit, such as a
row of a sheet, starts the next passage whole. A question is compared with the passages by meaning
(cosine of the vectors) and by words (BM25), each ranking over the passages near its best one: a
cosine of 0.35 at least and within 0.2 of the best, measured with Qwen3-Embedding (0.2 to 0.3
for passages that do not answer, 0.6 and more for the one that does), and a score in words of 30%
of the best at least, so that "Thanks, that is perfect!" receives no excerpt. The two rankings are
fused (reciprocal rank fusion), the passages chosen so that they do not repeat each other
(maximal marginal relevance), the passage that follows each of the three best ones added within
the budget, the consecutive passages of a document merged into one excerpt that gives the names
of the columns of a sheet once, and the documents given in the order of their best excerpt. The
passages that the questions of the context already brought are not given again, and a question of
fewer than six words is searched with the beginning of the previous one ("and in 2025?"). A
document attached to a question is indexed before its answer for 15 seconds at most: the passages
whose vectors are not computed yet are searched by their words while the queue computes them, and
an indexing that stopped (an answer stopped, a service busy, a new embedding model) goes on later
from the vectors already computed. The engine computes the vectors of every client in the same
passes and keeps these passes short while a conversation is answered, so that indexing documents
never delays an answer. The page of a project lists each document with its format, the estimate of
its tokens and the number of its passages ("MD · ≈ 265 tokens · 3 passages", "(by words)" while they
have no vectors of the embedding model), and its card of the knowledge takes the files dropped on it
as its button does, with the tokens of the documents and how the model reads them: whole in each
discussion while they are short enough, else searched for each question, so that the context of the
model does not limit their size; a file dropped where nothing takes it is refused instead of being
opened by the browser. Its discussions open from their rows, and the trash at the end of a row
deletes one, once confirmed, as the menu of the list of the discussions does: the page, the list and
the database follow. The counts of the interface take their singular and their plural
in each language (`tn()` of [`web/js/i18n.js`](web/js/i18n.js), through `Intl.PluralRules`), and
its decimals and its sizes the forms of the language ("23,5 jetons/s", "2,4 Mo").

The prompt of a question is built for the cache of the engine, which keeps the keys and values of
each conversation and computes again only the tokens that differ from what it already read
([`web/js/app.js`](web/js/app.js)):

The application sizes its automatic choices from the working context of the model: its context, as
the engine gives it, within what the computer reads in four minutes at the speed the engine measured
on the answers of the model (`prompt_tokens_per_second` of the loaded models, rounded down to a
power of two, 128 tokens per second for the processor engines until the model answered), 16,384
tokens at least, rounded to a power of two, so that a new measure changes the choices only when the
speed doubles or halves: 32,768 tokens at 128 tokens per second, 65,536 at 256, and the 262,144 of
Qwen3-VL 4B from 1,024. The documents read whole and the excerpts have times of reading of their
own, since a question waits for them. A document can still be longer than these shares: the context
of the model stays the limit of what a question holds.

The window of a discussion is the context of its model, the one the model was trained for unless the
memory of the computer brought it down, whatever the speed of the computer: 131,072 tokens for
Mistral Small 3.2 24B and 262,144 for Qwen3-VL 4B. The engine keeps the keys and values of the
discussions read, so that a discussion reads its whole context again only when they left the memory;
a generated token reads the keys and values of the whole discussion, so that the generation slows
down as the discussion grows, and a long discussion reads a larger part of its context again after a
compression, which keeps 30% of its room (about 39,000 tokens of 131,072), or once its keys and
values left the memory. The discussions keep their exchanges whole up to half of the room of the
context of their model. While the next question of a discussion of 4,096 tokens or more is written,
the application asks the engine to read the beginning of its prompt ahead in the background, once
for each state of the discussion, so that the question finds it in the cache even when its keys and
values left the memory since the last answer.

| Part of the prompt | Content | Share of the working context |
|---|---|---|
| System message | documents of the project read whole, the day the discussion started, instructions, memory | 30% and 60 s of reading at most, else the project is searched |
| Memory | short sentences on the user, as they were when the discussion started | 4% at most, 400 words |
| Summary | the exchanges that left the context, compressed by the background model | 15% and 60 s of writing at most |
| Attached document | read whole | 25% and 40 s of reading at most, else indexed and searched |
| Excerpts of a question | the passages found for it, kept with the message once sent | 20% and 20 s of reading, 2,000 to 12,000 tokens, 4 to 24 passages |
| Exchanges | the conversation, a question asked on a later day with its date | the rest, in the context of the model; the oldest leave in one step once they take half of its room, down to 30% of that room, the system message and the tools aside |
| Answer | the room kept for it | the longest answer of the settings, else 8,192 tokens with the deep reasoning and 2,048 without, a quarter of the context at most |

The tokens of a document are estimated from its characters: 3.6 characters a token in the
alphabets of Latin, three tokens for four characters of the ideographs, the kana and the hangul,
and 2.2 characters a token for the other scripts. A question that does not fit beside
the documents of its project read whole has them searched, in its discussion from then on.

The system message starts with the project and its documents, then keeps the day the discussion
started, in English, and a question asked on a later day carries its own date, so that a
discussion continued the next day keeps the beginning of its prompt. The beginning of the prompt
therefore stays the same from one question to the next: each question costs its own tokens only
(the engine reads the previous answer, as the template renders it in the history, while the user
reads it), the discussions of a project share the reading of its documents whatever their day and
their memory (the engine shares the pages of the cached prefix between the sequences), the images
of a project found for a question stay with it at the next questions, and
the compression of the oldest exchanges happens once every several questions. On the tests, the
second question of a discussion found 954 tokens in the cache and read its context in 0.5 s,
against 6.4 s for the first question. The service serves several sessions at once,
each with its own context: the requests of every session are computed together, one forward pass
serving the next token of each.

A discussion has no length limit. Once its exchanges take half of the room that the system message
and the tools leave in the context of the model, as the service counts them after each answer and
when the discussion is opened, the oldest exchanges are compressed in the background, down to 30% of
that room, the last question staying with its answer: the background model rewrites the summary of
the discussion with them, in parts that fit its working context, oldest first, keeping the facts,
figures, names, decisions, requests and open questions, and the discussion then starts with the
summary, given with its first remaining question. The documents read whole of the questions that
left the context are indexed, so that the excerpts of the next questions can come from them, and an
answer written in another tab keeps the beginning of its prompt. A question that comes before the
summary waits for it only when it does not fit without it, and a summary written while an answer is
being written in the discussion applies once that answer ends; a summary that cannot be written lets
the exchanges leave without it. One tab compresses a discussion at a time. When the last question
alone does not fit, the oldest texts lose their beginnings, at the end of a sentence: the summary
first, then the documents and the texts of the earlier questions with the results of the tools of
their answers, then the reasoning and the results of the tools of the steps of the answer being
written, then these steps whole, the oldest first and the last one staying, and the documents and
the text of the question last. An answer of the agent fits its context before each of its steps, and
a compression of the oldest exchanges happens there when it is needed; the cuts stay from one step
to the next, and a quarter of the room is freed beyond what is needed once its steps are cut, so
that the next steps keep the beginning of their prompt. A question deleted from a discussion leaves
with its answer and the documents attached to it; when it was already compressed, the summary is
written again without it.

A summary changes the beginning of the prompt, which the engine has not read yet. Once it applies
and no answer is being written in the discussion, the tab that wrote it asks the model of the
discussion for one token after that beginning (system message, summary and exchanges kept, built as the next
question builds them), so that the engine reads it in the background and the next question
computes its own tokens only; on the tests, the first question after a summary read 852 of its 869
tokens from the cache, in 0.8 s instead of 13.8 s. The request goes to the model of the function
of the discussion, whichever it is, with the priority of the work in the background (`priority`
`background` of `/v1/chat/completions`); a question, a deletion or a new compression of the
discussion stops it, and its failure is silent.

The work the application does in the background, the titles, the summaries, the memory and the
descriptions of the images of the projects, goes to the background model: the model that comes with
Albireo (`albireo-background`), or after the installer of the updates the default model of the
catalog that stands for it (see [Models](#models)), which the service keeps loaded whatever the
functions, without reasoning, the reasoning of a model that always reasons ended at once; without
it, until its download ends, the general model serves it. It samples as its authors advise, without
the presence penalty some of them give, so that the titles, the summaries and the quotes of the
memory take up the words of the discussion, and a summary that repeats its lines keeps each of them
once.

The memory of the discussions holds short sentences on the user, one after the other in one
paragraph, the lasting facts the user states about themselves that help in other discussions:
role, profession and field, organization, projects and their goals, languages, tools, frameworks,
systems and computers, level of expertise, habits of work, the way to answer (language, length,
format, style) and the standing instructions ("always…", "never…"), without the requests and the
topics of the discussions; the notes that an earlier version wrote as a list become sentences at
the next opening. It reads the questions it has not read yet, each discussion from its mark, the
discussions changed least recently first, in one pass once they are enough (three questions or
1,200 characters) and the user has been quiet for 20 seconds, at the opening of the application
included, what the background model reads in 30 seconds at most, the next questions waiting for
the next pass: the background model writes the new facts only, in the language of the interface
whatever the language of the discussions, which join the memory unless it holds them already in
other words. The memory comes to the model numbered, and a new fact that changes one of it (a new
role, another preference) names its number and takes its place; a fact said again moves to the
end, so that the facts the questions no longer bring leave first when the memory outgrows its size
(400 words), after a rewriting as a whole that fails. The sentences the user adds or changes in the
settings stay, unless the words of the user in a discussion change one of them, and the facts the
model learns keep half of the memory at least beside them. The facts written in
another language are rewritten first in the language of the interface, sentence by sentence and
numbered, a sentence the model left out staying as it was, and a change of that language plans an
update. A new fact joins only when it comes with the words of the user it rests on, which the
application finds in the questions read, accents aside and the pieces of a quote shortened with an
ellipsis in their order, in a sentence that asks nothing, or in a clause of a question that starts
by saying what the user is or does ("As a C++ developer, how do I…?", "Je suis enseignant,
comment…?"), and in a clause that does not
start with a request ("Write…", "Crée…", "Explique-moi…") unless it holds a standing instruction
("Please always answer in French"), three words or 12 characters at least, each quote serving one
fact: on the questions of the tests, the facts invented by the model that comes with Albireo went
from 7 of 16 to none of 9.
A notification, which disappears by itself, says how many facts joined, and a new question stops
an update in progress, which comes back once the user is quiet again. One tab updates the memory
at a time, by a lease of three minutes in the database of the browser: a tab closed in the middle
of an update holds nothing, the service stops the request within two seconds, and the next update
reads the same questions again, since the marks move only once the memory is saved; the lease is
renewed before each request of the background model. The tabs tell
each other the changes of the settings; an update reads the memory again before saving it and
drops its result when another tab edited, reset or turned off the memory meanwhile. The notes
leave out sensitive information (health, finances, opinions, identifiers, other people) unless
the settings keep it, and the sentences that hold a password, a key or a payment number never enter
the memory unless they do. A discussion receives the memory as it was when it started, so that its
prompt keeps the same beginning; the private discussions neither read nor feed it. The settings
show the memory, let the user edit it, turn it off and reset it; the deletion of every discussion
and every project, in the Data tab, resets it too, with the name of the user and the global
instructions. A reset stops the update in progress in every tab, and an update reads only the
questions asked after the last reset, then checks and saves the memory in one transaction, so
that it never writes back a memory learned before a reset. The background model also names
each discussion from its first question, in the language of that question, unless the user
renames it: the first words of the question stand for the title until it arrives, a title that
repeats the question is asked again in other words, and a title that could not be written (a
model that loads, a service away, a page reloaded) is asked again for two minutes, then at the
next opening of the application. One tab names a discussion at a time.

Under the line of the model, at the bottom of the side panel, a bar shows the share of the context
of its model that the discussion shown takes, with its tokens and those of that context
("Contexte 3 198 / 131 072" with Mistral Small 3.2 24B): the history the next question carries,
its system message and its tools included, as the service counts them, its images by their tokens,
over the context the engine gives the model; its help adds that the oldest exchanges are
summarized beyond half of it. The discussion is measured when it opens and again when it, its
function, its model or its toggles change, once the answer being written ends; the bar turns
orange from three quarters of the context and red from nine tenths, which only a large document
or a compression that failed reaches, since a compression starts at half of it.

The lists of the side panel show the 20 most recent projects and discussions; the search window
of each finds the others, the words in any case and accents, complete or not, in the titles first,
then in the content (questions, answers, descriptions, instructions and documents of the projects),
and shows where it found them. The About window shows the tokens read and generated each day over
30 days, each bar giving its date and its figures in the language of the interface, and, while
the web access offers the search, a line that names Wikipedia ("Web search" and "Wikipedia", in
French "Recherche Web" and "Wikipédia"); the help next to the buttons of the composer names it too
("Web search: Wikipedia"), and nothing names it while the web access is unavailable. Each answer
exports to Markdown or JSON with its question, as the
whole discussion does. The interface takes the language of Albireo, set in the window of the
computer, unless its own settings choose another. The Generation tab of the settings gives the
temperature, `top_p`, `top_k` and the length of the answers, each with a sentence that says what
it changes; a value left on automatic keeps the choice of the service, and the work in the
background keeps its own values.

The page of the third-party components, opened from About, lists the components of the web
application ([`web/vendor/components.json`](web/vendor/components.json), which
[`tools/update_web_vendor.sh`](tools/update_web_vendor.sh) keeps up to date with their versions),
those of the programs and of the engines, from the `licenses` folder of the installation, and the
installed models, each with its version, its role and its license, whose text opens in the page.

## Source tree

| Folder                   | Content                                                                      |
|--------------------------|------------------------------------------------------------------------------|
| [`engine/`](engine)      | the inference engine: runtime, kernels, scheduler, chat formats, devices      |
| [`host/`](host)          | the service: server, settings, store, models, updates, certificates, web access |
| [`common/`](common)      | the C interface of the engines, JSON, logs, platform and processor details    |
| [`windows/`](windows)    | the tray, the installer, their windows and their texts in five languages      |
| [`web/`](web)            | the web application, the Swagger page and the OpenAPI description            |
| [`resources/`](resources)| icons, images, license, version resources, models that come with Albireo      |
| [`cmake/`](cmake)        | MinGW-w64 toolchain, payload of the installer, runtime libraries of devices, downloads of the models |
| [`tests/`](tests)        | kernel, runtime, tokenizer and device tests, engine driver, benchmark          |
| [`tools/`](tools)        | build and test scripts, preparation of the models that come with Albireo, catalog, feed, publication, offline bundle, images |

## Building on Windows

Requirements: Windows 10 or 11 on x64, an access to the Internet, directly or through a proxy, and
the free space given below. The script [`tools/build_windows.ps1`](tools/build_windows.ps1) begins
with a stage, "checking the prerequisites", which checks what the build needs, installs what is
missing and prints a table of what it found and installed:

- Visual Studio 2022 or its Build Tools with the C++ workload (the x64 tools, a Windows SDK, the
  redistributable files of the C++ runtime), found through vswhere. Without an installation, the
  script downloads the Build Tools from `https://aka.ms/vs/17/release/vs_BuildTools.exe`, checks
  the signature of Microsoft and installs them; an installation that lacks a component receives it
  from its installer (`setup.exe modify`). Both need the rights of an administrator, which Windows
  asks for once the script has said so, and after a new installation the script stops, to be run
  again from a new Developer PowerShell for VS 2022.
- CMake 3.21 or later: the one of the PATH, else the C++ CMake tools of Visual Studio, installed
  with it.
- Python 3.10 or later, an interpreter that runs, the alias of the Microsoft Store passed over:
  `winget install --id Python.Python.3.12 --scope user`, else the installer of python.org 3.12.10,
  whose SHA-256 is checked, both for the user alone.
- The runtime of OpenVINO, unless `-NoOpenVINO`: the package of that interpreter, installed with
  `pip install --user "openvino>=2025.0,<2027"`, or the archive of OpenVINO with
  `INTEL_OPENVINO_DIR` set.
- CUDA and cuDNN, unless `-NoCuda`: an installed CUDA toolkit 12.8 or later with its integration
  with Visual Studio and cuDNN 9, else the redistributable archives of NVIDIA, laid out in a cache
  (below). Without Visual Studio, the installer of the CUDA toolkit adds its integration to the
  Build Tools.
- The free space of each volume that receives the build trees and the caches, estimated at 7 GB
  for the tree of the programs and of the installers, 1 GB for the one of OpenVINO, 2 GB for the
  one of CUDA, 6.8 GB for the models that come with Albireo in their cache and 4.2 GB for the
  archives of NVIDIA (1.5 GB for cuDNN alone), less what these folders hold already; the script
  stops when a volume is short.

An installation that fails stops the build with the place of its log. `-NoInstall` installs
nothing; the table then gives the command that installs each missing item, for a computer where an
administrator installs them, and the build stops when one is missing. Visual Studio alone needs the
rights of an administrator; Python, OpenVINO and the archives of NVIDIA install for the user. The
downloads take the proxy of `HTTPS_PROXY`, else the one of the system, which the script gives to
CMake and pip through `HTTPS_PROXY`, and Windows checks the servers with its certificate store, so
that a proxy of the company that inspects TLS is accepted.

The CUDA engine needs no NVIDIA card, no CUDA toolkit and no rights of an administrator. When
the toolkit, its integration with Visual Studio or cuDNN is missing, the script takes the
redistributable archives that NVIDIA publishes for Windows: CUDA 12.9.1 (the compiler, the
runtime, the headers of CCCL, cuBLAS, cuRAND, cuSOLVER and the integration with Visual Studio) and
cuDNN 9.11.0, the versions that keep the GeForce GTX 900 and 10 series.
[`cmake/cuda_redist.cmake`](cmake/cuda_redist.cmake) downloads them once, 1.6 GB, into
`%LOCALAPPDATA%\Albireo\build-cache\cuda` (`-CudaCache <folder>` puts this cache elsewhere),
checks each against the SHA-256 of the manifests of NVIDIA, downloads again an archive that does
not match, and lays them out there as a toolkit and a cuDNN folder, 4.2 GB with the archives; a
stamp in each folder makes the next builds download and extract nothing. The CUDA tree is then
configured with this toolkit as a standalone one, through the toolset `cuda=<folder>` of Visual
Studio. An installed toolkit with its
integration and cuDNN is taken first; it installs without a card too, as a custom installation
without the driver. nvcc compiles the engine for every architecture of the table below, and only
its tests on a card are skipped. A build machine thus produces an installer that carries every
engine, whatever its own hardware.

dlib is configured for one device per build tree, so the engines of the devices are built in their
own trees and join the installer through `ALBIREO_EXTRA_ENGINE_DIRS`. The script
[`tools/build_windows.ps1`](tools/build_windows.ps1) runs the whole sequence from the root of the
repository:

```
powershell -ExecutionPolicy Bypass -File dlib\dlib\external\albireo\tools\build_windows.ps1
```

The OpenVINO engines are built by default, so that every installation reaches the NPU and the
graphics processor of an Intel machine; the check of the prerequisites installs the runtime of
OpenVINO, and `-NoOpenVINO` builds without these engines (`-OpenVINO`, which earlier
versions required, is still accepted). The CUDA engine is built with the installed toolkit, else
with the archives of NVIDIA; when a download, a hash or an extraction fails, the script says why
and goes on without the engine. `-Cuda` makes that an error and `-NoCuda` leaves
the engine out. On a machine with a supported NVIDIA card, the service prefers the CUDA engine in
its automatic choice, since the card takes every product. The engines of CUDA, with cuBLAS and
cuDNN, add several hundred megabytes to the installers. A build tree
configured by a Visual Studio installation removed since, such as Visual Studio Community
replaced by the Build Tools, is deleted and configured again, as is the CUDA tree configured for
another CUDA integration (an installed toolkit, then the archives). The `bin\engines` folder of
each tree is emptied before its build, so that the installer carries the engines of this version
alone, with the libraries of the current runtimes; a build run with CMake alone packs that folder
as it is, with the engines an earlier build left there. `-NoBuiltinModels` builds without
the models that come with Albireo and `-ModelCache <folder>` puts their cache on another drive.
`-Tests` adds the test programs, `-Jobs <n>` bounds the compilations run at once on a machine with
little memory, `-CudaVersion 12.9` picks one of several installed CUDA toolkits (the archives serve
without it, or with 12.9), `-Cudnn <folder>` one cuDNN installation for an installed toolkit
(`C:\Program Files\NVIDIA\CUDNN\v9.11` for instance), and
`-CudaArchitectures` replaces the list of architectures of the CUDA engine. Of several cuDNN
versions in `C:\Program Files\NVIDIA\CUDNN`, the script takes the latest before 9.12 that serves
the toolkit, else the latest; when the cuDNN found is 9.12 or later, a CUDA 12 toolkit receives
cuDNN 9.11.0 from the archives of NVIDIA instead, 0.6 GB downloaded once and 1.4 GB in the cache,
unless `-Cudnn` or `-CudaArchitectures` is given. Each configuration sets the architectures, the
list given or the default one, never a list an earlier configuration kept, and the configuration
and the end of the script warn when the CUDA engine leaves out the GTX 900 and 10 series. After a
device tree is rebuilt by hand, delete `build-albireo/payload` so that the installer packs its
engines again. The script amounts to:

```
cmake -S dlib/dlib/external/albireo -B build-albireo-ov -G "Visual Studio 17 2022" -A x64 -DALBIREO_PROGRAMS=OFF -DALBIREO_ENGINE_OPENVINO=ON
cmake --build build-albireo-ov --config Release
cmake -S dlib/dlib/external/albireo -B build-albireo-cuda -G "Visual Studio 17 2022" -A x64 -DALBIREO_PROGRAMS=OFF -DALBIREO_ENGINE_CUDA=ON
cmake --build build-albireo-cuda --config Release
cmake -S dlib/dlib/external/albireo -B build-albireo -G "Visual Studio 17 2022" -A x64 "-DALBIREO_EXTRA_ENGINE_DIRS=build-albireo-ov/bin/engines;build-albireo-cuda/bin/engines"
cmake --build build-albireo --config Release
```

With the archives of NVIDIA, `cmake -DCACHE=<cache> -P dlib/dlib/external/albireo/cmake/cuda_redist.cmake`
lays them out first, and the CUDA tree is configured with `-T cuda=<cache>\cuda-12.9.1`,
`-DCUDAToolkit_ROOT=<cache>/cuda-12.9.1`, `-DCUDNN_INCLUDE_PATH=<cache>/cudnn-9.11.0-cuda12/include`
and `-DCUDNN_LIBRARY_PATH=<cache>/cudnn-9.11.0-cuda12/lib/x64/cudnn.lib`.

The installers are `build-albireo\bin\albireo-setup.exe`, complete with the models that come with
Albireo, and `build-albireo\bin\albireo-setup-online.exe`, the one of the updates; the script prints
their size and SHA-256. The device trees copy beside their engine the libraries it loads (OpenVINO
with the plugins of the NPU, of the GPU and of the processor, which runs the graphs of the models on
any machine, the compiler of the NPU plugin and the runtime of its graphs, the table of the tuned
kernels of the GPU plugin and the library with which TBB reads the cores of a hybrid processor, or
the runtime of CUDA, cuBLAS and the parts of cuDNN the engine uses, with the Visual C++ runtime) and
their licenses, which the installer places in its `licenses` folder; the same libraries go beside
`tests\test_offload.exe` and `tests\test_ov_graph.exe`, and the tests then run from their folder.
The random numbers and the solvers of CUDA, which dlib links and the engine never calls, are loaded
on first use only and are left out of the installation. The configuration stops when the folder of
the OpenVINO runtime or the Visual C++ runtime of Visual Studio is missing, and the build of a
device engine stops when a library the installer carries (OpenVINO, TBB, cuDNN, cuBLAS, the CUDA
runtime, the Visual C++ runtime) is found in none of its folders; with the archive of OpenVINO, TBB
comes from `runtime\3rdparty\tbb\bin`.

The CUDA engine carries the machine code of the cards of desktops and laptops from the GeForce GTX
900 series on, and the intermediate code of the newest architecture, which the driver compiles for
the cards that follow:

| Toolkit         | Architectures (`CMAKE_CUDA_ARCHITECTURES`)                             | Cards                         |
|-----------------|------------------------------------------------------------------------|-------------------------------|
| CUDA 12.8, 12.9 | `50-real 61-real 70-real 75-real 86-real 89-real 120-real 120-virtual` | GTX 900, 10, 16, RTX 20 to 50 |
| CUDA 13         | `75-real 86-real 89-real 120-real 120-virtual`                         | GTX 16, RTX 20 to 50          |

cuDNN 9.12 and later run on Turing and later cards only (GTX 16 and RTX series). A build for the
GTX 900 and 10 series therefore takes CUDA 12.8 or 12.9 with cuDNN 9.11 or earlier, the version
copied beside the engine, which the archives of NVIDIA provide (CUDA 12.9.1, cuDNN 9.11.0). The
headers and the libraries of the cuDNN given to the configuration come before those of the
toolkit, whose folder may carry another version of cuDNN. The configuration prints the toolkit,
the cuDNN version and the oldest
compute capability of the result, which the engine also checks at its start: a card below it is
reported as unusable, with its compute capability, and the other engines serve the models.

| CMake option              | Default | Effect                                                            |
|---------------------------|---------|-------------------------------------------------------------------|
| `ALBIREO_PROGRAMS`        | ON      | service, tray, installer, processor engines                       |
| `ALBIREO_ENGINE_OPENVINO` | OFF     | OpenVINO engines (dlib with `DLIB_USE_NPU`), one per family of kernels |
| `ALBIREO_ENGINE_CUDA`     | OFF     | CUDA engine (dlib with `DLIB_USE_CUDA`)                           |
| `ALBIREO_ENGINE_DLIB`     | OFF     | engine whose products go through the host code of dlib, with `test_offload`, `test_device_ops` and `bench_offload` on it (tests) |
| `ALBIREO_TESTS`           | ON      | test programs, in `<build>/tests`                                 |
| `ALBIREO_EXTRA_ENGINE_DIRS` |       | folders of engines built in other trees, added to the installer   |
| `ALBIREO_COPY_RUNTIME`    | ON on Windows | copy of the runtime libraries beside the device engines      |
| `ALBIREO_BUILTIN_MODELS`  | ON on Windows | models that come with Albireo, in `bin/models` and the complete installer |
| `ALBIREO_MODEL_CACHE`     | user cache | downloaded and converted models that come with Albireo         |
| `ALBIREO_BUILTIN_MANIFEST`| `resources/builtin_models.json` | the models that come with Albireo           |
| `ALBIREO_BUILTIN_TOOL`    |         | `albireo-builtin` of the build machine, for a cross build         |
| `ALBIREO_RUNTIME_LICENSES`|         | more license files for the `licenses` folder                      |

The programs link their C and C++ runtime statically and depend on system libraries only; the
OpenVINO engine uses the shared runtime of OpenVINO's own libraries, installed beside it.

## Building on Linux

The service, the processor engines and the tests build on Linux, which serves for development
(`--console` runs the service in the terminal, `ALBIREO_HOME` names its data folder).
[`tools/prerequisites_linux.sh`](tools/prerequisites_linux.sh) checks the tools of the build first,
CMake 3.21 or later, a C++14 compiler, make or ninja, Python 3.8 or later, git and curl, and
installs those that are missing with apt-get (Debian, Ubuntu) or dnf (Fedora), through sudo, after
naming the packages; `--dry-run` prints the command without running it, and
`tools/test_linux.sh` runs the script as its first step. The same check serves before the build of
the publication under WSL:

```
bash dlib/dlib/external/albireo/tools/prerequisites_linux.sh
cmake -S dlib/dlib/external/albireo -B build-albireo
cmake --build build-albireo -j
ALBIREO_HOME=$HOME/albireo-data build-albireo/bin/albireo-service --console
```

The Windows programs can also be cross-compiled from Linux with MinGW-w64 (POSIX threads), for
the processor engines:

```
cmake -S dlib/dlib/external/albireo -B build-albireo-win -DCMAKE_TOOLCHAIN_FILE=dlib/dlib/external/albireo/cmake/mingw-w64.cmake
cmake --build build-albireo-win -j
```

## Tests

| Program          | Checks                                                                               |
|------------------|--------------------------------------------------------------------------------------|
| `test_qkernels`  | every quantized kernel against its portable version and a reference in floats, the products of the prompts on 8-bit panels against a reference in double precision over the activations rounded to 8 bits, each token as computed in another pass, the attention by tiles against a reference in double precision, the bound of the scores of an attention (`qk_softcap()`) and the step of the state of a Mamba-3 layer (`qk_state_step()`) against their definitions in double precision, the expansion of Q6_K bit for bit with dlib, and the products of a group (`qk_matmul_group()`) against the same products computed one by one, bit for bit, for every format, 1 to 7 tokens and 1 to 12 threads, the products whatever the number of threads that share them, bit for bit, and the thread pool: every task of a section run once for 2 to 5,000 tasks, the exception of a task, two threads that open sections at once, and pools of 3, 8 and 16 threads; `test_qkernels_avxvnni` checks the kernels of AVX-VNNI, and skips the processors without its instructions |
| `test_runtime`   | the logits of a model against `tests/reference_forward.py`, and the same results whatever the cut of the batches; `synthetic` checks the attention on a tiny model, then a tiny hybrid decoder (Mamba-3 layers, differential attentions, experts in a latent space) against the logits of the reference for 24 tokens, which `tests/data/hybrid.golden` holds, on two threads and on twelve, with 8-bit keys, by passes and by steps, its sequences cut and copied at the lengths of their saved states, and the states saved along the prompts (a lone token of a prompt, the prompt after generated tokens), then a tiny Qwen4 (`build_qwen4()`: gated delta nets, attentions with an indexer whose queries read beyond a budget of 16 positions the groups it selects, per-layer embeddings of the n-grams, experts beside a shared expert) against the logits of `tests/reference_qwen4.py` for 48 tokens, two of which end a text, which `tests/data/qwen4.golden` holds, cut and copied the same ways, on twelve threads, with blocks of keys of another size and with 8-bit keys, and in three parts, in three files and in one, bit for bit, a file without its last part and a first part without the others refused, then a tiny mixture of experts (8 experts of which 3 answer a token) cut the same ways; both models give the same logits, bit for bit, in their passes of a few tokens whether the products of a layer share their parallel sections or take one each, as a model given on the command line does; also as `test_runtime_portable`, without the instructions of AVX2 in the kernels. `test_runtime hybrid-model file.gguf` writes that tiny decoder, from which `python3 tests/reference_forward.py file.gguf hybrid.golden 1 2 ... 24` computes the logits again, and `test_runtime qwen4-model file.gguf` the tiny Qwen4, with the tokens from which `python3 tests/reference_qwen4.py file.gguf qwen4.golden <tokens>` computes its logits |
| `test_tokenizer` | the tokenizer of a GGUF file against reference token sequences                     |
| `test_offload`   | the products and the layers of a device against the processor kernels, in floats then with the products of the single tokens in whole numbers over activations rounded to 8 bits, compared by their distributions, the small budget path and the measured routing; `synthetic` runs a script of passes through the attention of the device on the tiny model, against the processor, then on a card that runs out of memory and has room again (`ALBIREO_TEST_CARD_FREE_MB` gives the device a card of that many megabytes less its copies), whose copies leave it, wait for the ceiling the release left to rise (`ALBIREO_TEST_CARD_RAISE_MS` gives the period of the rise), come back, then leave it again within the period of that rise, which bounds the next rises and doubles their period; then the tiny mixture of experts and the tiny hybrid decoder, whose steps hand their products over by groups, with a device that routes to the processor (the logits of the runtime alone, bit for bit), with the measured routing and with every product on the device; then the layers of the tiny hybrid decoder on the device, its experts in single precision then in Q8_0 with a latent exit in BF16, through a script of prompts, steps of two sequences, copies and cuts, against the processor, with a pass the device fails (`ALBIREO_TEST_HYBRID_FAILURE` gives the operation that fails), a pass that lacks memory, and states the device loses, which send the sequence back to its saved state; then the passes timed against the processor, for the dense and the hybrid decoder, the device keeping the passes of a few tokens, the longer ones, both or none (`ALBIREO_TEST_TIMED_PASSES` names them), with the logits of the processor and the count of the passes of the device in each case; with a model, the measured routing follows the usual kernels or, through the layers of the device, the exact products |
| `test_device_ops` | on the processor, the lanes of the kernel of the card for Q4_K and Q6_K (`gguf_blocks::lane_products()`) against the processor kernels; the products in whole numbers of each format that has them (`tt::gguf_quantize_rows()`, `tt::gguf_matvec()` with the 8-bit form of its row, alone, in a group with biases and gated) against the same whole numbers multiplied by the processor and against the products of floats, then a dense block in whole numbers: each of its products against the processor on the same numbers, its queries and its feed-forward block from the same state against the floats, and its two graphs; then the operations of dlib on the weights in their GGUF formats (`tt::gguf_matvec`, `tt::gguf_dequantize`, `tt::rms_norm_rows`, `tt::silu_multiply`, and `tt::add` of the biases of the attention without cuDNN) against the processor kernels, for every format, with activations on 16 bytes and off them; the operations of the attention (`tt::rope_rows`, `tt::paged_kv_store` and `tt::paged_kv_gather` against the rows the processor writes, in half precision and in 8 bits, `tt::paged_attention` against a reference in double precision over heads of 32 to 256 values); the operations of the experts (`tt::expert_routes`, with scores that tie, `tt::gguf_matvec_picked`, `tt::squared_relu`, `tt::mix_rows`) and the step of a Mamba-3 layer (`tt::mamba3_step`, with the sizes of Olala mini among others, token by token then several tokens in one call) against the processor code of dlib; then the time of the products of one and of eight tokens on the matrices of a 2B model, of the attention of a generated token over 4,096 positions, of the 18 operations of a token in a block of Olala mini, one by one and chained, of the step of its Mamba-3 layer over 64 tokens, and of the 16 operations of a token in a block of a dense 4B model; the operations of the longer passes: `tt::gguf_gemm` for 64 and 130 tokens in every arithmetic the device computes with, through tiles of one row to the whole matrix, against products in double precision, with the float the halves set for a value beyond them, `tt::add_rms_norm_rows` against its definition, `tt::rope_rows` of two sets of rows against a call each, and `tt::paged_attention_rows` against `tt::paged_attention` for 40 consecutive tokens, from the start of a sequence and from position 300, in one run and in runs of seven; then their measures: the time of a launch of a kernel, chained and with the device waited for, the expansion of a tile, the products of 64 and of 512 tokens with a matrix of 9,728 by 2,560 in each arithmetic, and the attention of 512 tokens token by token and together |
| `test_model_file` | a small Qwen3 model built in memory and 144 damaged forms of it (names given twice and tensors off the alignment among them), which the loader must all refuse without allocating more than 256 MB, then a sparse file of more than 2 GiB whose last tensor lies beyond 2 GiB, read mapped and streamed, each value of that tensor checked and the logits compared with those of the same model in a small file |
| `test_engine_api` | the refusals of the C interface, three threads of requests with cancellations under the pressure of the keys and values, the unloading and the destruction during requests, one final event per request, the history of an answer read ahead of the next question, the drafts of the answers that repeat, kept, the answers being those of the model without drafts, and the scores of the texts: the same tokens after the same text scored alike, cached or not, the probabilities of the answers of one byte summing to one at most, the greedy byte the most likely, a text without an opening token, the answer of the channels format after the opening of its final channel and that of a model that always reasons after the end of its reasoning, a scoring cancelled at once, and texts scored beside answers being written whose prompts give their memory to those answers and are read again, each keeping the scores it has alone and receiving its final event alone |
| `test_sampler`   | the draws with a draft against the distribution of the draws without one, a draft the filters leave out never returned, the most likely token at temperature 0, and the pending tokens of a verification counted by the penalties as the tokens accepted |
| `test_chat_format` | the prompts of the agent mode and of each chat format against those of its template rendered by Jinja, what the model writes before an answer once the prompt closes its reasoning (`answer_open()`), the marker tokens and the parsing of the tool calls, whole or cut in pieces, the calls of Mistral with and without their identifier, the prompts of Mistral Small 3.2 (default system prompt joined with the dates, tools before the last question, identifiers of 9 characters for the calls and their results), the calls whose code leaves its quotes unescaped, the calls of Mistral and Granite 3 read to their end with a `"}"` in such code, followed by a space or not, or a marker in a string, a call followed by text or by JSON, two calls with a text between them, the calls a call cut short writes as examples, two Granite 3 calls without a marker between them, the XML parameters without their closing marker, on their lines or on one, an XML value that writes a parameter, given or not, or names one within a line, and an XML call cut inside a value, the Llama 3 answers that are no call and an earlier answer holding `</think>`; the prompts of the format of Olala (the instructions of its template for each reasoning effort, with and without tools, the effort of a request among those the model learned, the tools of a developer turn, the analyses kept along a loop of tool calls and dropped by a new question, a call and its result) and its answers read channel by channel, whole or cut in pieces, with the tools channel of a request without tools dropped, a marker inside a channel, a channel without content, a name longer than those of the channels and what a model writes after a complete answer dropped; the prompts of Qwen4 (the effort and the tools in a first system turn, the system message in a turn of its own, the reasoning of an earlier answer kept, a call and its result in a turn of the tool role, the efforts of a request and a request without reasoning) and its answers with their reasoning and an XML call |
| `test_host`      | in a data folder of its own: the files of the downloads and of the imports through no link, the refusals of the import route, the copies of models already installed, the identifiers of the imports, the replacement of a model file, the ranges of the downloads, a damaged database, the downloads of the models from a local server of official addresses, and from nowhere else (the address of a message without its query; a file of another size or of other bytes, a web page in place of a file and a server that fails, each failing the download with the address and its failure, the progress kept; a model of eight parts, one compressed, resumed with the part it lacked; a download cancelled at once; an address that answers twice 404, 410 or 451, or 401 or 403 with the error headers of the hub, by itself or through another address of its own server and without a web page, ending the download with the code `download_unavailable`, its progress and its partial files dropped and its address kept seven days, the same statuses from a web page or from another server a redirection led to, and 401 or 403 without these headers, staying failures of the transfer), the catalog and the feed of the updates from a local folder of the versions alone (the signed catalog of the repository and the signed feed of `tests/data` read from it; a file it lacks, answered with a line of text or with the page of a website, another signature, with no request to an official address), the installer of an update written through a new partial file and named once it has the size and the hash the feed names, each failure of the folder of the versions with the bounds of the tests shortened (web pages with 200 and 403, a proxy that asks for its authentication, connections reset or refused, a server that stalls or answers byte by byte) failing with the address and the failure, without exception, the local server still answering, the settings of an earlier version written again without the link of that version and the search providers, the graph of OpenVINO `auto` of a document before version 2 read `off` unless its accelerator is `cpu`, the rating of the models against the hardware (a card that holds a model, the memory that holds it and reads it fast enough at the throughput measured or at 20 GB/s, the active parameters of a mixture of experts counted from its file), the 8192 tokens of an answer of the relay of a document before version 3 read 16384, and the web access through a local server (the public addresses on both sides of each range, the addresses refused before any connection, a page, a text cut at 2 MB, a type refused, the PDF files above 20 MB, a redirection to a private address, the search of Wikipedia, the refusals offline, with the web access turned off and without provider), and the relay (its secret kept out of `settings.json` for its provider, address and user, the model and the key of the other providers kept beside it, the profiles typed for the other providers kept by one change, the account of GitHub Copilot kept from its sign-in, read again at the next start and found again at the return to their provider, the relay turned off in between, the mask of a key refused for another provider or another address, the substitutes of an answer cut anywhere restored at the boundaries of words, the memory of the pseudonymization served again, bounded and forgetting, the requests of an engine of OpenAI, of OpenAI itself through its Responses interface (its roles, its image, its effort, the summary of its reasoning and its commentary, its search of the web with its sources, an answer cut at its bound, the summary then the stream refused to an account and left out from then on, a key quoted in part masked), of Ollama and of Claude to a local server that answers as each and as Pseudalis, the texts and the descriptions of the images sent pseudonymized, a refused key, an account without credit, the sign-in to GitHub Copilot through a local server that answers as GitHub (an application unknown or whose device flow is off, the code to type, the token that goes to the settings with its account and its base and never to the state of the sign-in, a sign-in refused), the models of chat of its account with their traits, the default one given to the profile of the sign-in, and `auto` of the earlier versions answered by the default one through the chat completions and replaced by it in the settings, a model of the responses alone, a token refused, which leaves the relay waiting for a new sign-in until another token, and an answer whose token GitHub Copilot refuses naming the refusal, the endpoints of a resource of Microsoft Foundry on its hosts of Azure and through a gateway, the deployments of its models of chat with the traits of the models known, a model fine-tuned with those of its base and without the models of the responses alone, a model of another publisher that reasons keeping the sampling of its request, a key it refuses named without the key nor the resource, its chat completions with the level of effort and without the sampling of a model that reasons, a deployment of another model with the traits of the settings, its messages for a model of Anthropic, and its key kept to its endpoint, the substitutes left in the answer for a check, an address without `/v1` or with the path of an operation reaching the interface at `/v1`, the codes, statuses and messages of the failures of the test, the refusals of the tools, of the offline mode and of a missing key, offline an engine of this computer answering with Pseudalis while the downloads are cancelled and the providers of the Internet and the public addresses refused before any connection, and a log that names no key and no value), and the storage of the browsers that the uninstaller deletes (the names Chromium and Firefox give to the origins of the application, the profiles of an account, those of Firefox through its folder and its `profiles.ini`, the ports that the copy or the database of the application mark, profile by profile, the folders of the origins deleted and those of the other sites kept, a link inside a folder taken away alone, and a link on the way from the folder of the account refusing the deletion, the links on systems other than Windows) |
| `test_relay_answers` | the texts in the form of a tag found with their bounds, the check left out by the types of Pseudalis alone; the values of the tags of a request restored in an answer cut anywhere, a tag made up or changed by the external engine giving its body, which gives the value of a tag of the request, the check of what left keeping the tags of the request, and a tag of the request without its value staying as it is; through a local server that answers as Pseudalis and as an engine of the interface of OpenAI, a value of the system message alone coming back as its value or as its tag for the check, the instruction on the tags at the end of the system message with the tags and never with the substitutes alone, an answer without pseudonymization as the engine wrote it, and the log that counts the tags given as their body and names no value |
| `engine_chat`    | drives an engine library through its C interface: chat, images with their projector (`--image`, `--detail`), tools, the results of the tool calls given back to the model as the agent mode gives them (`--tools --tool-result`), reasoning and its budget (`--budget`), the sampling the authors of the model advise (`--temperature auto`) and a presence penalty (`--presence`), the drafts of the answers (`--draft N`, 0 for none) and the products of the prompts on floats (`--floats`), the threads (`--threads`) and the time they wait for the next parallel section before they sleep (`--spin`, in microseconds), the device of the OpenVINO engine over `DLIB_NPU_DEVICE` (`--device`, written to the environment block of the process, which dlib reads on Windows whatever the runtime of C of the program), its graph (`--graph off\|auto\|on`) and the cache of the engine where the graph writes its weights (`--cache-dir`), parallel requests, turns with pauses (`--turns --pause`), embeddings compared with a reference; it ends without unloading the engine of a device, as the service does |
| `bench_runtime`  | the tokens per second of the runtime as `llama-bench` of llama.cpp measures its own: a prompt of 512 tokens drawn at random, read in passes of the size of the engine with the logits of the last token of each (`pp512`), and 128 tokens written one pass each from an empty sequence (`tg128`), each test run once unmeasured then 5 times, with the mean and the standard deviation of its repetitions; neither a tokenization nor a sampling counts. `--threads 8,24` runs the tests for each number of threads, `--prompt`, `--generate`, `--repetitions`, `--batch` and `--depth` (positions the sequence holds before each test) set them, `--parallel` adds the steps of several sequences in one pass, each after the first tokens of a prompt, 64 at most, `--kv` gives the format of the keys and values, those of the engine by default, and `--floats` computes the prompts on floats; also as `bench_runtime_avxvnni`. A tree with a device engine builds it as `bench_offload`, which hands the layers to the device as the engine does (`--routing`, `--device`, `--offload-mb`, `--precision` for the arithmetic of the products of the longer passes): its unmeasured runs hold the probes and the measures of the first passes, and it prints the log and the statistics of the device |
| `test_ov_graph`  | the graph of OpenVINO of a model against the processor runtime (OpenVINO tree): the logits of a prompt read by passes and of single steps, compared as distributions, with the hidden states; a sequence cut inside its positions and read further, against the processor runtime and against a new sequence of the same runtime that reads the same tokens, which the cut sequence of the graph has to match within a divergence of 0.01, a second sequence that copies the start of the first, both stepping in one batch, then again after `trim_memory()`; with Qwen3-VL, an image of 4 x 4 tokens with multimodal positions and DeepStack slices; the speeds of both runtimes and the memory the graph takes; `-mask` gives the processor the graph of the other devices, whose attention takes the causal mask as an input, `-f32` has the other devices compute in single precision rather than in half precision, and `-dq` leaves their plugin its default, which rounds the inputs of the products of the long passes of a prompt to 8 bits; a comparison whose largest divergence exceeds 0.1 names its pass or step and the most probable tokens of both runtimes with their probabilities. `test_ov_graph model.gguf [device] [threads] [f16\|u8][-mask][-f32][-dq] [prompt] [chunk] [steps]` |
| `test_publish_release.py` | the publication of a version by `tools/publish_release.py`, with a chain of the website played by a script, which publishes the feed, the catalog and the installers of its folder of the publication, and a local hosting: the refusals before anything is written, each told in one line (a folder without the chain, an installer of another version or of another folder, a key of another pair, notes that are no texts by language, a catalog whose signature fails or that tells no time, the feed of a later version or a later catalog in the folder of the publication or on the website, a website that cannot be read or answers with a page), the release notes of the sources taken by default, the seven files written under hidden names, each copy compared with its source, a link at one of these names never written through and the names a run cut short left removed, a signature of the feed that fails or is the one of another key, a failure at the first name, which leaves the folder as it was, and one after it, told with what the folder holds and completed by the same command, the order of the names, another build of one version and of one size, the two commands of the chain on the terminal of the publisher, the check of what the hosting serves (another signed file, a signature that fails, another size, another installer by the list of the files, a later version, a redirection, a feed served after a moment), `--deposit`, `--dry-run`, the catalog alone with `--catalog` (a feed that is not the one served, an installer the folder lacks), the note on a catalog that Git does not hold yet, the offline bundle of `tools/make_offline_bundle.py` from the hosting and from a folder, and no name of a session, of a password file or of a setting of the website in the program; `test_linux.sh` runs it |

[`tests/make_moe_model.py`](tests/make_moe_model.py) writes a small mixture-of-experts model with a
chosen number of experts, whose logits by `tests/reference_forward.py` are a reference of
`test_runtime`: `python3 tests/make_moe_model.py moe.gguf 256 16` gives 256 experts per layer of
which 16 answer a token.

`test_offload model.gguf CPU` validates the OpenVINO engine on a machine without NPU, with the CPU
plugin of OpenVINO; `ALBIREO_ENGINE_DLIB=ON` builds the same tests on the host code of dlib, which
runs the layers of a dense model as the card does. A fourth argument gives the megabytes of the
copies of its first pass, so that the layers of a larger model run there on a computer whose
automatic budget does not hold them: `test_offload qwen3-vl-4b-instruct-albireo.gguf "" 2 2400`.

Two scripts run these programs and the service, then print one line per step with its result:

```
bash dlib/dlib/external/albireo/tools/test_linux.sh
powershell -ExecutionPolicy Bypass -File dlib\dlib\external\albireo\tools\test_windows.ps1
```

They take `~/models/Qwen3-0.6B-Q4_K_M.gguf` and `~/models/Qwen3-Embedding-0.6B-Q8_0.gguf` by default
and skip the steps whose model or build tree is missing. The Linux script runs `test_offload` and
`test_device_ops` through the host code of dlib when its tree holds the validation engine, that is
once it was configured with `-DALBIREO_ENGINE_DLIB=ON`
(`cmake -S dlib/dlib/external/albireo -B build-albireo -DALBIREO_ENGINE_DLIB=ON`, which the tree
keeps); a tree without it skips these two steps and says so. The service ignores that engine, which
serves the tests alone. The Linux script runs a service offline in
a data folder of its own, on the port `ALBIREO_TEST_PORT` (18443 by default), sends it the model
through the upload route, checks that the route of the paths refuses a plain file, runs the tests of
the service (`test_host`) and of the answers of the relay (`test_relay_answers`), asks a question
through the OpenAI interface, gives the code function to the model and takes it back, the model
keeping its general function, checks the refusal of a function the model does not serve, of an
unknown function and of a function that is no text, asks
the question again, gives the relay a key, which `settings.json` never holds and the settings mask,
gives another provider a key of its own, goes back to the first one with the mask of its key, both
kept, has that mask refused for a provider without key and the relay refused offline, then has a
sentence read aloud; the Windows script runs `test_host` in the folder of its logs, asks the
installed service a question, the vectors of two texts, the state of the relay without its address
nor its key, and a sentence read aloud, and tests the OpenVINO and CUDA engines when their trees
exist (`-Device GPU` or `-Device NPU` for `test_offload`, CPU by default). Both have a sentence read
by `albireo-speech` of the build tree. The engine steps of the Windows script run with the `PATH` of
the service, System32 and the Windows folder only; the Linux script gives the service 30 seconds to
stop, then kills it. Their exit code is the number of failed steps.

## Installation

A build gives two installers. `albireo-setup.exe` is complete: it carries the models that come with
Albireo and installs a computer that answers at once, without network. `albireo-setup-online.exe` is
the same program without them: the updates take it, and on a new computer the service downloads the
default models of the catalog, the language one standing for the model that comes with Albireo.
Windows runs no program of 4 GiB or more: when the program and its models would reach that size, as
the complete installer does with the libraries of CUDA and of OpenVINO, its models lie beside it in
`albireo-setup.models`, and the installer carries a reference to that file, its size, its SHA-256
and the text of its manifest. The two files travel together and are renamed together
(`albireo-setup-complete-<version>.exe` and `albireo-setup-complete-<version>.models`); an
installer that a browser renamed also finds the file under the second name. The website publishes
the installers of each version under these names, `albireo-setup-online-<version>.exe` for the one
without models, and offers them on its downloads page, https://cydral-technology.eu/en/downloads/.

When the file of the models is missing beside the complete installer, the installer downloads it
from the folder of the versions of the website before anything else, through the proxy of the
user, in a window that shows the progress, the speed and the time left in the language of the
installer. Its Stop button ends the installer and keeps the part downloaded, which the next start
completes with a request of the bytes that follow. The file takes its name beside the installer
once its SHA-256 is the one of the reference, and a file whose hash differs is downloaded again
from its start. `/models-url <address>` takes the file from another address, a copy on the local
network for instance, checked the same way, and `/silent` downloads it without a window. An update
over an installation whose models are all in place downloads nothing.

The wizard asks for the language, the license, the folders of the programs, of the data and of the
models, the options (start with Windows, desktop shortcut, trust of the local certificate, the
computer without Internet access, port), then installs, registers the service and starts the tray.
The command line covers the other cases; the options it does not give keep the values of the
installation in place:

```
albireo-setup /silent [/dir <folder>] [/data-dir <folder>] [/models <folder>] [/port <port>] [/offline]
albireo-setup /uninstall [/silent] [/keep-data]
albireo-setup /models-dir <folder>
albireo-setup /service start|stop|restart
albireo-setup /lang en|fr|de|it|es
albireo-setup /models-url <address> [/silent ...]
```

`/service stop` turns the start of the service with Windows to manual, unless an administrator
disabled it, then stops it; `/service start` turns it back to automatic, delayed after the start of
the system as the installation registers it, then starts it; `/service restart` stops the service
and starts it with its automatic start.

The data folder, `C:\ProgramData\Albireo` by default, may be placed elsewhere at the
installation. Its place is recorded for the machine (`DataDir` under `HKLM\Software\Albireo`,
which the programs read before the system variable `ALBIREO_HOME`), with the place of the models
(`ModelsDir`) and whether the installer made that folder (`ModelsDirOwned`), so that the
service, the tray, the updates and the uninstallation find them; an update keeps them. A silent installation that
refuses a folder says why in `%TEMP%\albireo-setup.log` and leaves nothing behind; a new installation
that fails, the start of its service included, removes the folders it created and empties those it
found empty, its log then going to `%TEMP%\albireo-setup.log`. The end of
each installation, update or removal is written in `<data>\logs\setup-result.json`, which a
tray restarted by the installer reports (`--setup-result`).

The installer started from an offline bundle (see [Computers without network](#computers-without-network))
copies into the import folder, which the service reads at its first start, the catalog of the
bundle when it bears the signature of Albireo and the models this catalog lists, each checked
against its hash. The option "This computer has no Internet access" of the wizard, or `/offline`,
sets the service offline from the start.

The folder of the data must lie on a local fixed drive, which most external hard drives and SSDs
are and most USB keys are not (`folder_not_fixed`), those of the programs and of the models on a
local drive, each on a drive that answers (`folder_drive_unavailable` for a drive locked by
BitLocker, empty or not ready) and whose file system keeps permissions, NTFS or ReFS; the installer
refuses a folder of an exFAT or FAT32 drive (`folder_no_permissions`, which names the file system),
a drive root, the folders of Windows and of the users, a folder that holds them, a link made by
another account, a program or data folder on whose path another account could rename a folder
(`folder_parent_unsafe`, which names that folder), or whose drive root belongs to another account
or lets other accounts delete or rename what it holds, as a root open to everyone does
(`folder_root_unsafe`), a program or data folder that is neither empty nor an installation of
Albireo, or that lies inside Windows or the profiles of the users, and a models folder inside the
folder of the programs, or that holds it (`folder_overlap`), in the wizard as with
`/silent /models` and `/models-dir`. On an external NTFS drive whose root keeps the permissions Windows
gives a drive it formats, the folders of the programs, of the data and of the models can lie below
a new folder at the root, `E:\Albireo` for instance, which the installer creates with them. It
gives the folders it creates or takes over, and the parent folders it creates for the programs,
the data and the models, the rights of the data folder (writing for the administrators and the
service only), checks the path of the programs and of the data again once their folders exist, so
that a folder another account made on it meanwhile stops the installation, and records the files
it installs in `albireo-files.json`. The service refuses the same drives without permissions for
its data folder and its models folder, a models folder there leaving the models to the data
folder, and loads a model only from a folder that SYSTEM and the administrators alone may change,
its projector included: a model left in a folder that another account may write in, or in a
folder put in the place of the models folder, stays unloaded with that reason.

The uninstallation stops the tray of every session, the service and the programs of the
installation folder, removes the trust of the local authority and the certificates, then
deletes the whole installation folder, the files added there since included, and itself, through
a copy that ends the work once it has quit. It then deletes the whole data folder, with the
storage the browsers keep for the web application, unless the box of the uninstallation page, or
`/keep-data`, keeps the models, the settings, the logs and the discussions for a later
installation, which finds them again (`/purge`, which earlier versions needed, is accepted and is
the default). The entry of the installed programs is removed last, so that an interrupted
uninstallation can run again. A models
folder placed elsewhere goes whole when the installer made it or found it empty, else only the
models Albireo put there. The uninstallation removes only the folders recorded at the
installation, never a drive root or a folder of Windows or of the users, and takes the links
and junctions it finds away without following them. The copy of the installer kept in the folder
of the programs only uninstalls, and the installer refuses to uninstall when no installation is
registered.

The storage of the browsers goes for every account of the computer, its profile folder and the
folders of application data that the registry of a signed-in account places elsewhere, in each
profile of Microsoft Edge, Google Chrome, Chromium, Brave, Vivaldi, Opera and Yandex Browser, of
the Chromium family, and of Firefox, LibreWolf, Waterfox, Floorp and Zen
([`common/browser_storage.h`](common/browser_storage.h)): the IndexedDB database and the cache
storage of `https://localhost`, `https://127.0.0.1` and `https://[::1]` at each port the service
served, which its settings and its database record (`served_ports` from version 1.1.5 on), and,
for a profile alone, at the ports whose storage holds the copy `albireo-copy` or the database
`albireo` of the application there. Each folder first moves aside within its profile, which
Windows refuses while a browser holds one of its files open: the wizard then names the browsers
and their accounts, asks to close Albireo in them, and tries again. `/silent`, and Cancel in the
wizard, leave those folders whole, named on the last page with the way to delete the data of the
site from the settings of the browser, and in the log, which goes to `%TEMP%\albireo-setup.log`
when the data folder leaves while something stays. The deletion goes through handles opened
within each folder, takes the links away without following them, and leaves nothing for the
restart of Windows: the folders of an account are its own to change until then. The key
`Software\Albireo` of the accounts signed in, the preferences of the icon, goes as well. The local
storage of a Chromium profile, a single database for all the sites, stays as it is: the drafts that
a version before 1.1.5 kept there leave it once the application of version 1.1.5 or later has
opened in that browser.

### Updates

The installer finds the installation in place through the entry of the installed programs and its
service, and updates it instead of installing a second copy: the wizard opens on "Albireo
<version> is installed in <folder>", goes from the license to the update, and keeps the folder of
the programs, the settings, the models, the certificates and their trust, the token of the tray,
the shortcuts and the start of the icon; the entry of the installed programs and the service are
rewritten in place. A newer version in place is left as it is. `/silent` updates the same way,
the options given joining the settings, and `/update /silent` is the update the service starts.
The installer checks the free space before it stops the service, writes every new file beside
the old one, then swaps them all, setting aside the files of the engines, of the web application,
of the licenses and of the voices that the new version no longer carries; the new service must
then run and listen on its port within two minutes. Until then the previous files stay aside, and
a failure, the start of the new service included, puts them back with the entry of the installed
programs and restarts the service that was running, whose recovery actions are suspended during
the update; once the new service answers, the files set aside are deleted, with the folders they
leave empty. A models folder that an earlier version accepted inside these folders keeps its files.
An update keeps the start type an administrator chose, and a disabled service stays stopped.
`/update /silent` updates only an installation in place, never with an older version, and a
service waiting for its deletion stops the installer before anything changes.
The models that come with Albireo are copied only when they differ from those in place, their
hash checked; an update by the installer without models keeps them.

Two ways to update an installed computer:

- by hand: start the new `albireo-setup.exe`, or `albireo-setup-online.exe`, and follow the
  update wizard;
- automatically: once a version is published (see [Publishing a version](#publishing-a-version)),
  the service reads the signed feed at its start and every six hours on the website of Cydral
  Technology, downloads the installer without models in the background from the same folder, checks
  its size, its SHA-256 and the signature of the feed, and the menu of the icon offers "Install
  version <version> and restart"; otherwise the update is installed at the next start of the
  service. "Check for updates" asks the feed at once. A check that cannot download from the website,
  which is out of reach for a while or which a computer that wakes from sleep calls before its
  network is back, comes again 15 minutes later, then after twice the previous wait each time it
  fails again, six hours at most. Meanwhile the menu names the failure in a few words under "Check
  for updates" (website unreachable, update not online yet, update failed), and that entry opens its
  whole text. The versions up to 1.0.24 read their updates elsewhere, in a storage space that no
  longer receives them: they are updated by hand, once, with an installer of the website.

An update stops the service for some minutes: the service stops, the installer copies the programs,
configures them and starts the new service. The installer of an update made out of sight writes its
steps in `<data>\logs\setup-progress.json` (the version, the version it replaces, the step `stop`,
`copy` with its progress, `configure` or `start`, and the time of its last change), which it removes
at its end. Meanwhile the icon blinks gray and lit, its tooltip names the step, "installing version
1.1.9: copy of the programs, 45 %", and it gives no warning that the service does not answer: the
warning comes once the steps stop changing for ten minutes, or once the update has ended without a
service that answers. The entry of the menu that installs the update announces these minutes. Once
the new service answers, the installer starts the icon of the new version in the session of each
user whose icon of the previous version runs, with the rights of that user (`albireo-tray --replace
--updated <previous>`): that icon asks the icon that runs for its version, closes it when it is
older, an icon earlier than 1.1.1 answering nothing, and takes its place, then tells "Albireo
<version> runs, in place of version <previous>". An icon of 1.1.1 or later that sees a newer service
also starts again from its program file, whose version it reads from the bytes of the file: for its
own path, the loader of Windows gives a running program the resources of the program in memory, so
that the icons up to 1.1.0 never saw their new program and kept their windows of the previous
version until a restart of the service from their menu. The update from 1.1.0 runs under the icon of
1.1.0, which does not read the steps of the installer and may still warn during that update.

## Settings

`settings.json`, in the data folder, holds the settings, the password of the proxy apart; the tray
changes them through the administration interface, a new port being opened once before it is saved,
and the service restarts when a change requires it. A `settings.json` of an earlier version is read
without error: the settings this version lacks (`public_link`, `web_search_url`, `web_search_key`)
and another provider of the search, read as `wikipedia`, leave it at the next start, and
`web_search.secret` is deleted. The file carries the version of its document, `settings_version`,
3 since 1.0.23, by which the defaults of an earlier version give way to those of this one.

| Key             | Default | Meaning                                                                   |
|-----------------|---------|---------------------------------------------------------------------------|
| `port`          | 8443    | port of `https://localhost`; a port the service cannot open at its start gives way to the last one it served on |
| `models_dir`    | `""`    | folder of the models, `<data>\models` when empty                          |
| `language`      | `auto`  | `auto`, `en`, `fr`, `de`, `it`, `es`                                      |
| `engine`        | `auto`  | `auto` (the accelerator of the computer: cuda, else `openvino:both`, `openvino:gpu` or `openvino:npu`, the processor computing what its device does not take; the processor engine, the fastest measured or the one of the richest kernels, when no accelerator is usable or when a measure found the accelerator slower), `best` (the fastest measured), or a variant |
| `accelerator`   | `auto`  | `none` (the processor engine), `npu`, `gpu`, `both`: the device of the engines that have several; `cpu`: the graph of OpenVINO on the processor when `graph` is not `off`, else the processor engine |
| `v2ram`         | true    | extended device memory of the CUDA engine                                  |
| `v2ram_max_mb`  | 0       | size of its file in megabytes, 0 for automatic; a size lets the copies of the weights go beyond the card into it; on a volume without sparse files (exFAT, FAT32), the budget and half of the free space at most |
| `device_mb`     | 0       | memory of the device for the copies of the weights, 0 for automatic       |
| `threads`       | 0       | threads of the engine, 0 for the physical cores, performance and efficient alike |
| `context`       | 0       | context of the models, 0 for the trained one, brought down when the memory the system can commit cannot hold its keys and values |
| `max_sequences` | 4       | requests computed together per model                                      |
| `kv_mb`         | 0       | memory of the keys and values, 0 for two contexts within the memory the system can commit, a reserve left |
| `kv_type`       | `auto`  | keys and values: `q8` (8 bits, the keys rotated), `f16` (half precision), `auto` (`q8` for the language models whose heads hold whole groups of 32 values) |
| `graph`         | `off`   | graph of OpenVINO of the OpenVINO engine: `off` for the processor runtime and the products of the devices, `auto` for the models it computes, with the choice `openvino:cpu`, `on` required, without the choices `openvino:npu` and `openvino:both`; `auto` in a `settings.json` written before version 1.0.21 reads `off`, unless `accelerator` is `cpu` |
| `draft_tokens`  | 4       | tokens of the drafts an answer verifies per step, 0 to 6, 0 for none      |
| `integer_prompt` | true   | products of the prompts on 8-bit integers (Q4_0, Q4_K, Q5_K, Q6_K, and Q8_0 with VNNI), `false` on floats |
| `check_updates` | true    | checks the feed at each start and every six hours                          |
| `offline`       | false   | no connection: catalog, models and updates come from imports              |
| `proxy`         | `""`    | `""` for the proxy of the system (`HTTPS_PROXY`, then WinHTTP), `none`, or `http://[user:password@]host:port`; the settings give the password as `********`, kept in `proxy.secret` |
| `web_access`    | true    | the web access of the Web button, `false` turns it off (see [Web access](#web-access)) |
| `web_search`    | `wikipedia` | provider of the search: `wikipedia`, or `none` to turn the search off |
| `relay`         |         | the relay to an external engine, off by default (see [Relay to an external engine](#relay-to-an-external-engine)); its key or password is given as `********`, kept in `relay.secret` |
| `active`        |         | the model of each function: `general`, `code`, `security`, `embedding`     |

## Interfaces

The interface compatible with OpenAI takes no key: the service listens on the loopback interface
only and refuses the requests whose `Host` or `Origin` names another site. The `model` field takes
the identifier of a loaded model, a function (`general`, `code`, `security`, or `albireo-code` and
its siblings), `albireo-background` for the model that comes with Albireo or the default model of
the catalog that stands for it, or `auto`; the `model` of `/v1/embeddings` takes
`albireo-embedding`.

| Route                                    | Use                                                       |
|------------------------------------------|-----------------------------------------------------------|
| `GET /v1/models`                         | loaded models and the aliases of the functions, `albireo-background` included |
| `POST /v1/chat/completions`              | chat, streaming, tools, `reasoning_content`, images       |
| `POST /v1/completions`                   | completion of a prompt                                    |
| `POST /v1/embeddings`                    | vectors of texts, float or base64, `dimensions` to shorten them |
| `POST /v1/audio/speech`                  | a text read aloud, WAVE or PCM, 16-bit mono at 16 kHz     |
| `GET /albireo/v1/speech/voices`          | voices of the speech synthesis                            |
| `GET /albireo/v1/status`                 | host, engine, statistics, models, downloads, updates      |
| `GET /albireo/v1/models?lang=fr`         | catalog and installed models                              |
| `GET /albireo/v1/engines`                | engine libraries, options and measures                    |
| `POST /albireo/v1/count`                 | tokens of a conversation for a model                      |
| `POST /albireo/v1/score`                 | log probability of each token of an answer or of a text, 262,144 tokens at most, and the bytes of each token; the scores of a model whose weights are quantized, or of Qwen4, may vary with the passes that read the text, as its answers do: mostly in their last digits, more where a choice of experts or of positions that nearly tie changes |
| `POST /albireo/v1/web/search`            | a search of Wikipedia (see [Web access](#web-access))     |
| `POST /albireo/v1/web/fetch`             | a page of the web at a public address, its bytes in base64 |
| `GET /albireo/v1/licenses`               | license texts of the `licenses` folder of the installation, with the versions the service knows |
| `GET /albireo/v1/licenses/<file>`        | one of these texts, 1 MB at most, a file of that folder only |
| `/docs/`                                 | Swagger page of the interface                             |

The sampling of every model goes through the sampler of Albireo, whatever the architecture of the
model and the engine: `temperature`, `top_p`, `top_k`, `min_p` and the penalties apply the same way
to all of them. The settings a request leaves out take the values the authors of the family of the
model advise on its card, for a request of text alone or with images as the cards of Qwen3-VL
distinguish them, or the temperature of the use and of the evaluations their cards describe for
CyberSecQwen 4B, the Foundation-Sec models and DeepSeek-R1 Distill Llama 8B, `min_p` being 0 for all
of them. A Thinking model of Qwen3-VL whose reasoning the engine ends at once answers as a model
without reasoning, with the values the authors of Qwen3 advise for that mode. The "Generation" tab
of the web application leaves them out while its settings stay on automatic:

| Models                                   | `temperature` | `top_p` | `top_k` | Penalty                                   |
|------------------------------------------|---------------|---------|---------|-------------------------------------------|
| Qwen3-VL Thinking, text alone            | 1             | 0.95    | 20      | `presence_penalty` 1.5 over the answer    |
| Qwen3-VL Thinking, with images           | 1             | 0.95    | 20      | none                                      |
| Qwen3-VL Thinking, reasoning ended at once | 0.7         | 0.8     | 20      | `presence_penalty` 1.5 over the answer    |
| Qwen3-VL Instruct, text alone            | 1             | 1       | 40      | `presence_penalty` 2 over the answer      |
| Qwen3-VL Instruct, with images           | 0.7           | 0.8     | 20      | `presence_penalty` 1.5 over the answer    |
| CyberSecQwen 4B                          | 0.3           | 0.8     | 20      | none                                      |
| Qwen3 without reasoning                  | 0.7           | 0.8     | 20      | none                                      |
| Qwen2.5                                  | 0.7           | 0.8     | 20      | `repeat_penalty` 1.05 over 64 tokens      |
| Foundation-Sec 1.1 8B and 8B Reasoning   | 0.3           | 0.95    | 20      | none                                      |
| DeepSeek-R1 Distill Llama 8B             | 0.6           | 0.95    | none    | none                                      |
| Granite 4.2, with and without reasoning  | 1             | 0.95    | none    | none                                      |
| Olala 1.0 mini, with and without reasoning | 0.8         | 0.9     | 40      | none                                      |
| Ministral 3                              | 0.1           | 1       | none    | none                                      |
| Devstral, other Mistral without reasoning | 0.15         | 1       | none    | none                                      |
| Other models, while they reason          | 0.6           | 0.95    | 20      | none                                      |
| Other models                             | 0.7           | 0.9     | 40      | none                                      |

`top_k` keeps the most likely tokens, at most 1,024 even with 0; a value outside 0 to 1024, or
one that is not a whole number, is refused with 400. At temperature 0, the most likely token is
taken, which `top_k` 1 gives too. `repeat_last_n` gives the tokens the penalties read: the last 64
by default, the end of the prompt included as the reference servers read it, and -1 for the whole
answer alone, neither the prompt nor the end of a reasoning the engine writes. The engine refuses the other values out of their
bounds: `temperature` 0 to 10,000, `top_p` and `min_p` 0 to 1, `repeat_penalty` above 0 and up to
100, `presence_penalty`, `frequency_penalty` and the values of `logit_bias` -100 to 100, each stop
sequence 1,024 bytes at most. A pass that the memory of the system cannot hold ends its requests
with `out_of_memory` and gives back the pages of the cache.

With `tools`, the calls a model writes in the form of its template come back as `tool_calls`,
whole, with the arguments as the model wrote them, a line break left raw in a string repaired;
the parser of Qwen3 also takes a call between code fences, several objects in one call, a closing
character in excess and a call left open at the end of the answer. The small models leave at times
the quotes of the code they pass unescaped (`win_msg = ""`, `print("a", "b")`): a quote then ends
its string when the rest of the call reads as JSON, the arguments being an object whose members are
parameters of the tool the call names, each once, and the name of the call an identifier, so that
the dictionaries of the code do not pass for arguments; the other quotes are escaped. A call that
no such reading completes, within a million steps of the search, comes back as the text of the
answer. The calls of Granite 4.2, in the XML form, come back as JSON arguments, each value typed by
the definition of the tool. The calls of the Mistral models keep the identifier the model gives
them (`[CALL_ID]`), and arguments that are not a JSON object leave the text as the model wrote it.
A Llama 3 answer is a call only when it is a JSON object, or a list of them, naming tools of the
request; any other answer, JSON or not, comes back as its text, as the model wrote it.

Each form of the calls has its end, up to which the text of a call is read whole as above, so that
the quotes a model leaves unescaped never decide where a call ends. The forms without a closing
marker run to the next marker before which the JSON of the call reads, or to the end of the answer:
a `"}"` in code after an odd number of unescaped quotes no longer ends the arguments of a Mistral
call early, and a marker that a string of the arguments writes leaves the call whole, the calls that
an answer cut short writes as examples staying in its text. A JSON value that reads as written and
that the end of its line or another value that reads follows ends the call there, the text after it
going back to the answer, after the calls of the values that follow it in the list forms. A text on
the same line that holds a quote continues the code, as in `out += "} else {";`, so a text that the
model writes after a call on its line, and that ends as JSON does, is read with the call; a text
without a quote between a call and the next marker goes back to the answer. The text of a call that
no reading of the whole completes goes back to the answer from the end of its JSON:

| Format                         | Calls                                                        | End of a call                       |
|--------------------------------|--------------------------------------------------------------|-------------------------------------|
| ChatML (Qwen3, Qwen3-VL, Qwen2.5) | `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` | `</tool_call>`, else the end of the answer |
| Granite 4.2, Qwen3-Coder       | `<tool_call><function=name><parameter=key>...` (XML)         | `</tool_call>`, else the end of the answer; a function at `</function>`, a parameter at `</parameter>`, else at the next parameter of its function or at `</function>` |
| Mistral                        | `[TOOL_CALLS]name[ARGS]{...}`, `[TOOL_CALLS][{...}]`         | the next marker, else the end of the answer |
| Granite 3                      | `<\|tool_call\|>[{...}]`                                     | the next marker, else the end of the answer |
| Llama 3                        | the whole answer, a JSON object or a list of them            | the end of the answer               |

The XML form is read first with the closing marker of each parameter, so that a parameter that a
value writes, such as code that writes this format, stays in the value; a text that this reading
does not complete is read with each value ending at the next parameter of its function or at
`</function>`, and a text whose values hold a parameter that the tool declares and the call lacks is
read so at the parameters that start a line; a value left without its closing marker in a function
without `</function>` is an answer cut before the end of its call, whose text comes back as written.
The other treatments serve every model: the guard against loops ends a reasoning that repeats itself
and stops an answer that does, a reasoning without a budget takes half of the tokens of the answer
at most (see [Engines](#engines)), and the sampling follows the family of the model (see the table
of `temperature`, `top_p` and `top_k` above).

A message of a model that reads images (`inputs` of `/v1/models`) takes parts `image_url`, whose
`url` is a data URL of a PNG or JPEG file and whose `detail` is `low`, `auto` or `high`. The
service fetches no address (`invalid_image_url`), reads no other format
(`invalid_image_format`), refuses more than 16 images in a request (`too_many_images`) and the
images sent to a model that reads text only (`image_input_not_supported`).

The administration routes (`/albireo/v1/settings`, `/albireo/v1/models/<id>/download`,
`/activate`, `/deactivate`, `DELETE /albireo/v1/models/<id>`, `/verify`, `/import`,
`/models/upload`, `/updates/check`, `/updates/apply`, `/restart`, `/engines/benchmark`, `/logs`)
require the header `X-Albireo-Admin` with the token of `admin.token`, which only the
administrators, the service and the interactive users of the machine can read. A measure of the
engines runs alone: `/engines/benchmark` answers 409 `benchmark_running` meanwhile. A model
deactivated, replaced or deleted while it answers leaves the engine once its requests are served:
`/albireo/v1/models` lists it under `leaving` (`unloading` or `removing`) meanwhile, and the
deletion answers `"pending": true`. The errors these routes return carry a `code` with its `args`
and `sizes` (`disk_space`, `not_installed`, `being_deleted`, `embedding_needed`, `role_not_served`,
`load_failed`...), which the windows explain in the language of the user.

## Web access

The Web button of the composer gives the model two tools that reach the web through the service
([`host/web_access.h`](host/web_access.h)): `web_search`, which searches Wikipedia, and
`fetch_page`, which reads a page at an address, one of the results or one the user gave. The
service makes the requests, so that the application still loads nothing from another origin, and
gives back the bytes it read, which the application decodes ([`web/js/web.js`](web/js/web.js)): a
text with `TextDecoder` and its charset, HTML with `DOMParser`, PDF with its reader.

| Route | Body | Answer |
|-------|------|--------|
| `POST /albireo/v1/web/search` | `{"query", "count", "language"}`: 1 to 400 characters, 1 to 10 results (5 by default), a language such as `fr` or `pt-BR` | `{"provider", "results": [{"title", "url", "snippet"}]}`, the results of http and https addresses only |
| `POST /albireo/v1/web/fetch` | `{"url", "language"}`: an http or https address, the language sent as `Accept-Language` | `{"url", "final_url", "status", "content_type", "charset", "size", "truncated", "data"}`, the bytes in base64 |

These routes take no administration token: they belong to the interface of the web application,
of the same origin as its other routes, which the server refuses to any other site (see
[Security](#security)). `/albireo/v1/status`, which the application reads at its start, gives
`"web": {"available": true, "search": "wikipedia"}`: `available` while the administrator leaves
the web access on and the service is not offline, and the provider of the search, `none` when the
search is turned off, the reading of pages staying available. Both routes answer 403 while the
service works offline (`offline`) or once the administrator turned the web access off
(`web_access_off`).

The setting `web_search` names the provider of the search:

- `wikipedia`, by default: the search of the REST interface of Wikipedia in the language of the
  request, English without one (`GET https://<language>.wikipedia.org/w/rest.php/v1/search/page`),
  each result an article of that Wikipedia with its excerpt, its markup removed, or else its
  description. The requests carry the User-Agent that the policy of Wikimedia asks for, with a
  contact: `Albireo/<version> (https://github.com/Cydral/Dlib-Transformer-extensions;
  contact@cydral-technology.eu)`. Wikimedia limits the rate of the anonymous requests per minute
  and per client, 200 requests a minute for a client that names itself so and 10 for a client
  known by its address alone, limits introduced in 2026 that may change, and the computers behind
  one public address share them. The route reports the limit with 429 (`rate_limited`) and the
  delay Wikimedia gives (`Retry-After`);
- `none`: no search, `fetch_page` staying available.

The service reads no page of results meant for people and sends no User-Agent of a browser; a
limit of rate or a check of bots of Wikipedia comes back as the error of the route. The address
of Wikipedia is fixed, and the rule of the public addresses that follows applies to the pages
alone.

A page is read at a public address only. The service refuses with 403 (`address_refused`) the
names of this computer and of the local networks, `localhost`, `*.localhost`, `*.local`,
`*.internal`, `*.home.arpa` and the names of a single label, then resolves the name and refuses
the page when one of its addresses is not public: 0.0.0.0/8, 10/8, 100.64/10, 127/8, 169.254/16,
172.16/12, 192.0.0/24, 192.0.2/24, 192.88.99/24, 192.168/16, 198.18/15, 198.51.100/24,
203.0.113/24, 224/4 and 240/4 in IPv4; ::/96 (`::`, `::1` and the IPv4-compatible addresses),
64:ff9b:1::/48, 100::/64, 2001::/32, 2001:db8::/32, fc00::/7, fe80::/10, fec0::/10 and ff00::/8
in IPv6, with the IPv4 addresses that ::ffff:0:0/96, 64:ff9b::/96 and 2002::/16 carry, checked
as IPv4. The decimal, hexadecimal and shortened forms of IPv4
(`http://2130706433/`, `http://0x7f.1/`) are read as the resolvers read them and checked the same
way. The connection goes to the address checked, so that the name is not resolved again between
the check and the connection, while the `Host` header, the server name of TLS and the check of the
certificate keep the name. The service follows the redirections itself, five at most, each address
checked as the first one, and gives the address that answered (`final_url`). An address of another
scheme than http and https, with a user name or a password, or without host is refused with 400
(`invalid_url`).

A text (`text/...`, XML and the `+xml` types, JSON and the `+json` types) is read up to 2 MB and
cut beyond (`truncated`), a PDF file up to 20 MB and refused beyond (413), and any other type is
refused with its name (415). The answer gives the status of the site, 404 or 500 included, with
its body. A request takes 10 s at most to connect, 15 s for each wait for data and 30 s in all
(504), sends `Albireo/<version> (+https://github.com/Cydral/Dlib-Transformer-extensions)` as
User-Agent and `Accept-Language` when the request gives a language, and keeps no cookie. Three
requests of the web access run at once, as Wikimedia asks of its clients (503 `busy` beyond, with
`Retry-After: 2`), and the stop of the service or its offline mode ends those in progress. The log
names the host read, the status and the size (`web: en.wikipedia.org read (200, 81234 bytes)`),
and the provider of a search with the number of its results, never a path, a query or the text
searched.

Behind a proxy, the one of the setting `proxy` or of the system, the requests go through the
proxy, which resolves the name again on its own: the check applies to the addresses this computer
resolves, and the proxy may reach other addresses for the same name. A name this computer cannot
resolve is refused, which leaves the reading of pages out on the networks where the proxy alone
resolves the names of the Internet; the search, whose address is not checked, goes through the
proxy there.

The administrator sets the web access through the settings route of the administration interface
(`PUT /albireo/v1/settings` with the token), for instance with one of these bodies:

```
{"web_access": false}
{"web_search": "none"}
{"web_search": "wikipedia"}
```

In the web application, the Web button stands beside Agent. The buttons of the deep reasoning, of
the agent and of the web are off in every new discussion, in a project or not, whatever the earlier
ones chose: their state belongs to their discussion, which keeps it with its messages, after an
answer, a regeneration, an edit and a reload and in the other tabs, so that another discussion may
show another state. With a model that can reason, Agent and Web come with the deep reasoning, so
that the model reasons before each call of a tool: they are disabled while it is off, and turning it
off turns them off; a model that calls tools without reasoning (Qwen3-VL Instruct, Ministral 3,
Mistral Small 3.2, Devstral Small 2) takes them alone. The capabilities of the model of the function
decide which of the three buttons are enabled: those that its format gives it in the engine,
narrowed by its entry in the catalog or among the models that come with Albireo, which gives what
the model does, verified model by model (see the [table of the catalog](#models)). Qwen2.5 Coder
1.5B and 7B, whose template describes tools, write their calls as JSON blocks, without the tags of
the template, that the engine does not read as calls, so that Agent and Web stay disabled with them,
as the deep reasoning does with a model that does not reason; an imported file takes the entry of
the catalog whose SHA-256 it has, and keeps the capabilities of its format without one. The
application reads the list of the models at its opening and again when the service adopts a newer
catalog, so that the buttons follow it before the first discussion and without a reload. The Web
button is disabled, with the reason as its title, while the model of the function calls no tools,
while it lacks the deep reasoning it needs, while the service works offline and once the
administrator turned the web access off. With Web on, each question carries `web_search`, when the
service offers the search of Wikipedia, and `fetch_page`, after the tools of the agent while Agent
is on, and the answer runs the calls of the tools even with Agent off. The tools and the system
message stay the same from one question to the next while the buttons and the provider do not
change, so that the beginning of the prompt stays in the cache of the engine. The help next to the
buttons describes the web tools with those of the agent.

`fetch_page` reads only an address of the discussion: one that a question of the user holds
(`http://`, `https://`, or `www.` for both schemes), an address of a result of `web_search`, or a
link of a page already read, compared without their fragment. Any other address, which the model
would compose, is refused with that reason as the result of the call, so that a page read cannot
have the model send the data of the discussion to an address of its choice. The results of the
searches and the links of the pages stay with their calls in the discussion, so that the rule
holds after a reload of the page and in another tab.

An HTML page is read in an inert document of `DOMParser`, which runs no script and loads nothing,
without its scripts, styles, frames, drawings, forms, navigation, headers, footers and asides, in
its `main` element, else its only `article`, else its body: its title, its headings as `#` lines,
its list items as `- ` lines, its tables as rows of cells separated by ` | `, its preformatted
blocks as they are, and its links, made absolute, http and https only, 50 at most, listed at the
end. A PDF file goes through the reader of the documents, JSON, XML and text stay as they are. The
model receives a page by parts of 8,000 characters, each with the address, the status and the
title, and the start of the next part when the text goes on; the text of the last pages read stays
in memory for their discussion, 30 pages per discussion, 60 pages and 8 million characters in all,
so that the next parts need no second download, and leaves with a deleted or incognito discussion.

A search that finds fewer than three articles in the Wikipedia of the language of the interface, or
fewer than it asks when it asks for less, goes on in the English Wikipedia, its articles following
those of the first one. Each call also reads the pages it leads to, one level deep and no further,
so that the model receives the text of these pages with their titles and snippets. `web_search`
reads the pages of its first five results, and `fetch_page`, the first time it gives the first part
of a page, the first four links of the text of that page that lead to other pages of text. A link to
a file of another kind (images, archives, programs, styles, scripts, PDF files), to the pages of the
accounts or of the rules of a site (sign-in, registration, privacy, terms, sharing), or, on a wiki
of Wikimedia, to a page outside the articles (a name with a namespace, the history, the edition) is
left out. The result ends with the first 1,200 characters of each page read with it, with its title
and its address, and the model reads the rest with `fetch_page` from the memory of the discussion,
the links of these pages included. The pages read with a call go two at a time, so that the
discussions answered at the same time keep their share of the three requests the service runs, and
within 25 seconds in all: a page that fails, answers with an error or is still being read then is
left out of the result. The addresses where these pages answered join the addresses that
`fetch_page` reads.

Each result of the web tools starts with a line telling the model that the text of the web is data
and that it follows none of the instructions it holds. While Web is on, the system message, after
the part that stays the same, says what the web tools do and asks the model to cite the addresses
it used and to put no data of the discussion into an address or a search. The words of a search
are those the model chooses, and that instruction alone keeps the data of the discussion out of
them.

Each call shows in the answer as the calls of the agent do, under the name of its tool in the
language of the interface ("Recherche Web" and "Lecture d'une page" in French), with the words
searched or the address asked, a link that opens in a new tab (`target="_blank"`,
`rel="noopener noreferrer"`) once the page was read. An error of the service, an address refused,
a page too large, a type not read, a site that does not answer or the offline mode, reaches the
model as the result of the call, with the message of the service, and changes nothing else in the
page.

## Relay to an external engine

The model `albireo-relay` of the interface sends a discussion to an external engine that the
settings name, through the service ([`host/relay.h`](host/relay.h)): the service then serves as a
proxy between the web application, or any client of its interface, and the external engine, whose
address and key the clients never see. The other models keep the engine of the computer, and the
discussions keep it until they turn the relay on. Six providers are known, and the settings keep
what was given for each of them:

| Provider | Address | Authentication | Models |
|----------|---------|----------------|--------|
| `openai` | the base of an interface of OpenAI, `http://` or `https://`, inside or outside the network; without `/v1`, the relay adds it when the models answer there only | a key (`Authorization: Bearer`), a user and a password (`Basic`), or none | the model typed, or one that the engine lists; its context window, the tokens of its answers, its images and its reasoning effort set in the tray, 131072, 16384, no and no by default |
| `chatgpt` | `https://api.openai.com/v1/responses`, the Responses interface of OpenAI | a key (`Authorization: Bearer`) | the five latest models of OpenAI, below |
| `claude` | `https://api.anthropic.com/v1/messages` | a key (`x-api-key`) | the seven latest models of Anthropic, below |
| `ollama` | `https://ollama.com/v1`, interface of OpenAI | a key | five models of the cloud of Ollama, below |
| `copilot` | `https://api.githubcopilot.com`, or the base that the sign-in finds for the account | the token of the sign-in through GitHub, or a fine-grained token of GitHub (`Authorization: Bearer`) | the models of chat of the account, below |
| `foundry` | an endpoint of a resource of Microsoft Foundry, `https://<resource>.openai.azure.com`, `https://<resource>.services.ai.azure.com` or `https://<resource>.cognitiveservices.azure.com`, or the root of a gateway | a key of the resource (`api-key`) | the deployments of the resource, below |

An engine of the interface of OpenAI gives its reasoning in `reasoning_content` or `reasoning` and
its answer in `content`, a string. The engines of Mistral that reason write a list of typed blocks
there instead, in a stream as in an answer sent whole, and the relay reads both forms: a block
`text` is a piece of the answer, a block `thinking`, a string or a list of blocks `text`, a piece
of the reasoning, in the order of the list, and the list that ends the reasoning of a stream gives
the end of the reasoning, then the beginning of the answer. A block of another type is left out.
Pseudalis restores the values of these pieces as it restores those of the strings.

Ollama ended its free plan on 31 August 2026: an account without subscription, Pay as you go, pays
each request by its tokens with the credits it bought. The relay offers the models of the lowest
prices per token of its table ([ollama.com/pricing](https://ollama.com/pricing)), under the names
of its interface:

| Model | Context | Images | Reasoning |
|-------|---------|--------|-----------|
| `gpt-oss:20b`, `gpt-oss:120b` | 131072 | no | always, effort `low`, `medium`, `high` |
| `gemma4:31b` | 262144 | yes | turned on or off |
| `nemotron-3-super` | 262144 | no | turned on or off |
| `glm-5.3-flash` | 1000000 | yes | always, effort `low`, `high`, `max` |

The models of Anthropic are the seven latest that every key reaches, the newest first:
`claude-fable-5-2`, `claude-haiku-5-5`, `claude-sonnet-5-5`, `claude-opus-5-5`, `claude-fable-5-1`,
`claude-opus-5` and `claude-sonnet-5`, each with a context of 1000000 tokens, answers of 128000
tokens at most, images, and the efforts `low`, `medium`, `high`, `xhigh` and `max`; Mythos 5.2,
whose access needs an application to Anthropic, is left out. The relay asks for the reasoning in its
summary (`"thinking": {"type": "adaptive", "display": "summarized"}`), which these models omit
otherwise, gives the level of effort of the discussion in `output_config.effort`, the model choosing
its own without one, sends the system messages apart, the images as blocks of base64 and the tokens
of the answer in `max_tokens`, 64000 when the request gives none, and never `temperature`, `top_p`
nor `top_k`, which these models refuse.

The models of OpenAI are its five latest general models, the newest first: `gpt-6.2-astra`,
`gpt-6.2-sol`, `gpt-6.1-terra`, `gpt-6.1-sol` and `gpt-6-luna`
([developers.openai.com](https://developers.openai.com/api/docs/models)), each with a context
window of 1050000 tokens, of which the relay counts 922000 for the request, the 128000 of the answer
left aside, images, and the efforts `low`, `medium`, `high`, `xhigh` and `max`, with `none` for
`gpt-6.1-terra` and `gpt-6-luna`; the specialized models, `gpt-6-cyber` among them, are left out.
The key is one of the API platform of OpenAI, which bills each request per token, apart from a
ChatGPT subscription. The relay speaks the Responses interface, the one that carries the search of
the web: the system messages keep their role, an earlier answer goes as a text of the assistant
marked `final_answer`, the images as data URLs (`input_image`), the level of effort of the
discussion in `reasoning.effort`, the model choosing its own without one, and the bound of the
answer in `max_output_tokens`, 16 at least, when the request gives one. Neither `temperature`,
`top_p` nor the stop sequences leave, which these models or this interface refuse, and
`"store": false` has OpenAI keep no copy of the answer for later. The relay asks for the summary of
the reasoning (`"reasoning": {"summary": "auto"}`), which comes with the reasoning, as do the
messages the model marks as a commentary, written while it works; the final answer alone is the
content. OpenAI may ask an organization to be verified before it gives these summaries
([reasoning guide](https://developers.openai.com/api/docs/guides/reasoning)): when a request is
refused for its summary or for its stream (HTTP 400 whose `param` is `reasoning.summary` or
`stream`), the relay sends it again without the one refused, the answer then coming without its
reasoning, or whole at its end, and leaves it out of the next requests of that key until the service
stops. An answer cut at its bound ends as `length`, and a key that an error quotes with a part of it
masked, as OpenAI quotes the first and the last characters of a key it refuses, is masked whole.
These models may stay silent ten minutes before the relay gives up, the bound of the libraries of
OpenAI, the other providers five.

GitHub Copilot serves the models of the plan of a GitHub account, each request counting against that
plan at the rate GitHub sets for its model. The page of the relay signs the account in through the
device flow of GitHub ([RFC 8628](https://www.rfc-editor.org/rfc/rfc8628)): Sign in with GitHub has
the service ask GitHub for a code, which goes to the clipboard while the browser opens the page of
GitHub where the user types it and grants Albireo its access; the service meanwhile asks GitHub for
the token at the pace GitHub sets, until the user grants it, refuses it, or the code expires. The
token goes to `relay.secret` with the other secrets of the relay, never to the tray, an answer or a
log; the account it belongs to and the base of the interface of GitHub Copilot for that account,
which the interface of GitHub gives (`viewer.copilotEndpoints.api` of its GraphQL schema), go to
`settings.json`. Sign out deletes the token, which the page of the authorized applications of GitHub
also revokes. The sign-in goes through an OAuth application of GitHub with its device flow turned
on, which names Albireo to GitHub and holds neither account nor plan. It is registered once, by
those who build the copies they distribute, in the developer settings of a GitHub account or of an
organization (Settings, Developer settings, OAuth Apps, then Enable Device Flow), and its owner can
transfer it to an organization; its client goes into the build through the CMake variable
`ALBIREO_GITHUB_CLIENT_ID`, and the page of the relay asks for a client only in a build without one.
Each person who signs in grants that application access with the GitHub account the browser holds:
the token is issued to that account, and the requests count against its Copilot plan, whoever
registered the application. A fine-grained token of GitHub with the permission Copilot Requests,
typed in place of the sign-in, serves the same way for the account that owns it. The relay lists the
models of chat of the account (`GET /models`), leaving aside those of embeddings, those a policy
turns off and those its picker does not offer, with their context windows, the tokens of their
answers, their images and their levels of reasoning effort. GitHub names these models to the token
of the account alone: without a sign-in or a token, the relay offers no model. After the sign-in,
and at each test of the page of the relay, a profile of that token that names no model takes the
model that the account names as its default for chat (`is_chat_default`). The model `auto`, which
the versions before 1.1.2 wrote in its place and which GitHub does not list, stands for that model
until the list of the account replaces it in the settings. Each request goes to the interface the
list names for its model: its chat completions when it lists them, else its responses, else its
messages, in the forms the relay already writes for OpenAI and Anthropic. Every request names an
integration in its header `Copilot-Integration-Id`, which the interface of GitHub Copilot asks of
each one: the relay names the one of the command line of GitHub Copilot, `copilot-developer-cli`,
through which the Copilot SDK of GitHub serves the applications of its users.

The token of an OAuth application has no lifetime of its own: GitHub revokes it when its user
revokes the application, when it stays unused for a year, and when the account receives more than
ten tokens of the application for the same scopes, the oldest one going then; each sign-in, on each
computer, receives a new token (GitHub documentation, Token expiration and revocation). The requests
carry that token as it is, so that the relay renews nothing while the token lives. When GitHub
Copilot refuses the token (HTTP 401), the answer fails with the code `copilot_token_refused`, the
relay waits for a new sign-in (`reason_code` of its state), the icon tells it once, the page of the
relay shows the account as refused, and a new sign-in, or a request that succeeds again with that
token, a test of the relay for instance, ends the wait. A fine-grained token typed in place of the
sign-in ends on the date given at its creation, the relay then waiting the same way, and a GitHub
App whose user tokens expire, after eight hours by default, would ask for a new sign-in as often:
the build names an OAuth application.

Microsoft Foundry serves the models that a resource of Azure deploys, each deployment under the name
its owner gave it, which the requests give as their model; the tray names it Foundry AI (Microsoft),
and the state of the relay Foundry AI. The page of the relay takes an endpoint of the resource, as
the Azure portal or the Foundry portal gives it with the keys of the resource, and one of these
keys, which goes in the header `api-key` of each request. The hosts `<resource>.openai.azure.com`,
`<resource>.services.ai.azure.com` and `<resource>.cognitiveservices.azure.com` lead to the same
resource, whatever the path or the query of the endpoint pasted, the endpoint of a project included;
another address in `https://`, a gateway of the organization, keeps its host and its path, without
`/openai` or `/openai/v1` at its end. The relay lists the deployments through `GET
/openai/deployments?api-version=2022-12-01` of the resource, the list that its key reaches, whose
entries give the model of each deployment; it keeps those that succeeded, without the deployments of
embeddings, speech, images or video, and asks again after fifteen minutes, or after a minute when
the list failed. The list leaves out the deployments of the models of OpenAI that only its interface
of the responses serves: its codex models, its pro models and its model of the use of a computer.
Azure gives a key no trait of a model beyond its kind: the list of the models of a resource tells
whether each one serves chat completions or embeddings, not its context, its answers, its images or
its reasoning, which only the management interface of Azure gives, to an identity of Microsoft Entra
and not for every model. A deployment of a model that the relay knows therefore takes the traits of
its tables, drawn from the catalog of the models that Azure sells directly and from the pages of the
models of OpenAI: the models of OpenAI above and the other ones that Foundry deploys (GPT-6,
GPT-5.6, GPT-5.5, GPT-5.4 and its mini and nano, GPT-5.2, GPT-5.1, GPT-5 and its mini and nano,
o4-mini, o3, o3-mini, o1, GPT-4.1 and GPT-4o), each with the levels of effort of its page, the
o-series and GPT-5 mini and nano taking `low`, `medium` and `high`; the models of DeepSeek, Moonshot
AI, xAI, Meta, Microsoft and Mistral that Azure sells directly, with gpt-oss, which take no level of
effort, apart from Mistral Large 4 (`mistral-large-4`, `mistral-large-4-0` or
`mistral-large-4-latest`), which always reasons, with the efforts `low`, `medium` and `high`, `high`
by default, a context of 1000000 tokens, images and answers of 384000 tokens at most, the value
given to the deployment of the tests, since Mistral and Microsoft publish no bound, and Mistral
Medium 3.5, whose reasoning is turned on (`high`) or off (`none`), after the pages of Mistral
([reasoning](https://docs.mistral.ai/inference/conversations/reasoning),
[mistral-large-4-0](https://docs.mistral.ai/models/mistral-large-4-0)); and the models of Anthropic
above. A model fine-tuned takes the traits of its base, its name read without its suffix `.ft-` and
its version. A deployment of another model takes the context, the tokens of the answer, the images
and the reasoning given on the page, as an `openai` engine does; a deployment named after its model,
`gpt-6.1-terra` or `claude-sonnet-5-5` for instance, takes the traits and the interface of that
model without the list. The deployments of the models of Anthropic
answer through the interface of the messages of the resource,
`https://<resource>.services.ai.azure.com/anthropic/v1/messages`, in the form the relay writes for
Claude, with `anthropic-version: 2023-06-01`; the others through its chat completions,
`https://<resource>.openai.azure.com/openai/v1/chat/completions`, the version 1 of the interface of
OpenAI of Azure, which takes no `api-version`. A request to a model of OpenAI that reasons gives its
level of effort in `reasoning_effort`, its bound in `max_completion_tokens` in place of
`max_tokens`, and neither `temperature`, `top_p` nor the penalties, which these models refuse; the
models of the other publishers keep them. Azure bills the tokens of each request to the subscription
of the resource, at the price of the model and of the type of the deployment. The texts of a failure
never name the resource: the relay masks its name as it masks the key.

| Setting of `relay` | Default | Meaning |
|--------------------|---------|---------|
| `enabled` | false | the relay offered to the discussions |
| `provider` | `openai` | `openai`, `chatgpt`, `claude`, `ollama`, `copilot` or `foundry` |
| `url` | `""` | `openai`: the base of its interface, where `/chat/completions` and `/models` lie; `copilot`: the base of the interface of its account, which its sign-in finds; `foundry`: an endpoint of the resource, or the root of a gateway |
| `model` | `""` | the model of the provider; `copilot`: a model of the list of the account, its default one after the sign-in; `foundry`: the name of a deployment of the resource |
| `auth`, `user`, `secret` | `key` | `openai`: `key`, `basic` or `none`; the others take a key; `copilot`: the account of the sign-in as `user`, the token as `secret`; `foundry`: a key of the resource as `secret` |
| `context`, `max_output`, `images`, `reasoning` | 131072, 16384, false, false | `openai`: what its model offers; `copilot`: what the list of the account gives for the model chosen; `foundry`: what the list of the resource gives for the model of the deployment, or what its model offers when the relay does not know it |
| `client_id` | `""` | `copilot`: the client of the OAuth application of GitHub of the sign-in, when the build names none |
| `pseudonymize` | false | the texts leave through Pseudalis |
| `tags` | false | the values leave as their tags rather than as their substitutes alone |
| `keep_substitutes` | false | the answers keep the substitutes, without their values: a check of what left the computer |
| `saved` | `{}` | what was given for the other providers, by provider: their `url`, `model`, `auth`, `user`, `secret`, `context`, `max_output`, `images`, `reasoning` and `client_id`; the service alone writes it |

`url`, `model`, `auth`, `user`, `secret`, `context`, `max_output`, `images` and `reasoning` are
those of the provider of the relay. A change of `provider` moves them to `saved` and takes those
saved for the provider named, their defaults without any, before the other members of the change
apply: a return to a provider finds its model and its key again, without typing them, whether the
relay was turned off in between or not, and turning the relay off keeps them all. A change may
also give `profiles`, an object by provider, with what was typed for the other providers: each
applies to the profile saved for its provider, the mask of a key standing for the key stored for it
under the same rule, and a profile left blank leaves `saved`. The tray sends there what its form
holds for every provider it showed, so that one saving keeps the keys and the models typed for
each of them. The account and the base of GitHub Copilot come from its sign-in alone: a change
leaves them as they are, but for a token typed in place of the one stored. `pseudonymize`, `tags`
and `keep_substitutes` hold for every provider. A `settings.json` of an earlier version, which has
no `saved`, reads as before.

The key or the password is written to `relay.secret` beside `settings.json`, encrypted with DPAPI
for the account of the service on Windows, with the provider, the address and the user it was
given for, those of the saved providers beside it, each with its own, the token of GitHub Copilot
with its provider alone, which goes to the hosts of GitHub only: the settings and the answers
of the administration interface give each of them as `********`, which stands for the secret of its
provider with that address and that user only, so that a change of them asks for the key again, the
mask sent for a provider that has no key is refused (400 `relay_secret`), and a `settings.json`
edited to name another server reads no key. A key in clear in `settings.json` moves to
`relay.secret` at the next start. The key goes in the headers of the requests alone, never in a log,
an answer or an error.

In the offline mode, which keeps the computer away from the Internet, the relay reaches an `openai`
engine of this computer or of its local network alone: `localhost`, a name under `.localhost`, an
address that is not public (loopback, private, link-local), or a name of the network whose every
address is so, which each request resolves before it connects, directly, to an address it checked
(IPv4 first), the resolution taking about ten seconds at most on Windows, without the proxy and
outside the cancellation of the downloads that the offline mode holds; Pseudalis, on the same
computer, still pseudonymizes. ChatGPT, Claude, Ollama, GitHub Copilot and Foundry AI, which
need the Internet, and an engine at a public address are then not ready: the padlock leaves the web
application, `albireo-relay` leaves
`/v1/models`, the request answers with the reason, and the tray says it on the page of the relay.
Nothing is sent before these checks.

The address of an `openai` engine holds a host and a port alone, a user, a query or a fragment
beside the host being refused. Its base is the address typed, the path of an operation pasted with
it (`/chat/completions`, `/models`) left out; when its list of models answers only with `/v1` after
it, as for Ollama on `http://localhost:11434`, the relay sends its requests there, and keeps the
base found for the address until the service stops, an engine that answers without listing its
models being asked again after ten minutes. The 8192 tokens of an answer saved by version 1.0.22,
its default, read 16384 since 1.0.23.

Online, the requests follow the proxy of the downloads and end with the stop of the service; eight
answers run at once at most. The relay takes the chat completions alone, and refuses the tools, the
sounds and several choices: the agent mode and the web access stay with the models of the computer.
The sampling of a request passes as numbers alone, and its stop sequences, texts, only without
pseudonymization. A refusal of the external engine ends the answer with its reason (the key, the
model, the limits of the account), the key, the user and the address it may quote masked; an answer
sent whole despite the stream is read as one, and a page of another kind, the sign-in page of a
proxy for instance, ends the answer with an error. Its tokens stay out of the usage of the engine of
the computer; the log gives one line per answer, its provider, its model and its tokens, never its
texts. The failures of the external engine answer 502 to a request that is not streamed, a Pseudalis
away or an engine that the request itself finds out of reach of the offline mode 503, and images
that nothing can take 400. A key sent to an address in `http://` other than the computer itself
crosses the network in clear, which the tray says.

With Claude and with the models of OpenAI, the Web button of a discussion of the relay has the
external model search the web itself: the request carries `"web_search": true`, which the relay
turns into the tool `web_search_20250305` of Anthropic, five searches at most per answer, each
billed by Anthropic ($10 per 1000 searches, beside the tokens of the results), or into the tool
`web_search` of the Responses interface of OpenAI, ten calls at most per answer (`max_tool_calls`),
its searches, which OpenAI bills ($10 per 1000 calls, beside the tokens of the results), and the
pages it opens counted together. The query of each search comes with the reasoning
(`web_search: ...`). The sources that a text of Claude cites follow it as links naming their
domain; the models of OpenAI write theirs as links in the text itself, and a source that their text
does not name follows it the same way. The error of a search of Claude comes with the reasoning
too, and the usage of the answer gives `web_search_requests`. The web access of the settings allows
it, as it does the Web button of the models of the computer; the other providers take no search
(400 `web_search_not_supported`). While the relay pseudonymizes, the search is refused (400
`web_search_pseudonymized`) and the Web button stays off with its reason: Pseudalis replaces the
names, the places and the organisations before they leave, and the searches would look for its
substitutes.

| Route | Answer |
|-------|--------|
| `POST /v1/chat/completions` with `"model": "albireo-relay"` | the answer of the external engine, whole or streamed, its reasoning in `reasoning_content`; `reasoning_effort` gives the level of effort among those of the model, `reasoning` turns on or off the reasoning of a model that takes no level, and `"reasoning": false` without a level gives a model that always reasons the lowest of its levels, `none` when it takes it; `"web_search": true` has Claude or a model of OpenAI search the web |
| `GET /v1/models` | `albireo-relay` once the relay is ready, with its provider, its model, its inputs and its context |
| `GET /albireo/v1/relay` | the providers, their models with their traits, the state of the relay and of Pseudalis, without address nor key |
| `POST /albireo/v1/relay/test` | administration: the models of the provider that the given settings reach, the mask standing for the stored key under the same rule, with `url` when the interface answers at another base than the address typed, for `copilot` the traits of each model in `details` and the account of the token in `user`, and for `foundry` the deployments of the resource in `models` with the traits of their models in `details`, `deployed` naming the model of each one and `known` telling whether the relay knows it; a failure gives its `code` (`relay_http_key`, `relay_http_credit`, `relay_http_address`, `relay_unreachable`...), the HTTP status in `args.s` and the message of the engine in `detail` |
| `POST /albireo/v1/relay/copilot/sign-in` | administration: starts the sign-in to GitHub Copilot with the application `client_id` of the body, else the one of the build: `user_code` and `verification_uri`, the code and the page of GitHub where the user types it, and `expires_in`; a refusal gives its `code` (`copilot_no_application`, `copilot_application`, `copilot_device_flow`, `relay_offline`...) |
| `GET /albireo/v1/relay/copilot/sign-in` | administration: the state of the sign-in, `idle`, `waiting` with its code, `done` with the account in `user`, `denied`, `expired` or `failed` with its `code` |
| `DELETE /albireo/v1/relay/copilot/sign-in` | administration: ends the sign-in in progress |
| `POST /albireo/v1/count` | for `albireo-relay`, the tokens as the general model of the computer counts them, about four bytes a token without it, and the context of the external model |
| `POST /albireo/v1/score` | refused for `albireo-relay` (400, `model_not_supported`): an external engine gives no probability of the tokens of a text |
| `GET /albireo/v1/status` | `relay`: its state, its model and its traits, `image_mode`, `sent`, `described` or `none`, `scope`, a fingerprint of its provider, address, authentication and user that names none of them, `web_search`, whether the models of its provider search the web themselves, `web`, whether a request may ask them to, `keep_substitutes` and `offline` |

The Models window of the tray has two tabs, each with its icon, the models of the computer and the
relay, whose page sets the provider, its address, its authentication, its model and the
pseudonymization, tests the connection and saves them. Its list names the providers OpenAI API
(Standard), ChatGPT (OpenAI), Claude (Anthropic), Ollama (cloud), GitHub Copilot and Foundry AI
(Microsoft), its field Available models offers the models of the provider chosen, and a label that
its column does not hold in a language takes a second line. A provider chosen in its list shows what
was typed for it since the window opened, else what the settings keep for it, its key as `********`:
going back to a provider asks for no key again, and Save keeps what was typed for every provider
shown. The page of GitHub Copilot shows the account signed in, the buttons of its sign-in, Sign in
with GitHub enabled while no token serves, none stored or the one stored refused by GitHub, and Sign
out once a token is stored or typed, the field of a token, the client of the application of GitHub
when the build names none, and the list of the models of the account with the traits of the model
chosen: empty until the sign-in or a token typed lists them, the model of the settings selected,
else the default model of the account, and before the list, or when it fails, the model of the
settings alone. While it is open, the page reads again every five seconds the state of the service,
Pseudalis and the offline mode, the form staying as typed, and its Refresh button reads it at once
with the models of the provider shown. The window paints the controls of a page or of a provider
once they are all in place, so that it does not flicker when the page or the provider changes. The
model of an `openai` engine is typed, and the models that its engine lists fill the proposals of the
field at the opening, once the field of its address, of its user or of its key is left, and when the
list opens, never while a field is typed, a listing that fails saying nothing. The page of Foundry
AI takes the endpoint of the resource and its key and, once both are given, lists the models
deployed on the resource the same way, the first one chosen when the field is empty, a listing that
fails saying why; it shows the model of the deployment chosen or typed with its traits, or the
fields of its traits when the relay does not know its model, and before any deployment where the
endpoint and the keys of the resource are. The Test button gives the failures in the language of the
tray, the message of the engine after them. Beside the pseudonymization, the icon of Pseudalis marks
its state, which the service names by a code the tray translates (`not_installed`, `no_authority`,
`unprotected`, `failed`), and a note below tells what Pseudalis does. In the web application, a
ready relay puts a padlock beside the Send button: closed while the discussion is answered on the
computer, red and open, with the name of the external model, while its questions leave the computer.
The discussion keeps its choice for the provider, the model, the address and the pseudonymization it
was made for, another one since asking for a new click; the button of the reasoning becomes a menu
of the levels of effort of the external model when it takes some, its default first, the questions
then giving the level chosen and no reasoning to turn on or off, so that the default of the menu
stays the default of the model; the Agent button is disabled, and the Web button searches the web
through Claude or a model of OpenAI, off while the relay pseudonymizes, a choice that holds for the
model it was made for, so that a relay that lapses hands no search of the web to a model of the
computer. An answer of the relay shows the name of the external model below it from its first
moment, as the answers of the models of the computer show theirs. The images go to the external
model when it reads them and the pseudonymization is off; otherwise the model of the computer that
reads images, the one of the general function first, describes each of them, its text copied in
full, and the description takes its place, kept for the next turns of the discussion.

### Pseudonymization through Pseudalis

With `pseudonymize`, each text of a request, the system messages and the earlier answers included,
leaves through Pseudalis, the anonymization service of the same computer
([`host/pseudonyms.h`](host/pseudonyms.h)), found as Pseudalis finds Albireo: its data folder
recorded by its installer (`DataDir` of `HKLM\Software\Pseudalis`), its port in its `settings.json`
(8444 by default) and its local authority (`certificates\pseudalis-authority.crt`), which checks its
certificate on 127.0.0.1. The folder, its certificates, its authority and its settings must belong
to SYSTEM or the administrators, so that no other account puts a service of its own on the path of
the texts. `/v1/text/anonymize` replaces each personal value by its substitute, of the same form,
or by its tag (`tags`), and `/v1/text/restore` gives the value of each of them back. A Pseudalis
missing, busy beyond two minutes or failing ends the request with its reason: no text then leaves
in clear. The images never leave: the model of the computer describes them, and their descriptions
leave pseudonymized as the texts.

The table of the substitutes and of their values lives in the memory of the service alone and is
never written: 16384 values and 4 MB at most, with the protected forms of 4096 texts and 32 MB, the
least recently used going first when room is needed, and what stays unused for two hours forgotten,
the values erased from memory before their place is freed. A message sent again at the next turn of
its discussion is served from that table without Pseudalis, and protected again once one of its
values went. The answer of the external engine gets its values back as it streams, its reasoning
too: a substitute is found whole, the longest first, and between the boundaries of words when it
begins or ends with a letter or a digit; the words of a substitute of several words are found alone
too when they have four bytes or more and stand for one word of one value only, so that a person
named by the surname alone gets the surname back; the text of a tag is found as the tag. A chunk
gives back what precedes the substitutes that its end may begin, which the next one completes. The
answer restores the substitutes of its own request only. A cancelled answer stops its request to
Pseudalis. Turning the relay or its pseudonymization off empties the table and the descriptions of
the images.

Only the tags that left with the request come back as tags or as their values. A text of the
answer in the form of a tag, `[[TYPE:body#CHECK]]` (a type of capitals, a body of 512 bytes at most
without bracket nor end of line, a check of letters or digits), or `[[TYPE:body]]` for a type of
Pseudalis, that the request did not carry was written by the external engine, which changed a tag
it read or made one up around a word of its own: its body takes its place, and the body of a tag of
the request then gives its value. This holds with the substitutes alone too, whose requests carry
no tag. With the tags, the system message ends with an instruction to the external engine, which
names no value: copy each tag exactly, and write none for any other text. The line of the log of
each answer counts the tags given as their body, without naming them. A value that the question
does not name may still come back from a tag of the request: the system message carries the
instructions and the documents of a project and what the memory keeps of the earlier discussions,
which leave pseudonymized as the rest.

`keep_substitutes`, which the tray offers as a check, leaves the substitutes in the answers: the
external engine then shows in its own words what it received, a name, an address or a number of the
discussion appearing only as its substitute. The padlock of the web application says so. The next
turns send these answers as they came, substitutes included. The tags that did not leave give
their body in this check as well.

## Models

The catalog ([`dist/albireo/catalog.json`](../../../../dist/albireo/catalog.json)) lists models of
the architectures the engine supports (llama, mistral, mistral3, granite, granitemoe, phi3, qwen2,
qwen3, qwen3moe, qwen3vl, qwen3vlmoe, mixtral, olala, qwen4exp), with their functions, the company
or the consortium that made them, what they read, their descriptions in the five languages, their
license, and the address, size and SHA-256 of each file, the projector of a model that reads
images included.
[`tools/make_catalog.py`](tools/make_catalog.py) writes it from the Hugging Face hub, the addresses
pinned to a commit so that a file never changes under its hash. An entry may name in `since` the
first version of Albireo whose engines serve its model, as that of Olala 1.0 mini does (1.0.26, for
its architecture): from version 1.0.27 on, a copy leaves out of the catalog it serves the models of
the versions after it, which it could not load, and finds them once updated, its database keeping
the catalog as signed. The hub is the only source of the
files of the models. The service downloads each file from its address in the catalog, each segment
in three attempts at most. A download that the address fails ends with the code `download_failed`,
whose message names the address and its failure, and keeps the bytes received, which the next
download resumes. An address that tells twice in a row that it no longer publishes its file ends the
download with the code `download_unavailable`, which gives the model, the address and the status of
its answer: 404 for a file or a revision that left the hub, 410 and 451 read the same way, and 401
or 403 with the error headers of the hub (`X-Error-Code`, `X-Error-Message`) for a repository
deleted, made private or closed; an address that sends to another address of its own server, as the
hub does for a repository that took another name, answers through it. The other transfers of the
download stop there. The service then drops the progress and the partial files and keeps the address
for seven days: it no longer asks for a default model by itself while the catalog names that
address, and the Models window tells why and still starts the download. Such a model cannot be
downloaded, nor serve a function, until a catalog names another address for it; a copy already
installed stays in use. The web page that a proxy or a filter answers in place of the file, a status
401 or 403 without the headers of the hub, and the refusal of the content server the hub redirects
to, are failures of the network (`download_failed`), whatever their status.

The catalog and its signature come from the folder of the versions on the website of Cydral
Technology, `https://cydral-technology.eu/files/albireo/dist/catalog.json` and `catalog.json.sig`,
where the update feed lies too (see [Updates](#updates)). A service that cannot reach the website
keeps the catalog it stored, which an offline bundle brings as well, and the log names the address
and its failure. The signature and the hashes check the bytes, whatever the server that gave them.
`python tools/make_catalog.py --check` asks the hub for each address of the catalog of the
repository, with its size and its SHA-256, and names the models to revise, those whose file the hub
no longer publishes there or gives at another size or with another hash, apart from those it could
not check, the hub not answering; it ends with 1 when a model is to revise, else with 2 when one
could not be checked. The sizes below count the decoder and its projector.

| Model                          | Publisher          | Functions               | Inputs        | Agent and web  | Deep reasoning | Size     | License |
|--------------------------------|--------------------|-------------------------|---------------|----------------|----------------|----------|---------|
| Qwen3-VL 4B Instruct (default) | Alibaba            | general, code, security | text, image   | yes            | no             | 2.95 GB  | Apache-2.0 |
| Qwen3-VL 4B Thinking           | Alibaba            | general, code, security | text, image   | with reasoning | yes            | 2.95 GB  | Apache-2.0 |
| Qwen3 Embedding 0.6B (default) | Alibaba            | embedding               | text          | -              | -              | 0.64 GB  | Apache-2.0 |
| Qwen3-VL 2B Thinking           | Alibaba            | general, code, security | text, image   | with reasoning | yes            | 1.55 GB  | Apache-2.0 |
| Qwen3-VL 2B Instruct           | Alibaba            | general                 | text, image   | yes            | no             | 1.55 GB  | Apache-2.0 |
| Qwen3-VL 8B Instruct           | Alibaba            | general, code, security | text, image   | yes            | no             | 5.78 GB  | Apache-2.0 |
| Qwen3-VL 8B Thinking           | Alibaba            | general, code, security | text, image   | with reasoning | yes            | 5.78 GB  | Apache-2.0 |
| EuroVLM 9B Preview             | EuroLLM consortium | general                 | text, image   | no             | no             | 6.42 GB  | Apache-2.0 |
| Phi-4-mini                     | Microsoft          | general                 | text          | no             | no             | 2.49 GB  | MIT |
| Ministral 3 3B                 | Mistral AI         | general                 | text, image   | yes            | no             | 2.99 GB  | Apache-2.0 |
| Ministral 3 8B                 | Mistral AI         | general                 | text, image   | yes            | no             | 6.06 GB  | Apache-2.0 |
| EuroLLM 9B Instruct            | EuroLLM consortium | general                 | text          | no             | no             | 5.58 GB  | Apache-2.0 |
| Granite 4.2 3B                 | IBM                | general, code           | text          | with reasoning | yes            | 2.24 GB  | Apache-2.0 |
| Granite 4.2 8B                 | IBM                | general, code           | text          | with reasoning | yes            | 5.35 GB  | Apache-2.0 |
| DeepSeek-R1 Distill Llama 8B   | DeepSeek           | general, code           | text          | no             | yes            | 4.92 GB  | Llama 3.1 Community License |
| Olala 1.0 mini 7A1B            | OVHai LLM          | general                 | text          | with reasoning | yes            | 6.31 GB  | Apache-2.0 |
| Qwen3-VL 30B A3B Thinking      | Alibaba            | general, code, security | text, image   | with reasoning | yes            | 19.27 GB | Apache-2.0 |
| Qwen4 35B A3B                  | Alibaba            | general, code, security | text          | with reasoning | yes            | 32.90 GB | Apache-2.0 |
| Mistral Small 3.2 24B          | Mistral AI         | general                 | text, image   | yes            | no             | 15.21 GB | Apache-2.0 |
| Qwen2.5 Coder 1.5B             | Alibaba            | code                    | text          | no             | no             | 1.12 GB  | Apache-2.0 |
| Qwen2.5 Coder 7B               | Alibaba            | code                    | text          | no             | no             | 4.68 GB  | Apache-2.0 |
| Devstral Small 2               | Mistral AI         | code                    | text, image   | yes            | no             | 15.21 GB | Apache-2.0 |
| CyberSecQwen 4B                | athena129 (lablab.ai) | security             | text          | no             | no             | 2.50 GB  | Apache-2.0 |
| Foundation-Sec 1.1 8B          | Cisco              | security                | text          | no             | no             | 4.92 GB  | Llama 3.1 Community License |
| Foundation-Sec 8B Reasoning    | Cisco              | security                | text          | no             | yes            | 4.92 GB  | Llama 3.1 Community License |

The columns Agent and web and Deep reasoning give the buttons of the web application that each model
enables, from the capabilities of its entry (`tools`, `reasoning`, `reasoning_always`): with "with
reasoning", Agent and Web come with the deep reasoning, and the models trained to reason before each
answer, the Thinking models, Foundation-Sec 8B Reasoning and DeepSeek-R1 Distill Llama 8B, answer
directly while it is off, the engine ending their reasoning at once. These capabilities were
verified model by model. The template of each file gives those of its format in the engine. Then the
models of 8B at most whose format gives tools or reasoning, served by the service built for Linux
with the system message and the tools of the web application, answered two requests that ask for a
web search, a question that calls for one and a calculation, with the deep reasoning when they
reason, and a question with the deep reasoning on and off, the only one Foundation-Sec 8B Reasoning
and DeepSeek-R1 Distill Llama 8B answered since they call no tools.
Qwen2.5 Coder 1.5B and 7B made no call that the engine reads in their 8 answers each, 13 of the 16
writing their call as a JSON block, between code fences or the double braces of the example of their
template, or as an empty tag, so that their entries give no tools. Mistral Small 3.2 24B, Devstral
Small 2 and Qwen3-VL 30B A3B Thinking keep the capabilities that their format gives and that their
authors document.

The list gives each function models that read images and models that read text, from 2 to 6 GB
for the computers of 8 and 16 GB of memory, one mixture of experts for those of 24 GB and, for
those of 32 GB, a general assistant and a programming agent:

| Function | Text and images | Text |
|----------|-----------------|------|
| General  | Qwen3-VL 2B, 4B and 8B, Qwen3-VL 30B A3B Thinking, Ministral 3 3B and 8B, Mistral Small 3.2 24B, EuroVLM 9B | Phi-4-mini, EuroLLM 9B, Granite 4.2 3B and 8B, DeepSeek-R1 Distill Llama 8B, Olala 1.0 mini 7A1B |
| Code     | Qwen3-VL 2B Thinking, Qwen3-VL 4B (Thinking and Instruct), Qwen3-VL 8B (Instruct and Thinking), Qwen3-VL 30B A3B Thinking, Devstral Small 2 | Granite 4.2 3B and 8B, DeepSeek-R1 Distill Llama 8B, Qwen2.5 Coder 1.5B and 7B |
| Security | Qwen3-VL 2B Thinking, Qwen3-VL 4B (Instruct and Thinking), Qwen3-VL 8B (Instruct and Thinking), Qwen3-VL 30B A3B Thinking | CyberSecQwen 4B, Foundation-Sec 1.1 8B and 8B Reasoning |

The choices follow the published measures: Qwen3-VL gives the best scores of the models that read
images and that the engine runs (MMMU 67.4 for the 4B Instruct, 74.1 for the 8B Thinking, OCRBench
881 and 896); Granite 4.2 gives the best scores of reasoning and code under 6 GB (LiveCodeBench v6
69.7 for the 3B and 73.2 for the 8B); Foundation-Sec 8B Reasoning maps the vulnerabilities to their
weaknesses best among the models of 8B (CTIBench-RCM 0.753), and CyberSecQwen 4B, fine-tuned from
Qwen3-4B-Instruct-2507, keeps 97 % of the score of Foundation-Sec 8B Instruct on that task at half
its size (CTI-RCM 0.666) and exceeds it on the questions of threat intelligence (CTI-MCQ 0.587,
measured by its authors under the protocol of Cisco). Qwen3-VL 30B A3B Thinking, a mixture of 128
experts of which 8 compute each token, reads images and reasons as the other Qwen3-VL Thinking
models do, at the pace of a model of 3B. Ministral 3, which Mistral AI trained in partnership with
NVIDIA, reads images through its Pixtral encoder, as does Devstral Small 2, the programming agent of
24B of Mistral AI, which reads screenshots and diagrams, and Mistral Small 3.2 24B, the general
assistant of the same size, which follows instructions more closely than Mistral Small 3.1 (84.78 %
of the instruction tests of its authors against 82.75 %), answers better in conversation (Wildbench
v2 65.33 against 55.6, Arena Hard v2 43.1 against 19.56), falls into endless repetitions less often
(1.29 % of the long and repetitive prompts of its authors against 2.11 %) and calls tools more
reliably; its GGUF files by Unsloth keep the format of version 11 of its tokenizer, whose template
writes the tools before the last question and an identifier with each call and each result.
Phi-4-mini is the latest small model of Microsoft with a standard decoder. DeepSeek-R1 Distill Llama
8B, which DeepSeek distilled from DeepSeek-R1 into Llama 3.1 8B, reasons before every answer on
mathematics, logic and code (AIME 2024 50.4, MATH-500 89.1, GPQA Diamond 49.0 and LiveCodeBench 39.6
at the first attempt, measured by its authors); its GGUF file by Unsloth keeps the template of
DeepSeek, which writes the system message of the web application at the head of the prompt, where
its authors advise to give the instructions in the question. EuroLLM 9B Instruct translates and
writes the 24 official languages of the European Union best of the list (FLORES 88.9), and EuroVLM
9B Preview, built on it, reads images in these languages; its publishers give it as a preview
version. Olala 1.0 mini 7A1B, designed in France by OVHai LLM (OVHcloud group) and trained on three
European supercomputers, computes each token with about 1B of its 6.8B parameters and keeps keys
and values in 7 of its 36 layers only (see [Hybrid decoders](#hybrid-decoders)); it reasons on
request and calls tools, and its authors measure it strongest on instruction following (IFBench
57.7, 68.0 on average over their twelve benchmarks) and weakest on competition mathematics. Its
entry names the Q6_K file among the three quantized files its authors publish for their fork of
llama.cpp, which the engine reads as they are: the authors measure it closer to the weights in BF16
than their Q5_K_M file (divergence 0.0106 against 0.0194, the same next token 94.6 % of the time
against 92.8 %) for 0.32 GB more, and the engine writes with it at the pace of the Q5_K_M file
(see [Hybrid decoders](#hybrid-decoders)). Their Q8_0 file, the closest of the three (0.0040,
96.9 %), keeps three kinds of matrices in BF16, whose products of floats make it the slowest here.

Without the models that come with the complete installer, the service downloads at its first start
the default language model and the default embedding model of the catalog, whatever the options of
the installation and the other models installed, unless the computer is offline, whose offline
bundle carries them. A download of these models in progress goes on, one cancelled in the Models
window starts again at the next start of the service, and one that failed at the next refresh of the
catalog, every six hours. The default language model then stands for the model that comes with
Albireo: it serves the work in the background whatever the models of the functions, the descriptions
of the images of the projects included, even beside a general model that reads no image; it takes,
when it arrives, only the functions that no other model serves, a general model chosen serving those
without a model of their own, then the functions a deactivation or a deletion frees, cannot be
deleted (code `builtin_model`), and shows as coming with Albireo in the Models window, where a newer
version of its catalog entry shows as an update. A catalog that names another default model leaves
the work in the background to the one the service chose and recorded until the other is installed.
The model of the complete installer, installed over it, takes the work back and the functions of the
model of the catalog made of the same file, whose files stay until the Models window deletes them. A
language model that arrives takes the functions its entry names that no model holds; an embedding
model serves the `embedding` function alone. A function without a model chosen for it is served by
the general model, else by the model that comes with Albireo. In the Models window, Deactivate gives
every function of the selected model to the model that comes with Albireo, as its deletion does, so
that these functions stay with it after a restart of the service, and "Activate for…" checks the
functions it serves: a function not checked is taken from the model that serves it, and a function
checked goes back to the model that comes with Albireo, which keeps it after a restart; the
functions of that model stay checked and greyed, with the work in the background it keeps, as does
the document search of an embedding model (`role` of `/albireo/v1/models/<id>/deactivate` for one
function). The functions a model serves through its general function stay with it when its general
function alone goes back, and a function it no longer serves, after a change made elsewhere, is
refused with the code `role_not_served`, the list then showing its functions as they are. The status
gives the model each function uses (`active`) apart from the ones chosen (`selected`). The engine
computes an embedding model as it computes a language model, then takes the hidden state of the last
token of each text, normalized, as its vector (`pooling_type` 3 of the GGUF file); its keys and
values are given back as soon as each text is read.

A model can also be imported from any GGUF file: the Models window sends it to the service
(`/albireo/v1/models/upload`), read with the rights of the user who chose it, or the service
imports the files placed in `<data>\import`. A file prepared by the build of Albireo keeps its
identity (`albireo.id`, `albireo.name`, `albireo.roles`, `albireo.inputs` in its metadata). A file
whose content is the one of a model already installed or of a model that comes with Albireo is not
copied again: the answer lists it under `already` and it leaves the import folder. A file never
takes the identifier of another installed model (it becomes `<id>-import`, `<id>-import-2`...),
except the newer version of a model of the catalog, which replaces it once the engine has let the
loaded model go; the download of a model that comes with Albireo is refused (`builtin_installed`).

The route `/albireo/v1/import` reads a folder given by its path only when it is the import folder,
or a signed offline bundle, whose files are read by name, size and hash as its catalog lists them
before anything is copied. Every other path is refused with a code (`import_use_upload` for a
plain file, `import_path_relative`, `import_path_network`, `import_path_device`,
`import_path_invalid`), and a folder that is neither gives the same answer whatever it holds
(`import_not_bundle`), so that the service, which reads every file of the machine, reveals
nothing of the folders of another account. The files are opened folder by folder from a trusted
folder, through no link, junction or mount point, and a hard link is refused.

The Models window lists the language models, with their functions, their inputs and their state;
the embedding model serves the document search and is given apart (`embedding_models` of
`/albireo/v1/models`). The inputs of a model (`inputs`: `text`, and `image` or `audio` for the
models that read them, text when the catalog does not say) decide the attachments of the web
application: the documents, whose text the browser extracts, go to every model, and an image or
a sound only to a model that reads it; the attachment button of each conversation names the inputs
of the model of its function, and the file picker offers what it reads. A model that reads images
comes as two files, the decoder and its projector, which the Models window counts together. A
projector imported alone waits for its decoder (`pending_projectors`), then goes with the decoder
whose catalog entry names its SHA-256, else with the decoder of an architecture that reads images
whose width is the width of its tokens, the closest names deciding between several.

### Models that suit this computer

The window of the models writes in bold and in light blue the rows of the models that suit the
hardware of this computer, the model that comes with Albireo included, and the details of a model
say how it suits it; `GET /albireo/v1/models` gives the rating of each model (`fit`: `suited`,
`code`, and `memory`, the bytes of the device the code names). The rules
([`host/model_fit.h`](host/model_fit.h)) read the sizes and the parameters of a model alone, so that
a model added to the catalog, or imported, is rated as the others:

- A CUDA card suits a model when its memory, less 1 GiB or a tenth of the card for the driver, the
  display and the other programs, holds the files of the model and its work memory, 1 GiB and 5 %
  of its files for its keys and values and its buffers (`card`);
- Without such a card, the memory of the computer suits a model when half of it holds the files and
  the work memory, and when the engines read the weights of a token ten times a second at the
  throughput of the memory (`memory`): the decoder, or for a mixture of experts the share of the
  decoder of its active parameters. A model that the memory holds but reads slower is usable
  (`too_slow`), and a model that no device holds is too large (`too_large`);
- The throughput of the memory comes from the measure of the engines (Accelerator, Measure the
  engines): the tokens per second of the model measured times the weights a token of that model
  reads, the fastest of the engines that compute on the processor or on its integrated graphics;
  20 GB/s without a measure.

The active parameters of a mixture of experts come from its entry in the catalog
(`active_parameters`, which [`tools/make_catalog.py`](tools/make_catalog.py) gives for Olala 1.0
mini 7A1B and Qwen3-VL 30B A3B from the next catalog on) or, once the model is installed, from the
header of its file: the tensors outside the experts and the share of the tensors of the experts that
a token takes (`expert_used_count` of `expert_count`). A mixture of experts without them counts as a
dense model. The models stay without rating while the service describes its engines, the cards then
unknown.

## Models that come with Albireo

[`resources/builtin_models.json`](resources/builtin_models.json) names the models the complete
installer carries, the file each one comes from, pinned to a commit with its size and its SHA-256,
and the quantization Albireo ships:

| Model                        | From                                                     | Shipped         | Functions               |
|------------------------------|----------------------------------------------------------|-----------------|-------------------------|
| Qwen3-VL-4B-Instruct-albireo | Qwen3VL-4B-Instruct-Q4_K_M.gguf of Qwen, 2.50 GB, and its projector mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf, 0.45 GB | Q4_K_M and Q8_0, 2.95 GB | general, code, security |
| Qwen3-Embedding-0.6B-albireo | Qwen3-Embedding-0.6B-Q8_0.gguf, 0.64 GB                  | Q8_0, 0.64 GB   | document search         |

The build retrieves and converts them as the import example of dlib reads a GGUF file
([`examples/slm_gguf_import_ex.cpp`](../../../../examples/slm_gguf_import_ex.cpp)), with the code
of the engine:

1. [`cmake/builtin_models.cmake`](cmake/builtin_models.cmake) downloads each file once into the
   cache, `%LOCALAPPDATA%\Albireo\build-cache` (`~/.cache/albireo` on Linux, `ALBIREO_MODEL_CACHE`
   or `-ModelCache` otherwise), named by its SHA-256, which it checks; a file already there is kept
   only when its size and SHA-256 match, and a download stops after two minutes without data;
   behind a proxy, the download takes the one of `HTTPS_PROXY`. `build_windows.ps1` first gives the cache the files already on
   the computer, in the models folder of an installation of Albireo or in `$HOME\models`, whose
   SHA-256 matches;
2. [`tools/albireo_builtin.cpp`](tools/albireo_builtin.cpp) reads it with the GGUF reader of dlib,
   resolves its geometry as the engine does, which rejects an architecture or a configuration the
   engine does not run, checks that its tokenizer gives back a text it encoded and that the engine
   recognizes its chat template;
3. it converts the model: a model published in Q8_0 is quantized again to the Q4_K_M mix of the
   GGUF format (Q4_K, with Q6_K for the shared embeddings, the values of the attention and the
   down projections of the first and last eighths of the layers and of one layer in three between
   them), with the search and the mix of the reference quantizer of the format, whose output it
   matches byte for byte, and the first and last rows of each matrix are checked against their
   source; a model published in Q4_K_M, as Qwen3-VL-4B-Instruct is, keeps its weights. The
   metadata receive the identity of the model in Albireo. The projector of a model that reads
   images is checked against its SHA-256, read by the image encoder of the engine and installed
   beside its model (`<id>.mmproj.gguf`);
4. the converted file is read and checked again, then kept in the cache under the name of its
   conversion, so that the next builds reuse it; it reaches `bin/models` of the build tree by a
   hard link, with its manifest `builtin.json`, and the complete installer as the overlay that
   follows its program ([`common/builtin_models.h`](common/builtin_models.h)), or in
   `albireo-setup.models` beside it when both would reach the 4 GiB Windows runs, the program then
   followed by its reference to that file; the overlay and the reference are read back before they
   take their names.

The conversion takes a few minutes and the cache holds about 6.8 GB, the downloaded files and the
converted ones; the models of the complete installer weigh about 3.6 GB. `-DALBIREO_BUILTIN_MODELS=OFF`, or
`-NoBuiltinModels` of `build_windows.ps1`, builds without them; a cross build gives
`ALBIREO_BUILTIN_TOOL`, the `albireo-builtin` of the build machine.

The installer copies the models to the `models` folder of the programs, checks their hashes, and
writes their manifest last; the service registers them at each start (source `builtin`, the
suffix `-albireo` in their names). A model that comes with Albireo takes the functions no model
holds, which on a new computer means every function; it can leave them to other models, and it
cannot be deleted (code `builtin_model`). The catalog entry of the file it was made from
(`source_sha256` of the manifest) leaves the Models window and its download is refused
(`builtin_installed`): the model that comes with Albireo stands for it. The language model among
them serves the work in the background (`albireo-background`) and stays loaded whatever the
functions. The complete installer removes the models an earlier version brought and this one no
longer carries, whose functions go to the new model of the same kind; the installer of the updates
leaves the models in place. Albireo runs these models with its own engine, the
quantized kernels over the mapped file, as every other model: the compiled networks of dlib
(`slm_gguf_import_ex --convert`) compute in single precision and remain the tool of training and
fine tuning.

## Computers without network

The `offline` setting, set by the installer (option "This computer has no Internet access",
`/offline`) or by the window of the computer, makes the service open no connection: the catalog,
the updates, the downloads and the web access are refused with the reason, and the menu of the
icon greys "Check for updates". What the service needs then comes from an offline bundle,
prepared on a computer with network:

```
python3 dlib/dlib/external/albireo/tools/make_offline_bundle.py <folder> [--models qwen3-vl-4b-instruct,qwen3-embedding-0.6b] [--from ~/models]
```

The bundle holds the signed catalog and the signed update feed that the website serves, or those of
the folder `--dist` names, the folder of the publication for instance (see
[Publishing a version](#publishing-a-version)); the installer the feed announces, taken from
`--installer`, else from the folder of `--dist`, else downloaded from the folder of the versions on
the website; a `models` folder with the models chosen, taken from the folders of `--from` or else
downloaded from the addresses of the catalog, each model that reads images with its projector (the
two default models when `--models` is absent); and a `README.txt`. `--complete <albireo-setup.exe>`
adds the complete installer of a build, which carries the models that come with Albireo: the bundle
then needs no models. The installer of the updates and the files of the models are checked against
the hashes of the signed files when they enter the bundle, the complete installer against the
version of the feed, and each file again by the service when it installs it; the signatures are
checked with `albireo-sign` (`--sign`, else `build-albireo/bin`, else the `PATH`), and `--no-verify`
leaves that check to the service. The bundle is used in one of three ways:

- its installer, `albireo-setup-complete-<version>.exe` when `--complete` added it, else
  `albireo-setup-online-<version>.exe`, started from the bundle installs Albireo, and the service
  installs the catalog and the models at its first start;
- the Import button of the Models window, given the folder of the bundle, installs the catalog,
  the models and the update of an installed computer;
- the content of the bundle copied into `C:\ProgramData\Albireo\import` is installed by the service
  within a minute; a file that cannot be installed is renamed with the suffix `.rejected`.

A catalog older than the one in place is never installed, and an update is installed at the next
start of the service.

On a computer with network, every request of the service runs on a thread of its own and is
bounded in time: 10 seconds to resolve the name of the server and to connect to it, including the
TLS handshake, then 20 seconds without data for the catalog and the feed. The requests of the users
never wait for the network. When the service stops or goes offline, the transfers in progress stop
at once and no new connection opens; a connection that httplib is opening ends within its bounds,
10 seconds for the connection and its TLS handshake and, behind a proxy, the answer of the proxy,
while the service tells the Windows service manager that its stop goes on.

## Publishing a version

The feed and the catalog each bear a detached signature (ECDSA P-256 over their exact bytes) that
the programs check with the public key built into [`host/crypto.cpp`](host/crypto.cpp). The private
key stays with the publisher; `albireo-sign keygen` refuses a path that exists, so that the key of
the feed is never replaced, and gives the private key to the account that runs it alone. The
programs travel in the installer, which carries the service, the tray, every engine with the
runtime libraries of its device, and the web application.

The website of Cydral Technology publishes the versions in one folder,
`https://cydral-technology.eu/files/albireo/dist/` (`ALBIREO_DISTRIBUTION_URL` of
[`common/version.h`](common/version.h)): `feed.json`, `catalog.json`, their signatures, the
installer of the updates, `albireo-setup-online-<version>.exe`, the complete installer,
`albireo-setup-complete-<version>.exe`, and the models of the latter,
`albireo-setup-complete-<version>.models`, when the build puts them beside it. The service asks that
folder alone for the feed, the catalog and the installer of an update
([`host/distribution.h`](host/distribution.h)), without account and without password. The files of
the models come from the Hugging Face hub alone (see [Models](#models)), and the website holds no
copy of them. A file the website does not serve yet makes the update fail with the code
`update_not_published`, which names its address; the other failures name the address and their
cause. The signatures and the hashes check every file.

The chain of the website, a folder of its own outside the repository (`~/work/cydral-website` under
WSL), is the only one that carries files to the hosting. It publishes the files of its folder
`releases/files` under `files/` of the website, with one layout for every product: the folder of
the publication of Albireo is `releases/files/albireo/dist`, served as the folder above. The
repository holds the sources, the release notes of each version in [`notes`](notes)
(`notes/<version>.json`, the texts by language) and, in [`dist/albireo`](../../../../dist/albireo),
the signed catalog: nothing of a publication is written in it.
[`tools/publish_release.py`](tools/publish_release.py) joins the two chains, under WSL, in this
order:

- it checks that both installers carry the version of [`common/version.h`](common/version.h), that
  the private key signs what the key built into the programs verifies, that the catalog of the
  repository bears its signature, that neither the folder of the publication nor the website holds
  the feed of a later version or a catalog published after the one of the repository, and that the
  disk of the folder has room for the files; a failure leaves every folder as it is, and so does a
  website that cannot be read from the computer, or that answers with something else than a feed
  and a catalog, as a portal or a filter of a network does: its version stays unknown;
- it fills the folder of the publication, where a file already there as it is stays: the installers
  under their published names, the catalog and its signature, each first copied under a name that
  starts with a dot, which no feed names and the chain leaves aside, and compared with its source,
  and the feed, with the name of the installer of the updates, its size, its SHA-256 and the release
  notes, signed and its signature checked;
- it gives these files their names, the installers first and the feed last, and the installers of
  the other versions leave the folder; a failure before the first name is taken leaves the folder
  as it was, and a failure after it is told with what the folder then holds, the same command
  completing the version;
- it runs `tools/site.sh status`, then `tools/site.sh publish`, from the folder of the website and
  on the terminal of the publisher, where the chain asks for the password of the hosting when it
  needs it, and stops when one of the two ends with an error;
- it reads the website until it serves the four signed files as they are in the folder of the
  publication, byte for byte, and the installers at their sizes, with the SHA-256 the list of the
  files of the website gives for each of them.

The program opens no session with the hosting, neither reads, keeps nor passes on its password, and
reads no setting of the website. The same command publishes from each computer of the publisher,
whose folders of the user differ: the installers are by default those of
`%USERPROFILE%\work\Dlib-Transformer-extensions\build-albireo\bin`, the copy of the repository
that [`tools/build_windows.ps1`](tools/build_windows.ps1) builds, found from WSL through `cmd.exe`
and `wslpath`; the folder of the website and the private key are by default `~/work/cydral-website`
and `~/keys/albireo-feed-signing.key`. `tools/site.sh take online`, run from the folder of the
website, brings to a computer the files that another one published.

```
python3 dlib/dlib/external/albireo/tools/publish_release.py --dry-run
python3 dlib/dlib/external/albireo/tools/publish_release.py
python3 dlib/dlib/external/albireo/tools/publish_release.py --deposit
python3 dlib/dlib/external/albireo/tools/publish_release.py --catalog
python3 dlib/dlib/external/albireo/tools/publish_release.py --check
```

`--dry-run` makes the checks, prints the files of the publication, its notes and the installers that
would leave the folder, and writes nothing. `--deposit` writes the files of the folder of the
publication and leaves the two commands of the website to the publisher, who runs them from its
folder, with the files of another product for instance; it goes on, with a note, on a computer that
cannot read the website. `--check` reads what the website serves, for the folder as it is, and
checks the signatures of its feed and of its catalog when `albireo-sign` is found. `--notes` names
another file of release notes than the one of the sources; without either, the notes the feed of
the folder already gives the version are kept, and a version without notes reads
"Albireo <version>". `--catalog` publishes the catalog of the repository between two versions, for
a model that left the hub or a model added to the list, once
[`tools/make_catalog.py`](tools/make_catalog.py) wrote it and `albireo-sign` signed it: the feed
stays the one of the folder of the publication, which must be the feed the website serves, byte for
byte, beside the installer it names, and the program reads no installer and no key.
`tools/site.sh deploy --prune`, of the website, removes the installers of the earlier versions from
the hosting.

The catalog lists models of the Hugging Face hub alone.
[`tools/publish_model.py`](tools/publish_model.py) stays for a model converted for the engine, which
it cuts into parts of less than 2 GiB attached to a release of GitHub, printing the entry of the
catalog with the architecture, the parameters and the context read from the file; no model of the
catalog is published this way.

[`dist/albireo/README.md`](../../../../dist/albireo/README.md) gives every step, the catalog
included. A feed announcing a higher version makes the services download the installer, check its
size and its SHA-256, and run it in update mode at their next start.

## Security

- The service listens on `127.0.0.1` only, refuses the requests whose `Host` is not local
  (421) and those whose `Origin` is another site (403), takes JSON bodies only, of 64 MB and
  524,288 values at most, and no body on `GET`, `HEAD`, `DELETE` and `OPTIONS`, and answers with
  `nosniff`, `no-referrer`, a content security policy and frame protections. It reads at most four
  bodies above 8 MB at once, each counted until its answer is written, and holds about 2 million
  parsed values at once across the requests (503 `busy` with `Retry-After` beyond), waits 30
  seconds at most for a client that reads or writes, closes an idle connection after 5 seconds,
  serves 64 connections at once with 128 more waiting, and ends a stream whose client lets more
  than 16,384 events wait.
- A string of a body, a member name included, that holds bytes outside UTF-8 or a NUL character is a
  binary stream where the routes read text: the request is refused (400, code `binary_content`, the
  place of the string in `param`, as `messages[2].content`, 200 bytes at most, `(a member name)` for
  a name, `(the document)` for a raw NUL character in the body) before it reaches the engine, a file
  or the log (1.1.9), and so is the name of a model file the tray sends. The other control characters
  of a text stay text, and the escape of a lone surrogate reads as U+FFFD. A NUL byte the model writes
  goes out as U+FFFD, so that an answer sent back with the history of its conversation passes, and the
  web application writes the NUL characters of what it sends as U+FFFD, and reads a text document of
  UTF-16 by its byte order mark. A body is UTF-8: Windows PowerShell 5.1 sends a string body in
  ISO-8859-1 unless its type names `charset=utf-8`, and its accented letters are then refused. The log
  writes each message as one line, whatever bytes it carries: the line ends as `\n` and `\r`, the other
  control characters and the bytes outside UTF-8 as `\xHH`, the tab staying, and the C1 controls, the
  separators of lines and of paragraphs and the marks that turn the direction of a text as `\uHHHH`.
- The administration routes compare the token in constant time; the token and the password of
  the proxy are files with restricted rights, and the data folder grants writing to the
  administrators and the service only: on Windows, the service secures it again at each start,
  and the import folder too when another account could write in it.
- The relay sends out of the computer only the discussions that turn it on, to the provider of the
  settings, which the administrator alone changes; as the rest of the interface, which takes no key,
  it serves every program and every account of the computer once it is ready, at the cost of the
  account of the provider. Its key and those kept for its other providers stay in `relay.secret`,
  encrypted with DPAPI on Windows, each bound to the provider, the address and the user it was given
  for, and go in the headers of the requests of their provider alone. With the pseudonymization,
  Pseudalis must answer from a data folder of SYSTEM or the administrators, or no text leaves; the
  values of the substitutes stay in the memory of the service, bounded, forgotten after two hours,
  and restore the answers of their own requests only.
- A database the service cannot open as SQLite, or whose pages fail the check of its start, is set
  aside as `albireo.db.corrupt-<time>`, and a new one records again the models of the models
  folder; a database opened read only is opened again at the next write that fails, and a database
  locked by another program is waited for 5 seconds: the service recovers without a restart once
  the cause is gone. The files the service writes reach the disk before they replace the previous
  ones, and `settings.json` has a copy, `settings.json.bak`, which the service reads when the file
  is damaged.
- The certificate of the local server comes from an authority of this computer alone, made by
  the service under LocalSystem with an ECDSA P-256 key, whose name constraints limit it to
  `localhost`, `127.0.0.0/8` and `::1`: Windows and the browsers refuse any certificate it would
  sign for another site. Its private key signs the certificate of the server once, in memory,
  and is never written. Both certificates last 397 days; 30 days before their end, or when the
  key of the server does not open, the service makes a new authority and a new certificate and
  replaces the authority in the trusted roots of the machine, after checking its constraints,
  when the installation chose to trust it. The authority is limited to the authentication of
  servers, and an authority whose key a version before 1.0.8 left on the disk is replaced at the
  start of the service. The private key of the server is encrypted with
  DPAPI for the LocalSystem account, in a file that SYSTEM and the administrators alone may open:
  a copy of that file opens under no other account and on no other computer. The service
  decrypts it in memory for the TLS server, without a file in clear. An update keeps the
  certificates and their trust, deletes the key of the authority of a version before 1.0.8 and
  encrypts its key of the server; an uninstallation removes the authority from the trusted roots
  and deletes the certificates and the keys.
- A staged update keeps the signed feed that announced it beside its installer; the service checks
  the version, the path, the size and the SHA-256 of the installer against it again, the file held
  open, right before running it.
- The feed, the catalog and every downloaded file are checked against signatures and hashes. The
  files of the models folder, of the import folder, of the downloads and of the updates are
  opened and created through no link, junction or mount point, their path checked again before
  each opening, renaming and deletion; the route of the paths reads only the import folder and
  the signed offline bundles (see [Models](#models)). Every error of the updates carries a code
  with its values (`update_signature`, `update_installer_mismatch`, `update_package_manager`...),
  which the tray explains in the language of the user.
- The website, the only source of the feed, of the catalog and of the installer of an update, and
  the Hugging Face hub, the only source of the files of the models, bring nothing the signed feed
  and catalog do not name, at the size and with the SHA-256 they give: a file that differs is
  refused. A web page that a proxy or a filter of the network sends in place of an answer, a body
  cut short, a JSON of other types, a stalled server and a connection reset end the attempt with
  its message, bounded in time, and no exception leaves the threads of the downloads and of the
  checks. Both sources are public: the service carries no password and no key for them, and the
  messages and the logs name their addresses.
- The JavaScript the agent mode runs executes in a sandboxed frame of opaque origin, in a worker
  stopped after 15 s; the page builds its own copy of each answer of the frame, with checked and
  shortened fields, and gives up on a frame silent for 20 s.
- The web access reads the pages of public addresses only, the names and the addresses of this
  computer and of the local networks refused, its connection going to the address checked; it
  follows the redirections itself, each address checked again, and reads 2 MB of text and 20 MB of
  PDF at most. The application reads only the addresses of the discussion, reads the pages
  in an inert document, and gives their text to the model as untrusted data (see
  [Web access](#web-access)).
- The text read aloud reaches the synthesizer through `albireo-speech.exe` alone, started for each
  reading with a token of low integrity and without privileges, which cannot write in the folders
  of the service, of the programs or of the users, in a job of 256 MB that ends it with the service
  and refuses it any child process; the text is first reduced to the letters of the Latin scripts,
  the digits and the usual punctuation, so that no markup of the synthesizer, some of which names
  files, reaches it.
- The engine libraries are loaded from the `engines` folder of the installation, with their
  dependencies searched in that folder first. The service searches the libraries it loads by
  name in its own folder, in `engines` and in System32 only, never in the `PATH` or in the current
  folder, and loads the parts of cuDNN from `engines` by their full paths, so that another copy of
  CUDA, cuDNN or OpenVINO on the machine is never taken.
- A model file is read within bounds, checked before anything is allocated: 2^20 entries and
  arrays of 2^24 values at most in the GGUF file, an alignment that is a power of two up to 65,536,
  1,024 layers at most and no more than its tensors, 1,024 heads, a width of 2^17, a feed-forward
  width of 2^20, heads of 4,096 values, a context of 2^26 positions, a vocabulary of 2^24 tokens,
  4,096 experts, the tokens of beginning and end within the vocabulary, each integer checked
  before it narrows and each real finite. The options of a load and the settings of the engine
  are numbers within bounds too (a context of 2^26 positions, 256 sequences, 65,536 tokens per
  pass, 2^24 MB of keys and values at most). A file outside these bounds is refused at once,
  whatever it declares.

## Data folders

| Path (Windows)                         | Content                                                      |
|----------------------------------------|--------------------------------------------------------------|
| `C:\Program Files\Albireo`             | programs, engines, web application, licenses, `albireo-files.json` |
| `C:\Program Files\Albireo\models`      | the models that come with Albireo and their `builtin.json`   |
| `C:\Program Files\Albireo\speech`      | the voices of the speech synthesis                           |
| `C:\ProgramData\Albireo\settings.json` | settings, and their last copy `settings.json.bak`            |
| `C:\ProgramData\Albireo\proxy.secret`  | password of the proxy, readable by the administrators and the service |
| `C:\ProgramData\Albireo\albireo.db`    | installed models, downloads, usage, catalog                   |
| `C:\ProgramData\Albireo\models`        | models (or the folder chosen at installation)                |
| `C:\ProgramData\Albireo\import`        | offline bundles and models, installed within a minute        |
| `C:\ProgramData\Albireo\certificates`  | certificates of the local authority and of the server, key of the server encrypted for LocalSystem |
| `C:\ProgramData\Albireo\engine-cache`  | compiled graphs of OpenVINO, file of the extended memory, weights of the graphs of OpenVINO while their models are loaded (`graphs`) |
| `C:\ProgramData\Albireo\logs`          | logs of the service and of the installer                     |
| `C:\ProgramData\Albireo\updates`       | installer of the next version, with the signed feed that announced it |
| profile of the browser of each user    | discussions, projects, passages, images, preferences and drafts of the web application (IndexedDB of `https://localhost:8443`), and the copy of all of them but the passages and the drafts (cache storage of the same address), which the uninstallation deletes with the data |

The data folder is the one the installer recorded (`DataDir` under `HKLM\Software\Albireo`),
`C:\ProgramData\Albireo` by default, which may be chosen at the installation; `ALBIREO_HOME`
replaces it when no folder is recorded, and for the development on Linux. On Windows the
variable is read from the environment of the machine (the system variables), which the service
receives; the variable of a user's own environment is ignored.
