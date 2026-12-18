# Dlib Transformer Extensions

> [!IMPORTANT]
> **Dlib Transformer Extensions** brings modern **Transformer-oriented modeling** into the **Dlib** ecosystem through reusable architectural components, language-model utilities, training helpers, progressive examples, and reusable checkpoints — all designed for practical use in standard **C++14**.
>
> The project now covers a complete lifecycle: **load an open-weight model from a GGUF container**, run it, **convert it into a native Dlib network**, **continue training it**, **specialize it by SFT and LoRA**, or **distill it into a smaller student of a different architecture** — without leaving C++ and without a Python runtime in the loop.

> [!NOTE]
> This repository is documented through two complementary entry points:
>
> - [`examples/`](examples) for the progressive workflows and runnable demonstrations
> - [`models/`](models) for reusable artifacts and pre-trained checkpoints

---

## At a glance

This repository exists to make **modern Transformer development more accessible, inspectable, and reusable inside Dlib**.

It is not just a collection of example programs, and it is not just a low-level patch set either. Instead, it provides a **full practical bridge** between:

- **core Transformer building blocks**
- **training and inference utilities**
- **reference usage programs**
- **reusable trained artifacts**

In concrete terms, the project gives Dlib users a way to explore, implement, test, and progressively industrialize Transformer-based workflows in a codebase that remains close to the strengths of the Dlib philosophy: **clarity, portability, composability, and C++ integration**.

---

## Project overview

Transformers were introduced in the 2017 paper **“Attention Is All You Need”**, which proposed an architecture based on attention mechanisms rather than recurrence or convolution.[^vaswani2017] The paper presented a full **encoder-decoder** architecture and emphasized improved parallelization and stronger modeling of sequence relationships.[^vaswani2017]

Since then, Transformers have become a dominant architecture across many machine learning applications. They are now widely used for a broad range of language-modeling and sequence-processing tasks, with encoder/decoder variants and self-attention at the core of their operation.[^google-transformers]

This repository brings that evolution into the Dlib world by extending Dlib with a practical base for:

- Transformer-oriented architectural components
- language-model data and utility layers
- training and scheduling support
- progressive example programs
- reusable trained model artifacts

The project is publicly exposed on GitHub as an open-source repository and is licensed under **BSL-1.0**, reinforcing its role as a reusable and inspectable codebase rather than a closed demonstration artifact.

---

## Why this project matters

### 1. It expands Dlib into a strategically important AI space
The repository positions Dlib within a domain that has become central to modern AI: Transformer-based modeling. In practice, this means giving Dlib users access to a family of methods that now underpins a wide range of state-of-the-art sequence and representation workflows.[^google-transformers][^islam2023]

### 2. It helps keep advanced model development open and inspectable
Because the repository is public and open source, it offers something many teams actively look for: a codebase that can be **read, modified, audited, adapted, and self-hosted**. That matters especially for organizations that want to reduce dependence on opaque hosted services and instead build **specialized, controlled, or sovereign AI workflows** around code they can inspect directly.

### 3. It makes specialization more realistic than generic model consumption
Large general-purpose models are powerful, but many real-world needs are domain-specific. This repository is particularly interesting because it does not stop at generic theory: it provides **example programs**, **training paths**, and **artifact organization** that make specialization more concrete.

### 4. It supports a full learning-to-reuse continuum
Many repositories are either too low-level to use easily or too high-level to teach anything. Here, the structure is more valuable because it spans:

- reusable library components
- practical workflows in `examples/`
- reusable artifacts in `models/`

That makes the project useful not only for experimentation, but also for reproducibility, adaptation, and eventual deployment.

### 5. It closes the loop between consuming a model and owning one
Most tooling around open-weight models stops at inference. This project deliberately goes further: a container read from disk becomes a **native Dlib network whose weights are ordinary trainable parameters**. From there the usual Dlib machinery applies — optimizers, visitors, serialization, fine-tuning — which turns a downloaded artifact into a starting point rather than an endpoint.

### 6. It turns the vocabulary into a decision rather than an inheritance

A published small model carries a tokenizer sized for the largest member of its family, and spends a third of its parameters on entries it barely needs. A project that builds its own tokenizer does not: it can size the vocabulary to the model, hold the embedding table to a sixth of the parameter count, and put the difference back into the blocks where it does work.

That freedom has to be used carefully, because a vocabulary is a fixed budget shared between writing systems that share nothing with each other, and one spent badly leaves a language segmented almost byte by byte — a defect no training curve reveals. The library measures it before a run starts rather than after. Training a tokenizer is quick as well: pair counts are updated incrementally over the distinct segments of the corpus, so a gigabyte of text yields an eight-thousand-entry vocabulary in minutes, with the same merges as the plain algorithm.

### 7. It creates a foundation for sovereign and specialized model stacks in C++
One of the strongest strategic dimensions of the project is that it supports an approach where organizations can build **specialized**, **inspectable**, and potentially **sovereign** model stacks without leaving the C++ / Dlib ecosystem. That is particularly compelling when teams need stronger control over model behavior, runtime integration, training artifacts, or deployment boundaries.

---

## What are Transformers?

Transformers are a family of neural network architectures built around **attention**, especially **self-attention**, which allows each token in a sequence to directly weigh the importance of other tokens in the same sequence.[^google-transformers]

The original Transformer introduced in 2017 used an **encoder-decoder** design. In broad terms:

- the **encoder** transforms the input sequence into an internal representation
- the **decoder** consumes that representation to produce an output sequence

This architecture was first applied to machine translation, but the same underlying principles generalized well beyond that initial use case.[^vaswani2017]

### Why Transformers changed the field

Transformers became so influential because they solved several practical limitations of earlier sequence models:

- they reduced the sequential bottleneck of recurrent processing
- they improved the handling of long-range dependencies
- they scaled better under parallel hardware training
- they generalized across many task families

This is one of the key reasons the architecture went on to underpin major modern model families and expanded far beyond NLP.[^google-transformers][^islam2023]

### Main Transformer families today

Modern practice commonly distinguishes between:

- **encoder-only models** for representation and understanding tasks
- **decoder-only models** for autoregressive generation
- **encoder-decoder models** for conditional transformation and structured transduction

This distinction is important for reading this repository because the project already covers some Transformer-derived workflows more directly than others, while still leaving room for future expansion.

---

## Why Dlib for Transformers?

Dlib has long been appreciated for its emphasis on **clean APIs**, **strong engineering discipline**, and **practical C++ use**. This repository matters because it extends those strengths into a domain that is usually dominated by Python-first ecosystems.

That creates a valuable alternative for users who need one or more of the following:

- close integration with existing C++ systems
- inspectable and portable model code
- direct control over data paths and training logic
- reusable abstractions rather than opaque wrappers
- an environment where modern Transformer experimentation can remain aligned with a systems-engineering mindset

In other words, the project is not only about adding Transformers to Dlib. It is about doing so in a way that preserves the practical identity of the Dlib ecosystem.

---

## What the project currently covers

The project has grown from a set of Transformer building blocks into a **model lifecycle**, from an existing open-weight artifact to a specialized model of your own design.

### Interoperability with the open-weight ecosystem

**GGUF containers are read directly.** The reader parses the metadata, detects the architecture family, and reports what it found before touching a single weight. Detection currently spans the **llama, mistral, mixtral, gemma, gemma2, qwen2, qwen3, granitemoe and olala** families, which together account for the large majority of open-weight decoder models published today.

**Quantized weights are dequantized on the fly.** The legacy block formats (**Q4_0, Q4_1, Q5_0, Q5_1, Q8_0**), the whole **k-quant** range (**Q2_K** through **Q6_K**) and **IQ4_NL** are supported. The grid-based i-quants (**IQ1, IQ2, IQ3**) are not, and the loader says so rather than producing plausible noise.

**Compatibility is reported, not assumed.** Before any import, a compatibility pass lists what is supported, what is merely noted, and what blocks. Mixture-of-experts containers, for instance, are served by the runtime engine but explicitly refused by the static path, because the compiled network has no expert packing. An honest refusal is worth more than a silent approximation.

**The bytes from outside are read within their bounds.** A container, a serialized model or a payload from another computer may be forged or damaged, so each reader checks the sizes it reads against the bytes it holds. The GGUF reader bounds the bytes of each tensor by the size of the container, and the product of the dimensions of a tensor that are not zero by 2^60. `dlib::deserialize()` compares the size that a stream declares for a string, a vector of bytes, a matrix, an image, a tensor or the elements of a `dlib::array` with the bytes the stream still holds before it takes more than 1 MiB of memory for them, the room of a `dlib::array` beyond its elements staying within 64 MiB, and reads the elements of the other standard containers as they come after a first reservation of 64 MiB at most, a vector of a type that holds nothing taking its declared size at once. From a stream that cannot tell its size, as a pipe or a socket, the bytes of a block larger than 1 MiB come into memory of their own until half of them came, and so do the elements of a matrix or an image beyond 64 MiB, a `dlib::array` growing with them from 64 MiB, or refused beyond 64 MiB when its elements cannot move, so that beyond 64 MiB the container takes at most twice what the stream gave and the memory held at once three times. It refuses negative dimensions and dimensions whose product overflows; the product of the dimensions of a tensor that are not zero is bounded all the same, a size of a matrix, of an image or of a tensor beside a size of zero stays within 2^30, and a signed integer keeps the bytes it was written with, the most negative one included. The tokenizers check the tables they read (each merge of a BPE vocabulary joins two earlier tokens and spells their bytes, the size of the vocabulary counts its merges and its special tokens at least, the tables of a pretrained vocabulary have one entry per token, a special id names a token or none), and a stream they refuse leaves the tokenizer read into as it was; the memory of n-grams checks the geometry it reads before it draws its tables and keeps what it held when it refuses one. The views of a tensor and the matrix products of the processor and of the card check their sizes, an empty operand included, so that a layer whose view of its parameters was altered is refused with a `dlib::error` where it would read past them. `test_serialize` reads forged sizes and dimensions through streams that tell their size, that cannot tell it, that seek by `seekoff()` alone and whose seek throws; `test_tokenizer` and `test_dnn_layers` read random, altered and cut bytes.

**Hybrid decoders are served by the runtime engine.** The `olala` family, that of Olala 1.0 mini 7A1B of OVHai LLM, replaces most attention layers with Mamba-3 layers of several inputs and outputs per channel, keeps a differential attention whose keys and values are tensor products in one layer out of five, routes each token through a mixture of experts in a latent space, and turns the hidden state on its sphere in place of normalizing it. `dlib::runtime_transformer` reads such a container token by token, each layer keeping its state, on two primitives added to the tensor tools, `tt::mamba3_step()` and `tt::geodesic_update()`, with their kernels for the processor and for CUDA; the first one takes one token or the tokens of a prompt in one call, a single launch on a card. Four more operations compute the experts of such a layer where its hidden states are: `tt::expert_routes()` chooses the experts of each token from the scores of the router, `tt::gguf_matvec_picked()` multiplies the matrices of the chosen experts where they lie among those of the layer, and `tt::squared_relu()` and `tt::mix_rows()` give their activation and their weighted sum; the `cuda` engine of Albireo computes the layers of Olala 1.0 mini on a card with them, for the passes it times faster there than on the processor. The static path refuses these containers, as it refuses the mixtures of experts.

**The layers of these families also train.** Each one is a Dlib layer with its backward pass, whose computation goes through the tensor tools, with a kernel for the processor and one for CUDA. `mamba3_` ([`linear_attention.h`](dlib/dlib/dnn/linear_attention.h)) runs a batch of sequences through the Mamba-3 recurrence in one call of `tt::mamba3_step()`, keeping the state every run of tokens, and `tt::mamba3_step_gradient()` computes each run again from its checkpoint to give its gradient. `routed_experts_` ([`experts.h`](dlib/dlib/dnn/experts.h)) chooses the experts of each token: by sigmoid scores, in a latent space, with experts in squared ReLU as Olala does (`latent_experts`), or by a softmax over the eight best, with SwiGLU experts as Qwen 4 does (`token_experts`); a loss or a selection bias balances their load, and the layer waits for the device once per pass, to sort the choices of the tokens. `differential_attention_` ([`differential_attention.h`](dlib/dlib/dnn/differential_attention.h)) computes the attention of Olala: keys and values as tensor products, the shift of each token towards the previous one, queries and keys normalized and scaled by the logarithm of the positions, differential heads and a gate, with the caches of generation. `geodesic_update_` turns the hidden state on its sphere towards the output of a sublayer, and `squared_relu_` gives the activation of the experts. The blocks of `hybrid_transformer`, `latent_moe`, `token_moe`, `geodesic_block` and `geodesic_stack`, assemble them into the layers of each family, and the tests compare every gradient with central differences computed in double precision. `test_dnn_layers` also checks the gradients of the attention, recurrent and mixture layers along random directions of their parameters, a half or a tenth of them at a time, then within each block of parameters a layer names, along random directions and along the gradient of the block, the layers that train part of themselves in their backward pass (`act_`, `moe_`, `modality_fusion_`) by what they must keep and by a loss that falls when they train alone, and sums of the outputs and of the gradients of each block on fixed parameters, which every build, CUDA included, must give again; in a build with CUDA, `test_dnn_kernels` runs each kernel of these layers on the host and twice on the device, the two runs of the device identical bit for bit where one thread writes each value and within 1e-3 where atomic additions sum it, so that a race between the threads of a kernel shows.

**Hybrid layers compose into named models.** `hybrid_decoder_config` ([`decoder_transformer_config.h`](dlib/dlib/dnn/decoder_transformer_config.h)) builds a decoder from a cycle of token mixers of the hybrid families (gated delta networks, Mamba-3, gated or differential attention), a feed-forward part (squared ReLU, SwiGLU, experts chosen per token, or in a latent space), an optional memory of n-grams above one layer, and one stream or several behind hyper-connections; the cycles of layers above the one that holds the memory are held by one `repeat` layer, so that a deep decoder compiles as one cycle. Its `configure()` sets before the first pass what the types do not carry, and `active_parameters()` counts what a token reads. Cygnus, the small language models of the library, are two of its instances ([`decoder_models.h`](dlib/dlib/dnn/decoder_models.h)): three gated delta networks for one gated attention and a memory of n-grams, Cygnus-S dense for processors (37 million parameters) and Cygnus-M with experts chosen per token for a graphics card (271 million parameters, 136 million read by a token), which the Cygnus examples and Albireo-Training build from the same definitions.

**Open weights become GGUF containers.** [`slm_safetensors_to_gguf.py`](dlib/examples/slm_tools/slm_safetensors_to_gguf.py) is a standalone program that reads a checkpoint published in safetensors and writes the GGUF containers of its inference: full precision (F32, F16, BF16) or quantized (Q8_0, Q6_K, Q5_K_M, Q4_K_M), with numpy as its only dependency. It covers the `olala` family, whose containers it writes with the names, the shapes and the metadata of the files of its authors, for Olala 1.0 mini 7A1B and for the models fine-tuned from it that are published as weights alone (Olala-v1.0-summarise, Olala-v1.0-translate); it keeps in BF16 a tensor whose values a quantized format cannot hold, sets each tensor of a container against the weights of its checkpoint (`verify`) and checks its own quantizers and its container format on a small model (`selftest`). The [guide of the examples](examples/Readme.md#slm_tools-python-witnesses) describes its commands.

### Two execution paths, one behaviour

The project deliberately maintains **two ways of running a model**, and holds them to bit-level agreement:

- a **shape-dynamic runtime engine**, compiled once, that adapts to whatever container it is given;
- a **statically compiled network**, generated as a C++ header from the model's own geometry, where every dimension is a compile-time constant.

The dynamic path is what you use to explore a new model. The static path is what you use to **train** it, since it is an ordinary Dlib network. Both are driven through a shared chat endpoint, so a discrepancy between them is a bug rather than a matter of interpretation.

### Vision and multimodality

**Vision Transformers are first-class.** A `vision_transformer_config` assembles the patch embedding, a learned position table, **bidirectional** attention blocks — image patches have no reading order — and the pooling that turns a bag of patch vectors into one image vector. The same configuration serves as a **standalone image backbone** for classification or self-supervised pretraining, or as the **encoder of a multimodal model**, by naming an image input instead of a tensor input.

**Multimodal fusion is a layer.** A fusion layer holds the vision tower as a subnetwork and writes its output over the positions a chat template reserved for an image. Because the tower lives inside the network rather than beside it, **a gradient reaches it**: the vision path is trainable, not merely pluggable.

### An interactive interface for the models you build

A built-in **web chat interface** and an **OpenAI-compatible endpoint** (`/v1/chat/completions`) let you exercise a model as soon as it exists, with streaming, sampling controls, multi-model selection, and **inline image attachments** when the model carries a vision tower. Serving is shared code between the two execution paths, so what you observe in the browser is what the library computes.

### Training, specialization, and distillation

**Continued training from a converted model.** A GGUF container converted to a native archive holds the decoder, the vision tower when there is one, the tokenizer, and the pixel normalization. Nothing external is needed afterwards.

**Supervised fine-tuning with prompt masking.** Question-and-answer records are rendered through the model's own chat template, and only the answer positions are scored — the standard SFT objective, with the padding hidden from attention rather than merely ignored by the loss.

**Parameter-efficient adaptation.** **LoRA** and **DoRA** adapters attach to the attention projections and the feed-forward path, with the base weights frozen and the adapters merged back into the weights when training ends. Host-resident parameters (`--offload-params`) already provide half of what **QLoRA** needs; the quantized base is the remaining step.

**Embedding tables trained by the solver.** The table of the `embeddings` layer is an ordinary parameter: each row receives the summed gradient of the positions that hold its token, and the solver moves it with the rest of the network, on the same learning-rate schedule. On a small decoder trained on encyclopaedic text for the same number of steps, this lowered the loss by 2.3 % against the earlier update, a step of fixed size taken inside the layer, apart from the solver and its schedule.

**Knowledge distillation, teacher to student.** A teacher is recorded once over a corpus — its top-k logits at every position — into a reusable trace file. Students are then raised on that recording without the teacher ever running again. Because the transfer happens **at the logits**, the student's internals are unconstrained: a **dense** teacher can raise a **mixture-of-experts** student, wider, deeper, or narrower. The only thing both models must share is the tokenizer, and a fingerprint in the trace file makes any disagreement impossible to miss.

**Distillation across tokenizers.** A student may also keep a vocabulary of its own. The teacher then gives every token of the text the student reads the probability of the token the text holds, after the same text; the chunks of text that both tokenizations write alike carry the probability the teacher gives them, and the student matches those probabilities while it learns its own targets (approximate likelihood matching, after Minixhofer, Vulić and Ponti, 2025). Two numbers per token of the teacher cross from one model to the other, its log probability and the bytes it writes: neither the teacher's vocabulary nor its logits are needed, so a teacher served behind an interface that returns these numbers teaches a student it never sees. The alignment, the loss and the scoring of a text by a teacher are in `dlib/data_io/distillation_traces.h`, and Albireo-Training distills its students this way on the probabilities that Albireo gives for their teachers.

**Depth pruning, as the other way to make a model smaller.** Rather than raising a student from nothing, whole blocks are removed from a published model and the survivors are distilled back into shape. Which blocks go is measured rather than guessed: a few forward passes record how far each one moves what passes through it, and those whose output stays closest to their input are the cheapest to lose. Since the survivors keep the teacher's weights, the run repairs what the missing blocks did instead of learning the language again — and what comes out is an ordinary model of its family with fewer blocks, which the standard converter turns into a container this library reads.

The two methods trade the same thing in opposite directions. Pruning starts from the teacher's weights and cannot change the architecture; logit distillation starts from nothing and can change everything. At an equal budget the first wins, which is exactly why the second exists.

**Federated training across hosts that keep their data.** Students train on their own data and send updates, compressed with error feedback, with a factored summary of the curvature they measured; a master consolidates them, weighing each coordinate by that curvature, shrinking the directions the students dispute, setting aside the extreme values of each coordinate when the federation is large enough for a trimmed mean, and choosing the step on their held-out losses, and keeps its last states as Dlib archives and GGUF containers. The federation may also stream (`parameter_fragments`, after Streaming DiLoCo): each round consolidates one fragment of the parameters spread over the depth of the network, with a momentum of its own, while the students keep training their own states, so that what a round exchanges falls with the number of fragments. The same protocol fine-tunes a model **loaded at run time** from a GGUF container: `runtime_transformer` trains LoRA and DoRA adapters through its own backward pass and writes the container back with the adapters merged. [`slm_federated_ex.cpp`](examples/Readme.md#slm_federated_excpp) runs a master and its students in threads on a text split between them, and the consolidated model recites the whole text while each student trained alone holds its own part only and the average of their models recites nothing.

### Retrieval, for answering from documents

An embedding model is the decoder already covered here **with its last step removed**: instead of projecting the final hidden state onto the vocabulary, it returns that state. Containers say so themselves — one such model declares itself a `qwen3`, carries the usual blocks and final normalization, and has no output projection at all — so the same loader reads them with no special case.

From there the library indexes a directory of text and answers a question with the passage that best matches it. The parts that decide whether this works are the unglamorous ones: cutting passages on sentence boundaries and starting them on a word, encoding questions and documents differently because retrieval models are trained on pairs of the two, and shortlisting by angular sketch once an index outgrows an exact scan. An index also records **what the model that built it makes of a fixed sentence**, because comparing tokenizers is not enough: an embedding model built from a decoder inherits its vocabulary, and an index searched with the wrong one would return a plausible ranking of the wrong thing.

This closes a loop a generative model cannot close alone — answering from documents it never saw during training, with the passage shown rather than paraphrased.

### Protecting the personal data of documents

**A document leaves with tags instead of personal data.** The `dlib/privacy` components find the personal data of Word, Excel, PowerPoint, PDF and text files, in French, English, Italian, Spanish and German, and replace each value with a tag that carries it, encrypted with format-preserving encryption (FF1 over AES-256). No correspondence table is kept: the key alone restores the document, or any text derived from it, such as the summary a language model wrote. Dates move together into the past by a secret shift, those written without their day included ("mars 2022", "en 2019"), so that no date left in clear gives the shift away. A PDF keeps its pages: its text is drawn again in place with the standard font of its style, each tag over the value it replaces, and its pictures become gray boxes.

**Rules and small learned recognizers share the work.** Validated scanners find what has a structure and a check digit, the national numbers of about forty countries among them. Linguistic rules read civilities, field labels, legal forms and public bodies, given names from every region of the world with their nicknames and stage names, and about two thousand organisations of all countries known by their own name. Two recognizers, a byte-level Transformer encoder and a structural SVM sequence labeler, find from context the names, places, addresses and organisations the rules miss.

**Trained on synthetic values.** The recognizers learn from annotated texts that a generator writes from templates and lexicons in the five languages: about forty document genres, places and organisations of about fifty countries written the way each country writes them, OCR and casing noise, and held-out values that score what training never showed; a private complement, never distributed, adds the layout of business and technical documents, health letters, exports without header, title pages and source files, their personal values replaced by synthetic ones. The trained models are compiled into [`slm_document_anonymizer_ex.cpp`](examples/slm_document_anonymizer_ex.cpp), which runs with no file beside it; built with its protection commands alone, it makes a single executable for the people who protect and restore documents, on Windows as on Linux.

**A Windows application carries it to the desk.** [Pseudalis Community](dlib/dlib/external/pseudalis), free and open source under the Boost license, runs the same protection as a service of the computer, for every session at once: a drive on which a copied document or folder is anonymized once written, its names and its properties included, Anonymize and Restore commands in the Explorer for files, whole folders and selections of up to 100 of them, the values written with their tags or, for a prompt, test data or a file sent outside, as their substitutes alone, which the record of the file gives back, a web application that takes files, archives and folders, with its documented local interface, up to 100 terms imposed by the administrators and replaced before anything else is read, the originals kept encrypted under a key that Windows protects within a bounded space, the oldest leaving first, the files whose original was forgotten, or written elsewhere from anonymized values, restored from their tags, and an installer that carries everything it needs, without driver, in the language of each user, published with its signed update feed on the website of Cydral Technology, [cydral-technology.eu](https://cydral-technology.eu).

The application, its four detection devices, its format-preserving encryption and the measures of its recognizers are described in [Technical application architecture of Pseudalis Community](docs/pseudalis-technical-architecture.pdf), a research report kept in [`docs/`](docs).

### Prediction as compression

A trained network is a probability model of what comes next, and an arithmetic coder turns such a model into a lossless code whose length is the model's cross-entropy on the data. One example builds the whole chain: a BPE tokenizer and a decoder declared and trained in Dlib, whose input reads its table from the head, weights quantized and compiled into the program as data, an inference engine whose arithmetic is fixed operation by operation, matrix products summed exactly in integers, so that a decoder on another machine reproduces every probability, output biases that the network learns while it codes, and 107 context models mixed with the network decision by decision as corrections of its prediction. The pages of a wiki dump are coded grouped by category, and the decoder restores their order by sorting them by number. The tokenizer can also cut its segments where letters, digits and punctuation meet, and the program can fold capitals into marker bytes so that a word and its capitalized form share their tokens; the saved network records the tokenizer it was trained with, and training refuses to continue on another. Its kernels, for AVX-512 VNNI, AVX-VNNI, AVX2 and portable code, are chosen when it starts from the extensions the processor offers, and all of them write the same archives. Two macros reduce the same source to what coding needs, compression and decompression or decompression alone, without the network definition and the training. On enwik9, the gigabyte of English Wikipedia text of the Large Text Compression Benchmark, the program writes an archive of 117,169,624 bytes, 0.937 bits per byte, which a decompressor of 7,063,888 bytes, tokenizer and network included, restores byte for byte; each direction takes about 25 hours on one core of an Intel Core Ultra 9 275HX.

### Python utilities, used as witnesses

A small set of Python tools lives beside the examples, and their role is verification rather than production:

- **reference evaluation through `llama-cpp-python`**, so that the C++ import can be checked against the implementation everyone else uses;
- **reference vision encoding**, for the same reason on the image side;
- **reference loss measurement** against Hugging Face weights, which is how a training pipeline is proven to measure what it claims;
- **corpus preparation** for knowledge-alignment and task-alignment datasets;
- **corpus collection for a tokenizer**, drawing on encyclopaedic prose, news archives, filtered and multilingual web text, and instruction data — the last of these being the one people leave out, and the one that cannot be recovered afterwards;
- **reference corpora for text compression**, downloaded and checked against their published checksums, so that a compression result can be compared with published ones on the same bytes;
- **benchmarking against published models**, each task run at the few-shot count under which it is normally reported, since a table built without that detail compares nothing;
- **synthetic data for the personal data recognizers**, labelled to the byte, with a held-out share of every lexicon for the test of unseen values.

A pipeline that nothing contradicts is a pipeline nobody has verified.

### Running a model larger than the card

A device holds what it holds, and a model that fits at one context length or one batch size stops fitting when either is raised. This fork can extend device memory in software: blocks are streamed between the card, host memory and a memory-mapped store under a budget, guided by the access sequence the run reveals about itself, with no change to any network, layer or training loop. It is a runtime option, and when it is off the cost is one predicted branch per tensor access.

The mechanism, what it costs, and what it does not do are treated at length in [Buffer-Level Residency Management for GPU Memory Extension](docs/buffer-level-residency.pdf), a research report kept in [`docs/`](docs).

### Quantized weights on the card

**Products read the GGUF blocks where they lie.** `tt::gguf_matvec()` multiplies activations with a weight matrix kept in a tensor in its GGUF format, for F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, Q4_K, Q5_K and Q6_K: on a card, a warp computes a row, each lane decoding groups of 32 weights once for up to eight rows of activations, so that a generated token reads the weights in their compact form rather than four bytes per weight. `tt::gguf_gemm()` computes the products of many tokens: it expands rows of such a matrix by tiles that cuBLAS multiplies, each tile writing its columns of the result in place, in single precision, in the single precision of the tensor cores (TF32) or with weights and activations in half precision and sums in single precision, as the caller chooses among those `tt::gguf_gemm_computes()` reports; the products in half precision tell when a value lies beyond the halves. `tt::rms_norm_rows()`, `tt::add_rms_norm_rows()`, which adds the output of a block to the hidden states and normalizes them in one pass, and `tt::silu_multiply()` give the normalizations and the gate of a decoder layer, so that its hidden states stay on the card from one layer to the next; `tt::paged_attention()` attends the tokens of a generation over keys and values kept in pages, and `tt::paged_attention_rows()` the consecutive tokens of a prompt together, with batched matrix products. The same decoders ([`gguf_blocks.h`](dlib/dlib/cuda/gguf_blocks.h)) run on the host and in the kernels, and the tests of Albireo check them against its own processor kernels for every format (`test_device_ops`).

### Code paths chosen by the processor

A program built for a baseline processor can still run its hot code with the extensions of the processor it finds. [`dlib/simd/cpu_features.h`](dlib/dlib/simd/cpu_features.h) reports them once, at the first call of `get_cpu_features()`: SSE, AVX, FMA, AVX2, the AVX-512 family with its VNNI, BF16 and FP16 instructions, AVX-VNNI and NEON, each counted only when the operating system saves the registers it uses, along with the vendor and the model name. A program then chooses at run time the functions it compiled for these extensions, whatever the options of its build. `DLIB_DISABLE_CPU_FEATURES=avx512_vnni,avx_vnni` makes a program report fewer extensions, so that one machine runs, times and compares each path. The token compressor routes its integer products, its attention, its softmax and its gates this way, every path writing the same archives; on one core of an Intel Core Ultra 9 275HX, its compression of enwik9 went from 30 h 18 min to 24 h 48 min with these kernels, for the same archive.

The tensor tools choose their functions the same way. [`dlib/cuda/avx2_dlib.h`](dlib/dlib/cuda/avx2_dlib.h) holds the functions written for AVX2, FMA and F16C: `tanh`, `sigmoid`, `silu`, `gelu`, `mish`, `elu`, the softmax over the columns of a plane or over the channels of a sample, and the quantized products of `tt::gguf_matvec()`, whose F32, F16, BF16, Q8_0, Q4_K and Q6_K weights are decoded eight at a time and whose rows the threads of dlib share. `tensor_tools.cpp` calls them after the CUDA and NPU routes when `avx2::is_available()` finds the instructions on the processor, and the functions of `cpu_dlib.h` compute otherwise, so that one build serves every x86 processor. Their kernels ([`dlib/cuda/avx2_kernels.cpp`](dlib/dlib/cuda/avx2_kernels.cpp)) are the one file compiled for these instructions whatever the options of the build; they take pointers and sizes and include no other header of dlib than the decoders of the GGUF formats, read under a namespace of their own, so that the linker never keeps for the whole program an inline function compiled for AVX2. On one core of a Xeon at 2.1 GHz, a value costs 1.0 ns in place of 21.4 for `tanh`, 1.1 in place of 24.9 for `gelu`, 0.8 in place of 4.5 for `sigmoid` and `silu`, 0.7 in place of 4.1 for `mish`, 0.8 in place of 6.9 for `elu`, 0.8 in place of 4.7 for a softmax over rows of 128 values, and a product with one vector reads 5.4 billion weights per second in place of 1.4 in Q4_K, 4.7 in place of 1.5 in Q8_0, 5.2 in place of 0.36 in F16, and 2.5 or more in place of 0.45 in Q6_K. The recurrence of the gated delta networks, `tt::gated_delta_rule()` and its gradient, takes the same route through kernels of one token of one head: on one core of a Xeon at 2.3 GHz, a batch of four windows of 256 tokens at the width of Cygnus-S takes 6.1 ms in place of 10.4 for its forward pass and 23.7 ms in place of 93.5 for its gradient. The rows of the losses take it as well: `tt::log_softmax_rows()` and `tt::add_softmax_rows_gradient()`, through which the distillation between tokenizers reads the rows of logits where they lie, and the cross entropy of `loss_cross_entropy_per_token_` and of its variant with several ignored targets, whose classes of `cpu_dlib.h` hand the positions they score to `avx2::cross_entropy_rows()`. On one core of a Xeon at 2.1 GHz, that cross entropy takes 34 ms in place of 120 for a batch of four windows of 256 tokens over the 24,576 tokens of Cygnus, a part of a step of Cygnus-S on the processor that a profile measured at 7 %. The results follow those of `cpu_dlib.h` within the rounding of single precision, `gelu` within 1.5e-7 of its error function, and the rows of a masked attention, the infinite values and the values that are not numbers give what `cpu_dlib.h` gives; `test_avx2` compares each function with its reference, and `test_dnn_kernels` the rows of the losses and that cross entropy with their definitions in double precision. The option `USE_AVX2_INSTRUCTIONS` of the CMake files compiles the whole library for AVX2, FMA and F16C, as `USE_AVX_INSTRUCTIONS` does for AVX: a program built this way runs only on the processors that have them.

### Routing operations to the NPU and the integrated GPU

**Each operation runs where it was measured to be fastest.** Dlib is compiled for one primary target, the host or CUDA. Built with `DLIB_USE_NPU` against the OpenVINO runtime, it also looks, when a program starts, for the inference devices of the processor, the NPU and the integrated GPU of an Intel Core Ultra by default, and every tensor operation the host would run is first offered to them: products, convolutions and pooling, softmax, normalizations, activations and their gradients, attention helpers, optimizer steps, and the cores of the loss layers. The first calls of a shape stay on the host while its graph is compiled in the background for each device; once no graph is compiling, since a compiler loads the processor and would make the host look slower than it is, the host and each device are timed on a few calls and the fastest keeps that shape. A device whose compiler is slower, as that of an NPU, joins the comparison when its graph is ready, and each choice is checked again after a number of calls that doubles at each check. An NPU takes only the operations it computed correctly in the tests, products, convolutions, activations, softmax and normalizations among them; its compiler stopped the program on the gradient of a strided convolution and on an average pooling, which the GPU or the host computes. The operands of products and convolutions that keep their values from one call to the next, the weights of a model above all, are converted once and their device copy is reused until a write to the tensor makes it outdated, so that a product of inference token by token costs the device the conversion of its activations and the fixed cost of a call, which the routing weighs against the host. The program needs no change, and a machine without these devices runs exactly as it did.

**Half precision, kept away from what must not round.** An NPU computes in FP16, and so does the GPU by default. Operands that enter a result linearly are scaled by a power of two chosen from their magnitude before conversion, accumulations into existing tensors are done on the host in single precision, and a result the device returns with an infinity or a NaN the host would not have produced is recomputed on the host. Operations whose result must not round, parameter updates, optimizer moments, embedding tables, thresholds and copies among them, run only on a device that computes in single precision, a GPU set to FP32 for instance, and on the host otherwise. Code whose decisions must not depend on the hardware present, such as the coding loop of the byte-level compressor or the detection of personal data, runs inside an `npu::exact_scope`.

**Coverage.** The operations of `tensor_tools.h` that Dlib defines, and those of the attention, the normalizations, the embeddings and the adaptive computation of the transformer layers of this library, have a device path when they have a CUDA implementation, random number generation aside, and so do the forward and backward passes of the convolution and pooling objects, the cores of the cross-entropy, per-pixel and mean squared losses, and the rows of the losses that the distillation between tokenizers reads (`log_softmax_rows()` and `add_softmax_rows_gradient()`, on a device that computes in single precision only, a coefficient of a row times a probability falling below what half precision holds). The operations of the hybrid decoders (the gated delta rule and its gates, Mamba-3, the causal convolution, the hyper-connections, the differential heads, the routes, selections, gathers, scatters and mixtures of the rows of the experts, the normalization, rotation and activations by rows, the token shift, the tensor products and the geodesic update) and those of inference (the products, quantization and dequantization of GGUF blocks, the paged attention and its cache) have a CUDA implementation and no device path: they run on the host, through the kernels for AVX2 where these exist. A device whose plugin cannot compile one of them leaves it to the other devices and the host: the GPU plugin of OpenVINO implements no matrix inversion, which `DLIB_NPU_VERBOSE=1` reports with the reason the plugin gives. The stablemax and halting losses keep their double precision accumulations on the host. In a build with both CUDA and the NPU module, CUDA takes every operation it implements and the module receives the others, which today leaves it none: the default configuration therefore leaves the module out of CUDA builds, and `DLIB_BACKENDS=CPU/NPU/CUDA` builds both.

**Choosing the devices when the program runs.** The build decides which backends the library holds; which devices a program uses is decided when it starts, by environment variables, so that one executable serves every case. By default, `DLIB_NPU_DEVICE=NPU,GPU` and `DLIB_NPU_ROUTING=auto`: each shape runs where it was measured to be fastest among the host, the NPU and the GPU. `DLIB_NPU_DEVICE=NPU` or `DLIB_NPU_DEVICE=GPU` keeps a single device beside the host, still chosen by measurement, and `DLIB_NPU=0` leaves every operation to the host. `DLIB_NPU_ROUTING=always` runs each operation on the first device of the list that takes it, once its graph is compiled, with neither measurement nor size threshold, and `DLIB_NPU_SYNC=1` makes the first call of each shape wait for that compilation: `DLIB_NPU_DEVICE=NPU` or `DLIB_NPU_DEVICE=GPU` with these two settings forces that device from the first call. `DLIB_NPU_OPS` enables or disables operations by name, `-conv` for instance.

**What forcing a device costs.** Forced routing is meant for tests and measurements. The operations a device does not take stay on the host: for an NPU, everything outside its list, and for any device that computes in half precision, the operations that must not round. The device computes the others in half precision, unless it is a GPU set to `:f32`, so that a model trained that way ends close to the one trained on the host without being identical. Each call also pays the fixed cost of a device call, at least 1.2 ms on the NPU of a Core Ultra 9 275HX, small operations included since forced routing lifts the size thresholds. The code inside an `npu::exact_scope`, such as the coding loop of the compressor, stays on the host whatever the settings, and should the NPU compiler stop the program on a convolution geometry it cannot handle, `DLIB_NPU_OPS=-conv` leaves the convolutions to the other devices and the host.

**What it brings, measured.** On a Core Ultra 9 275HX under Windows, with the Intel oneMKL on the host, automatic routing trains the small transformer of the offload example in 63.3 ms per step over the second half of its run instead of 97.4 ms, for a final loss within 0.001 of the host's. The GPU computes softmax, the activations, the cross entropy and the convolutions 2.2 to 6.9 times faster than the host, while most products of these sizes stay on the host. The NPU is the fastest of the three on none of the primitives of the benchmark, its fixed cost per call outweighing its arithmetic at these sizes.

**Build notes.**

1. Install the runtime, for instance with `python -m pip install openvino`; an OpenVINO archive set up by its `setupvars` script also works. CMake finds it through the Python package, `OpenVINO_DIR` or `INTEL_OPENVINO_DIR`, and reports `Enabling NPU support for dlib` or `DID NOT FIND OPENVINO`, as it does for CUDA.
2. `-DDLIB_BACKENDS=CPU/NPU` makes the NPU module mandatory and leaves CUDA out, `CPU/CUDA` does the reverse, `CPU/NPU/CUDA` builds both and `CPU` the host backend alone. `AUTO`, the default, uses what it finds, CUDA rather than the module when it finds both, and `-DDLIB_USE_NPU=OFF` leaves the module out.
3. Programs built with the module load the OpenVINO libraries when they start, as those of a CUDA build load the CUDA libraries, so these must be present where the programs run. On Linux the build records their folder in the executables. On Windows the folder CMake prints, `...\site-packages\openvino\libs` for the Python package, goes into the `PATH`, and the build is made in Release, the only configuration the Python package ships.
4. On Windows, CMake looks for a BLAS in the default folder of the Intel oneMKL. Without one, the host computes the products and the convolutions far slower, and automatic routing compares the devices with that host; a build folder configured before oneMKL was installed needs `-DDLIB_USE_BLAS=ON -DDLIB_USE_LAPACK=ON` to look again. The notes of [`slm_npu_offload_ex.cpp`](examples/Readme.md#slm_npu_offload_excpp) describe how the threads of oneMKL weigh on the devices.
5. In `DLIB_NPU_DEVICE`, a name may end with `:f16` or `:f32`, `GPU:f32` setting the GPU to single precision, and `CPU` runs the device paths on the OpenVINO CPU plugin, which validates them on a machine without these devices. WSL2 exposes no NPU; it exposes the Intel GPU once the Intel compute runtime is installed in the distribution. `DLIB_NPU_RESIDENT_MB` bounds the memory of the operand copies (2048 by default, 0 converts every operand at every call), and `DLIB_NPU_VERBOSE=1` prints at exit, operation by operation, the calls each device and the host computed; [`npu_dlib.h`](dlib/dlib/cuda/npu_dlib.h) lists the other settings. [`slm_npu_offload_ex.cpp`](examples/slm_npu_offload_ex.cpp) reports the devices, times the primitives of a transformer on the host and on each device, and compares training runs with and without routing.

### A local inference service for Windows: Albireo

**The library as an installed program.** [`dlib/dlib/external/albireo`](dlib/dlib/external/albireo) builds Albireo, a Windows 11 program that runs language models on the machine where it is installed, with the conversations, the documents and the models staying on that machine: an inference engine for quantized GGUF models, a Windows service that serves it on a local HTTPS address with an interface compatible with the OpenAI one, a web application served by that service, an icon in the notification area to manage it, and an installer.

**One interface, an engine per kind of processor.** The engines are libraries with a C interface, built from the same sources for every x86-64 processor, for AVX2, for the NPU and the integrated GPU of Intel processors through OpenVINO, and for NVIDIA graphics processors through CUDA. The service describes them in child processes, measures them on the machine and runs the fastest. The engines of the devices keep quantized processor kernels for the products they lose to the processor and send the others to the device through the tensors of this library: the routing of the NPU module decides with OpenVINO, measurements of the engine decide with CUDA, where the weights stay on the card in their GGUF formats and the card computes the layers of a dense model whole, the processor keeping the attention.

**What it serves.** The requests of every client are computed together in each forward pass, and the keys and values of a finished request stay cached for the next turn of its conversation. Three functions, general, code and security, each get a model from a signed catalog, downloaded in parallel parts from the Hugging Face hub and checked against its hashes, or imported from a disk for a machine without network. The web application keeps its discussions and projects in the browser, works without network, shows the reasoning of the models that reason, and lets a model call tools in agent mode. Updates come from a signed feed published on the website of Cydral Technology, [cydral-technology.eu](https://cydral-technology.eu), and install when the service restarts.

![A discussion in the web application of Albireo](dlib/dlib/external/albireo/docs/images/chat.png)

The [README of Albireo](dlib/dlib/external/albireo/README.md) describes its architecture, its build, its tests and its publication, with screenshots of the web application, of the windows of the icon and of the installer. The website of Cydral Technology presents the program on [its product page](https://cydral-technology.eu/en/products/albireo/), with a [product sheet](https://cydral-technology.eu/files/docs/albireo-product-sheet-en.pdf) in PDF, and offers the installers of the current version on its [downloads page](https://cydral-technology.eu/en/downloads/).

---

### Current project emphasis

Today, the project is especially strong as a platform for:

- importing, inspecting and running open-weight decoder models in C++
- converting them into trainable Dlib networks
- specializing them by supervised fine-tuning and low-rank adaptation
- raising smaller models by distillation, across architecture and tokenizer boundaries
- shrinking published models by depth pruning, into containers the ecosystem still reads
- indexing and searching a document collection with an embedding model
- finding and reversibly pseudonymizing the personal data of documents, with rules and small learned recognizers
- text, image, and text-with-image workflows in a single codebase
- training the layers of hybrid decoders, Mamba-3, experts routed token by token and differential attention, on the processor or on the card
- composing these layers into named small language models, the hybrid Cygnus family, trained from scratch then fine-tuned
- training and running models whose working set exceeds the device, on a laptop-class card
- routing the tensor operations of training and inference to the NPU and the integrated GPU of the processor when present, operation by operation
- choosing at run time the code written for the instruction set extensions of the processor
- coding text losslessly with a trained network compiled into the program, reproducible on any processor
- serving quantized models on Windows from an installed service, with engines for the processor, the NPU and the graphics processors, and a web application that works without network

---

---

## Repository structure

The repository is easiest to understand if you read it as three complementary zones.

### 1. Core implementation: [`dlib/`](dlib)
This is where the reusable library-side components live.

### 2. Progressive workflows: [`examples/`](examples)
This directory contains the practical entry points: training programs, inference pipelines, and specialized demonstrations.

### 3. Reusable artifacts: [`models/`](models)
This directory acts as the checkpoint and artifact layer.

### 4. Written material: [`docs/`](docs)
Longer-form articles, one subject at a time: what a design costs, where it breaks, and how to reproduce a result. The examples guide says what each program does; these say why. The directory also holds two research reports, on buffer-level residency and on the technical architecture of Pseudalis, which are papers rather than articles and are kept as PDF for that reason.

### 5. Distribution: [`dist/`](dist)
The signed model catalog of Albireo, in [`dist/albireo`](dist/albireo). The website, [cydral-technology.eu](https://cydral-technology.eu), publishes it with the installers and the signed update feed of each version, written at its publication, and the copies installed from version 1.0.25 read them there. The installer of Pseudalis and its signed update feed are published on the same website, and the repository holds neither: [`dist/pseudalis`](dist/pseudalis) gives their addresses. Each folder has a README that gives the steps of a publication.

The examples appear twice on purpose. [`examples/`](examples) is what a visitor reads: this project's files and the guide that explains them, with none of the upstream library's own examples in the way. `dlib/examples/` is what CMake builds: upstream's tree with this project's files added to it. Nothing connects the two, so `sync_examples.sh` at the repository root reports any drift between them and copies one over the other on request — the divergence being silent by construction, since both copies compile and both look complete.

---

## How to read the repository

A simple strategy is:

- start with the **main README** if you want the global picture
- move to [`docs/`](docs) if you want a subject treated at length
- move to [`examples/`](examples) if you want the workflow details
- move to [`models/`](models) if you want reusable trained artifacts

A practical rule of thumb is:

- if you want to **understand the architecture**, start here
- if you want to **run or study a workflow**, go to `examples/`
- if you want to **reuse a trained artifact**, go to `models/`

---

## Future directions

Several of the directions listed in earlier revisions of this page — image-oriented workflows and multimodal modeling — have since been implemented. The horizon has moved accordingly.

### Completing QLoRA
Host-resident parameters and per-layer materialization already exist. What remains is keeping the frozen base **quantized** in memory and dequantizing it per layer inside the forward and backward passes. The dequantization routines are already present for the import path; the work is to call them on the fly, and to split the parameter block so that the adapters stay in floating point while the base does not.

### Preference optimization
**DPO** replaces the heavy RLHF loop with a comparison between a preferred and a rejected answer. It normally requires a second frozen reference model, which doubles the memory. With LoRA that reference is free: the same network with its adapters neutralized. That makes preference optimization markedly cheaper here than in a general setting.

### Mixture-of-experts on the static path
The runtime engine already serves MoE containers, and the layers that train experts chosen token by token now exist (`routed_experts_`, `latent_moe`, `token_moe`). What remains is the import: writing the static network of such a container and loading its expert tensors into these layers through the offsets they expose, which would make those models trainable and convertible like any other, and let a distilled MoE student be served by the same tooling as a dense one.

### Tied embeddings
On a large vocabulary, the embedding table and the output projection dominate a small model: a 40-million-parameter student built on a 152k-token vocabulary spends four fifths of its parameters there. Sharing the two matrices, as several open-weight models do, would change what a small student can be. The token compressor already declares, in its own source, an input layer that reads its table from the head and passes its gradient back to it; moving that layer into the library would give the same choice to every model of this repository.

### A model of this library's own
Everything above serves one end: a small language model built here rather than borrowed, on a topology sized for a vocabulary this project chooses, with a mixture of experts that pays its capacity once in memory and adaptive computation that spends depth where the text is difficult. The tooling is in place — corpus collection, tokenizer training and measurement, pre-training, instruction tuning, benchmarking. What separates that from a finished model is compute, and the honest figure is billions of tokens rather than millions.

### Broader reusable ecosystem
Additional future progress can also happen around:

- richer loaders and preprocessing paths
- broader checkpoint availability
- stronger encoder-decoder coverage, which remains essential for translation and conditional generation[^vaswani2017][^google-transformers]
- clearer bridges between core layers, examples, and reusable artifacts

---

## Citing this project

If you wish to reference this project in a publication, report, article, technical note, or any other document, you can cite the repository in a software-oriented form such as the BibTeX entry below.

```bibtex
@misc{cydral_dlib_transformer_extensions,
  author       = {Cydral Technology, Aldric PIERRAIN},
  title        = {Dlib Transformer Extensions},
  howpublished = {GitHub repository},
  url          = {https://github.com/Cydral/Dlib-Transformer-extensions},
  note         = {Open-source repository for transformer architectures, language-model utilities, examples, and reusable artifacts for Dlib}
}
```

If you are discussing the broader methodological foundations rather than the repository itself, it is also appropriate to cite the key academic references listed below.

Cydral Technology presents the project and its products on its website, [cydral-technology.eu](https://cydral-technology.eu), and answers questions about them at contact@cydral-technology.eu.

---

## Final note

This main page is intended to remain the **stable architectural front door** of the repository:

- broad enough to explain the project at a glance
- strong enough to explain why the project matters
- concise enough not to duplicate the detailed example and model pages
- structured enough to support future growth of the repository

---

## Academic references

[^vaswani2017]: Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. **Attention Is All You Need**. *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.

[^google-transformers]: Google Developers. **LLMs: What's a large language model? / What's a Transformer?** Machine Learning Crash Course.

[^xu2023]: Peng Xu, Xiatian Zhu, and David A. Clifton. **Multimodal Learning with Transformers: A Survey**. *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)*, 2023.

[^islam2023]: Saidul Islam, Hanae Elmekki, Ahmed Elsebai, Jamal Bentahar, Najat Drawel, Gaith Rjoub, and Witold Pedrycz. **A Comprehensive Survey on Applications of Transformers for Deep Learning Tasks**. arXiv, 2023.
