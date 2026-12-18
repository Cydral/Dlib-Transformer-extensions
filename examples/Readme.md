# Examples

> [!IMPORTANT]
> This directory provides a **progressive, pragmatic, and implementation-oriented** tour of the most recent **Transformer-related capabilities** added around **Dlib** in this project.
>
> The objective is not only to provide runnable programs, but also to document the **design patterns**, **training utilities**, **specialized losses**, **tokenization strategies**, and **inference helpers** that make advanced Transformer systems easier to build in modern **C++**.

> [!NOTE]
> The examples are intentionally ordered from the most accessible foundations to more specialized and research-oriented pipelines. Taken together, they form a coherent path from **minimal next-token prediction** to **compact modern Transformer training**, **runtime-selectable model topologies**, **instruction tuning**, **large-text memorization**, **structured reasoning**, and **predictive compression**.
>
> A second family of examples then opens the door outwards: **importing open-weight GGUF models**, **serving them through a built-in chat interface**, **converting them into trainable Dlib networks**, **specializing them by SFT and LoRA**, **training Vision Transformers**, and **raising a new model by distillation from a larger teacher**.

---

## On this page

- [What this directory demonstrates](#what-this-directory-demonstrates)
- [Suggested reading order](#suggested-reading-order)
- [Pedagogical backbone](#pedagogical-backbone)
- [Example-by-example guide](#example-by-example-guide)
  - [`slm_basic_train_ex.cpp`](#slm_basic_train_excpp)
  - [`slm_advanced_train_ex.cpp`](#slm_advanced_train_excpp)
  - [`slm_advanced_gqa_train_ex.cpp`](#slm_advanced_gqa_train_excpp)
  - [`slm_transformer_configs_ex.cpp`](#slm_transformer_configs_excpp)
  - [`slm_enwiki_train_ex.cpp`](#slm_enwiki_train_excpp)
  - [`slm_hrm_arc_puzzle_ex.cpp`](#slm_hrm_arc_puzzle_excpp)
  - [`slm_hrm_sudoku_ex.cpp`](#slm_hrm_sudoku_excpp)
  - [`slm_predictive_compressor_ex.cpp`](#slm_predictive_compressor_excpp)
  - [`slm_advanced_gqa_kvc_train_ex.cpp`](#slm_advanced_gqa_kvc_train_excpp)
  - [`slm_cygnus_foundation_ex.cpp`](#slm_cygnus_foundation_excpp)
  - [`slm_cygnus_instruct_ex.cpp`](#slm_cygnus_instruct_excpp)
  - [`slm_lora_adapter_check_ex.cpp`](#slm_lora_adapter_check_excpp)
  - [`slm_tok_predictive_compressor_ex.cpp`](#slm_tok_predictive_compressor_excpp)
  - [`slm_gguf_runtime_ex.cpp`](#slm_gguf_runtime_excpp)
  - [`slm_gguf_import_ex.cpp`](#slm_gguf_import_excpp)
  - [`slm_lora_finetune_ex.cpp`](#slm_lora_finetune_excpp)
  - [`slm_vision_tower_ex.cpp`](#slm_vision_tower_excpp)
  - [`slm_vit_classify_ex.cpp` and `slm_vit_ssl_ex.cpp`](#slm_vit_classify_excpp-and-slm_vit_ssl_excpp)
  - [`slm_distill_ex.cpp`](#slm_distill_excpp)
  - [`slm_federated_ex.cpp`](#slm_federated_excpp)
  - [`slm_embed_ex.cpp`](#slm_embed_excpp)
  - [`slm_extended_memory_ex.cpp`](#slm_extended_memory_excpp)
  - [`slm_npu_offload_ex.cpp`](#slm_npu_offload_excpp)
  - [`slm_document_anonymizer_ex.cpp`](#slm_document_anonymizer_excpp)
  - [`slm_tools/` Python witnesses](#slm_tools-python-witnesses)
  - [`slm_data.h`](#slm_datah-shared-data-layer)
- [Cross-cutting concepts worth noticing](#cross-cutting-concepts-worth-noticing)
- [Which example should I start with?](#which-example-should-i-start-with)
- [Final perspective](#final-perspective)

---

## What this directory demonstrates

Across the full example suite, the repository now covers:

- **character-level and subword-level language modeling**
- **BPE tokenization** and tokenizer persistence
- **compact Transformer configurations** suitable for small and medium experiments
- **Grouped Query Attention (GQA)** and more advanced attention-efficient designs
- **specialized sequence losses** that avoid awkward tensor flattening stages
- **dataset construction utilities** for next-token prediction
- **training helpers** such as shuffling, augmentation, checkpointing, optimizer propagation, and padding-aware execution
- **multi-stage fine-tuning** for chatbot-style instruction following
- **runtime selection of pre-configured architectures** such as **MoE** and **HRM**
- **structured autoregressive generation** for text, grid reasoning, and byte-level prediction
- **non-standard Transformer applications**, including ARC-like symbolic reasoning and predictive compression
- **GGUF interoperability**: architecture detection, on-the-fly dequantization of legacy and k-quant formats, and a compatibility report that refuses rather than approximates
- **two execution paths held to bit-level agreement**: a shape-dynamic runtime engine and a statically compiled network generated from the model's own geometry
- **a built-in web chat interface** and an OpenAI-compatible endpoint, with streaming, sampling controls and inline images when the model carries a vision tower
- **Vision Transformers** as standalone backbones, for supervised classification and self-supervised pretraining
- **multimodal fusion** where the vision tower lives inside the network and receives a gradient
- **supervised fine-tuning and low-rank adaptation** (LoRA, DoRA) over an imported model
- **knowledge distillation** from a teacher container into a student of a freely chosen architecture, dense or mixture-of-experts
- **software-extended device memory**: a residency layer that lets a network occupy more than the card holds, driven by the access schedule the run reveals about itself
- **run-time routing to the NPU and the integrated GPU**: every tensor operation the host would run is offered to the inference devices of the processor when they are found, and runs where it was measured to be fastest
- **lossless compression from a trained predictor**: a token-level network compiled into the program, mixed with context models under an arithmetic coder, with inference arithmetic fixed operation by operation so that decoding reproduces every probability
- **privacy-preserving document processing**: reversible pseudonymization of Word, Excel, PowerPoint, PDF and text files, with a byte-level Transformer encoder and a structural SVM sequence labeler that learn, from synthetic data, where a name, a place or an organisation starts and ends, for people, addresses and organisations of many countries

> [!TIP]
> Read this directory not as a loose collection of demos, but as a **progressive design reference** for building Transformer-based applications with Dlib.

---

## Suggested reading order

1. [`slm_basic_train_ex.cpp`](#slm_basic_train_excpp)  
   Minimal entry point: **character-level next-token prediction**.
2. [`slm_advanced_train_ex.cpp`](#slm_advanced_train_excpp)  
   Compact practical Transformer with **BPE** and **sequence-native loss**.
3. [`slm_advanced_gqa_train_ex.cpp`](#slm_advanced_gqa_train_excpp)  
   Efficient attention with **GQA** and adaptive FFN computation.
4. [`slm_transformer_configs_ex.cpp`](#slm_transformer_configs_excpp)  
   Unified pipeline over pre-configured architectures (**MoE / HRM**).
5. [`slm_cygnus_foundation_ex.cpp`](#slm_cygnus_foundation_excpp) and [`slm_cygnus_instruct_ex.cpp`](#slm_cygnus_instruct_excpp)  
   A full **foundation then instruct** pipeline for Cygnus, the hybrid small language models defined in the core of the library.
6. [`slm_enwiki_train_ex.cpp`](#slm_enwiki_train_excpp)  
   Longer-corpus training and context-window management.
7. [`slm_hrm_arc_puzzle_ex.cpp`](#slm_hrm_arc_puzzle_excpp) and [`slm_hrm_sudoku_ex.cpp`](#slm_hrm_sudoku_excpp)  
   Hierarchical reasoning with the published network, on ARC-AGI with four ways of deciding when to stop, then on Sudoku-Extreme, trained the way the published work trains it.
8. [`slm_predictive_compressor_ex.cpp`](#slm_predictive_compressor_excpp) and [`slm_tok_predictive_compressor_ex.cpp`](#slm_tok_predictive_compressor_excpp)  
   Transformer as a **predictive model** for lossless compression, over bytes, then over BPE tokens mixed with context models, with the network compiled into the program.

Then the interoperability and specialization track, which can be read independently:

9. `slm_gguf_runtime_ex.cpp`  
   Run **any supported GGUF container** through the shape-dynamic engine: chat, serve, describe an image.
10. `slm_gguf_import_ex.cpp`  
   Turn a container into a **statically compiled Dlib network**, then convert it into a native archive.
11. `slm_lora_finetune_ex.cpp`  
   **SFT and LoRA** over an imported model, in two chainable stages.
12. `slm_vision_tower_ex.cpp`  
   Validate a **Vision Transformer** against the reference encoder, weight by weight.
13. `slm_vit_classify_ex.cpp` and `slm_vit_ssl_ex.cpp`  
   Train a Vision Transformer **from scratch**, with labels and without.
14. `slm_distill_ex.cpp`  
   Raise a new model by **distillation**, in three steps, on the teacher's tokenizer or on one of its own.
15. `slm_extended_memory_ex.cpp`  
   Run a model **larger than the card**, by making device residency a scheduling problem.
16. [`slm_document_anonymizer_ex.cpp`](#slm_document_anonymizer_excpp)  
   Protect the **personal data** of documents with reversible tags, and train a small **span tagger** that says, for any string, what is personal and where it starts and ends.
17. [`slm_npu_offload_ex.cpp`](#slm_npu_offload_excpp)  
   See what the **NPU** and the **integrated GPU** of the processor bring to the primitives of a transformer and to a training run, with routing decided at run time.
18. [`slm_federated_ex.cpp`](#slm_federated_excpp)  
   Learn a text by heart **across students that each hold one part of it**, and check that the model a master consolidates from their updates recites it whole.

A shared support layer, [`slm_data.h`](#slm_datah-shared-data-layer), provides embedded datasets and utilities used throughout the examples, and [`slm_tools/`](slm_tools) holds the Python witnesses used to verify the C++ paths against reference implementations.

---

## Pedagogical backbone

At a high level, almost all examples instantiate the same autoregressive idea:

$$
P(x_1,\ldots,x_T)=\prod_{t=1}^{T} P(x_t \mid x_1,\ldots,x_{t-1})
$$

and optimize a next-token objective of the form:

$$
\mathcal{L} = -\sum_t \log P_\theta(x_t \mid x_1,\ldots,x_{t-1})
$$

The key differences between examples come from:

- **how text is tokenized**: character-level, BPE, byte-level, or structured symbolic tokens
- **which Transformer block is used**: canonical, GQA, MoE, or HRM
- **how training data is built**: plain sliding window, padded prompt/answer formatting, grid contexts, or file bytes
- **how inference is constrained**: plain argmax, stochastic decoding, early-stop structural validation, or compression bitstream logic

For attention itself, the usual scaled dot-product mechanism remains central:

```math
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
```

Several examples show how this familiar building block can be packaged in Dlib with increasingly high-level abstractions.

---

## Example-by-example guide

<a id="slm_basic_train_excpp"></a>
## `slm_basic_train_ex.cpp`

### Purpose
A **minimal educational Transformer** for **character-level language modeling**. This is the best entry point if you want to understand the mechanics of next-token prediction with the smallest conceptual overhead.

### What the example teaches
- direct conversion of each character into a token ID
- construction of a sliding-window next-token dataset
- training a small Transformer with Dlib's standard training loop
- autoregressive generation with a moving inference context
- the difference between **memorization capacity** and **generalization**

### Main technical choices
- **tokenization**: one character = one token
- **vocabulary**: 257 symbols (256 byte-range characters + 1 padding token)
- **architecture**: 3 Transformer layers, 4 attention heads, 64-dimensional embeddings
- **context length**: 50 tokens
- **dataset source**: Shakespeare extract embedded in `slm_data.h`
- **generation**: deterministic next-token prediction over a rolling context window

### Why this example matters
This example keeps everything intentionally simple:
- there is no BPE training,
- no instruction tuning,
- no sparse experts,
- no runtime architecture dispatch,
- no advanced sampling pipeline.

That simplicity is its strength: it isolates the **core language-model loop** and shows that even a small Transformer can learn local sequential dependencies very effectively on a limited corpus.

### Useful reminders
Character-level models are pedagogically excellent because they avoid hidden preprocessing complexity. The tradeoff is that the model must learn:
- character composition into words,
- punctuation patterns,
- long-range dependencies,
- and formatting structure,
all from the raw sequence itself.

### What to inspect in the code
- `char_based_tokenize()`
- `build_single_token_prediction_dataset()`
- `shuffle_samples_and_labels()`
- `inference_context`

[⬆ Back to top](#on-this-page)

---

<a id="slm_advanced_train_excpp"></a>
## `slm_advanced_train_ex.cpp`

### Purpose
A **compact modern Transformer pipeline** showing how to move from toy character-level modeling to a more realistic **subword-based** workflow while keeping the implementation concise.

### What this example adds compared to the basic one
- **BPE tokenization** learned from corpus data
- a more compact but stronger practical configuration
- **token cache persistence** to avoid repeated preprocessing
- a **byte-accurate reconstruction / verification** workflow
- a more direct sequence modeling setup using a specialized loss adapted to Transformer logits

### Main technical choices
- **tokenization**: BPE
- **vocabulary size**: 2000
- **architecture**: 4 layers, 6 heads, 228-dimensional embeddings
- **context length**: 100 tokens
- **model objective**: sequence prediction with explicit reconstruction verification

### Pedagogical interest
This example is especially valuable because it shows the transition from a didactic Transformer to a **practical compact language model**:
- BPE reduces sequence length compared to pure character-level modeling,
- vocabulary growth remains controlled,
- unknown strings can still be decomposed into subword pieces,
- training remains manageable in memory and storage.

### Why BPE changes the game
Byte Pair Encoding sits at an interesting midpoint:
- **characters only** are simple but long and inefficient,
- **whole words** explode the vocabulary,
- **subwords** provide a strong compromise.

In practice, frequent character patterns become reusable units, which improves both compression of the input sequence and statistical reuse across related words.

### Why the specialized loss is interesting
In modern sequence models, it is often preferable to keep the tensor layout naturally aligned with sequence positions rather than flattening everything through an extra awkward reshaping step. This example highlights that design philosophy and makes the training graph easier to read and maintain.

### What to inspect in the code
- tokenizer training / loading logic
- token serialization helpers: `save_tokens_to_file`, `load_tokens_from_file`
- `verify_match()`
- compact `canonical_transformer_config` usage

> [!TIP]
> This example is the practical reference point for users who want a **small but serious baseline** before exploring more specialized variants.

[⬆ Back to top](#on-this-page)

---

<a id="slm_advanced_gqa_train_excpp"></a>
## `slm_advanced_gqa_train_ex.cpp`

### Purpose
This example extends the compact training pipeline with **Grouped Query Attention (GQA)** and an **Adaptive Computation Time-like FFN mechanism**, illustrating how more advanced Transformer internals can be exposed without making the surrounding training code significantly more complex.

### What the example demonstrates
- a GQA-based Transformer configuration
- separation between the number of **query heads** and the number of **key/value heads**
- reduced K/V projection cost while preserving a rich multi-query attention structure
- adaptive FFN computation with a bounded number of internal steps
- the same practical workflow as the advanced compact example: tokenization, training, persistence, generation, verification

### Main technical choices
- **tokenization**: BPE
- **vocabulary size**: 2000
- **architecture**: 4 layers
- **attention layout**: 6 query heads, 2 key/value heads
- **embedding dimension**: 228
- **context length**: 100
- **adaptive FFN cap**: 4 internal steps

### Why GQA is useful
In standard multi-head attention, each head often maintains its own Q/K/V projections. GQA relaxes that symmetry:
- multiple query heads can **share fewer K/V heads**,
- memory and compute for K/V projection can be reduced,
- inference becomes more efficient, especially when scaling context and generation.

A simple way to read the design is:
- queries remain finely split,
- keys/values are shared more aggressively.

This often preserves quality better than naively shrinking the model everywhere.

### Why adaptive FFN computation matters
Not all positions need the same depth of processing. An adaptive FFN design allows the model to spend more computation where needed, up to a bounded maximum. Conceptually, this is close to the broader literature on **conditional / adaptive computation**, where the network learns when additional internal refinement is useful.

### What to inspect in the code
- the GQA configuration type definition
- the explicit distinction between total heads and K/V heads
- the comments documenting the compute savings rationale
- the preservation of the exact same end-user workflow despite more advanced internals

[⬆ Back to top](#on-this-page)

---

<a id="slm_transformer_configs_excpp"></a>
## `slm_transformer_configs_ex.cpp`

### Purpose
A **unified high-level training / generation pipeline** for **pre-configured Transformer architectures** provided by Dlib. This is one of the most instructive examples in the repository because it shows how to industrialize experimentation without duplicating the whole application pipeline.

### What makes this example particularly important
This file is less about “one more model” and more about **software architecture for model experimentation**. It demonstrates how the same surrounding pipeline can drive several Transformer families selected at runtime.

### Supported architectures
- `--arch moe` : **Grouped Query Attention + Mixture-of-Experts FFN**
- `--arch hrm` : **Hierarchical Recurrent Model** for multi-scale sequence processing

### Main features of the pipeline
- runtime architecture selection with compile-time instantiation per configuration
- BPE tokenizer training / reuse
- support for **internal datasets** and **external text files / directories**
- recursive file collection for external corpora
- delimiter normalization and segment parsing
- token persistence to disk
- sliding-window dataset construction
- **dataset augmentation** with controlled noise injection
- checkpoint support
- optimizer parameter propagation to nested sub-networks
- padding-aware training and inference
- prompt/reference split validation during generation
- MoE parameter and expert-usage reporting when relevant

### Why this example is pedagogically strong
It teaches an essential point often missed in toy projects:

> building a modern model is not just about the block definition; it is also about the **training pipeline**, the **data path**, the **evaluation path**, the **checkpoint strategy**, and the **ability to switch architectures without rewriting the application**.

### Focus on the MoE branch
For `moe`, the file additionally exposes:
- per-expert parameter accounting
- distinction between training-time total parameters and inference-time active parameters
- expert usage statistics
- a simple balance diagnostic through usage variance / coefficient of variation

This is extremely useful for understanding one of the main MoE failure modes: **expert collapse**, where only a few experts dominate routing.

### Focus on the HRM branch
For `hrm`, the interest is different: the example illustrates how a sequence model can be configured to capture information at **multiple temporal scales**, which is particularly relevant when local token-level dependencies and broader context organization must coexist.

### Useful reminders
Mixture-of-Experts models aim to increase capacity without activating the whole network for every token. At a high level:

```math
\mathrm{FFN}(x) \approx \sum_{e \in \mathcal{S}(x)} g_e(x)\,E_e(x)
```

where only a small selected set of experts $\mathcal{S}(x)$ is active for a given input.

### What to inspect in the code
- `run_pipeline<TRANSFORMER_CONFIG>()`
- `load_external_data()` and `parse_delimited_segments()`
- `augment_training_dataset()` and `shuffle_training_dataset()`
- `network_context::set_optimizer_params(...)`
- `try_print_moe_info(...)`
- the prompt/reference split used in generation-time validation

> [!NOTE]
> This example is one of the best templates if you plan to build your own high-level executable on top of the library.

[⬆ Back to top](#on-this-page)

---

<a id="slm_enwiki_train_excpp"></a>
## `slm_enwiki_train_ex.cpp`

### Purpose
A text training / generation example designed for a **larger and more realistic corpus**, with utilities that make longer-text workflows easier to manage.

### What this example adds
- explicit file-size handling
- partial reading of a large corpus (`max_bytes` logic)
- token cache persistence bound to the input file
- a dedicated `context_manager` abstraction
- prompt-length and context-length management for long-sequence generation
- explicit byte-for-byte verification support

### Why it is useful
A lot of “minimal language model” code works only because the corpus is tiny and fully embedded. This example bridges the gap toward workflows where:
- the corpus is stored externally,
- reading the whole file may not always be desirable,
- prompt sizing and context truncation become first-class concerns.

### Pedagogical contribution
The `context_manager` abstraction is especially helpful because it makes explicit something that is often left implicit in simpler examples: **the model can only see a bounded context**, so the application must manage what remains visible and what falls out of the attention window.

### What to inspect in the code
- `get_file_size()` and `read_enwiki()`
- generation of token-cache filenames from the corpus path
- `context_manager`
- exact verification utilities for reconstruction analysis

[⬆ Back to top](#on-this-page)

---

<a id="slm_hrm_arc_puzzle_excpp"></a>
## `slm_hrm_arc_puzzle_ex.cpp`

### Purpose
Trains the hierarchical reasoning model on ARC-AGI the way the published work trains it, conditioned on a puzzle identifier, and puts the ways of deciding when to stop thinking side by side on the same data, the same network and the same budget.

### The network
The two modules take the reference structure of `hrm_transformer_config`, selected by its `hrm_structure::reference` argument. Their blocks are post-norm and normalized by `unit_rms_norm`, without a gain, so the state carried from pass to pass always has unit RMS. The feed-forward is a bias-free SwiGLU of width 1536, the attention is bidirectional with rotary positions, and the recurrence starts from two vectors drawn once from a truncated normal law. Every projection draws its weights from a truncated normal law of deviation one over the square root of its input width, as the reference draws them, and the output layer reads the H state as the last block leaves it.

### When a slot is done
- `--halting external` is the published arrangement and the default, a halting logit read at the identifier position and trained by the loss towards whether the answer is exact,
- `--halting none` runs every example through `--max-passes` passes, each one supervised,
- `--halting internal` places the adaptive computation layer around the feed-forward of every block, trained by a ponder cost,
- `--halting both` combines the adaptive layer inside the modules with the halting head outside them.

### The conditioning
The model sees one input grid and no worked example of the same task. What tells it which transformation to apply is the identifier at the first position, which `puzzle_embeddings` looks up in a table of its own, one row per puzzle, zero at first and trained by sparse sign descent on the rows a batch names, as the reference trains its puzzle embedding. An identifier never trained on keeps its zero row, so a puzzle can only be asked about by name if it was named during training. `--blank-puzzle-id` withholds it, which is the harder setting.

### The batch
The defaults are the published settings at a batch of 768. Another `--batch-size` carries them over by the square-root rule for adaptive optimizers (Malladi et al., 2022). The rates and the decoupled decays are multiplied by the square root of the batch ratio, each moment decay and the decay of the weight average keep their horizon in examples, and the warmup is divided by the ratio. A setting given on the command line is kept as given, and `--no-batch-scaling` turns the rule off.

### The average of the weights
Every measurement, the best model and the final model read an exponential moving average of the weights, which `parameter_average` keeps at a decay of 0.999 per step at a batch of 768, as the tiny recursive model averages them, while the training goes on from the weights as trained, for the reason the Sudoku section below gives. The identifier table, which moves by its own sign descent, stays out of the average. `--ema 0` measures the weights as trained, and `--patience N` stops the training after N measurements without a better held-out rate.

### Main ideas demonstrated
- the reference structure of `hrm_transformer_config`, one template argument away from the library's pre-norm structure,
- an identifier table trained by sparse sign descent beside a token table trained by the solver, in `puzzle_embeddings`,
- a recurrent layer whose state is carried across forward passes and restarted sample by sample,
- the measured weights averaged by `parameter_average` over every tensor `visit_learnable_parameters` reaches, the modules of the hierarchical layer included,
- the network type selected at compile time by whether the adaptive layer is present.

### Preparing the data
`slm_tools/build_arc_dataset.py` turns the ARC JSON into the flat arrays this program reads, in the layout the reference implementation uses, so a dataset built here can feed either codebase. Augmentation is optional, and `--protocol reference` reproduces the published arrangement while `--protocol held-out` is the setting that does not learn at test time.

### Useful reminders
The memory extension is on unless `--no-extended-memory` is given, and carries what does not fit the card at a cost in speed. A checkpoint resumes at the batch it was written with.

---

<a id="slm_hrm_sudoku_excpp"></a>
## `slm_hrm_sudoku_ex.cpp`

### Purpose
Reproduces, on Sudoku-Extreme, the published hierarchical reasoning model and its training procedure. A thousand training puzzles are each augmented a thousand times, the network, the halting, the loss and the optimizer are those of the published configuration, and the result is measured on the 423 thousand puzzles of the test split. The published work reports this setting from eight GPUs in minutes and gives a single-GPU recipe for a laptop card, which makes Sudoku the place to test whether the reproduction holds.

### The network
The network of the ARC example, with the reference structure of `hrm_transformer_config`: post-norm blocks without a gain, a bias-free SwiGLU of width 1536, bidirectional attention with rotary positions, initial states drawn once from a truncated normal law and projections drawn as the reference draws them. The cells are embedded through the token table of `puzzle_embeddings`, and every puzzle carries the same identifier, as in the reference, so its table holds one row trained by sign descent.

### How a batch is trained
A batch is a set of slots, each holding one puzzle and the recurrent state the network has reached on it. Every training step runs one pass of the recurrence on every slot, resuming from the state the previous step left, and supervises all of them, whatever pass each one is at. After the step, each slot decides whether it is done. A slot that halts takes a new puzzle and restarts from the initial state while its neighbours continue, which the hierarchical layer supports through `reset_state` on a per-sample mask.

### The halting head
The output projection is one channel wider than the vocabulary, and that channel, read at the first position, is a halting logit. `loss_halting_cross_entropy_per_token` scores the cells and trains the halting logit towards whether the whole answer came out exact. The loss is where this belongs, since only the loss sees the labels and exactness is a question about them. A slot halts when the logit is positive or when it reaches the maximum number of passes, and one time in ten it is held to a random minimum first, so that the head also sees the passes it would have skipped. The published work also trains a "continue" logit from one more pass of the network; this program trains the halting logit alone, as the tiny recursive model that followed it does, which removes that pass.

### The batch
The settings are the published ones at a batch of 768, the one behind the reported result. The default batch of 128 receives them by the square-root rule for adaptive optimizers, as in the ARC example, the decay of the weight average included, and the program prints the settings it derived; `--batch-size 768` runs the published setting as it is. The published single-GPU recipe, a batch of 384 at a rate of 7e-5, applies the same rule to the rate alone.

### The average of the weights
Trained on a thousand puzzles, the network overfits late in the run. The rate on the test sample peaks while the training answers are still far from exact and falls as they become exact, and the training then turns unstable, as the release of the reference warns. The tiny recursive model that followed it averages the weights exponentially and reports that the average prevents the collapse. This program keeps such an average in `parameter_average`, at a decay of 0.999 per step at a batch of 768, and every measurement, the best model and the final model read it, while the training goes on from the weights as trained. `--ema 0` measures the weights as trained, and `--patience N` stops the training after N measurements without a better held-out rate.

### Main ideas demonstrated
- the reference structure of `hrm_transformer_config`, with the parameter-free `unit_rms_norm`,
- a halting head trained jointly with the network, through a loss layer that splits the token logits from the halting logit,
- a recurrent state restarted sample by sample, so that halted sequences are replaced one at a time,
- stablemax cross-entropy and the Adam-atan2 solver, both as the published configuration uses them,
- the measured weights averaged by `parameter_average` over every tensor `visit_learnable_parameters` reaches, the modules of the hierarchical layer included,
- the solver's algorithm and settings handed to the modules the hierarchical layer updates itself, through `network_context`.

### Preparing the data
`slm_tools/build_sudoku_dataset.py` downloads Sudoku-Extreme, draws the training puzzles and applies the symmetries of the game, a digit permutation, a transposition and permutations of bands, rows, stacks and columns, to the puzzle and its solution together. It writes the `.bin` layout `build_arc_dataset.py` writes, read by the same loader, and the `.npy` layout of the reference implementation.

### Useful reminders
Evaluation runs every test puzzle through the full number of passes and counts a puzzle only when all 81 cells are right, and `--eval-samples 0` reads the whole split. A batch larger than the default of 128 can rely on the memory extension, on unless `--no-extended-memory` is given, which carries what does not fit the card. A checkpoint resumes at the batch it was written with.

---

<a id="slm_predictive_compressor_excpp"></a>
## `slm_predictive_compressor_ex.cpp`

### Purpose
A particularly original example using a Transformer as a **byte-level predictive model** inside a compression / decompression workflow.

### Why this example is remarkable
It shows that the library is not restricted to text generation or chatbot scenarios. A next-token model over bytes can become a **probabilistic predictor** for a compression scheme.

### What the example demonstrates
- byte-level vocabulary (`0..255`) without extra text tokenization
- compact GQA-based network for prediction
- bitstream input/output helpers
- separation between training, compression, and decompression modes
- file-level integrity checking via **CRC32**
- custom container format with a magic number

### Main technical choices
- **window size**: fixed prediction window of 10 bytes
- **vocabulary**: 256 exact byte values
- **architecture**: 2 layers, 4 heads, 16-dimensional embeddings
- **network family**: GQA-based Transformer configuration

### Pedagogical interest
This example is a very clean illustration of a deep idea:

> compression quality depends on prediction quality.

If the model assigns high probability to the next byte, an entropy-coding stage can encode that byte more efficiently. In that sense, predictive compression is a direct operational use of sequence modeling.

### What to inspect in the code
- `out_bit_stream` / `in_bit_stream`
- `compute_crc32(...)`
- `train_predictor_model(...)`
- `compress_file(...)`
- `decompress_file(...)`
- the compact GQA configuration used uniformly for training and inference

[⬆ Back to top](#on-this-page)

---

## Interoperability and specialization track

The examples above build models from nothing. The ones below start from **models that already exist** and take them somewhere: run them, convert them, specialize them, or use them to raise smaller ones.

---

## `slm_gguf_runtime_ex.cpp`

### Purpose
Run **any supported GGUF container** without recompiling anything.

### What the example teaches
The engine reads the container's metadata, detects the architecture, allocates its own structures at run time, and dequantizes weights as it loads them. Nothing about the model is a compile-time constant, which is what makes this the right tool for **exploring** a model you have never seen.

### Main technical choices
- **Architecture detection** across the llama, mistral, mixtral, gemma, gemma2, qwen2, qwen3, granitemoe and olala families.
- **On-the-fly dequantization** of the legacy block formats (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0), the k-quant range (Q2_K to Q6_K) and IQ4_NL. Grid-based i-quants are refused explicitly.
- **Mixture-of-experts routing** — softmax over router logits, top-k selection, renormalization of the selected weights — which the static path does not implement.
- A **KV cache** with a pinned prefix, so a system prompt survives eviction.
- **Hybrid decoders** of the `olala` family (Olala 1.0 mini 7A1B), read token by token: Mamba-3 layers that keep a state of fixed size in place of keys and values, differential attentions whose keys and values are tensor products, experts in a latent space, and hidden states turned on their sphere in place of being normalized. Their context does not slide: the engine refuses the tokens beyond it with an error that says so. `--probe-ids` gives the token identifiers of a probe, so that the logits can be set against those of another implementation.

### Why this example matters
It is the **reference behaviour** the rest of the project is measured against. When the statically compiled network and this engine disagree, one of them is wrong, and the disagreement is a bug rather than a matter of interpretation.

### What to inspect in the code
- `--probe-logits`, which prints the five most probable continuations and a per-position argmax: the cheapest possible check on a set of weights
- the serving path, shared with the compiled network through `chat_service`

[⬆ Back to top](#on-this-page)

---

## `slm_gguf_import_ex.cpp`

### Purpose
Turn a GGUF container into a **native Dlib network** whose weights are ordinary trainable parameters.

### What the example teaches
The program runs in **two phases**, and the reason is instructive: a Dlib network is a C++ type, so a model's geometry has to be known at compile time. Phase one reads the container and **generates a header** describing it. After a rebuild, phase two repacks the weights into that exact network and serializes the result.

### Main technical choices
- A **compatibility report** before any import, separating notes from blockers.
- **Weight repacking** rather than reinterpretation: matrices are transposed where the conventions differ, the attention prescale is folded into the stored query weights, and the result is checked against the reference implementation.
- A **self-contained archive**: decoder, vision tower when present, tokenizer, and the pixel normalization the tower was trained with. Nothing external is needed afterwards.
- **Chat, serve, describe, and probe** commands over either a container or an archive.

### Why this example matters
This is where a downloaded artifact stops being a black box. Once the weights sit in a Dlib network, the whole library applies: optimizers, visitors, serialization, fine-tuning.

### Useful reminders
A program compiled for one geometry reads archives of that geometry only. Serving a different model — a distilled student, for instance — means rebuilding against **its** header. That is a property of static compilation, not a limitation of the format.

[⬆ Back to top](#on-this-page)

---

## `slm_lora_finetune_ex.cpp`

### Purpose
Specialize an imported model by **supervised fine-tuning** and **low-rank adaptation**.

### What the example teaches
Two chainable stages: **knowledge alignment** over a plain corpus, and **task alignment** over question-and-answer records. The second is the standard SFT objective — the prompt is masked, only the answer is scored — with the chat template rendered by the model's own formatter.

### Main technical choices
- **LoRA and DoRA** adapters on the query, value and feed-forward projections, with a configurable rank, scale and width ceiling that keeps the vocabulary head out.
- The base weights are **frozen**, and a vision tower, when present, is frozen and reported as such.
- **Padding is hidden from attention**, not merely ignored by the loss: a window is padded to a fixed length, and without a mask every real position would attend to filler.
- A **loss measured before the first step**, so that a run improving a pretrained model can be told from one that first breaks it and then rebuilds it.
- Adapters are **merged into the weights** at the end, producing an archive indistinguishable from an imported one.

### Why this example matters
It is the difference between consuming a model and owning one. It also carries a hard-won instrument: without the loss measured before training, a falling curve says nothing about whether the model is getting better or merely recovering.

[⬆ Back to top](#on-this-page)

---

## `slm_vision_tower_ex.cpp`

### Purpose
Validate a **Vision Transformer** built as a Dlib network against the shape-dynamic encoder, weight by weight.

### What the example teaches
Two implementations of the same tower, fed the same image, must agree to the bit. Anything less means one of them has a convention wrong — a transposed matrix, a normalization on the wrong axis, a position table off by one.

### Main technical choices
- A **patch-per-sample layout**, which is what makes `layer_norm` and `fc` exact on a patch sequence without rewriting them.
- **Bidirectional** attention: an image has no reading order, and a causal mask would halve the receptive field of every patch.
- A **pixel shuffle** that folds neighbouring patches together before the projector, shortening the visual sequence a decoder has to read.

[⬆ Back to top](#on-this-page)

---

## `slm_vit_classify_ex.cpp` and `slm_vit_ssl_ex.cpp`

### Purpose
Train a Vision Transformer **from scratch**, with labels and without.

### What these examples teach
The tower built for multimodal work is a backbone in its own right. Naming an image input instead of a tensor input turns it into a standalone network, and the whole model then fits in two lines:

```cpp
using tower = dlib::vision_transformer_config<
    32, 4, 128, 6, 4, 512, 1, 128, dlib::input_rgb_image_sized<32>>;
using net_type = dlib::loss_multiclass_log<tower::classifier<10>>;
```

**`slm_vit_classify_ex`** trains that on CIFAR-10 and explains the three settings that are easy to get wrong on small images: patches of 4 rather than 16, the pixel shuffle disabled, and a projector as wide as the tower.

**`slm_vit_ssl_ex`** trains the same tower **without labels**, by Barlow Twins: two augmented views of one image go through the tower, a projector maps both to a wider space, and the loss drives the cross-correlation matrix towards the identity. Agreement teaches invariance, decorrelation prevents collapse. The representation is then measured by nearest neighbours — the labels appear only in the measurement.

### Why they matter
A tower pretrained this way can be handed to a fusion layer as an **already-trained encoder**, which is the first stage of the usual multimodal recipe, learned without a single caption.

[⬆ Back to top](#on-this-page)

---

## `slm_distill_ex.cpp`

### Purpose
Raise a **new model** by distillation: a student of a shape you choose, trained on what a larger teacher predicts over a corpus of your own.

### What the example teaches
A hard label says the next token is X. A teacher's distribution says X, but Y was nearly as good, Z was plausible, and the remaining fifty thousand were not. **That ordering over the vocabulary is not present in the corpus**, and no student could derive it from the text alone — which is why a student learns from a teacher far faster than from the same corpus on its own.

The transfer is bounded by the corpus, and the example says so plainly: the teacher is only ever asked what it would predict at the positions the corpus contains. What survives is the intersection of what the teacher knows and what the corpus probes.

### Three steps, and why there are three
1. **Emit the student's header.** Its geometry is yours; its vocabulary is the teacher's, which is not a choice.
2. **Record the teacher.** Its top-k logits at every position go into a trace file. This pass is the expensive one, and it is paid **once per corpus rather than once per student**: several students of different shapes can be raised on the same recording.
3. **Train the student.** Neither the teacher nor the corpus is needed again.

### A student with a tokenizer of its own
The same three steps raise a student whose vocabulary is not the teacher's: `--emit-student --student-tokenizer s.gguf` takes the tokenizer of another model, whose weights are not read; `--record-chunks` has the teacher read the text of each window of the student from its first token, as the student reads it, and keeps for each chunk of text both tokenizations write alike the probability the teacher gives it after the same text; `--train-chunks` trains the student on its own targets and on those chunks, from one recording or several, $\mathcal{L} = \alpha \cdot \mathrm{chunks} + (1-\alpha) \cdot \mathrm{hard}$, the chunk term being the binary divergence of approximate likelihood matching at a temperature of 100 by default. What comes out keeps the student's own tokenizer in its archive.

### Main technical choices
- The loss mixes both terms, $\mathcal{L} = \alpha T^2 \cdot \mathrm{soft} + (1-\alpha) \cdot \mathrm{hard}$. The temperature flattens both distributions so that what the teacher thinks of unlikely tokens becomes visible; the $T^2$ keeps the two terms comparable as $T$ varies.
- **Raw logits** are stored rather than probabilities, so a temperature can still be chosen at training time.
- A **tokenizer fingerprint** travels in the trace header. A student built on another tokenizer would read the recorded ids as perfectly valid integers standing for other words, and would train on nonsense without a single error being raised.
- **Several recordings are interleaved** within an epoch rather than chained, because a student raised on prose and then on conversation forgets the prose while it learns the conversation.
- The student may be **dense or a mixture of experts**, independently of the teacher: distilling on logits constrains the vocabulary and nothing else.

### Why this example matters
It is the model factory. The architecture becomes a parameter, the teacher and the corpus become inputs, and the recording becomes a reusable asset.

[⬆ Back to top](#on-this-page)

---

## `slm_federated_ex.cpp`

### Purpose
Check the whole federated training device on a text that **no student holds whole**, learned by heart from the updates of the students alone, and that the consolidated model then **recites from its first token**.

### What the example teaches
The text is split into as many parts as there are students, at the line ends nearest to equal shares, and each student, in a thread of its own, holds one part, preceded by the window of bytes before it, which only serves as context. A student never sends its text and the master never sends one: every exchange goes through a relay that the participants call, one compartment per task, and carries numbers only. A round goes as follows:
1. the master posts a command to train from the state of the round, with the digest of that state;
2. each student trains for a few steps on its part and posts its **update** (the state of the round minus the state it reached), compressed with **error feedback**, a **factored summary of the curvature** it measured, and the loss of the state of the round on its part;
3. the master **consolidates** the updates into one direction;
4. with `curvature_consensus`, the students measure the loss of three step lengths along it on their parts, and the master keeps the best one or rejects the round, where `average` and `outer_momentum` apply the step in full;
5. every replica applies the same step to the same state and checks the digest of the result.

Once the federation ends, the program, standing for the owner of the text and outside the master, makes the consolidated model recite from the start token and measures, for each part, the share of its bytes the model predicts from the text before them. As a control, the same students train apart for as many steps, and their two models are averaged once.

### What it shows
With the defaults (two students, twelve rounds of twenty-five steps, the perceptron), the consolidated model of each of the three methods recites the 631 bytes of the sonnet without an error. Each student trained alone holds its own part and about 15 % of the other one, and the average of the two models recites nothing, although it predicts 87 % of each part from the right text before it:

```
  model                                            recited   part 1   part 2
  federation, average                           631 of 631   100.0%   100.0%
  federation, outer_momentum                    631 of 631   100.0%   100.0%
  federation, curvature_consensus               631 of 631   100.0%   100.0%
  student 0 trained alone                       311 of 631   100.0%    15.0%
  student 1 trained alone                         0 of 631    13.8%   100.0%
  average of the students alone                   0 of 631    87.1%    86.6%
```

Averaging the weights of the two students once loses what each one knew; the rounds, which bring every student back to the consolidated state before it trains again, join the two parts. With `--students 3`, the three methods again recite the whole text. The run takes less than a minute on two cores.

### Two networks, two stages
- **Recite** (`--stage recite`, the default): a network compiled into the program learns the first text from scratch. The default is a perceptron over a window of sixteen bytes (`--arch mlp`), which holds the text after a few hundred steps; `--arch transformer` takes a small decoder (`decoder_transformer_config`), which needs more rounds and whose states the master also writes as GGUF containers through `export_gguf_weights()`. The federation only handles vectors of parameters (`get_parameter_vector()`, `set_parameter_vector()`, `get_parameter_layout()`), so any network can take their place.
- **Adapt** (`--stage adapt` with `--model`, or `--stage both` after the decoder): the consolidated container is **loaded at run time** by `runtime_transformer`, which trains LoRA adapters on every projection through its own backward pass (`accumulate_adapter_gradients()`) so that the model learns a second text, split between the students the same way. The pool keeps the adapters and the container with the adapters merged (`write_merged_gguf()`), and the check loads that container afresh and makes it recite from the title. `--model` takes any dense decoder in a GGUF file, whose own tokenizer splits the text.

With `--arch transformer --stage both`, the decoder (47,776 parameters) predicts 98 to 100 % of each part after forty rounds, and its recitation drifts after some dozens or hundreds of bytes depending on the build, where the perceptron recites the whole text after twelve rounds. The adapt stage then loads its container, and after thirty rounds the LoRA adapters of rank 32 (45,056 parameters) give merged containers that predict 92 to 99 % of each part of the second sonnet, depending on the method. The container consolidated by `curvature_consensus`, which ends with the lowest loss (0.106 against 0.156 for `average` and 0.283 for `outer_momentum`), predicts 98.9 and 99.4 % of its parts and recites its first three lines from the title. That run takes about three minutes on two cores.

### The consolidation
`delta_consolidator` offers three methods, compared on the same initial state:
- `average`: FedAvg, the weighted mean of the updates applied in full;
- `outer_momentum`: DiLoCo, the same mean through an outer Nesterov momentum;
- `curvature_consensus`: each coordinate weighted by the curvature each student measured there, shrunk where the students disagree, each block of an update bounded by a multiple of the median across three students or more, and the step length chosen on the losses of the students, by their median from three students on and by their mean below.

With every method, `--trim` sets aside, at each coordinate, that fraction of the students with the lowest values and as many with the highest before the mean (the coordinate-wise trimmed mean): with the three students of the example any trimming keeps the median, so it serves larger federations, where it holds a coordinate within the values of the honest students as long as the hostile ones are no more numerous than those trimmed at each end.

Every stage of the consolidation has a switch on the command line (`--curvature-mix`, `--consensus`, `--spectral`, `--norm-bound`, `--multipliers`, `--outer-lr`, `--outer-momentum`, `--trim`), and `--text` takes any text to learn.

### Fragments
`--fragments n` synchronizes the model by fragments (Streaming DiLoCo, Douillard et al., 2025): `parameter_fragments` splits the blocks of the parameters into n fragments that each spread over the depth of the network, and round r synchronizes fragment r modulo n. Each student keeps training a state of its own across the rounds and sends the outer gradient of the fragment of the round (`outer_delta()`), with the curvature of that fragment alone; the master consolidates the fragment with a momentum of its own (`delta_consolidator::consolidate()` with the blocks of the fragment) and publishes its direction on it, and each student merges the fragment into its own state, keeping the share `--mixing` of its own values (`mix_parameters()`, 0 by default). With `--arch transformer --methods curvature_consensus`, forty rounds of twenty-five steps end at a loss of 0.032 when every parameter is synchronized at each round (5,405 KiB sent by the students, 4,975 KiB received), at 0.056 with two fragments (2,718 and 2,775 KiB) and at 0.172 with four (1,375 and 1,675 KiB); the four fragments of this decoder hold 13,632, 6,208, 10,272 and 17,664 values, the blocks of its embeddings and of its output making two of them larger. Four fragments over 166 rounds of six steps, 996 steps in all, each fragment synchronized every 24 steps, end at 0.028 for 5,696 and 5,183 KiB, below the synchronous run, and two fragments over 83 rounds of twelve steps at 0.047 for 5,647 and 5,161 KiB, above it: for nearly the bytes of the synchronous run, rounds four times as frequent, which the fragments make light, consolidate better, as long as the latency of the network allows them. A mixing of 0.5 without training during the exchange slows the convergence (0.885 with four fragments).

### The master
It keeps its last three accepted states in `--pool`, each as a `.dat` archive and, for the decoder, a `.gguf` container, written under a temporary name and renamed. `--pause-at` and `--stop-at` show the two controls of an operator: the students pause between two steps and resume where they were, and a stop keeps the last state every replica agreed on. A student out of step asks for the state and receives it alone; a student that fails leaves the quorum.

### Main technical choices
- Payloads from another participant are read with `deserialize_bounded()`, which checks every declared length against the bytes received before anything is allocated, and a `compressed_delta` refuses any scale or value out of the range of a float, so what it decodes is finite. The relay bounds a payload by the size of the model: 8 bytes per parameter plus 1 MiB, 64 MiB at least.
- The bounds of `curvature_consensus` hold against a hostile student once three or more take part. With two students, or with `average` and `outer_momentum`, one student can move the direction or have every round rejected.
- The update of a replica is applied by `apply_consolidated_step()`, which depends on its arguments only, so the master and the students reach the same state bit for bit.
- The library runs its parallel loops in the thread of each student (`DLIB_NUM_THREADS=0` unless set), and every operation stays on the processor (`DLIB_NPU_ROUTING=never` unless set), so the students do not wait on one another and two runs on one machine compute the same numbers. Another build rounds differently, with BLAS, FMA instructions or a device that takes some operations: the perceptron gives the same results to the last printed decimal, and the decoder follows another trajectory, which predicts the same share of each part and recites a text of another length. Each computing thread takes the values below the smallest normal float as zeros, which keeps the arithmetic at its normal speed.
- The weights of a container stay as it stores them, quantized or not, and each product of the training reads the weight it needs: a student holds about the size of the file, and the gradients of its adapters are those of the weights dequantized once. A merged container keeps the floats of a container of floats and takes 8 bits for a quantized one. A `DLIB_NUM_THREADS` set beforehand gives the students and the checks more cores, and two runs then no longer compute the same numbers.
- The relay holds one lock, released before a participant does anything else, and every wait has a deadline and reads the stop flags.

### Why this example matters
It is the first iteration of a distributed training product. The mechanisms it shows live in the library (`dnn/utilities.h`, `dnn/visitors.h`, `dnn/runtime_transformer.h`, `data_io/gguf_reader.h`, `data_io/gguf_weight_loader.h`), and a product replaces the in-memory relay by a network one.

[⬆ Back to top](#on-this-page)

---

## `slm_embed_ex.cpp`

### Purpose
Turn text into vectors, index a directory of it, and answer a question with the passage that best matches — the retrieval half of a retrieval-augmented system, with no generation involved.

### What the example teaches
An embedding model is the decoder you already know **with its last step removed**. An ordinary language model ends by projecting the final hidden state onto the vocabulary; an embedding model stops one step earlier and returns that state. The container reflects this literally: `jina-embeddings-v5-text-small-retrieval` declares itself a `qwen3`, carries `token_embd`, twenty-eight blocks and `output_norm`, and has no `output.weight` at all.

Nothing else in the stack changes. The attention stays causal, the rotary encoding stays as it is, the tokenizer is the model's own.

### Which position becomes the vector
A causal decoder has exactly one position that has seen the whole text: the last one. Averaging would mix a vector that saw everything with vectors that each saw a prefix, and would produce something the model was never trained to produce. **The container states its own convention** in `<arch>.pooling_type`, and the example follows it rather than assuming.

### Main technical choices
- **Asymmetry is not optional.** A retrieval model is trained on question-and-passage pairs, so the two sides are encoded into different regions of the space on purpose. The prefixes `Query:` and `Document:` are applied accordingly, and using the wrong one degrades results without raising anything.
- **Chunking cuts on sentence boundaries and starts on a word.** Overlap otherwise opens every passage mid-syllable, and a passage returned to a reader as `nse Incident Responder` reads as damaged even when it answers the question.
- **A long question is cut, not truncated.** A passage then scores on its **best** matching piece rather than on an average: a long question usually asks several things, and a passage answering one of them is relevant.
- **Matryoshka truncation** keeps a prefix of the vector and renormalizes. At 256 dimensions instead of 1024 the ordering is preserved and the index is a quarter of the size.
- **The search strategy is the program's business.** Below fifty thousand passages every vector is compared, which is exact and costs milliseconds. Above it, a 256-bit angular sketch shortlists a few hundred candidates that are then ranked exactly, so the approximation decides what was *considered* and never the order of what was.
- **An index knows which model built it**, by keeping what that model made of a fixed sentence. Comparing tokenizers is not enough: an embedding model built from a decoder inherits its vocabulary, so an index built with one and searched with the other passes every check on identifiers and returns confident nonsense.
- **Weights are dequantized once.** Indexing uses the same matrices thousands of times, and paying the expansion at every use made that work dominate the pass — it was the difference between four hours and four minutes on the same corpus.

### Why this example matters
It closes the loop that a generative model alone cannot: answering from documents the model never saw during training, with the passage shown rather than paraphrased.

[⬆ Back to top](#on-this-page)

---

<a id="slm_extended_memory_excpp"></a>
## `slm_extended_memory_ex.cpp`

### Purpose
Run a network whose tensors do not all fit in VRAM at once, without changing a line of the network, the trainer, or the generation loop.

### The problem it addresses
A Dlib network holds every tensor it contains on the device from the moment that tensor is sized until the network is destroyed. The footprint of a run is therefore the **sum of the whole graph**, which is why a model that would stream comfortably refuses to start on a smaller card. Nothing in that arrangement is required by the computation: at any instant a kernel reads a handful of tensors and ignores the rest.

The example switches on a residency layer that makes this explicit. A managed block lives on the device, in a pinned host mirror, or in a mapped store on disk, and moves between the three under a budget. Every pointer the program obtains is the same pointer it obtained before, through the same call.

### What the example teaches
**Prefetching needs a schedule, and a network hands you one for free.** The usual way to overflow device memory is to let a pager fault pages in as the GPU touches them, through unified memory or a mapped file. That gives transparency and not performance, because a pager learns a page is needed at the instant it is too late to fetch it. What rescues the idea is that the access pattern of a network is **periodic**: training and inference walk the same blocks in the same order on every step, and the order is a property of the graph rather than of the data.

An observation thread reads the access trace, finds its period, confirms the candidate over two full repetitions before adopting it, and follows the cursor from then on. Three things become possible at once:

- **prefetch**, because the schedule says which block is next,
- **eviction by furthest next use**, which is the optimal replacement policy and is unavailable to anything that cannot see forward,
- **page-cache warming** on a deeper horizon still, so that a block's pages are in memory before the transfer that reads them starts.

If the pattern changes, for instance when the program switches from training to generation, verification fails, the schedule is dropped and the search restarts. Until one exists the policy is least recently used. A wrong guess therefore costs a slower step and never a wrong result.

### Main technical choices
- **The store is a mapping, not a file being read and written.** Its pages are page cache: while there is host memory they stay resident and the tier runs at memory speed, and when there is not the kernel writes them back and reclaims them. The same tier is a RAM cache on a machine with room and a disk overflow on a machine without, with no threshold to pick. A buffer the program holds cannot behave this way, because it is memory the kernel may not reclaim.
- **A stored block costs nothing to read on the host.** `host()` returns a pointer straight into the mapping, so deserializing a model writes **through** to the store instead of into pinned buffers that would then have to be spilled. This is what makes it possible to load a model larger than host memory: at no point does the whole thing have to exist in RAM.
- **Transfers go through a small pinned buffer, in halves.** A mapping cannot feed a DMA engine well, since its pages are pageable and a fault in the middle of a transfer stalls it. Every store-to-device move is chunked, with the host copy of one chunk overlapping the transfer of the one before it. That buffer is the only pinned allocation whose size does not follow the model.
- **Read-only weights are written once.** A block carries a flag saying whether the store copy still matches, cleared only by an accessor that lets the caller write to the device. In generation nothing writes the weights, so after the first eviction each later one is free: the device buffer is dropped and nothing is transferred.
- **Only a compute thread lowers a block's tier; the observation thread only raises it,** and only into headroom the budget already allows. That single invariant is what lets the common case run **without taking a lock**: a resident block costs a stamp and two ring writes.
- **A device pool sits under the whole thing,** because `cudaFree` synchronizes the device and an eviction that paid for that would cost more than it saves.

### Useful reminders
**Activation belongs in the first statements of `main`, and there is no way back.** A block settles where its host copy lives when it is sized, so a network built before the call would keep pinned mirrors for the rest of the run and quietly lose most of the benefit; `enable_extended_memory()` therefore refuses to start once any tensor exists, rather than letting that become a mystery about memory that never drops. There is deliberately no counterpart to switch it off: doing so means bringing every block back to VRAM at once, which is the thing the subsystem exists because you cannot do.

**Run new code with `--paranoid` once.** `device()` hands out a raw pointer and the caller holds it across the kernel launch. The subsystem protects the last `hot_window` pointers handed out, which covers every operation in Dlib and anything written in the same style, and `device_scope` pins an explicit set for code that gathers many pointers before launching. Paranoid mode fills every released device block with NaN, so a violation of that rule shows up on the first step instead of drifting.

**Raise `--hot-window` when training.** `dnn_trainer` runs a worker thread of its own, so two threads hand out device pointers on the same card and share the window.

**This buys capacity, not speed.** A small model has a low arithmetic intensity, so with residency streamed across the bus the run becomes limited by PCIe long before it is limited by the card. The point is to let something run at all that otherwise would not, and to make the cost of doing so predictable.

### What to inspect in the output
The line reporting the **access cycle** is the one that matters: until it appears, victims are chosen by age and the prefetcher has nothing to work from. Once the period is reported, restores should start being counted as anticipated, and the ratio between those two numbers is the honest measure of whether the schedule is being followed.

The **pinned mirrors** line is the other one. With a store it should stay small whatever the size of the model, because only tensors below `--min-block` keep a buffer of their own. That number staying flat as the model grows is the whole argument for mapping the store rather than reading and writing it.

[⬆ Back to top](#on-this-page)

---

## `slm_npu_offload_ex.cpp`

### Purpose
Show, on the machine it runs on, what routing the tensor operations of a model to the NPU and the integrated GPU brings: which devices were found and how they compute, how fast each primitive of a transformer runs on each of them compared with the host, and what a training run looks like when the routing is left to the library.

### What the example teaches
**The routing does not appear in the program.** Neither the network, nor the trainer, nor the calls of the example name a device. The same binary runs every operation on the host when no device is found, and a build without `DLIB_USE_NPU` compiles the same source.

**A decision per shape, from measurements.** The benchmark forces each primitive on each device in turn to time it, with `npu::restrict_to_device()`. The training run leaves the decision to automatic routing: a graph is compiled for each device the second time a shape is seen, the host and each device are timed on a few calls once no graph is compiling, and the fastest keeps that shape. The choice is checked after 64 calls, then after twice as many calls at each check, on one call of the host and of each device. The routing summary printed at the end gives, operation by operation, the calls each device and the host computed, the graphs compiled and the time spent compiling them.

**Weights stay on the device.** The benchmark writes its activations before every call, as a network does, while its weights do not change: from the second call on, the device reuses its copy of them and converts the activations only. The products with one and eight token rows against the weights of a model of half a billion parameters show what that brings to token by token inference; `DLIB_NPU_RESIDENT_MB=0` converts every operand at every call, for comparison.

**What half precision costs is measured.** Next to each timing, the benchmark prints the largest difference between the device result and the host result, relative to the magnitude of the result; the OpenVINO CPU plugin computing in FP16 (`DLIB_NPU_PRECISION=f16`) gives a few 1e-4. The training run reports the loss of both runs, started from the same weights on the same batches.

### Running it
- On Windows, with an Intel Core Ultra processor: build in Release with OpenVINO found by CMake, put the OpenVINO `libs` folder that CMake prints in the `PATH`, then run `slm_npu_offload_ex`. The NPU and the integrated GPU are both used; `DLIB_NPU_DEVICE=NPU` or `DLIB_NPU_DEVICE=GPU` keeps one of them. The CMake of dlib looks for a BLAS in the default folder of the Intel oneMKL, and a build folder configured before oneMKL was installed needs `-DDLIB_USE_BLAS=ON` to look again. Without a BLAS, the host computes the products and the convolutions far slower, and the speed-ups of the benchmark compare the devices with that host. With oneMKL, the OpenMP threads of its products stay active for 200 ms after each call, as `KMP_BLOCKTIME` sets by default, and slow down the devices and the rest of the host code while they wait; `KMP_BLOCKTIME=0` puts them to sleep at once, at the price of slower series of small products on the host. The routing measures under the setting in force.
- Under WSL2, which exposes no NPU: the integrated GPU is used once the Intel compute runtime is installed in the distribution, and `DLIB_NPU_DEVICE=CPU ./slm_npu_offload_ex` runs the device paths on the OpenVINO CPU plugin. The timings of the CPU plugin compare two host implementations, while its results and its routing are those of a real device.
- `--info`, `--benchmark` and `--train` run one part; `--reps` and `--steps` size them.

### Useful reminders
- **Copies follow the writes.** A copy kept for the device is current until an access to the tensor that may change it (non-const `host()`, `host_write_only()`, `set_size()`): the next call then converts the tensor again. The `reused` column of the routing summary counts the device calls that bound a kept copy.
- **The first run pays for compilation.** OpenVINO keeps compiled graphs in a cache, under the user cache folder unless `DLIB_NPU_CACHE_DIR` says otherwise, and later runs start from it.
- **What must not round stays in single precision.** Parameter updates, optimizer moments, embedding tables, thresholds and data movement run only on a device that computes in single precision, such as `GPU:f32`, and on the host otherwise.
- **Hardware-independent decisions.** Code that must produce the same decisions on every machine, such as the coding loop of a compressor, runs its inference inside an `npu::exact_scope`.
- **Environment.** `DLIB_NPU=0` disables the routing, `DLIB_NPU_ROUTING=never|auto|always` sets its mode, `DLIB_NPU_OPS=gelu,-softmax` enables or disables operations by name, and `DLIB_NPU_VERBOSE=2` reports every compilation.

### What to inspect in the output
Each `device` line of the status gives a device and the precision it computes in, and the routing summary has a column of calls for each of them. In the benchmark, a speed-up above one marks a primitive whose arithmetic outweighs the conversions and copies the device adds, as the products and the convolutions do, and a `-` marks a device that does not take the primitive, as an NPU does not take the cross entropy: it takes only the operations it computed correctly in the tests of dlib. In the routing summary of the training run, an operation with a few device calls per graph and every other call on the host is one the host was measured to compute faster at those sizes; the device calls are those of the measurements and of the checks. On a first run, the graphs compile while the training runs, and the calls stay on the host until they are all compiled; with the graph cache, a second run starts from them.

[⬆ Back to top](#on-this-page)

---

## `slm_advanced_gqa_kvc_train_ex.cpp`

### Purpose
The same model, the same data and the same command line as `slm_advanced_gqa_train_ex.cpp`, with **one** difference: the fused attention layer carries a **KV cache**.

### What the example teaches
Autoregressive generation recomputes the whole prefix at every step unless the keys and values of past positions are kept. The cache is held **inside the attention layer** rather than managed by the generation loop, which therefore has nothing to do about it: the same code generates with or without a cache.

### Why this example matters
It exists to prove that the cached path is **byte-accurate** against the uncached one. A cache is exactly the kind of optimization that produces almost-right output, and almost-right is indistinguishable from right until someone compares.

[⬆ Back to top](#on-this-page)

---

<a id="slm_cygnus_foundation_excpp"></a>
## `slm_cygnus_foundation_ex.cpp`

### Purpose
The **foundation** stage of Cygnus, the small language models of this library: the model learns the next token on a corpus and writes `cygnus_<size>_foundation.dat`, the network with its tokenizer, which the instruct stage reads.

### What the example teaches
Cygnus is defined in the core of the library, in [`decoder_models.h`](../dlib/dlib/dnn/decoder_models.h), as two sizes of one composition built with `hybrid_decoder_config`:
- **three gated delta networks for one gated attention**: the delta networks hold what the sequence wrote so far in a state of bounded size, written by the delta rule and forgotten through a gate, and the attention layers recall any token of the window, with normalized queries and keys, a rotary embedding on half of each head and a gate on their output;
- a **memory of n-grams** above the first layer: the n-grams of 2 and 3 tokens ending at each token are hashed into a table, whose rows a token reads without any product;
- **squared ReLU** feed-forward sublayers for **Cygnus-S**, dense and sized for processors (37 million parameters, windows of 256 tokens), and **experts chosen token by token** beside a shared expert for **Cygnus-M**, sized for a graphics card (271 million parameters, 136 million read by a token, windows of 1,024 tokens).

This program, `slm_cygnus_instruct_ex` and the federated training of Albireo-Training build their networks from these two definitions, so that a model written by one is the network the others read.

### Main technical choices
- `--model s` or `--model m` (the default) chooses the size; both read the same tokenizer of 24,576 tokens, which `--build-tokenizer` trains once.
- `configure()` of the definition gives the network what its type does not carry before its first pass: the memory of the n-grams cuts its n-grams at `</text>`, the end of a document, and the experts of Cygnus-M are balanced by a loss that their routers learn in their parameters.
- The cycles of layers above the one that holds the memory of the n-grams are held by one `repeat` layer, so that the compiler builds their type once, whatever the depth.
- The corpus is cut into windows that do not overlap (`build_causal_lm_dataset()`): each token is scored once per epoch, every position of a window learning from the tokens before it.
- The tokenizer must hold the 24,576 tokens of Cygnus, which the program checks before it tokenizes anything.
- Chunked corpus handling, so that pre-training is not bounded by memory.

### What the composition rests on
Small decoders of the same depth and width (8 layers, width 128, a byte-pair vocabulary of 2,048 tokens), trained on WikiText-2 for 2 million tokens with the same schedule, gave on held-out windows:

| Decoder | Parameters | Held-out loss |
|---|---:|---:|
| Former Cygnus-S: chained attention, adaptive computation time on SwiGLU | 1.98 M | 2.973 |
| Fused attention, SwiGLU | 1.98 M | 2.667 |
| Three Mamba-3 layers for one gated attention, squared ReLU | 2.12 M | 2.620 |
| The same with the memory of n-grams | 3.21 M | 2.550 |
| **Three gated delta networks for one gated attention, squared ReLU, memory of n-grams** | 3.20 M | **2.488** |
| The same behind hyper-connections of two streams | 3.37 M | 2.495 |
| Former Cygnus-M: attention, four experts chosen per window | 5.14 M | 2.797 |
| **The composition of Cygnus with experts chosen per token** | 6.09 M | **2.459** |

The memory of n-grams brought the largest gain, the delta networks came ahead of Mamba-3 and of a cycle mixing both, the hyper-connections brought none, and the adaptive computation time slowed the training without helping it at this budget.

### What `--check-tokenizer` is for
A vocabulary is a fixed budget shared between writing systems that share nothing with each other. Latin scripts pool their subwords, so four European languages cost little more than one; every other script starts from the raw bytes, and UTF-8 spells a Han character in three of them.

**A budget spent badly leaves one language segmented almost byte by byte**, and the model then pays for that language for the rest of its life: several times the sequence length to say the same thing, and the attention and memory that go with it. Nothing in a training run reveals this. The loss falls, the samples look plausible, and the only symptom is that answers in one language are inexplicably shorter and worse.

The option measures it before a single step is taken, on one sentence per language saying roughly the same thing, plus a code sample and a Markdown answer since those are what a chat model produces all day. The figure to read is **bytes per token**: four and above means the language is covered, near one means it is being spelled out.

[⬆ Back to top](#on-this-page)

---

<a id="slm_cygnus_instruct_excpp"></a>
## `slm_cygnus_instruct_ex.cpp`

### Purpose
The **instruct** stage that follows the foundation model: it reads `cygnus_<size>_foundation.dat`, specializes it on question and answer pairs and writes `cygnus_<size>_instruct.dat`; a second run, with `--chat`, opens an interactive chat with that model.

### What the example teaches
The two stages of the usual recipe, made explicit. A foundation model completes text; an instruct model recognizes a turn, answers it, and stops. The difference is entirely in the data and the formatting, not in the architecture: both stages build the network from the same definition of the core, `cygnus_s` or `cygnus_m`, chosen by the same `--model` option.

Each conversation is split into its prompt, up to `<answer><text>`, and its response, the answer with the `</text>` that closes it. `build_supervised_finetuning_dataset()` writes one window per conversation in which only the response is scored: the prompt carries a label past the vocabulary, which the loss ignores, so that the model learns to answer and to stop, never to repeat the questions. The windows are padded after their content, which a causal model never reads back. A checkpoint left by an earlier run, in its two files `chkpt-cygnus_<size>_instruct.dat` and `chkpt-cygnus_<size>_instruct.dat_`, takes the fine-tuning on from where it stopped, which the program says; deleting them with `cygnus_<size>_instruct.dat` starts again from the foundation.

### Useful reminders
The chat reads the whole recent dialogue again at each turn in the prefill mode, which starts every state of the network from zero: the keys and values of the attention, the states of the delta networks and of their short convolutions, and the last tokens of the memory of the n-grams. Each new token then goes alone in the incremental mode.

The console is set to UTF-8 on entry and restored on exit. A model trained on seven writing systems will print Cyrillic or Japanese sooner or later, and a Windows console still starts in a legacy code page where every byte above 127 becomes a different character: the output is not merely ugly, it is a different text, and a reader would conclude the model is broken rather than the console.

[⬆ Back to top](#on-this-page)

---

## `slm_lora_adapter_check_ex.cpp`

### Purpose
Numerical validation of the **low-rank adaptation core**, against a double-precision reference written straight from the definition.

### What the example teaches
`low_rank_adapter` is the one piece of the fine-tuning path whose correctness cannot be read off a training run. A wrong gradient does not crash: it produces a loss curve that goes down slowly and a model that is merely disappointing. This program settles the question **before** the core is wired into the attention layer.

### Why this example matters
It is the pattern worth copying more than the code. Any component whose failure mode is "slightly worse results" deserves a test that compares it to a reference implementation, because no amount of watching the loss will ever reveal the problem.

[⬆ Back to top](#on-this-page)

---

<a id="slm_tok_predictive_compressor_excpp"></a>
## `slm_tok_predictive_compressor_ex.cpp`

### Purpose
Lossless text compression with a Transformer trained in Dlib on BPE tokens. The tokenizer and the quantized network are compiled into the program through a generated header, and the network's predictions are mixed with those of adaptive context models before a binary arithmetic coder writes them.

### What the example teaches
A language model gives a distribution over the next token, and an arithmetic coder turns that distribution into a code whose length is the model's cross-entropy on the data. Three questions decide whether this holds in practice, and the program answers each of them in code.

**How a distribution over tokens drives a coder of bits.** The vocabulary is kept in lexicographic order of the byte patterns of its tokens. The tokens sharing a prefix then form a contiguous range, each bit of the next byte splits that range in two, and the probability the network gives to a bit is the mass of one half of the range over the mass of the whole, with no approximation. A token is coded as the bits of its bytes plus, wherever the vocabulary allows both, a decision saying whether it ends at the current byte; bits that the vocabulary leaves no choice for cost nothing. Context models over the bytes already coded predict the same decisions, and the two sources are mixed decision by decision.

**How the decoder reproduces every probability of the encoder.** Decoding goes wrong at the first probability that differs by one bit. Training runs wherever Dlib runs, a graphics card included, and only the weights cross over. Coding runs in an inference engine of the program, on one processor thread, with sums taken in an order fixed by the shapes alone, exponentials, logarithms and rotations computed by its own routines from basic IEEE operations, and multiplications fused with additions only where the source calls for it. A position gets the same probabilities whether it is coded alone or beside fifteen other streams, and on a processor with or without AVX2.

**What belongs in the archive.** The merge table and the weights are static data, compiled into the program. The archive holds the coded text, its CRC-32 and the checksum of the data it was coded with, and a build holding another tokenizer or network refuses to decode it.

### Main technical choices
- **Tokenizer.** `bpe_tokenizer` in `space_prefixed` mode by default, where the space before a word opens the word's segment, so that ` the` is learned as one token. On encyclopaedic text this gives about 40% more bytes per token than splitting segments on whitespace. Training counts pair frequencies incrementally over distinct segments and builds an 8,192-entry vocabulary from a gigabyte in a few minutes. Two options change what the merges are learned on:
  - `--segmentation classes` selects `character_classes`, which also cuts a segment where letters, digits and other bytes meet. A word keeps the same tokens next to brackets, quotes or markup, at the cost of more tokens for markup, numbers and character entities.
  - `--fold-capitals` makes the tokenizer work on a reversible form of the text in which each ASCII capital becomes a marker byte followed by its lower-case letter, and a run of capitals one marker followed by the run in lower case. The marker of a capitalized word is written before the space that precedes it, so that ` The` and ` the` share the token ` the`. The program folds the text before tokenizing it and unfolds what it decodes, and the archive checks the CRC-32 of the original.

  With 8,192 entries learned on a gigabyte of encyclopaedic text, and words of three letters or more counted on its first hundred megabytes:

  | Form | Bytes per token | Tokens per word starting in lower case | Tokens per word starting with a capital |
  |---|---|---|---|
  | spaces | 3.49 | 1.53 | 2.41 |
  | spaces, folded capitals | 3.50 | 1.49 | 2.20, plus the marker |
  | classes | 2.99 | 1.43 | 2.14 |
  | classes, folded capitals | 2.94 | 1.38 | 1.86, plus the marker |

  Under `classes` the marker forms a token with the punctuation before it about half the time; under `spaces` it joins the run before the space, word included. Trained alike for 4,000 steps on 16 MB of encyclopaedic text, a network of two blocks of width 128 codes that text in 1.8 % fewer bytes with classes and folded capitals than with spaces, context models included, and 2.9 % fewer with the network alone, for 15 % more tokens per byte. Which form compresses best at full scale depends on the network trained on it, and each takes a training from scratch. On the whole gigabyte, its pages in the order the codec gives them, the 8,192 entries of classes with folded capitals give 340 million tokens: 102 entries never occur, the special tokens and bytes the text never holds, and 7,910 occur a thousand times or more. Cut to its first 4,096 entries, which a training stopped halfway would have learned, the tokenizer gives 9 % more tokens per byte; four blocks of width 128 with a shared table, trained alike for 3,600 steps on 100 MB, coded 4 MB of validation text in 2.6 % more bytes with it, context models included, for compiled-in data 29 % smaller.
- **Network.** Declared in the program as `tok_compressor_config<8192, 8, 4, 2, 256>`, a configuration in the namespace of Dlib written in the manner of its transformer configurations: eight pre-norm blocks of width 256, each the fused grouped-query attention of Dlib with four query heads over two key-value heads and rotary positions, then a SwiGLU of 8/3 of the width; a final RMS normalisation and a linear head scored at every position. The input reads its vectors from the head through `tied_embeddings`, a layer the program adds to Dlib: the vector of a token is its column of the head's weights times a learned scale, and the head's gradient receives the gradient of the inputs before the solver moves the shared weights. The network holds 7.9 million parameters, 2.1 million of which form the shared table; a table of its own would add 2.1 million. Trained from scratch alike on 100 MB of encyclopaedic text, four blocks of width 128 coded 4 MB of validation text in 3.6 % fewer bytes with the shared table than with two tables, network alone, and in 1.8 % fewer with the context models, for 36 % less compiled-in data. Adaptive computation time, the hierarchical recurrence and the mixture of experts that Dlib offers repeat blocks or multiply weights, which the time the decoder takes per token and the size it carries leave out. The sizes are macros (`SLM_EMBEDDING_DIM`, `SLM_NUM_LAYERS`, `SLM_NUM_HEADS`, `SLM_NUM_KV_HEADS`, `SLM_WINDOW`), and the engine reads the shape from the compiled-in data, so that a header written with other sizes still codes and decodes. The engine also reads the networks of the earlier versions, whose input has a table of its own.
- **Training.** AdamW (0.9, 0.98, weight decay 0.01) on every parameter, a linear warmup then a cosine decay to a tenth of the peak rate unless `--min-rate` says otherwise, windows drawn at random from the tokenized corpus, and a synchronization file every ten minutes. `--slice` reads the corpus in consecutive slices of that many megabytes, one at a time, each for an equal share of the steps: only the tokens of the current slice are held, and a resumed run reads the slice its step falls in. Each progress line gives the mean loss of the steps since the previous line, in nats per token and in bits per byte of the corpus. At the end, the program saves the network followed by its tokenizer, runs the last window of the corpus through the trained network and through the compiled form of its exported weights, prints both cross-entropies, and writes the header.
- **Quantization.** Symmetric, one scale per output channel, per token for the head and its table, the clipping point of each channel chosen among eight fractions of its largest magnitude as the one of least squared error, 4 to 8 bits per weight (`--bits`). The header holds the result coded by a small context model of the program, which the decompressor needs anyway.
- **Context models.** 107 contexts: orders one to thirty-two, sparse contexts, the last letters and the last bytes other than spaces, the classes of the last bytes, the current word with the previous ones in 26 combinations, the word that followed the previous words the last time, the line above with the opening of the line and the column, the state of the links, templates, tables, quotes and entities of the wiki text, numbers, the bytes that followed the last bytes the previous times, the previous tokens with the bytes of the current one and the network's most likely token, the bytes the matches predict, and the current page. Each context keeps a bit history per decision: a one-byte state, drawn from 205 states that count the zeros and ones seen and discount old counts, held with the other states of the same nibble in a slot of 16 bytes behind a check byte, four slots to a 64-byte line, and for the token ends in a table of its own, each state behind a check byte. A map learned per context, per kind of decision and per bucket of the network's prediction turns a state into what it adds to the centre of the bucket, nothing for a state that has seen nothing. The contexts enter eight mixers, two inputs each. Three match models give the bit of the byte that followed the most recent repeat of the last 6, 12 and 24 bytes across every stream, and the network enters raw and through four maps that recalibrate it. The eight mixers select their weights by the kind of decision with the network's confidence, by the previous byte, by the match, by the number of contexts already seen, by what the network's most likely token costs, by the class of the last byte and the kind of line, by the length of the current word inside or outside links, and by what the network has paid for the current token so far; a final mixer combines them, and four adaptive probability maps refine the result. The mixers weigh 16-bit inputs with 16-bit weights in AVX2 vectors, whose sums and updates are exact, so that the portable code gives the same archives. On the first 100 MB of encyclopaedic text, with an earlier network of eight blocks and 16 streams, the network alone codes 14,528,625 bytes and the 107 contexts with tables of 2^21 code 14,144,660 bytes, 2.6 % fewer; the twenty contexts of the previous version, with tables of 2^23 and as much memory, coded 14,273,554. Ninety-three further contexts measured on the same text, among them classes of tokens drawn from the head of the network, coded no fewer bytes with the same tables and more with the same memory, and were left out. On the first 300 MB, its pages grouped by category, the same network alone codes 42,883,125 bytes and the 107 contexts with tables of 2^23 code 41,023,203 bytes, 4.3 % fewer, from 3.0 % fewer on its first twelfth to 5.1 % on its last; they take 28 µs per byte of folded text on one core of a 2.1 GHz Xeon, besides the time of the network. The tables of the largest contexts take 2^`--tables` units of four bytes, from the input size up to 2^24 unless given, one unit for 32 to 64 bytes of text; at 2^24, the default for 1 GB of text, they hold 4.1 GB, beside which coding keeps the bytes coded so far and the tokens of the input as 16-bit ids.
- **Learning while coding.** Each stream has an output bias per token, added to the network's logits and moved after every token by a step of gradient descent on the coding cost, so that the distribution follows the tokens the stream's own text uses. The decoder takes the same steps after the same tokens. On encyclopaedic text this codes about one percent fewer bits than the network alone.
- **Streams.** A long input is cut at line boundaries into up to 255 streams, 16 by default, which the engine advances together so that each step multiplies the weights by several rows at once. The context models are shared by all streams, and the match models search all of them.
- **Page order.** A dump of wiki pages in XML, whose pages carry numbers that increase through the file, is coded with its pages grouped by their first category, then by title, each page followed by the redirects to it. The decoder sorts the decoded pages by number, which restores the input with no record of the order in the archive; the compressor checks that inverse before coding. The text before the first page and an incomplete last page stay in place. On the first 100 MB of encyclopaedic text, with the network of eight blocks and the default context models, the pages grouped by category code in 0.11 % fewer bytes than in their own order; with the twenty context models of the previous version and no network, they coded in 0.9 % fewer bytes, and those sorted by title alone in 0.5 % fewer. `--keep-order` codes the pages in the order of the input.
- **Inference engine.** Integer matrix products: the inputs of a product are rounded to signed bytes with one scale per row, multiplied by the quantized weights of the header, and summed exactly in 32 bits before the two scales bring the result back to floating point; the rounding of the inputs costs about 0.1 % of the archive. An integer sum does not depend on its order, so the kernels for AVX-512 VNNI, AVX-VNNI and AVX2 and the portable code write the same archives. In AVX2, the products of bytes are summed by pairs into 16 bits, which stays exact for weights of at most 63 in magnitude, those of 7 bits or fewer; weights of 8 bits are multiplied as 16-bit integers. Attention, normalisations, the softmax and the gates run in floating point, with AVX2 kernels that apply the operations of the scalar code element by element, fused only where the scalar code calls `std::fma`, and per-stream key-value rings in which keys are kept rotated relative to a base that moves forward by a window every window steps; the two query heads of a key-value head read its keys and its values in one pass. The program chooses its kernels when it starts from the extensions `dlib::get_cpu_features()` reports, whatever the options of its build, and names them in the report of `--compress`; `DLIB_DISABLE_CPU_FEATURES=avx512_vnni,avx_vnni` runs it through the AVX2 kernels and `DLIB_DISABLE_CPU_FEATURES=avx2` through the portable code. On one core of a 2.1 GHz Xeon, with the default context models and network, 16 MB cut into 16 streams code at 2,950 tokens per second with the AVX-512 VNNI kernels and at 2,550 with the AVX2 kernels alone, for the same archive.
- **Reduced builds.** Two macros compile the same source without the network definition and the training. `SLM_CODEC_ONLY` set to 1 keeps compression and decompression, the program to hand over when one executable does both; `SLM_DECOMPRESSOR_ONLY` set to 1 keeps decompression alone, the program to hand over with an archive. Both keep the options of the full program and use only header-only parts of Dlib, `bpe_tokenizer`, `crc32` and `command_line_parser`, so that one compiler command builds each of them, at about 385 KB and 320 KB of code plus the compiled-in data. Every build of the source writes and reads the same archives.

### Workflow
```bash
# A reference corpus, downloaded, checked against its published MD5 and unpacked
python3 slm_tools/fetch_text_benchmark.py --out-dir corpus --name enwik8

# From a build directory under dlib/examples/; each step writing the header is followed by a rebuild
./slm_tok_predictive_compressor_ex --build-tokenizer --input corpus/enwik8 --header ../slm_tok_predictive_compressor_ex.h
./slm_tok_predictive_compressor_ex --train --input corpus/enwik8 --header ../slm_tok_predictive_compressor_ex.h

# The other forms of the tokenizer, each followed by a training from scratch
./slm_tok_predictive_compressor_ex --build-tokenizer --segmentation classes --fold-capitals --input corpus/enwik8 \
    --header ../slm_tok_predictive_compressor_ex.h

./slm_tok_predictive_compressor_ex --compress --input data.txt
./slm_tok_predictive_compressor_ex --decompress --input data.txt.dlc --output data.txt.out

# The decompressor alone, compiled from the same source and the same header, with the same options
g++ -std=c++14 -O3 -s -DSLM_DECOMPRESSOR_ONLY=1 -I../.. ../slm_tok_predictive_compressor_ex.cpp -o slm_tok_decompressor
./slm_tok_decompressor --input data.txt.dlc --output data.txt.out
```

### Measured on enwik9
The program compressed and decompressed enwik9, the gigabyte of English Wikipedia text in XML that the Large Text Compression Benchmark uses, with the header of the repository and the default options, on one core of an Intel Core Ultra 9 275HX and with the AVX-VNNI kernels it chose for that processor.

| Measure | Value |
|---|---|
| Archive | 117,169,624 bytes, 0.937 bits per byte |
| Decompressor (`SLM_DECOMPRESSOR_ONLY`), compiled-in data included | 7,063,888 bytes |
| Archive and decompressor | 124,233,512 bytes |
| Program that compresses and decompresses (`SLM_CODEC_ONLY`) | 7,129,424 bytes |
| Compiled-in data, tokenizer and network | 6,742,715 bytes |
| Compression | 24 h 48 min, 5.97 GiB of memory at most |
| Decompression | 25 h 12 min, 5.09 GiB of memory at most |

The decompressed file is identical to the input, byte for byte. The previous version of the engine, without the AVX2 kernels of the softmax, the gates and the normalisations and without the pass that serves two query heads at once, wrote the same archive in 30 h 18 min on the same processor.

### Useful reminders
- The repository provides a header with a tokenizer and a network quantized to 6 bits and trained on encyclopaedic text, so that a fresh build compresses at once; its second line gives the form of the tokenizer and the shape of the network. That network, eight blocks of width 256 trained by an earlier version, has an input table of its own. Trained for 16,000 steps of 16 windows through the ten slices of a gigabyte of encyclopaedic text, starting from its blocks and its head, the network with the shared table coded 4.3 % and 4.6 % more bytes than it on two samples of 2 MB, network alone, for 22 % less compiled-in data; the shared form has yet to be trained as long as its predecessor was. `--train` and `--embed` write the tokenizer and the new network together; `--build-tokenizer` writes a header without a network, since a network belongs to the tokenizer it was trained with.
- For the same reason, `slm_tok_predictive_compressor.dat` holds the network followed by its tokenizer, and the checkpoint of a run has its tokenizer in `chkpt-slm_tok_predictive_compressor.dat.tokenizer`. `--train` and `--embed` stop at once on a saved network or a checkpoint whose tokenizer differs from the compiled-in one, and name the files to delete before a training from scratch. A network saved by an earlier version, without its tokenizer, is taken with a warning.
- The archive is coded with the network trained beforehand, so its cost on a text the network was trained on is what the training paid for. The longer the training on the corpus to code, the lower the cost, until the capacity of the network is used. Trained on 64 MB of encyclopaedic text, a network of two blocks of width 96 lowered the archive of that text by 2.0 %, 2.0 %, 1.7 % and 1.2 % at each doubling of the passes over it, from half a pass to eight, and its compiled-in data by 2 to 6 %; four blocks lowered the archive by a further 2.9 % at one pass and 3.1 % at two, for 12 % and 11 % more compiled-in data.
- What a decoder needs is the archive and an executable that decodes it, whose size includes the compiled-in data; `--compress` prints the size of the archive and that of the data. The reduced builds carry the same data for the cost of their own code.
- `--bits` trades the size of the compiled-in weights against the cost of the archive. Every bit removed from the weights costs some prediction quality, measured by the check printed at the end of `--train`. With the network of the shared form trained through the slices of a gigabyte, 5 bits instead of 6 cost 1.3 % of the archive of two samples of 2 MB for 18 % less compiled-in data, and 4 bits 7.9 % for 34 % less; at the scale of a gigabyte, 6 bits keep the smallest total.
- Training is interrupted cleanly with Ctrl+C, which brings the synchronization file up to date, saves the network and writes the header from it; restarting the same command resumes from the synchronization file, and a restart with another `--steps` or `--min-rate` continues from the step reached on the schedule these options give. Without that file, a saved `slm_tok_predictive_compressor.dat` is taken as the starting point of a new schedule; without either, training starts from scratch.
- An archive depends on the code that wrote it as much as on the compiled-in data: a change in the context models or in the engine changes the code, so an archive is decoded by a build of the same source. The archives of the earlier format, `DLC3`, came from other context models, and the program refuses them with a message saying so. Builds with other compiler options give the same archives, provided that a GCC build enabling FMA for the whole program (`-march=native`, `-mfma`, 64-bit ARM) also passes `-ffp-contract=off`.

### Why this example matters
It turns the next-token objective trained throughout this repository into a measurable quantity, bits per byte of a lossless code, and shows the pattern needed whenever a trained network has to give identical results on two machines: train anywhere, ship the weights as data, and run inference in arithmetic whose every operation is fixed.

[⬆ Back to top](#on-this-page)

---

<a id="slm_document_anonymizer_excpp"></a>
## `slm_document_anonymizer_ex.cpp`

### Purpose
Protect the personal data of documents before they leave the organisation that owns them, or before they are sent to a language model, and restore them afterwards: Word, Excel, PowerPoint, PDF and every kind of text file, in French, English, Italian, Spanish and German.

### What the example teaches
**A tag can carry its value.** Each personal value is replaced by a tag such as `[[PERSON:Xoydoeh Nuggwdfsorn#EKR]]`, whose body is the value encrypted with format-preserving encryption (FF1 over AES-256) and whose last characters authenticate it. No correspondence table is written: the key alone restores a protected document, or any text derived from it, such as the summary a language model wrote. The codes are chosen per type so that protected data stays usable: the same name gets the same code everywhere, a protected IBAN still passes its checksum, every date moves into the past by the same secret number of weeks, and a month with its year or a year that dates a fact by whole months or years, so that no date left in clear tells how far the others moved.

**Four channels find the data.** Validated scanners find what has a structure and a check digit (e-mails, phones, IBAN, cards, social security and foreign national numbers, IMEI, VIN, UUID, GPS coordinates) and the dates, written whole or without their day (`mars 2022`, `03/2022`, `en 2019`, the years of a CV line). Linguistic rules read civilities, field labels in their usual spellings (`Nom :`, `first_name`, `firstName`, `LastName`, `zipcode`, as the header of a table or the key of a record), legal forms, the names of companies and public bodies, nicknames announced by their cue ("dit « Jojo »", "a.k.a."), the streets and postal codes of other countries in their own layout ("ul. Długa 5", "Kossuth Lajos utca 16", "00-238 Warszawa", "Tel Aviv 6688116"), and lexicons of given names from every region of the world, nicknames and stage names included, of about two thousand organisations of all countries known by their own name, of nationalities and of places. Regular expressions and term lists add what is specific to an organisation: the terms of `--terms` (one `TYPE<tab>term` per line, `TYPE<tab>term<tab>case` to match their case and accents) are replaced before any other reading of the text, as whole words, and a value read over one of them keeps its parts outside it. Two learned recognizers find, from the context in which they appear, the names, places, addresses and organisations the rules miss.

**The model answers with spans of its input.** `pii_span_model` is an encoder that gives each byte of its input a BIO class, and a constrained Viterbi pass turns the classes into spans. Every span it returns is a substring of its input with exact offsets, so the answer to "is there personal data here, where, and what is it" always points into the text.

### Quick start
Protecting a Word file and restoring it, with the recognizers compiled into the program:

```bash
./slm_document_anonymizer_ex keygen --key demo.key
./slm_document_anonymizer_ex scan contract.docx                       # lists what was found, writes nothing
./slm_document_anonymizer_ex anonymize --key demo.key --report contract.docx
                                                                      # writes contract.anon.docx and its JSON report
./slm_document_anonymizer_ex restore --key demo.key contract.anon.docx
                                                                      # writes contract.restored.docx
./slm_document_anonymizer_ex text < prompt.txt > protected.txt        # the same on text, for a language model
./slm_document_anonymizer_ex text --restore < answer.txt
```

Using models of your own, then training and evaluating them on the synthetic data:

```bash
./slm_document_anonymizer_ex anonymize --model pii_span.dat contract.docx
./slm_document_anonymizer_ex anonymize --tagger pii_tagger.dat --model pii_span.dat contract.docx
python3 slm_tools/build_pii_dataset.py --out-dir pii-data --train 100000
./slm_document_anonymizer_ex train-tagger pii-data/train.tsv --dev pii-data/dev.tsv --examples 70000 --out pii_tagger.dat
./slm_document_anonymizer_ex tune-tagger pii-data/train.tsv --dev pii-data/dev.tsv --trials 20 --cache 5 --log trials.tsv
                                                                      # searches the C and the entity loss of the tagger
./slm_document_anonymizer_ex train-model pii-data/train.tsv --dev pii-data/dev.tsv --init embedded --lr 0.0005 \
    --steps 10000 --out pii_span.dat
./slm_document_anonymizer_ex evaluate pii-data/test.tsv --tagger pii_tagger.dat --model pii_span.dat
./slm_document_anonymizer_ex embed --tagger pii_tagger.dat --model pii_span.dat --out slm_document_anonymizer_ex.h
```

Building the protection commands alone, with the compiled recognizers, for the people who only protect and restore documents:

```bash
g++ -std=c++14 -O2 -DNDEBUG -DDLIB_NO_GUI_SUPPORT -DANONYMIZER_ESSENTIALS_ONLY=1 -I.. slm_document_anonymizer_ex.cpp \
    ../dlib/all/source.cpp -lpthread -o slm_document_anonymizer
x86_64-w64-mingw32-g++-posix -std=c++14 -O2 -DNDEBUG -DDLIB_NO_GUI_SUPPORT -DANONYMIZER_ESSENTIALS_ONLY=1 -I.. \
    slm_document_anonymizer_ex.cpp ../dlib/all/source.cpp -static -lws2_32 -lwinmm -o slm_document_anonymizer.exe
```

### Main technical choices
- **Byte input.** The span model reads UTF-8 bytes: no tokenizer to train, no unknown word, and OCR accidents such as `JeanDupont` or `rn` read as `m` are just other byte sequences. Offsets come out exact, and span limits move to word limits after decoding, so that no end of a word stays readable.
- **Bidirectional attention.** The fused `gqa_attention_` layer runs with its causal mask switched off, since whether `Rose` is a person depends on the words that follow as much as on those before.
- **No padding.** Training windows are cut from the examples laid end to end, at lengths drawn from 32 to 256 bytes (32 to 128 for the tiny model), so attention never sees a padded position and the model reads a table cell as well as a paragraph. Long texts are read through overlapping windows; each byte keeps the prediction of the window where it is most central.
- **A classical learner beside the Transformer.** `pii_sequence_tagger` is `dlib::sequence_labeler` trained as a structural SVM over hashed lexical, shape and context features, and trains in minutes. When both models are loaded, the detector combines their spans (`attach_pii_recognizers()` of `dlib/privacy/pii_recognizers.h`): where two spans overlap, the one that counts more is kept, a span counting its confidence and a tenth more when the leading recognizer reads it. A span of the leading recognizer needs `--min-confidence` (0.5), a span of the other one `--second-min-confidence` (0.9), or only the first for a name part that completes a name already kept, so that the given name and the family name of a person are replaced together. `--threshold` raises both for every span but the secrets, which keep theirs: where one recognizer reads a value below it and the other above, the reading above is kept, and the values of the rules keep their own confidence. The recognizer that scores higher alone leads: the tagger beside the tiny span model, the span model when it is the small one; `--leading tagger` or `--leading model` sets either, to measure both orders after a new training. On secrets the span model leads in both cases, since it reads bytes where the tagger reads words, and its secrets are kept before every other span. A town that the leading tagger reads with less than 0.9 is kept only where the span model reads a town or a postal code too, even weakly: context alone tells a town from the capitalized word of a heading.
- **Fine labels, coarse replacement.** The models learn `GIVEN_NAME`, `FAMILY_NAME`, `USERNAME`, `STREET_ADDRESS`, `POSTAL_CODE`, `CITY`, `ORGANIZATION` and `SECRET`; the detector merges a given name and a family name side by side into one `PERSON`, a postal code and its city into one `LOCATION`, and replaces them as the rules would.
- **Secrets beside personal data.** A password, a PIN, the key of a programming interface, an access token or a private key is no personal data, and a document, a log or a prompt must not carry it outside its organisation any more than a name: the type `SECRET` covers them. No single reader finds them all, so each channel takes what it reads best. The form tells the secrets that are issued in a format (`secret_formats.h`): the lines of a private key between its opening and closing lines, the tokens that a prefix of their issuer opens, JSON Web Tokens, the hashes of passwords, the password of a connection string. The key tells the values of settings, environments, JSON and YAML documents, queries, headers, command options and XML elements (`DB_PASSWORD=...`, `"client_secret": "..."`, `--password ...`), read through the words of its name (`secret_key_strength()`), so that `password_policy`, `max_tokens` and `public_key` announce nothing. Labels and cues in the five languages tell the secrets of forms, tables and sentences (`Mot de passe :`, `Ihr Passwort lautet ...`, `Code PIN 4821`). A placeholder is never a secret (`********`, `<password>`, `${DB_PASSWORD}`, `getpass.getpass()`, the path of a key file). What is established once is found again wherever the document writes it. The password a text gives without any of these (`voici les accès : jdupont / Tournesol2024!`) is left to the two models: the tagger reads the statistics of the whole value each token belongs to (length, kinds of characters, entropy of its bytes, the key joined to it, the cue before it), and the span model reads its bytes. A value that a model reads as a secret leaves the quotes or brackets taken with it, and is left when it is plainly something else: the login at a machine of a command (`ssh root@srv-01`), the body of a public key, the short name of a commit, the host of a log line, the reference of an object as programs print it (`Object@1b6d3586`, the marker of a picture in a document protected before), the name of a file, a code of capitals joined by underscores (`REQ_SEC_B2`), the value of a key that names no secret (`host=`, `checksum:`, `client_id=`), a program or an algorithm written with its number (`Debian12`, `TLS_AES_128_GCM_SHA256`). The name of a secret before its value is a label, whatever a model reads there (`Jeton :`). The code that replaces a secret is the encryption of the value padded to a multiple of 16 bytes: it tells neither the length of the secret nor the kinds of its characters.
- **Learned spans judged as a whole.** The pieces a recognizer cuts inside a word or a name (`E` and `sch-sur-Alzette`, `Inès`, `de` and `Brunet`) are merged before anything is judged. A span that names nothing is then dropped: a greeting or a field label alone, function words alone, a common word in lower case, a common word that opens a slide, a cell, a comment or a sentence, capitalized by its place only (`Recette`, `Doublon possible`, `Médecin-conseil`), a capitalized word joined to lower case words (`Le projet`), a number before a unit or before common words, read as an address (`à 14 h`, `212 doublons`), a login inside a file name, a country read as a place (`Cameroun` on the line after `Douala`), a state between a town and its postal code (`NSW` in `Sydney NSW 2010`), a term of a medical record or of a table heading (`Créatinine`, `LDL-cholestérol`, `Niveau`). A name or a place ends with its last word, the part after an apostrophe included (`Le Floc'h`, `Penmarc'h`); a person takes the particle written before it in its case (`LE FLOC'H Yann`) and stays a person when a civility, a name label or the header of its column announces it, whatever type a recognizer gives it; a first name joins the family name that follows it (`Yann` and `Le Floc'h`), even when a recognizer reads it as a place or an organisation (`Nolwenn Le Floc'h`). A name that a recognizer read, a part of which another value takes, keeps its other words replaced when they may be parts of a name: the given name of `cn: Ilario Venturi` stays replaced where `Venturi` is a town elsewhere in the document, and a common word left alone stays readable.
- **Organisations rebuilt to their limits.** A recognizer often returns an organisation in pieces, or stops before its legal form. The detector joins the pieces that a connector, an ampersand or a hyphen links (`Merrow Oil and Gas Plc`, `Le Moigne & Sons plc`), carries a name on to the legal form, the trade word or the partner form that follows it in the spellings of about forty countries (`Kerexa SARL AU`, `Xanium Insaat Ltd. Sti.`, `Foxglove A/S`, `Haugen Konsult`), reads a short form such as `AS` or `Oy` as a legal form only when it is written as one, turns into an organisation a person or a place that such a word follows, and stops a name at a line written in capitals or at a common word that opens it. The names of public bodies and of the organisations known by their own name take precedence over a learned span that cuts across them, written with a conjunction for their ampersand as well (`Marks and Spencer`); two organisations that the rules read on both sides of a conjunction stay two values when a recognizer joins them (`Siemens Energy and Veolia Water`), unless partners or a legal form close the whole name (`Gestoría Navarro y Asociados S.L.`, `Hermanos Martinez y Merino SL`). A capitalized word that a conjunction joins to a person found with a confidence of 0.8 at least is another person (`Martin and Dupont`), and the word completes the name of such an organisation (`Clifford & Chance`, `Oficina de Asilo y Refugio`, `Porcu e Lo Cascio S.a.s.`), unless the pair ends a list after a comma or the word is a common word, a role, a month, a holiday, a region, a partner word, a part of a compound or written in capitals beside a name that is not.
- **Business documents.** Proposals, tender answers, audit reports and slides fill their headings, cells and bullets with capitalized words that name nobody: a value made of generic words only (`Le Consortium`, `Architecte junior`, `Politique de sauvegarde`, the letters `A, R` and `C I` of a RACI matrix, `REQ_SEC_B2`, `allée du SIEM`, `Google Chrome`) stays readable whatever reads it, and such words are never learned for the rest of the document; the common words, roles, technical acronyms, products and the vocabulary of these documents are listed in the five languages (`business_words()`, `acronym_words()`, `product_names()` of `pii_lexicons.h`). A given name, a civility or a label of names keeps a person, a head noun followed by its complement keeps an organisation (`ministère de la Pêche`), and so does the country, the region or the town that a name opened by a capital serves (`Électricité de France`, `Opéra de Paris`, not `Plan de relance de la France`), an organisation opened by generic words starts at its head noun, and the acronym an organisation defines between parentheses after its name is found again wherever it is written in capitals (`ministère de la Pêche et des Eaux intérieures (MPEI)`, then `le MPEI`), unless the user allows it. The identifiers of the public catalogues of vulnerabilities (`CVE-2014-0160`) stay readable. The span model also passes the names it reads below the confidence of a value, as weak evidence: a capitalized word that a conjunction joins to a person found with 0.5 at least is another person when the model reads it as a name, however weakly (`Martin and Dupont`).
- **Technical documents.** Security bulletins, architecture files, inventories and the reports of scans and code analyses name programs, versions, ports and hosts more than people. The dotted numbers of a version are no date after a product, a word of versions, a word of comparison, a sign, another version or the cell of a product (`Tomcat 6.1.24`, `versions publiées 6.1.25`, `< 5.4.18`, `6.1.24, 6.2.19 et 6.3.11`, `| Tomcat | 7.1.24 | 7.1.26 |`, `Django;4.2.17`), glued to the name of a package (`requests:2.31.19`), on the line of a port scan (`22/tcp open ssh OpenSSH 8.9.13`), after a name written as programs are when their day or month has one digit (`GitLab 9.4.12`, `urllib3 1.26.18`), and whenever they are a date in the other order of day and month only (`7.25.31`); so are the value of a field that a word of versions or a product names (`version: 4.7.20`, `"version": "4.7.20"`), the numbers that a comparison places after its articles (`anteriores a la 6.1.25`, `precedenti alla 10.1.33`) or a preposition after a word of versions (`versions before 5.8.29`, `Versionen vor 5.8.29`), and the cells of a column that a word of versions heads (`Product;Installed version;Fixed version` over its rows); the same numbers stay readable alone in a cell of the same document, while a preposition of dates or the word that dates a document keeps a date (`Fassung vom 01.02.24`); the servers, runtimes, databases, libraries and scanners of these documents are listed as products, and the maker written before its product names nothing either (`Google` in `autour de Google Chrome`). A port after its protocol (`LDAPS 636`), a code of one or two capitals and digits (`W8`, `H12`), a word repeated with numbers (`Échelon 3 Échelon 2 Échelon 1`), the scheme of a package identifier (`pkg:`), the entry of a public catalogue of vulnerabilities or of a public series of security advisories after a noun of references (`Reference: CVE-2014-0160`, `Avis CERTFR-2024-AVI-0123`), a piece of a host name or of a reference (`kel` in `kel-billing-api`, `FILE-SRV-12`) and the words of their tables and headings stay readable, and a department of generic words joined by `pour` to the organisation it serves leaves that organisation alone (`Direction Juridique et Technique pour Électricité de France`), the public bodies staying whole. The host names and the web sites written on the domain of an e-mail address of the document are web addresses (`intranet.acme-conseil.fr` after `j.martin@acme-conseil.fr`), since the organisation is replaced, the webmail services left out, and an organisation named after its descriptor (`la société Novexa`) is found alone in the rest of the document. A program, an algorithm, a protocol or a technique written with its number is neither a secret nor a name, whatever a recognizer reads there: a product of the lexicon before the digits of its version (`Debian12`, `Python3`), an algorithm, an encoding or a suite of algorithms (`SHA256`, `Base64`, `TLS_AES_128_GCM_SHA256`), a name known with a digit inside (`Web2py`, `x86_64`), a technique of a public matrix (`T1566`); the same characters after the label of a secret, or among other signs, stay a secret (`Mot de passe : Debian12`, `Debian12!`). The ligatures of the fonts of a PDF (`ﬁ`, `ﬀ`) are read as their letters, so that the words and the names that hold one stay whole.
- **Synthetic data, held-out values.** `slm_tools/build_pii_dataset.py` writes the training sets from templates and lexicons, and reserves part of every lexicon for a `test_unseen` split, which scores the detection of names, streets, cities and organisations absent from training. The texts span about forty document genres, from forms, letters and contracts to booking confirmations, incident tickets, shipping labels, utility bills, social media posts and CVs, and a share of their places and organisations lies in one of about fifty other countries, written the way that country writes them ("ul. Długa 5, 00-238 Warszawa", "Toronto, ON M5H 2N2"). The recognizers were trained in three steps: a first training, with a tagger whose solver stops at the 400 iterations of its default limit and a tiny span model of 180000 steps, a complementary one, which trains the tagger again until its solver stops by itself and the span model for 280000 more steps, then an extended one, which gives the span model three cycles of 140000 more steps over the whole training set, each read in another order. With the recognizers of the third step, which the header compiles, the rules and the recognizers reach, on test sets written by the generator in the five languages and held out from training, an F1 of 0.959 over every category, 0.945 under heavy OCR noise and 0.965 when every place, organisation, phone number and IBAN belongs to another country; organisations, the hardest of the categories the recognizers learn, reach 0.917 on the main test set and 0.940 on the one abroad, and dates, whole or without their day, 0.993; alone, on the fine labels of the main test set, the tagger reaches 0.970 and the tiny span model 0.928, and on a held-out set of settings, logs, messages and tables that carry secrets, kept outside the repository, secrets reach a precision of 0.999 and a recall of 0.981. The first step gave 0.946, 0.927 and 0.951 on the same three sets, 0.934 for the tagger alone and 0.884 for the span model alone: inside the detector, the second step raises the F1 of the categories the recognizers learn by 0.018 on average over eleven held-out sets, none of them losing, with 100 false positives instead of 126 on 2000 texts without personal data, and the third step, measured with the same program, by 0.0020 more, with 91 false positives, the span model alone going from 0.908 to 0.928 on the main test set. The small span model, trained as in the first step and left out of the compiled header, reaches 0.977 alone on the main test set, for three to five times the detection time on a processor.

- **PDF pages kept.** A PDF is written again from what was read, never edited in place: every text operator of its pages, forms and field appearances is replaced, at the same place, by the same text drawn with the standard font of its style (Helvetica, Times or Courier, bold or italic), each run condensed or expanded to its width, so that tables, vector graphics, colors and the order of painting stay as they were. A tag is drawn over the value it replaces and takes room from the rest of its line when it is longer; pictures become gray boxes, and the original fonts, annotations, bookmarks, metadata, attachments, alternate texts and earlier revisions are left out. Restoration draws each value back where its tag was. `--pdf-text-only` rebuilds the PDF as text only, without its graphics. A restoration made without the original removes the texts that an image describer wrote in the place of pictures, which it cannot give back, when a finder tells where they are (`document_anonymizer::set_picture_text_finder()`): from the runs of a Word document, with the gray text box of a slide, from over the gray box of a PDF page.

### Useful reminders
- `detect` reads a text on standard input and prints `found: yes` or `found: no`, then one line per span with its byte offsets, its type, its confidence and its value; with recognizers loaded, it also prints what each of them finds on its own, with fine labels.
- `evaluate` scores the rules alone, each recognizer alone and the whole detector on the same test set, at the level of the fine labels and at the level at which values are replaced.
- `embed` writes `slm_document_anonymizer_ex.h`, which compiles the trained recognizers into the program: the executable then travels alone and uses them by default, `--tagger` and `--model` each replace one of them by a model file, and `train-model --init embedded` continues the training of the compiled span model on new data. The repository provides this header with trained recognizers; `embed` rewrites it after a new training.
- `train-tagger --cache 5` lets the SVM solver keep five labelings per example: the training runs about three times faster and needs about six times the memory (about 15 kB per example of 50 tokens without cache). With the default settings, more examples no longer improve the tagger beyond some 40000. `--c`, `--loss`, `--bits` and `--epsilon` set the C of the SVM, the cost of a wrong label on a token of an entity, the bits of the feature hash and the stopping tolerance of the solver. The solver also stops after `--iterations` cutting planes (400 by default), before its tolerance is met when C is large: `--verbose` prints its progress, and a larger limit lets it end by itself.
- `tune-tagger` searches these settings with `dlib::find_max_global()`, the global optimizer behind dlib's automatic trainers. Each trial trains a tagger on the same draw of examples (`--examples`, 10000 by default) and scores it on the development set, alone on its exact spans and inside the detector; the search maximizes the first score, or the second with `--objective detector`, which also depends on the confidence thresholds of the detector. `--c-range` and `--loss-range` bound the search (1 to 1000, on a logarithmic scale, and 1 to 4 by default), `--bits-range` moves the hash size too, `--trials` and `--minutes` bound its length, and `--log` appends each trial to a file from which a later search goes on. The command ends with the `train-tagger` line of the best settings found. A development set whose values the training did not see, such as the `test_unseen` split written with another `--seed`, scores what the settings generalize to. On the data of the built-in resources (10000 examples drawn from `--train 60000`, seed 1), the F1 of the tagger alone over the six test splits goes from 0.891 with the default C of 10 to 0.981 with a C of 1000 and an entity loss of 1, held-out values included (0.855 to 0.958 on `test_unseen`), and the F1 of the detector, which follows the span model, from 0.962 to 0.965 with a C of 400 and an entity loss of 4; a C of 5000 and 22 hash bits bring nothing more.
- Built with `-DANONYMIZER_ESSENTIALS_ONLY=1`, the program keeps `keygen`, `anonymize`, `restore`, `scan` and `text`, with the recognizers compiled into it, and leaves out `detect`, `train-tagger`, `tune-tagger`, `train-model`, `evaluate` and `embed`; the default, `0`, builds every command, as the CMake build of the repository does. Cross-compiled with MinGW-w64 and `-static`, it gives one Windows executable that needs no library beyond those of the system; on Windows it reads and writes standard input and output as bytes and sets the console to UTF-8 while it runs.
- `train-model --init` also continues a model trained before a label joined the list of the library: its output layer grows to the new classes (`linear_::widen_outputs()`), the classes it knew keep their weights, and it gives the spans it gave until the training teaches it the new label. A tagger holds no such weights: it is trained afresh, and the program refuses a tagger trained for other labels or for another generation of features.
- `train-model --optimizer adam-atan2` trains the span model with `dlib::adam_atan2`, whose step needs no epsilon and stays bounded; AdamW remains the default, the two reaching the same scores on this task.
- `train-model` prints every 200 steps the mean loss of those steps, and every 2000 steps the loss on the same windows of the development set with the span F1. With `--init`, it prints them before its first step too: the point the complementary training starts from.
- `train-model` reads the examples in an order drawn from `--seed`, the same at every run, and draws it again at each pass over the file. A run of fewer steps than a pass reads the start of that order only, and a later run with `--init`, on the same file with the same seed, reads the same windows again: each run of a training made of several takes its own `--seed`, or the examples of the file in another order. The seed also draws the 2000 examples of `--dev` that a run evaluates, so that the losses printed by runs of different seeds are measured on different examples.
- The output is **pseudonymized** data in the sense of the GDPR: whoever holds the key can restore it. `--irreversible` drops the key.

### Why this example matters
It puts the Transformer stack of this repository to work on a task whose result can be measured, and shows a pattern for extraction tasks whose answer must come from the input: a small encoder, byte-level input, constrained decoding, and test sets built around the errors to watch (unseen values, OCR noise, texts without personal data, whole documents, places abroad).

[⬆ Back to top](#on-this-page)

---

## `slm_tools/` Python witnesses

### Purpose
Verify the C++ paths against the implementations everyone else uses.

### What lives here
- **`slm_reference_chat.py`** and **`slm_reference_vision.py`** evaluate a GGUF model through `llama-cpp-python`, so that an import can be checked against the reference rather than against itself.
- **`slm_eval_loss.py`** measures the loss of a source model on a prepared dataset through Hugging Face weights, with the same masking, windowing and label smoothing as the C++ run. It is how a training pipeline is proven to measure what it claims.
- **`nist_corpus_prepare.py`** and **`cve_qa_prepare.py`** build knowledge-alignment and task-alignment corpora in the sentinel format the C++ side reads.
- **`slm_lora_finetune.py`** performs the same fine-tuning in PyTorch, as a comparison point for the training curve.
- **`slm_prune_distill.py`** removes blocks from a published model and distils the survivors back into shape. Which blocks go is measured rather than guessed: a few forward passes record how far each block moves what passes through it, and the ones whose output stays closest to their input are the ones to drop. The survivors keep the teacher's weights, so the run repairs what the missing blocks did rather than learning the language again. What comes out is an ordinary model of its family with fewer blocks, so the standard converter produces a container this library reads.
- **`slm_benchmark.py`** places a model against published small models on the usual tasks, each at the few-shot count under which it is normally reported — a detail that decides whether a table means anything, since five-shot and zero-shot MMLU differ by several points on the same model. The comparison figures are read from a file carrying each one's source and date, not fetched: a number quoted without its evaluation settings compares nothing.
- **`build_arc_dataset.py`** and **`build_sudoku_dataset.py`** prepare ARC-AGI and Sudoku-Extreme for the hierarchical reasoning examples, in the layout of the reference implementation as well as in the one the C++ loader reads, so that the same data can feed either codebase.
- **`build_pii_dataset.py`** writes the synthetic French, English, Italian, Spanish and German training and test sets of the personal data recognizers: templates by document genre, names drawn by origin or synthesized from about twenty naming traditions, places and organisations abroad with the address layouts, legal forms, phone numbers and IBANs of their country (`--abroad-share`), nicknames and stage names, OCR and casing noise applied to labelled fragments so that every offset stays exact, and a held-out share of every lexicon for the test of unseen values. Sentences without personal data surround a share of the examples and make examples of their own, the evaluation splits hold no text of the training set, and the five languages come in equal shares unless `--languages` and `--shares` say otherwise; `--by-language` also writes each evaluation split by language. The lexicons, templates and sentences of a resource directory (`--resources`) replace the built-in ones of the same name.
- **`fetch_text_benchmark.py`** downloads the reference corpora of the Large Text Compression Benchmark, enwik8 and enwik9, checks each against its published size and MD5, and unpacks it, so that the results of `slm_tok_predictive_compressor_ex` can be set against published ones on the same bytes.
- **`slm_bpe_corpus.py`** collects a corpus for training a tokenizer, from encyclopaedic prose, news archives, filtered web text, multilingual web text and instruction data. The last of these is the one people leave out, and it cannot be recovered afterwards: a tokenizer trained on prose alone cuts numbered lists, code blocks and tabular answers into far more tokens than it needs, and those are what a chat model produces all day. It also reduces a corpus to a much smaller one that yields **the same merge table**, since BPE merges depend on pre-token frequencies and nothing else.
- **`slm_safetensors_to_gguf.py`** converts a model published as open weights in safetensors, the format of training and fine-tuning, into GGUF containers for inference, in full precision (`f32`, `f16`, `bf16`) or quantized (`q8_0`, `q6_k`, `q5_k_m`, `q4_k_m`). It is a standalone program whose only dependency is numpy: `fetch` downloads a checkpoint from the Hugging Face hub and resumes the files already begun, `plan` prints the tensors a conversion would write from the header of the weights alone, `convert` writes one container per `--type` with `--jobs` processes, keeps in BF16 a tensor its format leaves beyond the distance `verify` accepts, and copies the license and the notices of the checkpoint beside them, `verify` sets each tensor of a container against the values its checkpoint gives it, so that a tensor written from other values or in another layout fails, `inspect` prints the metadata and the tensors of a container, `compare` sets two containers side by side, by their bytes where both store a tensor in the same format and by their values otherwise, and `selftest` checks the quantizers against their own decoders, then converts a small random model, verifies it and reads it back. It covers the `olala` family, the hybrid decoders of OVHai LLM: the containers it plans from Olala 1.0 mini 7A1B have the tensor names, the shapes, the formats and the metadata of the files of its authors, the full precision and 8-bit tensors have their bytes, and the k-quants are computed with the search of the ggml library, without the importance matrix the files of the authors use. The scales of a quantized format are numbers in half precision, which round to zero for values under about 1e-4: the latent down projections of five layers of this model (7, 8, 9, 10 and 14) hold values near 2e-5, as the other tensors of the routed experts of these layers do, whose part in the output of their block stays under 2e-18 of that of the shared expert. The 6-bit file of the authors reads these projections as zeros; a 6-bit container written here keeps them in BF16. A quantized format is a base format for the matrices; the vectors stay in single precision, and each family names the matrices that keep more bits than the base format gives. The models fine-tuned from Olala 1.0 mini that are published as weights alone, Olala-v1.0-summarise and Olala-v1.0-translate, convert the same way: their checkpoints store in BF16 the biases and the other small tensors, which a container keeps in single precision whatever the type of the checkpoint. The containers load in `slm_gguf_runtime_ex` and in Albireo.

### Why this matters
An import pipeline that nothing contradicts is a pipeline nobody has verified. These tools exist so that a number produced in C++ can be put next to a number produced elsewhere, on the same data, with the same conventions.

[⬆ Back to top](#on-this-page)

---

<a id="slm_datah-shared-data-layer"></a>
## `slm_data.h` shared data layer

### Purpose
This header is not merely a convenience include: it is a **small data access layer** embedded directly into the example suite.

### What it provides
- embedded compressed datasets
- a central `dataset_id` enumeration
- decompression utilities
- accessors returning datasets as:
  - raw text
  - segmented text
  - paired text

### Why it matters
Having a unified data layer makes the examples easier to compare because they share the same access conventions. It also removes boilerplate around dataset loading and keeps the pedagogical focus on the model pipeline itself.

### What to inspect in the code
- `dataset_id`
- `get_dataset_as_text(...)`
- `get_dataset_as_segments(...)`
- `get_dataset_as_pairs(...)`
- the embedded compression / decompression path

[⬆ Back to top](#on-this-page)

---

## Cross-cutting concepts worth noticing

### 1. Padding-aware execution
Several examples explicitly propagate padding information through `network_context`. This is important because many practical sequence pipelines require correct masking or padding semantics when batches contain variable effective lengths.

### 2. Token persistence
Multiple files save tokenized corpora to disk. This is a very practical optimization: tokenization can be expensive, and caching improves iteration speed when experimenting on model definitions or training parameters.

### 3. Exact verification mindset
A recurring pattern in the examples is not merely “generate something plausible”, but also **measure exact reconstruction fidelity**. This makes the examples particularly useful for debugging and benchmarking.

### 4. Architectural abstraction without hiding the mechanics
The repository strikes a useful balance:
- the APIs are high-level enough to simplify experimentation,
- but the examples still expose the important moving parts: tokenization, windows, padding, optimizer configuration, generation loop, and validation.

---

## Which example should I start with?

- Start with **`slm_basic_train_ex.cpp`** if you want the clearest conceptual introduction.
- Move to **`slm_advanced_train_ex.cpp`** if you want a compact practical baseline.
- Use **`slm_advanced_gqa_train_ex.cpp`** if attention efficiency matters.
- Use **`slm_transformer_configs_ex.cpp`** if you want a strong reusable application template.
- Use **`slm_cygnus_foundation_ex.cpp`** then **`slm_cygnus_instruct_ex.cpp`** if your target is a compact model trained end to end, from pre-training to instruction following.
- Use **`slm_enwiki_train_ex.cpp`** if you work with larger external corpora.
- Explore **`slm_hrm_arc_puzzle_ex.cpp`** if you are interested in structured reasoning beyond plain text, and in where adaptive computation belongs.
- Explore **`slm_predictive_compressor_ex.cpp`** or **`slm_tok_predictive_compressor_ex.cpp`** if you want to see Transformers used as generic sequence predictors outside classical NLP.
- Start with **`slm_gguf_runtime_ex.cpp`** if you already have a model and want to run it today.
- Use **`slm_gguf_import_ex.cpp`** then **`slm_lora_finetune_ex.cpp`** if you want to specialize an existing open-weight model.
- Use **`slm_vit_classify_ex.cpp`** or **`slm_vit_ssl_ex.cpp`** if your data is images rather than text.
- Use **`slm_distill_ex.cpp`** if you want to build a smaller model of your own design from a larger one.
- Read **`slm_extended_memory_ex.cpp`** if a model you want to run does not fit in your VRAM, or if you want to understand why prefetching needs a schedule rather than a heuristic.
- Use **`slm_document_anonymizer_ex.cpp`** if documents must leave your organisation without their personal data, or if you want a template for a small, grounded extraction model.
- Run **`slm_npu_offload_ex.cpp`** if your processor has an NPU or an Intel GPU, to see which operations they accelerate and what automatic routing makes of a training run.

---

## Final perspective

Taken together, these examples document a clear evolution of the library toward a **high-level yet explicit Transformer toolkit for Dlib**:

- simple enough to learn from
- modular enough to extend
- rich enough to cover modern practical needs such as compact training, GQA, architecture dispatch, instruction tuning, long-context preparation, structured generation, and non-standard predictive tasks

In that sense, this directory is not just a collection of demos: it is a **progressive design reference** for building Transformer-based applications in **C++ with Dlib**.
