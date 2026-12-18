/*!
    @file slm_cygnus_foundation_ex.cpp
    @brief Foundation pre-training of the Cygnus small language models, first stage of the chain
           foundation then instruct.

    Cygnus is the family of small language models of this library, defined in its core
    (dlib/dnn/decoder_models.h) so that this program, slm_cygnus_instruct_ex and the federated
    training of Albireo-Training build the same networks. Both sizes share one composition
    (hybrid_decoder_config):
      - three gated delta networks for one gated attention: the delta networks hold what the
        sequence wrote so far in a state of bounded size, written by the delta rule and forgotten
        through a gate, the attention layers recall any token of the window;
      - a memory of the n-grams of 2 and 3 tokens above the first layer, a hashed table whose rows
        a token reads without any product;
      - squared ReLU feed-forward sublayers for Cygnus-S, experts chosen token by token beside a
        shared expert for Cygnus-M.
    Cygnus-S (--model s) is dense and sized for processors, with windows of 256 tokens; Cygnus-M
    (--model m, the default) is sized for a graphics card, with windows of 1024 tokens. Both read
    the same tokenizer of 24,576 tokens.

    The chain has two stages, each a program:
      1. Foundation (this program): the model learns the next token on a corpus.
           slm_cygnus_foundation_ex --build-tokenizer --external-data corpus.txt
           slm_cygnus_foundation_ex --train --external-data corpus.txt [--model s|m]
         It writes cygnus_<size>_foundation.dat, the network and its tokenizer.
      2. Instruct (slm_cygnus_instruct_ex): the foundation learns to answer questions.
           slm_cygnus_instruct_ex --fine-tune [--model s|m]
           slm_cygnus_instruct_ex --chat [--model s|m]
         It reads cygnus_<size>_foundation.dat and writes cygnus_<size>_instruct.dat.

    Foundation objective and design choices:
      - The corpus is concatenated into a single token stream with <text> ... </text>
        document separators, then cut into contiguous windows that do not overlap (no
        left padding): each token is scored once per epoch. The last window of the
        stream, or of a chunk of it, is padded, and its padded positions are not scored.
        This is the standard causal pre-training objective.
      - The loss is loss_cross_entropy_per_token (the per-position causal-LM loss),
        which supervises every position via teacher forcing: contexts of length
        1..window are learned inside every window.
      - The memory of the n-grams cuts its n-grams at </text>, the end of a document.
      - No input-token augmentation: random-token noise perturbs the conditional the
        model must learn and creates a train/inference token mismatch.
      - Output z-regularization (z-loss) is enabled to bound logit drift and stabilize
        long runs; label smoothing is left at its default.
      - Large corpora are streamed from disk in chunks so the tokenized stream and the
        training samples never need to fit in RAM at once.
!*/

#ifdef _WIN32
// For the console code page, so that non-Latin output is not reinterpreted byte by byte.
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#endif
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <fstream>
#include <sstream>
#include <chrono>

#include <dlib/dnn.h>
#include <dlib/data_io.h>
#include <dlib/cmd_line_parser.h>
#include <dlib/misc_api.h>
#include <dlib/tokenizer.h>

#include "slm_data.h"

using namespace std;
using namespace dlib;

/* Series identity. The model artifacts are prefixed with the series name so they
   never collide with other example programs of the library. Downstream programs
   (fine-tuning, serving) should be pointed to these same default names. */
constexpr char SERIES_NAME[] = "Cygnus";

/* The two sizes of the family read one tokenizer: its vocabulary is that of both models. */
static_assert(cygnus_s::VOCAB_SIZE == cygnus_m::VOCAB_SIZE, "the sizes of Cygnus share their tokenizer");
constexpr long NUM_TOKENS = cygnus_m::VOCAB_SIZE;

/* z-loss weight added at every supervised position by loss_cross_entropy_per_token.
   0 disables it. A small value stabilizes foundation training without distorting the
   conditional; it is appropriate here because the goal is generalization, not the
   byte-exact reproduction targeted by the GQA-only reconstruction example. */
constexpr double Z_LOSS_WEIGHT = 1e-4;

/* Default sampling budget for tokenizer training (in bytes). */
constexpr size_t DEFAULT_MAX_TOKENIZER_BYTES = 200ull * 1024 * 1024;

/* Derive the tokens cache filename from the source corpus path. When the same corpus
   is reused across runs, the cached tokens are reloaded instead of re-tokenizing. */
std::string derive_tokens_filename(const std::string& external_path)
{
    if (external_path.empty()) return "cygnus_tokens.bin";
    size_t sep = external_path.find_last_of("/\\");
    std::string base = (sep == std::string::npos) ? external_path : external_path.substr(sep + 1);
    size_t dot = base.find_last_of('.');
    if (dot != std::string::npos) base = base.substr(0, dot);
    return "cygnus_tokens_" + base + ".bin";
}

/* Read file content, optionally applying stratified sampling. When sample is false the
   full content is returned verbatim. When sample is true and the file exceeds max_bytes,
   the file is divided into equal windows and a whitespace-aligned chunk is taken from
   each one, ensuring uniform coverage without truncating words. */
std::string read_file_content(const std::string& filepath, bool sample = false, size_t max_bytes = 0)
{
    std::ifstream file(filepath, std::ios::binary);
    if (!file) { cerr << "Warning: Cannot open file: " << filepath << "\n"; return ""; }

    file.seekg(0, std::ios::end);
    const size_t file_size = static_cast<size_t>(file.tellg());
    file.seekg(0, std::ios::beg);

    if (!sample || max_bytes == 0 || file_size <= max_bytes) {
        std::stringstream buffer;
        buffer << file.rdbuf();
        return buffer.str();
    }

    constexpr size_t num_samples = 1024;
    constexpr size_t alignment_margin = 1024;
    const size_t chunk_size = max_bytes / num_samples;
    const size_t stride = file_size / num_samples;
    auto is_ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };

    std::string result;
    result.reserve(max_bytes + num_samples);
    std::vector<char> buffer(chunk_size + 2 * alignment_margin);

    for (size_t i = 0; i < num_samples; ++i) {
        const size_t offset = i * stride;
        if (offset >= file_size) break;
        const size_t to_read = std::min(buffer.size(), file_size - offset);
        file.seekg(offset);
        file.read(buffer.data(), to_read);
        const size_t got = static_cast<size_t>(file.gcount());
        if (got == 0) continue;

        size_t start = 0;
        if (i > 0) {
            while (start < got && !is_ws(static_cast<unsigned char>(buffer[start]))) ++start;
            while (start < got && is_ws(static_cast<unsigned char>(buffer[start])))  ++start;
        }
        size_t end = std::min(start + chunk_size, got);
        while (end > start && !is_ws(static_cast<unsigned char>(buffer[end - 1]))) --end;
        while (end > start && is_ws(static_cast<unsigned char>(buffer[end - 1])))  --end;

        if (end > start) { result.append(buffer.data() + start, end - start); result.push_back('\n'); }
    }

    cout << "Stratified sampling: " << (result.size() / (1024.0 * 1024.0)) << " MB extracted from "
        << (file_size / (1024.0 * 1024.0)) << " MB in " << num_samples << " aligned chunks\n";
    return result;
}

/* Load a text corpus and group consecutive non-blank lines into coherent training
   segments. Each segment contains lines_per_segment source lines joined by '\n'. */
std::vector<std::string> load_external_corpus_grouped(const std::string& path, size_t lines_per_segment)
{
    std::vector<std::string> segments;
    std::ifstream file(path);
    if (!file) { cerr << "Error: Cannot open corpus file: " << path << "\n"; return segments; }

    auto flush_buffer = [&](std::vector<std::string>& buffer) {
        if (buffer.empty()) return;
        std::string segment;
        size_t total = 0;
        for (const auto& l : buffer) total += l.size() + 1;
        segment.reserve(total);
        for (size_t i = 0; i < buffer.size(); ++i) { segment += buffer[i]; if (i + 1 < buffer.size()) segment += '\n'; }
        segments.push_back(std::move(segment));
        buffer.clear();
        };

    std::string line;
    std::vector<std::string> buffer;
    size_t total_lines = 0;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        buffer.push_back(std::move(line));
        ++total_lines;
        if (buffer.size() == lines_per_segment) flush_buffer(buffer);
    }
    flush_buffer(buffer);

    cout << "Loaded " << total_lines << " non-blank lines grouped into " << segments.size()
        << " segments (" << lines_per_segment << " lines/segment)\n";
    return segments;
}

/* Chunked on-disk tokens storage.

   Beyond TOKEN_STREAMING_THRESHOLD total tokens, the tokens cache switches from a
   single serialized vector to a chunked format and the training loop iterates chunks
   sequentially: one chunk is loaded, its flat windowed samples are rebuilt, the trainer
   processes them, then the chunk is dropped before the next is loaded.

   File layout (little-endian):
     [8 bytes]   Magic "CYGNTKNS"
     [4 bytes]   Version (uint32)
     [8 bytes]   Number of chunks (uint64)
     [8 bytes]   Total token count (uint64)
     [N*8 bytes] Per-chunk byte offsets (uint64)
     [N*8 bytes] Per-chunk token counts (uint64)
     [...]       Chunk 0 ... Chunk N-1: each a dlib::serialize'd
                 std::vector<std::vector<int>> (the wrapped segments in the chunk)

   The reader caches the most recently fetched chunk so consecutive get_chunk(i) calls
   do not trigger a disk read. */
constexpr size_t TOKEN_STREAMING_THRESHOLD = 100000;
constexpr size_t CHUNK_TOKEN_TARGET = 500000;
constexpr char CHUNKED_TOKENS_MAGIC[8] = { 'C','Y','G','N','T','K','N','S' };
constexpr uint32_t CHUNKED_TOKENS_VERSION = 1;

bool is_chunked_tokens_file(const std::string& path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;
    char magic[8];
    f.read(magic, 8);
    return f.gcount() == 8 && std::memcmp(magic, CHUNKED_TOKENS_MAGIC, 8) == 0;
}

void write_chunked_tokens(const std::string& path,
    std::vector<std::vector<int>>& full_tokens,
    size_t chunk_token_target)
{
    std::vector<std::pair<size_t, size_t>> ranges; // [start, end) over full_tokens
    {
        size_t start = 0, accum = 0;
        for (size_t i = 0; i < full_tokens.size(); ++i) {
            accum += full_tokens[i].size();
            if (accum >= chunk_token_target) {
                ranges.emplace_back(start, i + 1);
                start = i + 1;
                accum = 0;
            }
        }
        if (start < full_tokens.size()) ranges.emplace_back(start, full_tokens.size());
    }
    const uint64_t num_chunks = ranges.size();
    uint64_t total_tokens = 0;
    for (const auto& seg : full_tokens) total_tokens += seg.size();

    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) throw std::runtime_error("cannot write " + path);

    out.write(CHUNKED_TOKENS_MAGIC, 8);
    uint32_t version = CHUNKED_TOKENS_VERSION;
    out.write(reinterpret_cast<const char*>(&version), sizeof(version));
    out.write(reinterpret_cast<const char*>(&num_chunks), sizeof(num_chunks));
    out.write(reinterpret_cast<const char*>(&total_tokens), sizeof(total_tokens));

    const std::streampos table_pos = out.tellp();
    std::vector<uint64_t> offsets(num_chunks, 0), counts(num_chunks, 0);
    out.write(reinterpret_cast<const char*>(offsets.data()), num_chunks * sizeof(uint64_t));
    out.write(reinterpret_cast<const char*>(counts.data()), num_chunks * sizeof(uint64_t));

    for (size_t c = 0; c < num_chunks; ++c) {
        offsets[c] = static_cast<uint64_t>(out.tellp());
        std::vector<std::vector<int>> chunk;
        chunk.reserve(ranges[c].second - ranges[c].first);
        uint64_t toks = 0;
        for (size_t i = ranges[c].first; i < ranges[c].second; ++i) {
            toks += full_tokens[i].size();
            chunk.push_back(std::move(full_tokens[i]));
        }
        counts[c] = toks;
        dlib::serialize(chunk, out);
    }

    out.seekp(table_pos);
    out.write(reinterpret_cast<const char*>(offsets.data()), num_chunks * sizeof(uint64_t));
    out.write(reinterpret_cast<const char*>(counts.data()), num_chunks * sizeof(uint64_t));
}

class chunked_tokens_reader
{
public:
    explicit chunked_tokens_reader(const std::string& path) :
        cached_idx_(static_cast<size_t>(-1)), cache_valid_(false)
    {
        in_.open(path, std::ios::binary);
        if (!in_.is_open()) throw std::runtime_error("cannot open " + path);

        char magic[8];
        in_.read(magic, 8);
        if (in_.gcount() != 8 || std::memcmp(magic, CHUNKED_TOKENS_MAGIC, 8) != 0)
            throw std::runtime_error(path + " is not a chunked tokens file");

        uint32_t version = 0;
        in_.read(reinterpret_cast<char*>(&version), sizeof(version));
        if (version != CHUNKED_TOKENS_VERSION)
            throw std::runtime_error("unsupported chunked tokens version");

        in_.read(reinterpret_cast<char*>(&num_chunks_), sizeof(num_chunks_));
        in_.read(reinterpret_cast<char*>(&total_tokens_), sizeof(total_tokens_));

        offsets_.resize(num_chunks_);
        counts_.resize(num_chunks_);
        in_.read(reinterpret_cast<char*>(offsets_.data()), num_chunks_ * sizeof(uint64_t));
        in_.read(reinterpret_cast<char*>(counts_.data()), num_chunks_ * sizeof(uint64_t));
    }

    size_t num_chunks() const { return static_cast<size_t>(num_chunks_); }
    uint64_t total_tokens() const { return total_tokens_; }
    uint64_t chunk_token_count(size_t i) const { return counts_[i]; }

    const std::vector<std::vector<int>>& get_chunk(size_t idx)
    {
        if (cache_valid_ && cached_idx_ == idx) return cached_chunk_;
        if (idx >= num_chunks_) throw std::out_of_range("chunk index out of range");

        in_.clear();
        in_.seekg(static_cast<std::streamoff>(offsets_[idx]));
        cached_chunk_.clear();
        dlib::deserialize(cached_chunk_, in_);
        cached_idx_ = idx;
        cache_valid_ = true;
        return cached_chunk_;
    }

private:
    std::ifstream in_;
    uint64_t num_chunks_ = 0;
    uint64_t total_tokens_ = 0;
    std::vector<uint64_t> offsets_;
    std::vector<uint64_t> counts_;

    std::vector<std::vector<int>> cached_chunk_;
    size_t cached_idx_;
    bool cache_valid_;
};

/* Build the foundation training samples for one chunk (streaming) or the whole corpus
   (in-memory). Segments already carry their <text> ... </text> wrappers, so the flat
   stream is their plain concatenation, cut into windows of window tokens that do not
   overlap (no left padding): the standard foundation objective, each token scored once
   per epoch. The per-token loss supervises every position, so contexts of length
   1..window are learned inside each window without any cold-start set, and no
   input-token augmentation is applied. The positions past the end of the stream carry
   the padding token as their label, which the loss ignores. */
void build_flat_samples_from_segments(
    const std::vector<std::vector<int>>& segments,
    long window, int pad_token,
    std::vector<matrix<int, 0, 1>>& out_samples,
    std::vector<matrix<unsigned long, 0, 1>>& out_labels)
{
    build_causal_lm_dataset(segments, window, /*stride*/window, pad_token, static_cast<unsigned long>(pad_token),
        /*pack_documents*/true, out_samples, out_labels);
}

/* What a tokenizer costs, language by language.

   A vocabulary is a fixed budget shared between writing systems that share nothing with each
   other. Latin scripts pool their subwords, so four European languages cost little more than
   one; every other script starts from the raw bytes, and UTF-8 spells a Han character in
   three of them. A budget spent badly leaves one language segmented almost byte by byte, and
   the model then pays for that language for the rest of its life: three times the sequence
   length to say the same thing, three times the attention, three times the memory.

   Nothing in a training run reveals this. The loss falls, the samples look plausible, and
   the only symptom is that answers in one language are inexplicably shorter and worse. It is
   measured here instead, before a single step is taken, on one sentence per language saying
   roughly the same thing.

   The figure to read is characters per token, and the distinction from bytes per token
   matters more than it looks. UTF-8 spells a Latin letter in one byte, a Cyrillic one in
   two and a Han one in three, so a byte-based ratio flatters the heavier scripts
   mechanically: a tokenizer cutting Japanese two characters at a time scores seven bytes
   per token and looks twice as good as one cutting English two characters at a time, when
   both are doing exactly the same work. Characters per token compares like with like.

   Three and above means the language is well served. Below two means most tokens are one
   or two characters, which is close to spelling the text out, and every sentence in that
   language will cost the model several times what it should.

   Every literal below is written as \u escapes rather than as the characters themselves,
   so the file stays pure ASCII. A source file carrying Cyrillic and Han directly compiles
   under GCC and Clang and needs /utf-8 under MSVC, which this project does not pass; the
   escapes remove the question rather than answer it. */
int run_check_tokenizer(const std::string& tokenizer_file)
{
    bpe_tokenizer tokenizer;
    try
    {
        deserialize(tokenizer_file) >> tokenizer;
    }
    catch (const std::exception& e)
    {
        cerr << "Error: cannot read " << tokenizer_file << ": " << e.what() << "\n";
        return 1;
    }

    cout << "=== TOKENIZER REPORT ===\n"
         << "File             : " << tokenizer_file << "\n"
         << "Vocabulary size  : " << tokenizer.get_vocab_size()
         << " (target " << NUM_TOKENS << ")\n\n";

    /* The same statement in every language, so that what is compared is the writing system
       and not what happens to be said. Two other registers follow, because a model that
       answers questions spends its life producing lists and code rather than prose. The
       texts are spelled in UTF-8 bytes, which the tokenizer reads: a compiler stores the
       characters of an ordinary literal in its execution character set, which MSVC takes
       from the code page of the machine. */
    const std::vector<std::pair<std::string, std::string>> samples = {
        {"English", "The cryptographic module must be validated against the standard that "
                    "applies to the system before it is deployed in production."},
        {"French",  "Le module cryptographique doit \xC3\xAAtre valid\xC3\xA9 selon la norme "
                    "applicable au syst\xC3\xA8me avant sa mise en production."},
        {"German",  "Das kryptografische Modul muss vor der Inbetriebnahme nach der f\xC3\xBCr "
                    "das System geltenden Norm validiert werden."},
        {"Spanish", "El m\xC3\xB3" "dulo criptogr\xC3\xA1" "fico debe validarse conforme a la "
                    "norma aplicable al sistema antes de su puesta en producci\xC3\xB3n."},
        {"Russian", "\xD0\x9A\xD1\x80\xD0\xB8\xD0\xBF\xD1\x82\xD0\xBE\xD0\xB3\xD1\x80\xD0\xB0"
                    "\xD1\x84\xD0\xB8\xD1\x87\xD0\xB5\xD1\x81\xD0\xBA\xD0\xB8\xD0\xB9 "
                    "\xD0\xBC\xD0\xBE\xD0\xB4\xD1\x83\xD0\xBB\xD1\x8C "
                    "\xD0\xB4\xD0\xBE\xD0\xBB\xD0\xB6\xD0\xB5\xD0\xBD "
                    "\xD0\xB1\xD1\x8B\xD1\x82\xD1\x8C "
                    "\xD0\xBF\xD1\x80\xD0\xBE\xD0\xB2\xD0\xB5\xD1\x80\xD0\xB5\xD0\xBD "
                    "\xD0\xB4\xD0\xBE \xD0\xB2\xD0\xB2\xD0\xBE\xD0\xB4\xD0\xB0 \xD0\xB2 "
                    "\xD1\x8D\xD0\xBA\xD1\x81\xD0\xBF\xD0\xBB\xD1\x83\xD0\xB0\xD1\x82\xD0\xB0"
                    "\xD1\x86\xD0\xB8\xD1\x8E."},
        {"Chinese", "\xE5\xAF\x86\xE7\xA0\x81\xE6\xA8\xA1\xE5\x9D\x97\xE5\x9C\xA8\xE6\x8A\x95"
                    "\xE5\x85\xA5\xE7\x94\x9F\xE4\xBA\xA7\xE4\xB9\x8B\xE5\x89\x8D\xE5\xBF\x85"
                    "\xE9\xA1\xBB\xE6\xA0\xB9\xE6\x8D\xAE\xE9\x80\x82\xE7\x94\xA8\xE4\xBA\x8E"
                    "\xE8\xAF\xA5\xE7\xB3\xBB\xE7\xBB\x9F\xE7\x9A\x84\xE6\xA0\x87\xE5\x87\x86"
                    "\xE8\xBF\x9B\xE8\xA1\x8C\xE9\xAA\x8C\xE8\xAF\x81\xE3\x80\x82"},
        {"Japanese","\xE6\x9A\x97\xE5\x8F\xB7\xE3\x83\xA2\xE3\x82\xB8\xE3\x83\xA5\xE3\x83\xBC"
                    "\xE3\x83\xAB\xE3\x81\xAF\xE3\x80\x81\xE3\x82\xB7\xE3\x82\xB9\xE3\x83\x86"
                    "\xE3\x83\xA0\xE3\x81\xAB\xE9\x81\xA9\xE7\x94\xA8\xE3\x81\x95\xE3\x82\x8C"
                    "\xE3\x82\x8B\xE8\xA6\x8F\xE6\xA0\xBC\xE3\x81\xAB\xE5\xBE\x93\xE3\x81\xA3"
                    "\xE3\x81\xA6\xE6\xA4\x9C\xE8\xA8\xBC\xE3\x81\x95\xE3\x82\x8C\xE3\x81\xAA"
                    "\xE3\x81\x91\xE3\x82\x8C\xE3\x81\xB0\xE3\x81\xAA\xE3\x82\x89\xE3\x81\xAA"
                    "\xE3\x81\x84\xE3\x80\x82"},
        {"Code",    "for (long i = 0; i < n; ++i) { total += weights[i] * values[i]; }"},
        {"Markdown","## Findings\n\n- **Severity**: High\n- **CVSS**: 9.8\n"
                    "1. Patch the service\n2. Rotate the credentials\n"},
    };

    cout << "  language     chars   bytes  tokens  chars/token  bytes/token  verdict\n"
         << "  ---------------------------------------------------------------------\n";

    for (const auto& sample : samples)
    {
        const std::vector<int> ids = tokenizer.encode(sample.second);
        const size_t bytes = sample.second.size();

        /* Characters rather than bytes, counted by skipping UTF-8 continuation bytes, so
           that a Han character weighs one and not three. */
        size_t chars = 0;
        for (unsigned char c : sample.second)
            if ((c & 0xC0) != 0x80) ++chars;

        const double per_token = ids.empty() ? 0.0
            : static_cast<double>(chars) / static_cast<double>(ids.size());
        const double bytes_per_token = ids.empty() ? 0.0
            : static_cast<double>(bytes) / static_cast<double>(ids.size());
        const char* verdict = per_token >= 3.0 ? "well served"
                            : per_token >= 2.0 ? "adequate"
                                               : "UNDER-SERVED";

        cout << "  " << std::left << std::setw(12) << sample.first << std::right
             << std::setw(6) << chars << std::setw(8) << bytes << std::setw(8) << ids.size()
             << std::setw(13) << std::fixed << std::setprecision(2) << per_token
             << std::setw(13) << bytes_per_token
             << "  " << verdict << "\n";
    }

    cout << "\nCharacters per token is the figure that matters, not bytes per token: UTF-8\n"
            "spells a Han character in three bytes and a Latin one in one, so a byte ratio\n"
            "flatters the heavier scripts without them doing any more work. Three characters\n"
            "per token and above means the language is covered; below two means most tokens\n"
            "are one or two characters, and every sentence in it costs several times what it\n"
            "should.\n";

    /* A round trip, because a tokenizer that segments well and decodes badly is worse than
       one that does neither: the damage would appear only in generated text. */
    const std::string probe = samples[0].second + " " + samples[5].second;
    const std::string back = tokenizer.decode(tokenizer.encode(probe), false);
    cout << "\nRound trip      : "
         << (back == probe ? "exact" : "DIFFERS, the tokenizer does not restore its input")
         << "\n";
    return 0;
}

int run_build_tokenizer(const std::string& external_path, const std::string& tokenizer_file, size_t max_tokenizer_bytes)
{
    cout << "=== BUILDING BPE TOKENIZER (" << SERIES_NAME << ") ===\n"
        << "Target vocabulary size  : " << NUM_TOKENS << "\n"
        << "Max corpus size (sample): " << (max_tokenizer_bytes / (1024.0 * 1024.0)) << " MB\n";

    std::string corpus;
    if (!external_path.empty()) {
        cout << "Loading corpus from: " << external_path << "\n";
        corpus = read_file_content(external_path, /*sample=*/true, max_tokenizer_bytes);
        cout << "Corpus size after sampling: " << (corpus.size() / (1024.0 * 1024.0)) << " MB\n";
    }
    corpus += "\n" + get_dataset_as_text(dataset_id::GENERAL_KNOWLEDGE);
    if (corpus.empty()) { cerr << "Error: Corpus is empty. Provide --external-data.\n"; return 1; }

    cout << "Total corpus size for tokenizer training: " << (corpus.size() / (1024.0 * 1024.0)) << " MB\n";

    bpe_tokenizer tokenizer;
    cout << "Training BPE...\n";
    auto t0 = std::chrono::high_resolution_clock::now();
    tokenizer.train(corpus, NUM_TOKENS, /*max_bytes=*/0, /*verbose=*/true);
    auto t1 = std::chrono::high_resolution_clock::now();
    cout << "Training complete in " << std::chrono::duration_cast<std::chrono::seconds>(t1 - t0).count() << " seconds\n"
        << "Final vocabulary size: " << tokenizer.get_vocab_size() << "\n";

    serialize(tokenizer_file) << tokenizer;
    cout << "Tokenizer saved to: " << tokenizer_file << "\n";
    return 0;
}

/* Pre-training pipeline for the Cygnus target architecture. */
template <typename MODEL>
int run_pipeline(bool do_train, const double learning_rate, const size_t batch_size,
    const long patience, const size_t max_epochs, const double weight_decay, const double beta1, const double beta2,
    const std::string& model_file, const std::string& tokenizer_file, const std::string& tokens_file,
    std::vector<std::string>& text_segments, bpe_tokenizer& tokenizer, std::vector<int>& gpus)
{
    const long window = MODEL::WINDOW;
    cout << MODEL::name() << "\n" << MODEL::model_info::describe() << "\n";
    cout << "Tokens cache file: " << tokens_file << "\n";

    if (do_train)
    {
        if (tokenizer.get_vocab_size() == 0) { cerr << "Error: tokenizer is empty. Run --build-tokenizer first.\n"; return 1; }

        std::vector<std::vector<int>> full_tokens;
        bool tokens_loaded = false;
        bool use_streaming = false;
        size_t total_token_count = 0;

        if (file_exists(tokens_file)) {
            cout << "Found pre-tokenized tokens file: " << tokens_file << "\n";
            if (is_chunked_tokens_file(tokens_file)) {
                try {
                    chunked_tokens_reader probe(tokens_file);
                    total_token_count = static_cast<size_t>(probe.total_tokens());
                    cout << "Format: chunked (" << probe.num_chunks() << " chunks, "
                        << total_token_count << " tokens). Streaming mode enabled.\n";
                    use_streaming = true;
                    tokens_loaded = true;
                }
                catch (const std::exception& e) {
                    cerr << "Failed to open chunked tokens file: " << e.what() << "\nWill tokenize again.\n";
                }
            }
            else {
                try {
                    dlib::deserialize(tokens_file) >> full_tokens;
                    for (const auto& seg : full_tokens) total_token_count += seg.size();
                    cout << "Loaded " << full_tokens.size() << " segments ("
                        << total_token_count << " tokens)\n";
                    tokens_loaded = true;
                    if (total_token_count > TOKEN_STREAMING_THRESHOLD) {
                        cout << "Token count exceeds streaming threshold (" << TOKEN_STREAMING_THRESHOLD
                            << "); migrating cache to chunked format...\n";
                        write_chunked_tokens(tokens_file, full_tokens, CHUNK_TOKEN_TARGET);
                        std::vector<std::vector<int>>().swap(full_tokens);
                        use_streaming = true;
                    }
                }
                catch (const std::exception& e) {
                    cerr << "Failed to load tokens: " << e.what() << "\nWill tokenize again.\n";
                    full_tokens.clear();
                }
            }
        }

        if (!tokens_loaded) {
            long text_start_id = tokenizer.get_special_token_id("<text>");
            long text_end_id = tokenizer.get_special_token_id("</text>");
            if (text_start_id < 0 || text_end_id < 0) { cerr << "ERROR: Required special tokens missing.\n"; return 1; }

            const size_t total_segs = text_segments.size();
            cout << "Tokenizing " << total_segs << " segments...\n";
            auto t_start = std::chrono::high_resolution_clock::now();
            size_t total_tokens = 0;
            constexpr size_t progress_every = 5000;

            for (size_t s = 0; s < total_segs; ++s) {
                std::vector<int> seg_tokens;
                seg_tokens.push_back(static_cast<int>(text_start_id));
                auto encoded = tokenizer.encode(text_segments[s]);
                seg_tokens.insert(seg_tokens.end(), encoded.begin(), encoded.end());
                seg_tokens.push_back(static_cast<int>(text_end_id));
                total_tokens += seg_tokens.size();
                full_tokens.push_back(std::move(seg_tokens));

                if ((s + 1) % progress_every == 0 || s + 1 == total_segs) {
                    auto now = std::chrono::high_resolution_clock::now();
                    auto secs = std::chrono::duration_cast<std::chrono::seconds>(now - t_start).count();
                    double rate = (secs > 0) ? static_cast<double>(s + 1) / secs : 0.0;
                    cout << "  " << (s + 1) << "/" << total_segs << " segments ("
                        << std::fixed << std::setprecision(0) << rate << " seg/s)\r";
                    cout.flush();
                }
            }
            cout << "\n";
            auto t_end = std::chrono::high_resolution_clock::now();
            cout << "Tokenization complete: " << total_tokens << " tokens in "
                << std::chrono::duration_cast<std::chrono::seconds>(t_end - t_start).count() << "s\n";
            text_segments.clear();
            total_token_count = total_tokens;

            if (total_token_count > TOKEN_STREAMING_THRESHOLD) {
                cout << "Token count exceeds streaming threshold (" << TOKEN_STREAMING_THRESHOLD
                    << "); writing chunked tokens to: " << tokens_file << "\n";
                try {
                    write_chunked_tokens(tokens_file, full_tokens, CHUNK_TOKEN_TARGET);
                    cout << "Chunked tokens saved.\n";
                    std::vector<std::vector<int>>().swap(full_tokens);
                    use_streaming = true;
                }
                catch (const std::exception& e) {
                    cerr << "Warning: failed to write chunked tokens: " << e.what()
                        << "\nFalling back to in-memory training.\n";
                }
            }
            else {
                cout << "Saving tokens to: " << tokens_file << "\n";
                try { serialize(tokens_file) << full_tokens; cout << "Tokens saved.\n"; }
                catch (const std::exception& e) { cerr << "Warning: Failed to save tokens: " << e.what() << "\n"; }
            }
        }

        std::vector<matrix<int, 0, 1>> samples;
        /* One target per position, which is what the loss reads. */
        std::vector<matrix<unsigned long, 0, 1>> labels;
        const int pad_token = static_cast<int>(tokenizer.get_special_token_id("<pad>"));
        std::unique_ptr<chunked_tokens_reader> stream_reader;

        if (use_streaming) {
            cout << "Preparing chunked streaming training (window=" << window << ")...\n";
            stream_reader.reset(new chunked_tokens_reader(tokens_file));
            cout << "Streaming dataset: " << stream_reader->num_chunks() << " chunks, "
                << stream_reader->total_tokens() << " tokens total.\n";
        }
        else {
            cout << "Preparing training sequences in memory (window=" << window << ")...\n";
            build_flat_samples_from_segments(full_tokens, window, pad_token, samples, labels);
            full_tokens.clear();
            cout << "Training windows (each token scored once per epoch): " << samples.size() << "\n";
        }

        using train_net_type = typename MODEL::template network_type<true>;
        train_net_type net;
        /* What the type of the network does not carry: the memory of the n-grams cuts them at the
           end of a document, and the experts of Cygnus-M balance their load. A model read from a
           file holds these settings already. */
        MODEL::configure(net, tokenizer.get_special_token_id("</text>"));

        /* A checkpoint of an earlier run holds the network and the state of the trainer, which
           takes them back when it starts from the newer of its two files. */
        const std::string checkpoint = "chkpt-" + model_file;
        if (file_exists(checkpoint) || file_exists(checkpoint + "_"))
            cout << "Resuming the training from its checkpoint: " << checkpoint << "\n";
        else if (file_exists(model_file)) {
            cout << "Loading existing model from " << model_file << "\n";
            try { deserialize(model_file) >> net >> tokenizer; }
            catch (const serialization_error&) {
                cerr << "Error: " << model_file << " does not hold a " << MODEL::name()
                    << " network: check --model.\n";
                return 1;
            }
        }

        /* The loss settings of this stage, after a model read from a file, whose loss holds its own:
           the padded tail of the last window carries the padding token as its label. */
        layer<0>(net).loss_details().set_ignore_index(pad_token);
        layer<0>(net).loss_details().set_z_loss_weight(Z_LOSS_WEIGHT);

        const size_t total_params = count_network_parameters(net, window);
        cout << "Model parameters: " << total_params << " (read by a token: "
            << MODEL::active_parameters(net) << ")\n";

        dnn_trainer<train_net_type, adamw> trainer(net, adamw(weight_decay, beta1, beta2), gpus);
        trainer.set_learning_rate(learning_rate);
        trainer.set_min_learning_rate(1e-8);
        trainer.set_learning_rate_shrink_factor(0.1);
        trainer.set_mini_batch_size(batch_size);
        trainer.set_iterations_without_progress_threshold(patience);
        trainer.set_synchronization_file("chkpt-" + model_file, std::chrono::minutes(15));
        trainer.be_quiet();

        cout << "Starting foundation training...\n";
        size_t epoch = 0, batches_count = 0;

        /* The foundation dataset has no leading padding, so no per-batch padding state is
           pushed to the context, and every layer of the network takes its learning rate from
           the trainer: the steps run without a barrier. */
        auto run_one_step = [&](std::vector<matrix<int, 0, 1>>& batch_X,
            std::vector<matrix<unsigned long, 0, 1>>& batch_Y,
            double& total_loss, size_t& batches_seen, size_t& samples_seen,
            std::chrono::high_resolution_clock::time_point epoch_start)
            {
                trainer.train_one_step(batch_X, batch_Y);

                total_loss += trainer.get_average_loss();
                batches_seen++;
                samples_seen += batch_X.size();

                if (batches_count++ % 50 == 0) {
                    double avg_loss = total_loss / batches_seen;
                    auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::high_resolution_clock::now() - epoch_start).count();
                    double sps = samples_seen / (elapsed > 0 ? elapsed : 1);

                    std::ostringstream line;
                    line << "epoch#: " << std::setw(4) << std::right << (epoch + 1)
                        << "/" << std::left << std::setw(4) << max_epochs
                        << "  loss: " << std::fixed << std::setprecision(4)
                        << std::setw(8) << std::right << avg_loss
                        << "  lr: " << std::scientific << std::setprecision(2)
                        << std::setw(9) << trainer.get_learning_rate()
                        << "  speed: " << std::fixed << std::setprecision(0)
                        << std::setw(6) << std::right << sps << " samples/sec";

                    std::string s = line.str();
                    if (s.size() < 90) s.append(90 - s.size(), ' ');
                    cout << "\r" << s << std::flush;
                }
            };

        auto run_one_dataset_pass = [&](std::vector<matrix<int, 0, 1>>& X,
            std::vector<matrix<unsigned long, 0, 1>>& Y,
            double& total_loss, size_t& batches_seen, size_t& samples_seen,
            std::chrono::high_resolution_clock::time_point epoch_start)
            {
                shuffle_training_dataset(X, Y);
                for (size_t i = 0; i < X.size() && !signal_handler::is_triggered(); i += batch_size) {
                    size_t batch_end = std::min(i + batch_size, X.size());
                    std::vector<matrix<int, 0, 1>> batch_X(X.begin() + i, X.begin() + batch_end);
                    std::vector<matrix<unsigned long, 0, 1>> batch_Y(
                        Y.begin() + i, Y.begin() + batch_end);
                    run_one_step(batch_X, batch_Y, total_loss, batches_seen, samples_seen, epoch_start);
                }
            };

        if (!use_streaming)
        {
            while (trainer.get_learning_rate() >= trainer.get_min_learning_rate()
                && epoch < max_epochs && !signal_handler::is_triggered())
            {
                double total_loss = 0.0;
                size_t batches_seen = 0, samples_seen = 0;
                auto epoch_start = std::chrono::high_resolution_clock::now();
                run_one_dataset_pass(samples, labels, total_loss, batches_seen, samples_seen, epoch_start);
                epoch++;
            }
        }
        else
        {
            /* An epoch is one pass over all chunks in shuffled order. Each chunk is loaded
               from disk, its flat windowed samples are rebuilt, the trainer runs through
               them, then the samples are freed before the next chunk is loaded. */
            std::vector<size_t> chunk_order(stream_reader->num_chunks());
            std::iota(chunk_order.begin(), chunk_order.end(), 0);
            dlib::rand chunk_rng(std::chrono::system_clock::now().time_since_epoch().count());

            while (trainer.get_learning_rate() >= trainer.get_min_learning_rate()
                && epoch < max_epochs && !signal_handler::is_triggered())
            {
                for (size_t i = chunk_order.size(); i > 1; --i) {
                    size_t j = static_cast<size_t>(chunk_rng.get_random_64bit_number() % i);
                    std::swap(chunk_order[i - 1], chunk_order[j]);
                }

                double total_loss = 0.0;
                size_t batches_seen = 0, samples_seen = 0;
                auto epoch_start = std::chrono::high_resolution_clock::now();

                for (size_t c = 0; c < chunk_order.size() && !signal_handler::is_triggered()
                    && trainer.get_learning_rate() >= trainer.get_min_learning_rate(); ++c)
                {
                    const size_t chunk_idx = chunk_order[c];
                    const auto& chunk_segments = stream_reader->get_chunk(chunk_idx);

                    std::vector<matrix<int, 0, 1>> chunk_samples;
                    std::vector<matrix<unsigned long, 0, 1>> chunk_labels;
                    build_flat_samples_from_segments(chunk_segments, window, pad_token, chunk_samples, chunk_labels);

                    run_one_dataset_pass(chunk_samples, chunk_labels,
                        total_loss, batches_seen, samples_seen, epoch_start);

                    std::vector<matrix<int, 0, 1>>().swap(chunk_samples);
                    std::vector<matrix<unsigned long, 0, 1>>().swap(chunk_labels);
                }
                epoch++;
            }
        }
        cout << "\n";

        trainer.get_net();
        net.clean();
        serialize(model_file) << net << tokenizer;
        cout << "Model saved to " << model_file << "\n";

        /* What the run actually needed, printed here rather than at the end of main because
           the network is still alive and the block inventory therefore still means
           something. A sizing pass is a minute of training and a Ctrl-C. */
        if (extended_memory_enabled())
        {
            cout << "\n";
            print_extended_memory_stats(cout);
            cout << "\n";
            print_extended_memory_blocks(cout);
        }
        network_context::reset();
    }

    return 0;
}

// ----------------------------------------------------------------------------------------

/* Makes the console able to show what the model actually produces.

   A model trained on seven writing systems will sooner or later print Cyrillic or Japanese,
   and where that lands depends entirely on the terminal. Linux terminals have used UTF-8 for
   twenty years and need nothing. A Windows console still starts in a legacy code page,
   commonly 850 or 437, in which every byte above 127 is reinterpreted as a different
   character: the output is not merely ugly, it is a different text, and anyone reading it
   would conclude the model is broken rather than the console.

   Both ends are set. The output page decides how bytes written are interpreted; the input
   page decides how typed characters are delivered, which matters as soon as someone asks a
   question with an accent in it. The previous pages are restored on the way out, because a
   program that leaves a shell in a different state than it found it is a nuisance.

   Nothing here is conditional on the model or the language: a console that can show UTF-8
   shows ASCII correctly too, so the safe thing is to do it always. */
class console_utf8
{
public:
    console_utf8()
    {
#ifdef _WIN32
        previous_out = GetConsoleOutputCP();
        previous_in = GetConsoleCP();
        SetConsoleOutputCP(CP_UTF8);
        SetConsoleCP(CP_UTF8);
#endif
    }

    ~console_utf8()
    {
#ifdef _WIN32
        if (previous_out) SetConsoleOutputCP(previous_out);
        if (previous_in) SetConsoleCP(previous_in);
#endif
    }

private:
#ifdef _WIN32
    unsigned int previous_out = 0;
    unsigned int previous_in = 0;
#endif
};

int main(int argc, char** argv)
{
    // Restored when this object goes out of scope, at the end of main.
    const console_utf8 console;

    try
    {
        signal_handler::setup();
        command_line_parser parser;

        parser.add_option("build-tokenizer", "Train the BPE tokenizer on the corpus and exit");
        parser.add_option("check-tokenizer", "Report what the tokenizer costs per language and exit");
        parser.add_option("train", "Pre-train the model (requires a previously built tokenizer)");
        parser.add_option("model", "The size of Cygnus: s (processors) or m (graphics card) (default: m)", 1);

        parser.add_option("external-data", "Path to external corpus file", 1);
        parser.add_option("lines-per-segment", "Number of consecutive lines grouped as one segment (default: 10)", 1);
        parser.add_option("max-tokenizer-bytes", "Max corpus size in MB for BPE training (default: 200)", 1);

        parser.add_option("learning-rate", "Base learning rate (default: 3e-4 for s, 1e-4 for m)", 1);
        parser.add_option("batch-size", "Mini-batch size (default: 16)", 1);
        parser.add_option("patience", "Steps without progress before LR reduction (default: 20000)", 1);
        parser.add_option("max-epochs", "Maximum number of training epochs (default: 50)", 1);
        parser.add_option("weight-decay", "AdamW weight decay (default: 0.05)", 1);
        parser.add_option("beta1", "AdamW beta1 coefficient (default: 0.9)", 1);
        parser.add_option("beta2", "AdamW beta2 coefficient (default: 0.98)", 1);

        parser.add_option("model-file", "Model file path (default: cygnus_<size>_foundation.dat)", 1);
        parser.add_option("tokenizer-file", "Tokenizer file path (default: cygnus_tokenizer.vocab)", 1);

        /* Extended device memory. Off unless asked for, so a run that does not mention it
           behaves exactly as before, and inert in a build without CUDA, where enabling it
           returns false and nothing else changes. */
        parser.add_option("extended-memory", "Stream tensors through the device under a budget "
            "when the working set does not fit");
        parser.add_option("vram-budget", "Device memory the extension may use, in MiB (default: 8192)", 1);
        parser.add_option("vram-store", "Directory holding the store, or \"none\" to keep evicted blocks "
            "in host memory only (default: DLIB_XMEM_STORE, else the temp dir)", 1);
        parser.add_option("host-limit", "Pinned host memory the extension may take for evicted "
            "blocks, in MiB. Gigabytes of overflow belong in a store instead: its pages are "
            "ordinary memory the system can reclaim (default: the same as the budget)", 1);
        parser.add_option("blocks", "list the managed blocks by size when the run ends");

        parser.parse(argc, argv);

        /* Before any tensor exists, which is why this sits at the top of main rather than
           beside the code that builds a network. The subsystem cannot be switched on later
           and cannot be switched off at all: turning it off would mean bringing every block
           back at once, which is the operation it exists because one cannot perform. */
        if (parser.option("extended-memory"))
        {
            extended_memory_options xopts;
            xopts.vram_budget = (size_t)get_option(parser, "vram-budget", 8192) << 20;
            /* The store is the tier that carries the overflow. Its pages are ordinary
               memory the system can reclaim, which is what makes it the right place for
               gigabytes; pinned host memory cannot be paged out and is bounded for that
               reason. Point it at a volume with room. */
            xopts.store_path  = get_option(parser, "vram-store", default_extended_memory_store_path());
            if (xopts.store_path == "none")
                xopts.store_path.clear();
            xopts.max_pinned_bytes = (size_t)get_option(parser, "host-limit",
                                        (unsigned long)(xopts.vram_budget >> 20)) << 20;
            xopts.verbose     = true;

            if (!enable_extended_memory(xopts))
                cout << "Extended memory was requested but is unavailable in this build; "
                        "continuing without it.\n";
        }

        /* The tokenizer report needs nothing but the tokenizer, so it runs before the
           checks below decide that a run without --build-tokenizer or --train has
           nothing to do and prints the help instead. */
        if (parser.option("check-tokenizer"))
            return run_check_tokenizer(get_option(parser, "tokenizer-file",
                std::string("cygnus_tokenizer.vocab")));

        const bool do_build_tok = parser.option("build-tokenizer");
        const bool do_train = parser.option("train");

        if (!do_build_tok && !do_train) {
            parser.print_options();
            cout << "\n" << SERIES_NAME << " foundation pre-training\n"
                << "Example usage:\n"
                << "  Build tokenizer : " << argv[0] << " --build-tokenizer --external-data corpus.txt\n"
                << "  Pre-train       : " << argv[0] << " --train --external-data corpus.txt [--model s|m]\n"
                << "  Check tokenizer : " << argv[0] << " --check-tokenizer\n"
                << "\n  Add --extended-memory to any of the above when the batch or the window\n"
                   "  no longer fits the card. --vram-budget sets what the extension may use,\n"
                   "  in MiB, and defaults to 8192. Raise it until the working set fits and the\n"
                   "  extension goes quiet; that is the regime it is meant to run in.\n";
        return 0;
        }

        const std::string size = get_option(parser, "model", std::string("m"));
        if (size != "s" && size != "m") {
            cerr << "Error: --model takes s or m.\n";
            return 1;
        }
        const double learning_rate = get_option(parser, "learning-rate", size == "s" ? 3e-4 : 1e-4);
        const size_t batch_size = get_option(parser, "batch-size", 16);
        const long   patience = get_option(parser, "patience", 20000);
        const size_t max_epochs = get_option(parser, "max-epochs", 50);
        const double weight_decay = get_option(parser, "weight-decay", 0.05);
        const double beta1 = get_option(parser, "beta1", 0.9);
        const double beta2 = get_option(parser, "beta2", 0.98);
        const size_t lines_per_segment = get_option(parser, "lines-per-segment", 10);
        const size_t max_tok_mb = get_option(parser, "max-tokenizer-bytes", DEFAULT_MAX_TOKENIZER_BYTES / (1024 * 1024));
        const size_t max_tok_bytes = max_tok_mb * 1024 * 1024;

        const std::string tokenizer_file = get_option(parser, "tokenizer-file", std::string("cygnus_tokenizer.vocab"));

        const std::string model_file = get_option(parser, "model-file", "cygnus_" + size + "_foundation.dat");
        const std::string external_path = parser.option("external-data") ? parser.option("external-data").argument() : "";

        cout << "=== " << SERIES_NAME << " configuration ===\n"
            << "  Model            : " << (size == "s" ? cygnus_s::name() : cygnus_m::name()) << "\n"
            << "  Model file       : " << model_file << "\n"
            << "  Tokenizer file   : " << tokenizer_file << "\n"
            << "  Vocabulary       : " << NUM_TOKENS << "\n"
            << "  Window           : " << (size == "s" ? long(cygnus_s::WINDOW) : long(cygnus_m::WINDOW)) << "\n"
            << "  z-loss weight    : " << Z_LOSS_WEIGHT << "\n\n";

        if (do_build_tok) return run_build_tokenizer(external_path, tokenizer_file, max_tok_bytes);

        bpe_tokenizer tokenizer;
        if (!file_exists(tokenizer_file)) {
            cerr << "Error: Tokenizer file not found: " << tokenizer_file << "\nRun --build-tokenizer first.\n";
            return 1;
        }
        cout << "Loading tokenizer from: " << tokenizer_file << "\n";
        deserialize(tokenizer_file) >> tokenizer;
        cout << "Tokenizer vocabulary size: " << tokenizer.get_vocab_size() << "\n";
        if (tokenizer.get_vocab_size() != static_cast<size_t>(NUM_TOKENS)) {
            cerr << "Error: the tokenizer holds " << tokenizer.get_vocab_size() << " tokens, Cygnus reads "
                << NUM_TOKENS << ". Build it with --build-tokenizer.\n";
            return 1;
        }

        std::vector<std::string> text_segments;
        if (do_train) {
            cout << "Loading internal bootstrap datasets...\n";
            std::vector<dataset_id> internal_ids = { dataset_id::GENERAL_KNOWLEDGE, dataset_id::PHYSICS_PARAGRAPHS };
            auto internal_segs = get_dataset_as_segments(internal_ids);
            text_segments.insert(text_segments.end(), internal_segs.begin(), internal_segs.end());
            cout << "Internal segments: " << internal_segs.size() << "\n";

            if (!external_path.empty()) {
                auto ext_segs = load_external_corpus_grouped(external_path, lines_per_segment);
                cout << "External segments: " << ext_segs.size() << "\n";
                text_segments.insert(text_segments.end(),
                    std::make_move_iterator(ext_segs.begin()), std::make_move_iterator(ext_segs.end()));
            }
            cout << "Total training segments: " << text_segments.size() << "\n";
        }

        std::vector<int> gpus{ 0 };
        const std::string tokens_file = derive_tokens_filename(external_path);

        if (size == "s")
            return run_pipeline<cygnus_s>(do_train, learning_rate, batch_size, patience, max_epochs,
                weight_decay, beta1, beta2, model_file, tokenizer_file, tokens_file, text_segments, tokenizer, gpus);
        return run_pipeline<cygnus_m>(do_train, learning_rate, batch_size, patience, max_epochs,
            weight_decay, beta1, beta2, model_file, tokenizer_file, tokens_file, text_segments, tokenizer, gpus);
    }
    catch (exception& e) { cerr << "Exception thrown: " << e.what() << endl; return 1; }
}
