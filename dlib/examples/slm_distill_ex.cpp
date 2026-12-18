// The contents of this file are in the public domain.
// See LICENSE_FOR_EXAMPLE_PROGRAMS.txt
/*
    This is an example illustrating how to raise a new model by distillation: a student of
    a shape you choose, trained on what a larger teacher predicts over a corpus of your own.

    WHY DISTILL RATHER THAN TRAIN FROM SCRATCH

        A hard label says the next token is X. A teacher's distribution says X, but Y was
        nearly as good, Z was plausible, and the remaining fifty thousand were not. That
        ordering over the vocabulary is not present in the corpus and no student could
        derive it from the text alone, which is why a student learns from a teacher far
        faster than from the same corpus on its own.

        The transfer is bounded by the corpus, though, and it is worth being clear about
        that: the teacher is only ever asked what it would predict at the positions the
        corpus contains. What survives is the intersection of what the teacher knows and
        what the corpus probes. Distillation carries generalization, not an encyclopedia.

    THE THREE STEPS, AND WHY THERE ARE THREE

        The student's shape is a set of compile-time constants, so it cannot be chosen at
        run time any more than an imported model's can. The flow is therefore the same one
        slm_gguf_import_ex established: emit a header, rebuild, then work.

        1. Emit the student's header. Its vocabulary is the teacher's: distillation on
           traces compares distributions position by position, so the two models must
           number their tokens identically. A student with a tokenizer of its own learns
           from chunks of text instead (below).

               slm_distill_ex --teacher t.gguf --emit-student --layers 12 --width 512
                              --heads 8 --kv-heads 2 --ffn 1536 --out-prefix student

        2. Put the header next to this file, rebuild, then record what the teacher
           predicts. This
           pass is the expensive one, hours on a large teacher, and it is paid once per
           corpus rather than once per student: the trace file is an asset, and several
           students of different shapes can be raised on it without the teacher running
           again.

               slm_distill_ex --teacher t.gguf --corpus corpus.txt --record traces.bin
                              --window 512 --top-k 64

        3. Train the student on the traces. Neither the teacher nor the corpus is needed
           again.

               slm_distill_ex --traces traces.bin --train --epochs 3 --out student.dat

        What comes out is an archive slm_gguf_import_ex reads, so the student can be
        served, chatted with, and fine-tuned with everything already in this library.

    THE WINDOW IS THE STUDENT'S, NOT THE TEACHER'S

        A teacher that reads four thousand tokens can teach a student that reads one
        thousand, but the recorded windows must fit what the student can read. The window
        is therefore fixed before the recording pass and travels in the trace header, where
        step 3 checks it against the compiled student and refuses a mismatch rather than
        training on windows it will truncate.

    A STUDENT WITH A TOKENIZER OF ITS OWN

        The traces above keep the teacher's highest entries by token id, which mean nothing
        to a student that numbers its tokens otherwise. A student may want a vocabulary of
        its own all the same: smaller than the teacher's, the one of a model it will be
        served beside, or one closer to its languages. What the two models still share is
        the text. The teacher is asked, at every token of the corpus, the probability of the
        token the text holds; the chunks of text both tokenizations write alike then carry
        the probability the teacher gives them, and the student learns its own targets and
        those chunks (loss_cross_tokenizer_distillation_, approximate likelihood matching).
        The student's tokenizer is taken from another model, a .gguf file whose weights are
        not read.

            slm_distill_ex --teacher t.gguf --emit-student --student-tokenizer s.gguf
                           --layers 12 --width 512 --out-prefix slm_student_model
            slm_distill_ex --teacher t.gguf --corpus corpus.txt --record-chunks chunks.bin
                           --tokenizer slm_student_model_tokenizer.dat --window 512
            slm_distill_ex --traces chunks.bin --tokenizer slm_student_model_tokenizer.dat
                           --train-chunks --out student.dat

        The teacher reads the text of each window of the student on its own, from the
        window's first token, as the student reads it: the two probabilities of a chunk are
        then taken after the same text. Each document has windows of its own, the student's
        end of document closing its last one, so that a corpus of short documents leaves
        much of each window padded: join them into longer documents first. A recording of
        chunks keeps the student's windows, its targets and the chunks with their
        probabilities, and the training step reads every recording it is given into memory,
        the windows of all of them shuffled together.
*/

#include <chrono>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <dlib/cmd_line_parser.h>
#include <dlib/data_io.h>
#include <dlib/dnn.h>

/* The student header is detected rather than declared, as slm_gguf_import_ex does for the
   imported model: step 1, before any header exists, always compiles; once the header sits
   next to this file, or anywhere on the include path, the next build of the target enables
   the training command by itself. A header created after a previous build is not tracked as
   a dependency of the old object file, so rebuild the target explicitly after generating
   it. An external definition of either macro keeps priority over the detection. */
#ifndef STUDENT_MODEL_HEADER
#  define STUDENT_MODEL_HEADER "slm_student_model.h"
#endif
#if !defined(WITH_STUDENT_MODEL) && defined(__has_include)
#  if __has_include(STUDENT_MODEL_HEADER)
#    define WITH_STUDENT_MODEL 1
#  endif
#endif

#ifdef WITH_STUDENT_MODEL
#  include STUDENT_MODEL_HEADER
#endif

using namespace std;
using namespace dlib;

/* The target of the positions that carry no term: beyond any vocabulary, and positive as a
   long even where long holds 32 bits, as on Windows, so that the losses, whose ignore index is
   a long, read it as the label to skip. Recordings written with 0xFFFFFFFF, its value before,
   are read with it in its place. */
const unsigned long IGNORE_LABEL = 0x7FFFFFFF;
const unsigned long OLD_IGNORE_LABEL = 0xFFFFFFFF;

inline matrix<unsigned long, 0, 1> current_targets(const matrix<unsigned long, 0, 1>& hard)
{
    matrix<unsigned long, 0, 1> out = hard;
    for (long p = 0; p < out.size(); ++p)
        if (out(p) == OLD_IGNORE_LABEL) out(p) = IGNORE_LABEL;
    return out;
}

// ---------------------------------------------------------------------------------------

/* The student's shape, as the command line describes it.

   Everything here is free except the vocabulary, which the teacher fixes, or the tokenizer
   the student takes for a distillation on chunks. That is the whole point of a model
   factory: the objective and the data are given, the architecture is the variable. */
struct student_shape
{
    long layers = 12;
    long width = 512;
    long heads = 8;
    long kv_heads = 2;
    long ffn = 0;          // 0 derives the usual 8/3 ratio
    double rope_base = 10000.0;
    double rms_eps = 1e-5;
    long experts = 0;      // 0 keeps the dense stack, > 1 routes to a mixture
    long experts_used = 0; // 0 lets the configuration derive it
};

static model_spec spec_for_student(const student_shape& s, const model_spec& teacher)
{
    model_spec out;
    out.arch_name = "llama";
    /* Named after its own geometry, as the pruning tool names its students.

       The teacher is deliberately absent: the shape already implies the lineage for anyone
       who looks, and a name carrying a provenance ages badly the moment the same shape is
       reached another way. What produced it belongs beside the weights, not in the name. */
    out.model_name = "Dlib-SLM-" + std::to_string(s.width) + "x" + std::to_string(s.layers);
    out.n_layers = s.layers;
    out.n_heads = s.heads;
    out.n_kv_heads = s.kv_heads > 0 ? s.kv_heads : s.heads;
    out.d_model = s.width;
    out.head_dim = s.width / s.heads;
    out.d_ffn = s.ffn > 0 ? s.ffn : (s.width * 8 / 3);
    out.rms_eps = s.rms_eps;
    out.rope_freq_base = s.rope_base;

    /* The vocabulary given, the teacher's or that of the tokenizer the student takes, and so
       are the special tokens: the student is driven by that tokenizer for the rest of its
       life. */
    out.vocab_size = teacher.vocab_size;
    out.tied_embeddings = false;
    out.quantized = false;

    const long g = gcd_long(out.d_ffn, out.d_model);
    out.ffn_num = out.d_ffn / g;
    out.ffn_den = out.d_model / g;
    return out;
}

/* Writes the student's header by hand when it is a mixture of experts.

   emit_header knows one shape, the dense decoder, because that is the only one a set of
   GGUF weights can be repacked into. A student has no weights to repack: it starts empty,
   and nothing prevents it from having an inside its teacher does not share. That is the
   whole appeal of distilling on logits rather than on hidden states, and refusing it here
   would throw away the only architectural freedom the method offers. */
static void emit_moe_student_header(const model_spec& s, const std::string& path,
    const student_shape& shape, const std::string& ns)
{
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write " + path);

    out << "// Generated by slm_distill_ex. Do not edit.\n"
        << "// Student of " << s.model_name << ", raised by distillation.\n"
        << "#ifndef SLM_STUDENT_MODEL_H_\n#define SLM_STUDENT_MODEL_H_\n\n"
        << "#include <dlib/dnn.h>\n\n"
        << "#define DLIB_STUDENT_IS_MOE 1\n\n"
        << "namespace " << ns << "\n{\n"
        << "    static const char* const MODEL_NAME = \"" << s.model_name << "\";\n\n"
        << "    constexpr long VOCAB_SIZE    = " << s.vocab_size << ";\n"
        << "    constexpr long NUM_LAYERS    = " << s.n_layers << ";\n"
        << "    constexpr long NUM_HEADS     = " << s.n_heads << ";\n"
        << "    constexpr long NUM_KVHEADS   = " << s.n_kv_heads << ";\n"
        << "    constexpr long EMBEDDING_DIM = " << s.d_model << ";\n"
        << "    constexpr long NUM_EXPERTS   = " << shape.experts << ";\n"
        << "    constexpr long EXPERTS_USED  = " << shape.experts_used << ";\n\n"
        << "    using config = dlib::gqa_moe_transformer_config<\n"
        << "        VOCAB_SIZE, NUM_LAYERS, NUM_HEADS, NUM_KVHEADS, EMBEDDING_DIM,\n"
        << "        NUM_EXPERTS, EXPERTS_USED>;\n"
        << "}\n\n#endif // SLM_STUDENT_MODEL_H_\n";
}

static void check_shape(const student_shape& s)
{
    if (s.width % s.heads != 0)
        throw std::runtime_error("the width must divide evenly among the heads: "
            + std::to_string(s.width) + " over " + std::to_string(s.heads));
    if (s.kv_heads > 0 && s.heads % s.kv_heads != 0)
        throw std::runtime_error("the query heads must group evenly over the key-value "
            "heads: " + std::to_string(s.heads) + " over " + std::to_string(s.kv_heads));
    if (s.layers <= 0 || s.width <= 0 || s.heads <= 0)
        throw std::runtime_error("layers, width and heads must all be positive");
    if (s.experts == 1)
        throw std::runtime_error("a mixture of one expert is a dense stack written the "
            "long way; pass --experts 0 or --experts 4");
    if (s.experts > 1 && s.experts_used > s.experts)
        throw std::runtime_error("more experts used than there are: "
            + std::to_string(s.experts_used) + " of " + std::to_string(s.experts));
}

// ---------------------------------------------------------------------------------------

/* Step 1: describe the student and write its header. With student_tokenizer, the student
   takes the tokenizer of that model instead of the teacher's, for a distillation on chunks. */
static int run_emit_student(const std::string& teacher_path, const student_shape& shape,
    const std::string& prefix, const std::string& ns, const std::string& student_tokenizer)
{
    check_shape(shape);

    cout << "Reading teacher: " << teacher_path << "\n";
    gguf_reader g(teacher_path);
    const model_spec teacher = detect_model(g);
    cout << "  name       : " << teacher.model_name << "\n"
         << "  vocabulary : " << teacher.vocab_size << "\n"
         << "  layers     : " << teacher.n_layers
         << ", width " << teacher.d_model << "\n";

    hf_tokenizer tok;
    tok.load_from_gguf(g);
    model_spec vocabulary = teacher;
    if (!student_tokenizer.empty())
    {
        gguf_reader sg(student_tokenizer);
        hf_tokenizer own;
        own.load_from_gguf(sg);
        tok = own;
        vocabulary.vocab_size = static_cast<long>(own.size());
        cout << "Student tokenizer: " << student_tokenizer << ", vocabulary " << own.size()
             << "\n  The student learns from chunks of text (--record-chunks, --train-chunks).\n";
    }

    model_spec student = spec_for_student(shape, vocabulary);
    student.n_experts = shape.experts;
    student.n_experts_used = shape.experts_used;
    const std::string header = prefix + ".h";
    if (shape.experts > 1) emit_moe_student_header(student, header, shape, ns);
    else                   emit_header(student, header, ns);
    cout << "\nStudent header : " << header << "\n"
         << "  layers     : " << student.n_layers << "\n"
         << "  width      : " << student.d_model
         << " (head dim " << student.head_dim << ")\n"
         << "  heads      : " << student.n_heads
         << " (key-value " << student.n_kv_heads << ")\n"
         << "  ffn hidden : " << student.d_ffn << "\n"
         << "  vocabulary : " << student.vocab_size
         << (student_tokenizer.empty() ? ", from the teacher" : ", its own") << "\n"
         << "  feed-forward: "
         << (shape.experts > 1
                ? "mixture of " + std::to_string(shape.experts) + " experts"
                : std::string("dense")) << "\n";

    const std::string tok_path = prefix + "_tokenizer.dat";
    serialize(tok_path) << tok;
    cout << "Tokenizer      : " << tok_path << "\n";
    cout << "  fingerprint  : " << tokenizer_fingerprint(tok) << "\n";

    /* A rough count, so that a shape can be judged before an hour is spent on it. The
       embedding table dominates a small student and is easy to forget. */
    const long emb = student.vocab_size * student.d_model;
    const long per_layer = 4 * student.d_model * student.d_model + 3 * student.d_model * student.d_ffn;
    cout << "\nAbout " << (2 * emb + student.n_layers * per_layer)
         << " parameters, of which " << (2 * emb) << " in the embedding table and the "
            "output projection.\n";

    /* Serving the student is a second build, not a second format.

       A program that runs a compiled model is compiled for one geometry. slm_gguf_import_ex
       built for a teacher cannot read a student's archive any more than it could read a
       stranger's: the weights are fine, the network they are poured into is not. Emitting
       the same student a second time under the name that program expects makes it
       readable, which is why the namespace is an option rather than a constant. */
    if (ns != "imported_model")
        cout << "\nTo serve this student later, emit it again for the serving program:\n"
             << "  --emit-student ... --header-namespace imported_model "
                "--out-prefix slm_imported_model\n"
             << "then rebuild slm_gguf_import_ex against that header.\n";
    cout << "\nCopy " << header << " next to the examples and rebuild to record.\n";
    return 0;
}

// ---------------------------------------------------------------------------------------

/* Step 2: run the teacher over the corpus and keep what it predicted. */
static int run_record(const std::string& teacher_path, const std::string& corpus_path,
    const std::string& out_path, long window, long top_k, long limit, bool supervised,
    bool mask_prompt, const std::string& system_prompt)
{
    cout << "Reading teacher: " << teacher_path << "\n";
    gguf_reader g(teacher_path);
    const model_spec spec = detect_model(g);
    hf_tokenizer tok;
    tok.load_from_gguf(g);
    cout << "  " << spec.model_name << ", vocabulary " << spec.vocab_size << "\n";

    std::vector<matrix<int, 0, 1>> X;
    std::vector<matrix<unsigned long, 0, 1>> Y;

    if (supervised)
    {
        const chat_template_formatter fmt = chat_template_formatter::for_tokenizer(
            tok, spec.model_name);
        std::vector<chat_record> records;
        load_chat_records(corpus_path, records);
        if (limit > 0 && static_cast<long>(records.size()) > limit)
            records.resize(static_cast<size_t>(limit));
        if (!system_prompt.empty())
            for (chat_record& r : records) r.system = system_prompt;
        cout << "  records    : " << records.size() << "\n";

        const std::vector<supervised_example> examples =
            encode_supervised_examples(tok, fmt, records);

        if (mask_prompt)
        {
            build_supervised_finetuning_dataset(examples, window,
                tok.pad_id() >= 0 ? tok.pad_id() : 0, IGNORE_LABEL,
                sequence_overflow_policy::truncate_prompt_head, X, Y);
        }
        else
        {
            /* Rendered through the teacher's chat template, then read straight through.

               Masking the prompt is right for supervised fine-tuning, where a model must
               not be taught to produce the user's question. It is wrong here. The teacher's
               prediction at a prompt position is language modelling of exactly the same
               quality as anywhere else, and dropping it throws away two fifths of a
               recording that costs hours. Worse, the markers that open and close a turn sit
               in the masked part: masked, the student never sees the teacher predict them,
               and never learns where an assistant's answer begins or ends.

               So the template is applied, and then the whole exchange is treated as text. */
            std::vector<std::vector<int>> flat;
            flat.reserve(examples.size());
            for (const supervised_example& e : examples)
            {
                std::vector<int> one;
                one.reserve(e.prompt.size() + e.response.size());
                one.insert(one.end(), e.prompt.begin(), e.prompt.end());
                one.insert(one.end(), e.response.begin(), e.response.end());
                flat.push_back(std::move(one));
            }
            build_causal_lm_dataset(flat, window, window,
                tok.pad_id() >= 0 ? tok.pad_id() : 0, IGNORE_LABEL, false, X, Y);
        }
    }
    else
    {
        std::vector<std::string> documents;
        load_document_corpus(corpus_path, documents);
        if (limit > 0 && static_cast<long>(documents.size()) > limit)
            documents.resize(static_cast<size_t>(limit));
        const std::vector<std::vector<int>> ids = tokenize_documents(tok, documents, true);
        size_t tokens = 0;
        for (const auto& d : ids) tokens += d.size();
        cout << "  documents  : " << documents.size() << ", " << tokens << " tokens\n";
        build_causal_lm_dataset(ids, window, window,
            tok.pad_id() >= 0 ? tok.pad_id() : 0, IGNORE_LABEL, true, X, Y);
    }

    if (X.empty()) { cerr << "Error: the corpus yielded no window.\n"; return 1; }

    const double bytes = distillation_bytes_per_window(window, top_k) * X.size();
    cout << "  windows    : " << X.size() << " of " << window << " tokens\n"
         << "  top-k      : " << top_k << "\n"
         << "  file size  : about " << (bytes / (1024.0 * 1024.0)) << " MB\n";

    cout << "\nLoading the teacher's weights...\n";
    /* Weights dequantized once, not once per window.

       The engine keeps quantized bytes in memory by default, expanding each matrix just in
       time, which is the right trade for a model answering one question. A recording pass
       is the opposite: the same matrices serve thousands of windows, and paying the
       expansion at every use makes that work dominate the pass on any device, since it
       happens before the arithmetic does. */
    runtime_transformer teacher;
    teacher.set_quantized_at_rest(false);
    teacher.load(g, spec, gguf_load_options());

    distillation_header head;
    head.tokenizer_id = tokenizer_fingerprint(tok);
    head.teacher_name = spec.model_name;
    head.vocab_size = spec.vocab_size;
    head.top_k = top_k;
    head.window_len = window;

    /* Interruptible, and the file survives it.

       A recording pass over a real corpus runs for hours. Losing all of it to an interrupt
       would make the pass an all-or-nothing bet, so the writer is closed properly on the
       way out: what was recorded stays usable, and the run can be resumed by recording the
       rest of the corpus into a second file and training on both. */
    dlib::signal_handler::setup();
    const auto started = std::chrono::steady_clock::now();
    distillation_writer out(out_path, head);
    long last_percent = -1;
    bool interrupted = false;
    record_distillation_traces(teacher, X, Y, top_k, IGNORE_LABEL, out,
        [&](long done, long total)
        {
            const long pct = 100 * done / total;
            if (pct != last_percent)
            {
                last_percent = pct;
                cout << "\r  recording  : " << pct << "%   " << std::flush;
            }
            if (dlib::signal_handler::is_triggered()) interrupted = true;
        }, [&]() { return interrupted; });
    const long written = out.finish();
    const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::steady_clock::now() - started).count();

    cout << "\r  recorded   : " << written << " of " << X.size() << " windows in "
         << elapsed << " s\n"
         << "Written to " << out_path << "\n";
    if (interrupted)
        cout << "Interrupted, but the file is complete and usable as far as it goes.\n"
             << "To cover the rest, record with a larger --limit into a second file and\n"
             << "train on both: recordings are read side by side, not one after the other.\n";
    return 0;
}

// ---------------------------------------------------------------------------------------

/* A window of a student with a tokenizer of its own: its tokens, its targets and the chunks
   the teacher scored, as a recording of chunks keeps them one after the other. */
struct chunk_window
{
    matrix<int, 0, 1> tokens;
    cross_tokenizer_target target;
};

inline void serialize(const chunk_window& w, std::ostream& out)
{
    dlib::serialize(w.tokens, out);
    dlib::serialize(w.target, out);
}

inline void deserialize(chunk_window& w, std::istream& in)
{
    dlib::deserialize(w.tokens, in);
    dlib::deserialize(w.target, in);
}

static const char* const chunk_recording_version = "slm_distill_chunks_1";

/* The byte at which each token ends in the text the tokens write, empty when they do not
   write it back: a tokenizer that normalizes its text names no part of it. */
static std::vector<long> token_ends(const hf_tokenizer& tok, const std::vector<int>& ids,
    const std::string& text)
{
    std::vector<long> ends;
    std::string back;
    for (int id : ids)
    {
        back += tok.token_bytes(id);
        ends.push_back(static_cast<long>(back.size()));
    }
    if (back != text) ends.clear();
    return ends;
}

/* Step 2 for a student with a tokenizer of its own. Each document is cut into the student's
   windows, window tokens apart, as build_causal_lm_dataset() cuts a stream, the student's end
   of document closing its last one. The teacher then reads the text of each window from the
   window's first token, behind its own opening token when it has one: the student reads a
   window from its first token as well, so that both probabilities of a chunk are taken after
   the same text. The chunks both tokenizations write alike in that text take the probability
   the teacher gives them, and the window keeps the student's targets and those chunks. */
static int run_record_chunks(const std::string& teacher_path, const std::string& corpus_path,
    const std::string& tokenizer_path, const std::string& out_path, long window,
    long teacher_window, long limit)
{
    if (window < 2) { cerr << "Error: --window must be 2 at least.\n"; return 1; }
    cout << "Reading teacher: " << teacher_path << "\n";
    gguf_reader g(teacher_path);
    const model_spec spec = detect_model(g);
    hf_tokenizer teacher_tok;
    teacher_tok.load_from_gguf(g);
    hf_tokenizer student_tok;
    { std::ifstream fin(tokenizer_path, std::ios::binary);
      if (!fin) { cerr << "Error: cannot open " << tokenizer_path << "\n"; return 1; }
      deserialize(student_tok, fin); }
    cout << "  " << spec.model_name << ", vocabulary " << spec.vocab_size
         << "; the student's has " << student_tok.size() << "\n";

    const bool teacher_bos = teacher_tok.add_bos_default() && teacher_tok.bos_id() >= 0;
    if (teacher_window < (teacher_bos ? 3 : 2))
    { cerr << "Error: --teacher-window must be " << (teacher_bos ? 3 : 2) << " at least.\n"; return 1; }

    std::vector<std::string> documents;
    load_document_corpus(corpus_path, documents);
    if (limit > 0 && static_cast<long>(documents.size()) > limit)
        documents.resize(static_cast<size_t>(limit));

    cout << "\nLoading the teacher's weights...\n";
    runtime_transformer teacher;
    teacher.set_quantized_at_rest(false);
    teacher.load(g, spec, gguf_load_options());

    std::ofstream out(out_path, std::ios::binary);
    if (!out) { cerr << "Error: cannot write " << out_path << "\n"; return 1; }
    serialize(std::string(chunk_recording_version), out);
    serialize(tokenizer_fingerprint(student_tok), out);
    serialize(spec.model_name, out);
    serialize(window, out);
    out.flush();
    if (!out) { cerr << "Error: cannot write " << out_path << "\n"; return 1; }

    /* Each document starts the student's stream with its opening token, and ends it with its
       end of document, when its tokenizer has them, as the student will read and write it once
       served. */
    const bool student_bos = student_tok.add_bos_default() && student_tok.bos_id() >= 0;
    const int padding = student_tok.pad_id() >= 0 ? student_tok.pad_id() : 0;
    dlib::signal_handler::setup();
    const auto started = std::chrono::steady_clock::now();
    long windows = 0, chunks = 0, positions = 0, skipped = 0, parted = 0;
    bool interrupted = false, written_whole = true;
    std::vector<int> t_in;
    std::vector<float> lp;
    for (size_t d = 0; d < documents.size(); ++d)
    {
        const std::string& text = documents[d];
        const std::vector<int> s_ids = student_tok.encode(text, false, false, false, false);
        const std::vector<long> s_ends = token_ends(student_tok, s_ids, text);
        if (s_ids.empty()) continue;
        if (s_ends.empty()) ++skipped;

        std::vector<int> stream;
        if (student_bos) stream.push_back(student_tok.bos_id());
        stream.insert(stream.end(), s_ids.begin(), s_ids.end());
        if (student_tok.eos_id() >= 0) stream.push_back(student_tok.eos_id());
        // Text token k of the document is token k + o of the stream.
        const long o = student_bos ? 1 : 0;
        const long n = static_cast<long>(stream.size());
        const long text_tokens = static_cast<long>(s_ids.size());
        for (long start = 0; start + 1 < n; start += window)
        {
            chunk_window w;
            w.tokens.set_size(window);
            w.target.hard.set_size(window);
            for (long t = 0; t < window; ++t)
            {
                const long at = start + t;
                w.tokens(t) = at < n ? stream[static_cast<size_t>(at)] : padding;
                w.target.hard(t) = at + 1 < n ? static_cast<unsigned long>(stream[static_cast<size_t>(at + 1)])
                    : IGNORE_LABEL;
            }

            /* The text tokens [a, b] of the window, from its first token to its last target,
               and the bytes they write. Position t predicts stream token start + t + 1, so that
               text token k takes position k + o - start - 1; the first token of a window that
               does not open with the opening token is read, never predicted. */
            const long a = std::max(0L, start - o);
            const long b = std::min(std::min(start + window, n - 1) - o, text_tokens - 1);
            if (!s_ends.empty() && b >= a)
            {
                const long from = a == 0 ? 0 : s_ends[static_cast<size_t>(a - 1)];
                const std::string part = text.substr(static_cast<size_t>(from),
                    static_cast<size_t>(s_ends[static_cast<size_t>(b)] - from));
                std::vector<long> part_ends;
                for (long k = a; k <= b; ++k)
                    part_ends.push_back(s_ends[static_cast<size_t>(k)] - from);
                const std::vector<int> t_ids = teacher_tok.encode(part, false, false, false, false);
                const std::vector<long> t_ends = token_ends(teacher_tok, t_ids, part);
                if (t_ends.empty())
                {
                    ++skipped;
                }
                else
                {
                    t_in.clear();
                    if (teacher_bos) t_in.push_back(teacher_tok.bos_id());
                    t_in.insert(t_in.end(), t_ids.begin(), t_ids.end());
                    if (static_cast<long>(t_in.size()) > teacher_window) ++parted;
                    score_text_tokens(teacher, t_in, teacher_window, lp, teacher_bos);
                    const size_t shift = teacher_bos ? 1 : 0;
                    const bool first_read = a + o == start;
                    /* The byte of the document after the text of the window: a window that ends in
                       the middle of a word keeps no chunk of the piece of the word it ends with. The
                       chunk that opens a window whose first token is a token of the text is skipped
                       below, that token being read, never predicted, and with it the piece of a word
                       the window may open with. */
                    const int next = b + 1 < text_tokens ?
                        static_cast<unsigned char>(text[static_cast<size_t>(s_ends[static_cast<size_t>(b)])]) : -1;
                    for (const token_chunk& c : align_token_chunks(part, t_ends, part_ends, true, next))
                    {
                        if (first_read && c.student_begin == 0) continue;
                        double sum = 0;
                        for (long k = c.teacher_begin; k < c.teacher_end; ++k)
                            sum += lp[static_cast<size_t>(k) + shift];
                        if (!std::isfinite(sum)) continue;
                        chunk_target ct;
                        ct.begin = a + c.student_begin + o - start - 1;
                        ct.end = a + c.student_end + o - start - 1;
                        ct.teacher_log_prob = static_cast<float>(sum);
                        w.target.chunks.push_back(ct);
                        positions += ct.end - ct.begin;
                    }
                }
            }
            chunks += static_cast<long>(w.target.chunks.size());
            /* Each window is written whole before the next one is read, so that a failure of the
               disk or a stop leaves a recording that trains on the windows before it. */
            std::ostringstream one(std::ios::binary);
            serialize(w, one);
            const std::string bytes = one.str();
            out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
            out.flush();
            if (!out) { written_whole = false; break; }
            ++windows;
            if (dlib::signal_handler::is_triggered()) { interrupted = true; break; }
        }
        cout << "\r  documents  : " << (d + 1) << "/" << documents.size() << "   " << std::flush;
        if (interrupted || !written_whole) break;
    }
    out.flush();
    if (!written_whole || !out)
    {
        cerr << "\nError: " << out_path << " could not be written whole (a full disk?); the " << windows
             << " windows before the failure are kept.\n";
        return 1;
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::steady_clock::now() - started).count();
    cout << "\n  recorded   : " << windows << " windows of " << window << " tokens in " << elapsed << " s\n"
         << "  chunks     : " << chunks << ", "
         << (windows > 0 ? 100.0 * positions / (static_cast<double>(windows) * window) : 0.0)
         << " % of the positions\n";
    if (skipped > 0)
        cout << "  " << skipped << " documents or windows whose tokens of one model do not write their text "
                "back carry no chunk\n";
    if (parted > 0)
        cout << "  " << parted << " windows whose text takes more than --teacher-window tokens of the teacher, "
                "read in parts\n";
    cout << "Written to " << out_path << "\n";
    if (interrupted)
        cout << "Interrupted after window " << windows << ": the recording holds the windows written before the "
                "stop, and trains as it stands.\n";
    return 0;
}

// ---------------------------------------------------------------------------------------

#ifdef WITH_STUDENT_MODEL

/* The student's own network, with the distillation loss in place of the ordinary one.

   config::network_type would give the cross-entropy head, which is what a plain training
   run wants; here the head has to read soft targets. Everything below it is identical, so
   what this network serializes is exactly what slm_gguf_import_ex deserializes: the
   student is a model of this library from its first step, not a special case. */
#ifdef DLIB_STUDENT_IS_MOE
/* The mixture keeps its own stack; only the head changes, and it changes the same way. */
using student_head = linear<student_model::VOCAB_SIZE,
    rms_norm<typename student_model::config::template transformer_stack<
        student_model::NUM_LAYERS, dlib::training_mode_tag,
        embeddings<student_model::VOCAB_SIZE, student_model::EMBEDDING_DIM,
        input<matrix<int, 0, 1>>>>>>;
#else
using student_head = linear_no_bias<student_model::VOCAB_SIZE,
    rms_norm<typename student_model::config::subnet>>;
#endif
using train_net = loss_distillation_per_token<student_head>;

/* Step 3: train the student on the recording. */
static int run_train(const std::vector<std::string>& trace_paths, const std::string& tok_path,
    const std::string& out_path, const std::string& load_path, long epochs, long batch,
    double lr, double temperature, double alpha, long patience, long valid_windows,
    const std::string& sync_file)
{
    hf_tokenizer tok;
    { std::ifstream fin(tok_path, std::ios::binary);
      if (!fin) { cerr << "Error: cannot open " << tok_path << "\n"; return 1; }
      deserialize(tok, fin); }

    /* Several recordings are read side by side rather than one after the other.

       A student raised on prose and then on conversation forgets the prose while it learns
       the conversation: that is the ordinary catastrophic forgetting, and chaining two
       corpora walks straight into it. Interleaving them means every part of the training
       sees both, so the student ends up able to do both.

       Batches are taken from each recording in turn. The overall proportion is therefore
       exactly the ratio of the file sizes, which is how the mixture is chosen: record more
       of what should weigh more. */
    std::vector<std::unique_ptr<distillation_reader>> traces;
    for (const std::string& path : trace_paths)
    {
        traces.emplace_back(new distillation_reader(path));
        const distillation_header& h = traces.back()->header();
        cout << "Traces      : " << path << "\n"
             << "  teacher   : " << h.teacher_name << "\n"
             << "  vocabulary: " << h.vocab_size << "\n"
             << "  window    : " << h.window_len << ", top-k " << h.top_k << "\n"
             << "  windows   : " << h.windows << "\n";

        try { traces.back()->check_tokenizer(tok); }
        catch (const std::exception& e) { cerr << "Error: " << e.what() << "\n"; return 1; }

        if (h.vocab_size != student_model::VOCAB_SIZE)
        {
            cerr << "Error: '" << path << "' carries a vocabulary of " << h.vocab_size
                 << " and the compiled student expects " << student_model::VOCAB_SIZE
                 << ".\nRegenerate the student header from the same teacher.\n";
            return 1;
        }
        if (h.vocab_size != traces.front()->header().vocab_size)
        {
            cerr << "Error: '" << path << "' and '" << trace_paths.front()
                 << "' disagree on the vocabulary; they cannot be mixed.\n";
            return 1;
        }
    }
    /* No window check here, and it is worth saying why rather than leaving a silence.

       Neither configuration carries a compile-time context length: the positional tables
       are sized when the network first runs, so a student reads whatever window it is
       given. What bounds the window is memory and the quadratic cost of attention, not the
       type. The trace header still records the window, because a reader has to know what
       shape the file holds, but there is nothing to refuse it against. */

    train_net net;

    /* A student already raised can be raised further.

       Nothing about distillation makes a second pass destructive in itself: the weights are
       ordinary parameters and the objective is the same. What is destructive is a second
       corpus that is narrower than the first, because the student will fit it and forget
       what it no longer sees. The remedy is the one the mixing of recordings already
       applies, and it holds across runs too: keep the earlier recordings in the list rather
       than replacing them.

       The vocabulary cannot change between runs, and the fingerprint carried by every
       recording is what enforces it. */
    if (!load_path.empty())
    {
        model_archive_info prior;
        hf_tokenizer prior_tok;
        try
        {
            load_model_archive(load_path, net.subnet(), prior_tok, prior, false);
        }
        catch (const std::exception& e)
        { cerr << "Error: " << e.what() << "\n"; return 1; }

        if (tokenizer_fingerprint(prior_tok) != tokenizer_fingerprint(tok))
        {
            cerr << "Error: '" << load_path << "' was raised on another tokenizer than the "
                    "one given here.\nA student cannot change vocabulary between runs.\n";
            return 1;
        }
        cout << "Resuming    : " << prior.model_name << " from " << load_path << "\n";
    }

    net.loss_details().set_ignore_index(static_cast<long>(IGNORE_LABEL));
    net.loss_details().set_temperature(temperature);
    net.loss_details().set_alpha(alpha);

    cout << "\nStudent     : " << student_model::config::model_info::describe() << "\n"
         << "  soft/hard : alpha " << alpha << ", temperature " << temperature << "\n";

    const float weight_decay = 0.01f, beta1 = 0.9f, beta2 = 0.95f;
    dnn_trainer<train_net, adamw> trainer(net, adamw(weight_decay, beta1, beta2));
    trainer.set_learning_rate(lr);
    trainer.set_min_learning_rate(lr * 1e-3);
    trainer.set_mini_batch_size(static_cast<unsigned long>(batch));
    trainer.set_learning_rate_shrink_factor(0.1);
    trainer.set_iterations_without_progress_threshold(patience);
    trainer.be_verbose();
    if (!sync_file.empty())
        trainer.set_synchronization_file(sync_file, std::chrono::minutes(10));

    /* The experts and the gate of a mixture-of-experts student, like the transition
       networks of an adaptive computation layer, are updated by their layers with
       solvers of their own, out of the trainer's reach. The context hands those solvers
       the trainer's settings here, and its rate at every step, so that they train as
       the rest of the network does. */
    network_context::set_optimizer_params(weight_decay, beta1, beta2);

    /* A slice of the recording is held back and never trained on.

       Without it the only number a run reports is its own training loss, which falls
       whether the student is learning the corpus or memorizing it, and which cannot be
       compared between two runs on different mixtures. Measured before the first step, it
       also gives the baseline the final number means nothing without: a student that starts
       at four and ends at two has done something, one that starts at two has not. */
    std::vector<distillation_window> held;
    traces.front()->read(valid_windows, held);
    cout << "  held out  : " << held.size() << " windows, never trained on\n";

    auto measure = [&](train_net& net) {
        if (held.empty()) return 0.0;
        double total = 0.0;
        std::vector<matrix<int, 0, 1>> bx;
        std::vector<distillation_target> by;
        for (size_t i = 0; i < held.size(); i += static_cast<size_t>(batch))
        {
            const size_t upto = std::min(i + static_cast<size_t>(batch), held.size());
            bx.clear(); by.clear();
            for (size_t k = i; k < upto; ++k)
            {
                bx.push_back(held[k].tokens);
                distillation_target t;
                t.hard = current_targets(held[k].hard); t.ids = held[k].ids; t.logits = held[k].logits;
                by.push_back(std::move(t));
            }
            total += net.compute_loss(bx.begin(), bx.end(), by.begin())
                   * static_cast<double>(upto - i);
        }
        return total / static_cast<double>(held.size());
    };

    cout << "  loss before training : " << measure(trainer.get_net(force_flush_to_disk::no))
         << "  (on the held-out windows)\n";

    dlib::signal_handler::setup();
    const auto started = std::chrono::steady_clock::now();
    bool interrupted = false;
    std::vector<distillation_window> chunk;
    std::vector<matrix<int, 0, 1>> bx;
    std::vector<distillation_target> by;

    for (long e = 0; e < epochs; ++e)
    {
        for (auto& r : traces) r->rewind();
        long seen = 0;
        /* Read a batch's worth at a time: a recording of a real corpus does not fit in
           memory, and holding one batch is all the training loop ever needs. */
        /* Drawn from whichever recording is furthest from being finished, so that all of
           them run out together.

           Strict alternation was the obvious schedule and the wrong one: the shorter file
           runs dry first and the tail of every epoch is made of a single corpus. When the
           two corpora differ in difficulty, and prose and templated records certainly do,
           that tail shifts the running loss upward at the end of each epoch, and a plateau
           detector reads the shift as divergence and reloads a checkpoint. The mixture is
           unchanged; only its spread over the epoch is fixed. */
        while (true)
        {
            /* The largest remaining *fraction*, not the largest remaining count: the
               count alone would empty the big file first and leave the small one for the
               end, which is the same homogeneous stretch moved elsewhere. Compared by
               cross-multiplication to keep it in integers. */
            size_t who = traces.size();
            for (size_t i = 0; i < traces.size(); ++i)
            {
                if (traces[i]->remaining() <= 0) continue;
                if (who == traces.size()) { who = i; continue; }
                const long ri = traces[i]->remaining(), ti = traces[i]->header().windows;
                const long rw = traces[who]->remaining(), tw = traces[who]->header().windows;
                if (ri * tw > rw * ti) who = i;
            }
            if (who == traces.size()) break;
            if (traces[who]->read(batch, chunk) == 0) break;

            bx.clear();
            by.clear();
            for (const distillation_window& w : chunk)
            {
                bx.push_back(w.tokens);
                distillation_target t;
                t.hard = current_targets(w.hard);
                t.ids = w.ids;
                t.logits = w.logits;
                by.push_back(std::move(t));
            }
            network_context::set_learning_rate(trainer.get_learning_rate());
            trainer.train_one_step(bx, by);
            seen += static_cast<long>(chunk.size());
            if (trainer.get_learning_rate() < trainer.get_min_learning_rate()) break;
            if (dlib::signal_handler::is_triggered()) { interrupted = true; break; }
        }
        train_net& current = trainer.get_net(force_flush_to_disk::no);
        cout << "  epoch " << (e + 1) << "/" << epochs
             << "  windows " << seen
             << "  learning rate " << trainer.get_learning_rate()
             << "  average loss " << trainer.get_average_loss()
             << "  held-out " << measure(current) << "\n";
        trainer.clear_average_loss();
        if (interrupted)
        {
            /* Interrupted, not abandoned. What the student has learned is written out, so
               that hours of training are not lost to a keystroke, and --load carries on
               from there. */
            cout << "  interrupted; the student is written as it stands\n";
            break;
        }
        if (trainer.get_learning_rate() < trainer.get_min_learning_rate())
        {
            cout << "  stopped early: the learning rate reached its floor\n";
            break;
        }
    }

    trainer.get_net();
    net.clean();
    const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::steady_clock::now() - started).count();
    cout << "  trained in  : " << elapsed << " s\n";

    model_archive_info info;
    info.model_name = student_model::MODEL_NAME;
    info.has_vision = false;
    save_model_archive(out_path, info, net.subnet(), tok);
    cout << "\nWritten to " << out_path << "\n";
#ifdef DLIB_STUDENT_IS_MOE
    cout << "This student routes to a mixture of experts, which slm_gguf_import_ex cannot\n"
            "read: its compiled network is dense. Serving a mixture needs a serving program\n"
            "built against this same header, which does not exist yet.\n";
#else
    cout << "It loads with slm_gguf_import_ex --load " << out_path << " --chat\n";
#endif
    return 0;
}

/* Step 3 for a student with a tokenizer of its own: its targets and the chunks of the
   teacher, mixed by alpha, the chunk term sharpened or flattened by the temperature. */
using chunk_net = loss_cross_tokenizer_distillation<student_head>;

/* The windows of a recording of chunks, appended to windows. A recording cut short, by a full
   disk or a stop in the middle of a window, keeps the windows before the cut. */
static bool read_chunk_recording(const std::string& path, const hf_tokenizer& tok, long& window,
    std::string& teacher_name, std::vector<chunk_window>& windows)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) { cerr << "Error: cannot open " << path << "\n"; return false; }
    std::string version, fingerprint;
    long this_window = 0;
    try
    {
        deserialize(version, in);
        if (version != chunk_recording_version)
        { cerr << "Error: '" << path << "' is no recording of chunks.\n"; return false; }
        deserialize(fingerprint, in);
        deserialize(teacher_name, in);
        deserialize(this_window, in);
    }
    catch (const std::exception&)
    { cerr << "Error: '" << path << "' is no recording of chunks.\n"; return false; }
    if (fingerprint != tokenizer_fingerprint(tok))
    { cerr << "Error: '" << path << "' was recorded for another tokenizer.\n"; return false; }
    if (window != 0 && this_window != window)
    {
        cerr << "Error: '" << path << "' holds windows of " << this_window << " tokens and the recording "
                "before it of " << window << ": the windows of one batch have one length.\n";
        return false;
    }
    window = this_window;
    const size_t before = windows.size();
    long chunks = 0;
    while (in.peek() != EOF)
    {
        chunk_window w;
        try { deserialize(w, in); }
        catch (const std::exception&)
        {
            cout << "  '" << path << "' ends in the middle of a window: the windows before it are kept\n";
            break;
        }
        if (w.tokens.size() != window || w.target.hard.size() != window)
        { cerr << "Error: '" << path << "' holds a window of another length.\n"; return false; }
        w.target.hard = current_targets(w.target.hard);
        chunks += static_cast<long>(w.target.chunks.size());
        windows.push_back(std::move(w));
    }
    cout << "Chunks      : " << path << "\n"
         << "  teacher   : " << teacher_name << "\n"
         << "  windows   : " << (windows.size() - before) << " of " << window << " tokens, " << chunks
         << " chunks\n";
    return true;
}

static int run_train_chunks(const std::vector<std::string>& trace_paths, const std::string& tok_path,
    const std::string& out_path, const std::string& load_path, long epochs, long batch, double lr,
    double temperature, double alpha, long patience, long valid_windows, const std::string& sync_file)
{
    hf_tokenizer tok;
    { std::ifstream fin(tok_path, std::ios::binary);
      if (!fin) { cerr << "Error: cannot open " << tok_path << "\n"; return 1; }
      deserialize(tok, fin); }
    if (static_cast<long>(tok.size()) != student_model::VOCAB_SIZE)
    { cerr << "Error: the tokenizer holds " << tok.size() << " tokens and the compiled student "
           << student_model::VOCAB_SIZE << ".\n"; return 1; }

    /* Every recording is read into memory, and the windows of all of them are shuffled
       together at each epoch: the student sees the mixture throughout, as run_train() makes
       it see its recordings side by side. The held-out windows come from the first one. */
    std::vector<chunk_window> windows;
    long window = 0;
    size_t first_count = 0;
    for (const std::string& path : trace_paths)
    {
        std::string teacher_name;
        if (!read_chunk_recording(path, tok, window, teacher_name, windows)) return 1;
        if (first_count == 0) first_count = windows.size();
    }
    if (windows.empty()) { cerr << "Error: the recordings hold no window.\n"; return 1; }

    chunk_net net;
    if (!load_path.empty())
    {
        model_archive_info prior;
        hf_tokenizer prior_tok;
        try { load_model_archive(load_path, net.subnet(), prior_tok, prior, false); }
        catch (const std::exception& e) { cerr << "Error: " << e.what() << "\n"; return 1; }
        if (tokenizer_fingerprint(prior_tok) != tokenizer_fingerprint(tok))
        { cerr << "Error: '" << load_path << "' was raised on another tokenizer.\n"; return 1; }
        cout << "Resuming    : " << prior.model_name << " from " << load_path << "\n";
    }
    net.loss_details().set_ignore_index(static_cast<long>(IGNORE_LABEL));
    net.loss_details().set_temperature(temperature);
    net.loss_details().set_alpha(alpha);
    cout << "\nStudent     : " << student_model::config::model_info::describe() << "\n"
         << "  chunks/targets : alpha " << alpha << ", temperature " << temperature << "\n";

    const float weight_decay = 0.01f, beta1 = 0.9f, beta2 = 0.95f;
    dnn_trainer<chunk_net, adamw> trainer(net, adamw(weight_decay, beta1, beta2));
    trainer.set_learning_rate(lr);
    trainer.set_min_learning_rate(lr * 1e-3);
    trainer.set_mini_batch_size(static_cast<unsigned long>(batch));
    trainer.set_learning_rate_shrink_factor(0.1);
    trainer.set_iterations_without_progress_threshold(patience);
    trainer.be_verbose();
    if (!sync_file.empty())
        trainer.set_synchronization_file(sync_file, std::chrono::minutes(10));
    network_context::set_optimizer_params(weight_decay, beta1, beta2);

    // The first windows of the first recording are held back and never trained on.
    const size_t held = std::min(first_count / 2, static_cast<size_t>(std::max(0L, valid_windows)));
    auto measure = [&](chunk_net& n) {
        if (held == 0) return 0.0;
        double total = 0;
        std::vector<matrix<int, 0, 1>> bx;
        std::vector<cross_tokenizer_target> by;
        for (size_t i = 0; i < held; i += static_cast<size_t>(batch))
        {
            const size_t upto = std::min(held, i + static_cast<size_t>(batch));
            bx.clear(); by.clear();
            for (size_t k = i; k < upto; ++k) { bx.push_back(windows[k].tokens); by.push_back(windows[k].target); }
            total += n.compute_loss(bx.begin(), bx.end(), by.begin()) * static_cast<double>(upto - i);
        }
        return total / static_cast<double>(held);
    };
    cout << "  held out  : " << held << " windows, loss before training " << measure(net) << "\n";

    dlib::signal_handler::setup();
    const auto started = std::chrono::steady_clock::now();
    dlib::rand rnd;
    std::vector<size_t> order;
    for (size_t k = held; k < windows.size(); ++k) order.push_back(k);
    std::vector<matrix<int, 0, 1>> bx;
    std::vector<cross_tokenizer_target> by;
    bool interrupted = false;
    for (long e = 0; e < epochs; ++e)
    {
        for (size_t i = order.size(); i > 1; --i)
            std::swap(order[i - 1], order[rnd.get_random_64bit_number() % i]);
        for (size_t i = 0; i < order.size(); i += static_cast<size_t>(batch))
        {
            bx.clear(); by.clear();
            for (size_t k = i; k < std::min(order.size(), i + static_cast<size_t>(batch)); ++k)
            {
                bx.push_back(windows[order[k]].tokens);
                by.push_back(windows[order[k]].target);
            }
            network_context::set_learning_rate(trainer.get_learning_rate());
            trainer.train_one_step(bx, by);
            if (trainer.get_learning_rate() < trainer.get_min_learning_rate()) break;
            if (dlib::signal_handler::is_triggered()) { interrupted = true; break; }
        }
        cout << "  epoch " << (e + 1) << "/" << epochs << "  learning rate " << trainer.get_learning_rate()
             << "  average loss " << trainer.get_average_loss()
             << "  held-out " << measure(trainer.get_net(force_flush_to_disk::no)) << "\n";
        trainer.clear_average_loss();
        if (interrupted)
        {
            cout << "  interrupted; the student is written as it stands\n";
            break;
        }
        if (trainer.get_learning_rate() < trainer.get_min_learning_rate())
        {
            cout << "  stopped early: the learning rate reached its floor\n";
            break;
        }
    }
    trainer.get_net();
    net.clean();
    const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::steady_clock::now() - started).count();
    cout << "  trained in  : " << elapsed << " s\n";
    model_archive_info info;
    info.model_name = student_model::MODEL_NAME;
    info.has_vision = false;
    save_model_archive(out_path, info, net.subnet(), tok);
    cout << "\nWritten to " << out_path << ", with the student's own tokenizer.\n";
    return 0;
}

#endif // WITH_STUDENT_MODEL

// ---------------------------------------------------------------------------------------

int main(int argc, char** argv)
{
    try
    {
        command_line_parser parser;
        parser.add_option("teacher", "Teacher model, a .gguf container", 1);
        parser.add_option("emit-student", "Write the student header and stop");
        parser.add_option("out-prefix", "Prefix of the generated files (default: slm_student_model)", 1);
        parser.add_option("header-namespace", "Namespace of the generated header; use "
            "imported_model to build a serving program against it (default: student_model)", 1);
        parser.add_option("layers", "Student blocks (default: 12)", 1);
        parser.add_option("width", "Student embedding width (default: 512)", 1);
        parser.add_option("heads", "Student attention heads (default: 8)", 1);
        parser.add_option("kv-heads", "Student key-value heads; 0 means as many as heads (default: 2)", 1);
        parser.add_option("ffn", "Student feed-forward width; 0 derives the usual 8/3 ratio", 1);
        parser.add_option("rope-base", "RoPE frequency base of the student (default: 10000)", 1);
        parser.add_option("experts", "Student experts per block; 0 keeps a dense stack (default: 0)", 1);
        parser.add_option("experts-used", "Experts routed to per token; 0 lets the configuration derive it", 1);
        parser.add_option("student-tokenizer", "A .gguf model whose tokenizer the student takes instead of the "
            "teacher's, for a distillation on chunks of text; its weights are not read", 1);

        parser.add_option("corpus", "Text the teacher will be questioned over", 1);
        parser.add_option("supervised", "Read the corpus as question-and-answer records");
        parser.add_option("mask-prompt", "Record only the answer positions of a supervised corpus; off by default");
        parser.add_option("system", "System block forced on every supervised record", 1);
        parser.add_option("record", "Where to write the traces", 1);
        parser.add_option("window", "Tokens per window; must fit the student (default: 512)", 1);
        parser.add_option("top-k", "Teacher entries kept per position (default: 64)", 1);
        parser.add_option("limit", "Stop after this many documents or records; 0 reads them all", 1);
        parser.add_option("record-chunks", "Where to write the chunks the teacher scores for a student with a "
            "tokenizer of its own (needs --tokenizer)", 1);
        parser.add_option("teacher-window", "Tokens the teacher reads at once; the text of a window of the "
            "student that takes more is read in parts that overlap (default: 1024)", 1);

        parser.add_option("traces", "Recording to train on; repeat it to mix several, "
            "which is how a student learns prose and conversation at once instead of "
            "forgetting one while it learns the other", 1);
        parser.add_option("tokenizer", "Tokenizer written beside the student header", 1);
        parser.add_option("train", "Train the student on the traces");
        parser.add_option("train-chunks", "Train a student with a tokenizer of its own on a recording of chunks");
        parser.add_option("load", "Student archive to carry on from, instead of starting "
            "from an untrained network", 1);
        parser.add_option("out", "Where to write the student (default: student.dat)", 1);
        parser.add_option("epochs", "Passes over the traces (default: 3)", 1);
        parser.add_option("batch-size", "Windows per step (default: 4)", 1);
        parser.add_option("learning-rate", "Initial learning rate (default: 3e-4)", 1);
        parser.add_option("temperature", "Softens both distributions (default: 2; 100 for the chunks)", 1);
        parser.add_option("alpha", "Weight of the teacher against the corpus (default: 0.9; 0.5 for the chunks)", 1);
        parser.add_option("patience", "Steps without progress before the rate is lowered (default: 2000)", 1);
        parser.add_option("valid-windows", "Windows held back from the first recording and "
            "never trained on; 0 disables the measure (default: 64)", 1);
        parser.add_option("sync", "Trainer synchronization file", 1);
        parser.add_option("h", "Display this help message");
        parser.parse(argc, argv);

        if (parser.option("h") || argc == 1)
        {
            cout << "Raise a model by distillation, in three steps.\n\n";
            parser.print_options();
            cout << "\nSteps:\n"
                 << "  1. slm_distill_ex --teacher t.gguf --emit-student --layers 12 "
                    "--width 512 --out-prefix slm_student_model\n"
                 << "     then copy slm_student_model.h next to the examples and rebuild\n"
                 << "  2. slm_distill_ex --teacher t.gguf --corpus corpus.txt "
                    "--record traces.bin --window 512 --top-k 64\n"
                 << "  3. slm_distill_ex --traces flat.bin --traces chat.bin --tokenizer "
                    "slm_student_model_tokenizer.dat --train --out student.dat\n"
                 << "\nA student with a tokenizer of its own:\n"
                 << "  1. slm_distill_ex --teacher t.gguf --emit-student --student-tokenizer s.gguf "
                    "--layers 12 --width 512\n"
                 << "  2. slm_distill_ex --teacher t.gguf --corpus corpus.txt --record-chunks chunks.bin "
                    "--tokenizer slm_student_model_tokenizer.dat\n"
                 << "  3. slm_distill_ex --traces chunks.bin --tokenizer slm_student_model_tokenizer.dat "
                    "--train-chunks --out student.dat\n";
            return 0;
        }

        const std::string prefix = get_option(parser, "out-prefix",
            std::string("slm_student_model"));

        if (parser.option("emit-student"))
        {
            if (!parser.option("teacher"))
            { cerr << "Error: --emit-student needs --teacher for the vocabulary.\n"; return 1; }
            student_shape shape;
            shape.layers = get_option(parser, "layers", 12L);
            shape.width = get_option(parser, "width", 512L);
            shape.heads = get_option(parser, "heads", 8L);
            shape.kv_heads = get_option(parser, "kv-heads", 2L);
            shape.ffn = get_option(parser, "ffn", 0L);
            shape.rope_base = get_option(parser, "rope-base", 10000.0);
            shape.experts = get_option(parser, "experts", 0L);
            shape.experts_used = get_option(parser, "experts-used", 0L);
            return run_emit_student(parser.option("teacher").argument(), shape, prefix,
                get_option(parser, "header-namespace", std::string("student_model")),
                get_option(parser, "student-tokenizer", std::string()));
        }

        if (parser.option("record"))
        {
            if (!parser.option("teacher") || !parser.option("corpus"))
            { cerr << "Error: --record needs --teacher and --corpus.\n"; return 1; }
            return run_record(parser.option("teacher").argument(),
                parser.option("corpus").argument(),
                parser.option("record").argument(),
                get_option(parser, "window", 512L),
                get_option(parser, "top-k", 64L),
                get_option(parser, "limit", 0L),
                parser.option("supervised") != 0,
                parser.option("mask-prompt") != 0,
                get_option(parser, "system", std::string()));
        }

        if (parser.option("record-chunks"))
        {
            if (!parser.option("teacher") || !parser.option("corpus") || !parser.option("tokenizer"))
            { cerr << "Error: --record-chunks needs --teacher, --corpus and --tokenizer.\n"; return 1; }
            return run_record_chunks(parser.option("teacher").argument(),
                parser.option("corpus").argument(),
                parser.option("tokenizer").argument(),
                parser.option("record-chunks").argument(),
                get_option(parser, "window", 512L),
                get_option(parser, "teacher-window", 1024L),
                get_option(parser, "limit", 0L));
        }

        if (parser.option("train-chunks"))
        {
#ifdef WITH_STUDENT_MODEL
            if (!parser.option("traces") || !parser.option("tokenizer"))
            { cerr << "Error: --train-chunks needs --traces and --tokenizer.\n"; return 1; }
            std::vector<std::string> chunk_paths;
            for (unsigned long i = 0; i < parser.option("traces").count(); ++i)
                chunk_paths.push_back(parser.option("traces").argument(0, i));
            return run_train_chunks(chunk_paths,
                parser.option("tokenizer").argument(),
                get_option(parser, "out", std::string("student.dat")),
                get_option(parser, "load", std::string()),
                get_option(parser, "epochs", 3L),
                get_option(parser, "batch-size", 4L),
                get_option(parser, "learning-rate", 3e-4),
                get_option(parser, "temperature", 100.0),
                get_option(parser, "alpha", 0.5),
                get_option(parser, "patience", 2000L),
                get_option(parser, "valid-windows", 64L),
                get_option(parser, "sync", std::string()));
#else
            cerr << "This build has no student header compiled in.\n"
                    "Emit one with --emit-student --student-tokenizer, copy slm_student_model.h next\n"
                    "to the examples, and rebuild this target.\n";
            return 1;
#endif
        }

        if (parser.option("train"))
        {
#ifdef WITH_STUDENT_MODEL
            if (!parser.option("traces") || !parser.option("tokenizer"))
            { cerr << "Error: --train needs --traces and --tokenizer.\n"; return 1; }
            std::vector<std::string> trace_paths;
            for (unsigned long i = 0; i < parser.option("traces").count(); ++i)
                trace_paths.push_back(parser.option("traces").argument(0, i));
            return run_train(trace_paths,
                parser.option("tokenizer").argument(),
                get_option(parser, "out", std::string("student.dat")),
                get_option(parser, "load", std::string()),
                get_option(parser, "epochs", 3L),
                get_option(parser, "batch-size", 4L),
                get_option(parser, "learning-rate", 3e-4),
                get_option(parser, "temperature", 2.0),
                get_option(parser, "alpha", 0.9),
                get_option(parser, "patience", 2000L),
                get_option(parser, "valid-windows", 64L),
                get_option(parser, "sync", std::string()));
#else
            cerr << "This build has no student header compiled in.\n"
                    "Emit one with --emit-student, copy slm_student_model.h next to the\n"
                    "examples, and rebuild this target.\n";
            return 1;
#endif
        }

        cout << "Nothing to do. Run with -h for the three steps.\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        cerr << "\nFATAL: " << e.what() << "\n";
        return 1;
    }
}
