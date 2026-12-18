// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#undef DLIB_DISTILLATION_TRACES_ABSTRACT_H_
#ifdef DLIB_DISTILLATION_TRACES_ABSTRACT_H_

#include <functional>
#include <string>
#include <vector>

#include "../matrix.h"
#include "../tokenizer/hf_tokenizer_abstract.h"

namespace dlib
{

// ----------------------------------------------------------------------------------------

    std::string tokenizer_fingerprint (
        const hf_tokenizer& tok
    );
    /*!
        ensures
            - Returns a sixteen character hexadecimal digest of tok's whole vocabulary.
            - Two tokenizers agreeing on their size while disagreeing on one entry produce
              different digests, which is the point: the size alone would let such a pair
              pass.
    !*/

// ----------------------------------------------------------------------------------------

    struct distillation_header
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                What a trace file declares about itself.

                - tokenizer_id: the fingerprint of the tokenizer the teacher used, which
                  the student must share.
                - teacher_name: recorded for the report and never checked.
                - vocab_size, top_k, window_len: the shape of every window in the file.
                - windows: how many the file holds, measured when the file is opened rather than
          read from the trailer, so that an interrupted recording is counted just as
          well as a finished one.
        !*/

        std::string tokenizer_id;
        std::string teacher_name;
        long vocab_size;
        long top_k;
        long window_len;
        long windows;
    };

// ----------------------------------------------------------------------------------------

    struct distillation_window
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                One window of a recording: the tokens the teacher read, the hard target of
                every position, and the teacher's highest scoring entries there.

                - tokens is window_len by 1, the input the student will be given.
                - hard is window_len by 1, the target of every position or the ignore index.
                - ids and logits are window_len by top_k, row t holding what the teacher
                  would have predicted at position t.

                The hard targets travel with the traces so that training needs this file and
                nothing else: the corpus, the tokenizer and the teacher are all upstream of
                it and none is required again once it exists.
        !*/

        matrix<int, 0, 1> tokens;
        matrix<unsigned long, 0, 1> hard;
        matrix<unsigned long> ids;
        matrix<float> logits;
    };

// ----------------------------------------------------------------------------------------

    const std::string& distillation_magic (
    );
    /*!
        ensures
            - Returns the string every trace file begins with.
    !*/

// ----------------------------------------------------------------------------------------

    class distillation_writer
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A trace file being written, one window at a time.

                Streaming rather than accumulating, so that a recording pass over a corpus
                larger than memory never holds more than one window. A flag precedes every
                window and a cleared flag closes the file, so nothing in the payload can be
                mistaken for an end marker and a reader knows whether a window follows
                before trying to parse one.

                WHY THE COUNT IS WRITTEN LAST

                    A recording pass does not know how many windows a corpus yields until it
                    has read it all. Writing the count at the end rather than patching a
                    header in place means an interrupted run leaves a file that says so,
                    instead of one that looks complete and is not.
        !*/

    public:

        distillation_writer (
            const std::string& path,
            const distillation_header& head
        );
        /*!
            ensures
                - Creates path and writes head to it. head.windows is ignored.
            throws
                - std::runtime_error if path cannot be written.
        !*/

        void write (
            const distillation_window& w
        );
        /*!
            requires
                - w.tokens.nr() == the window_len given at construction.
                - w.ids.nr() == window_len and w.ids.nc() == the top_k given at
                  construction.
                - w.logits has the same shape as w.ids.
            ensures
                - Appends w to the file.
                - #count() == count() + 1
        !*/

        long finish (
        );
        /*!
            ensures
                - Closes the file, recording how many windows it holds.
                - Returns that number.
                - A file whose writer was destroyed without this call is incomplete, and
                  distillation_reader::read reports it as such.
        !*/

        long count (
        ) const;
        /*!
            ensures
                - Returns how many windows have been written so far.
        !*/
    };

// ----------------------------------------------------------------------------------------

    class distillation_reader
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A trace file being read, in batches a caller sizes.

                A recording of a real corpus does not fit in memory, so windows are handed
                over a few at a time and the file is walked once per epoch.
        !*/

    public:

        explicit distillation_reader (
            const std::string& path
        );
        /*!
            ensures
                - Opens path and reads its header.
            throws
                - std::runtime_error if path cannot be opened or is not a trace file.
        !*/

        const distillation_header& header (
        ) const;

        void check_tokenizer (
            const hf_tokenizer& tok
        ) const;
        /*!
            ensures
                - Does nothing when tok's fingerprint matches the one in the header.
            throws
                - std::runtime_error naming both fingerprints otherwise.

            WHY THIS EXISTS

                Distillation compares distributions position by position, which only means
                something if both models number their tokens identically. A student built on
                another tokenizer would read the recorded ids as perfectly valid integers
                standing for other words, and would train on nonsense without a single error
                being raised. This makes that disagreement impossible to miss rather than
                impossible to detect.
        !*/

        long read (
            long n,
            std::vector<distillation_window>& out
        );
        /*!
            ensures
                - Reads at most n windows from the current position into out and returns how
                  many were read.
                - Returns 0 once the file is exhausted, which is how a caller loops over a
                  recording larger than memory.
            throws
                - std::runtime_error if the file stops in the middle of a window, which
                  means the recording pass did not finish.
        !*/

        void rewind (
        );
        /*!
            ensures
                - The next read() returns the first window again, for a further epoch.
                - #remaining() == header().windows
        !*/

        long remaining (
        ) const;
        /*!
            ensures
                - Returns how many windows have not yet been handed over in this pass.

            WHY A CALLER NEEDS THIS

                To mix several recordings evenly. Drawing from them in strict turn empties
                the shortest first and leaves the tail of every epoch made of one corpus
                alone; when the corpora differ in difficulty, that tail shifts the running
                loss and a plateau detector reads the shift as divergence. Drawing instead
                from whichever recording has the largest remaining *fraction* spreads each
                of them evenly from one end of the pass to the other.
        !*/
    };

// ----------------------------------------------------------------------------------------

    template <
        typename engine_type
        >
    long record_distillation_traces (
        engine_type& teacher,
        const std::vector<matrix<int, 0, 1>>& X,
        const std::vector<matrix<unsigned long, 0, 1>>& Y,
        long top_k,
        unsigned long ignore_label,
        distillation_writer& out,
        const std::function<void(long, long)>& progress = std::function<void(long, long)>(),
        const std::function<bool()>& is_cancelled = std::function<bool()>()
    );
    /*!
        requires
            - X.size() == Y.size(), and every Y[i] has as many entries as X[i].
            - top_k > 0 and top_k <= the teacher's vocabulary size.
            - out was constructed with the same window length and top_k.
            - engine_type provides:
                - void set_context(long capacity, long keep);
                - const tensor& forward_prefill(const std::vector<int>& ids);
              and the second returns logits laid out as (1, 1, seq_len, vocab_size).
              Both engines of this library qualify, as does anything else that does.
        ensures
            - Runs teacher over every window of X and writes to out what it predicted, the
              top_k highest scoring entries of every position with their raw logits.
            - Positions whose hard target equals ignore_label are written zeroed rather than
              sorted. The loss skips them, and on a supervised set that is two thirds of the
              file: sorting a vocabulary of fifty thousand entries there would triple the
              recording pass for nothing.
            - Every window is shown to the teacher from a cleared cache, so that it sees
              each one on its own, exactly as the student will.
            - Calls progress(done, total) after each window when it is set.
            - Stops early when is_cancelled is set and returns true, which is asked only
              after a window has been written: an interrupted pass therefore leaves a file
              whose last window is whole, and out.finish() closes it into a shorter but
              perfectly readable recording. A pass over a real corpus runs for hours, and
              losing all of it to a keystroke would make the pass an all-or-nothing bet.
            - Returns out.count(). The caller still has to call out.finish().

        WHY THE DATASET IS AN ARGUMENT RATHER THAN A CORPUS

            The windows and hard targets come from whichever dataset builder suits the
            corpus, the plain causal one or the masked supervised one. The emitter adds the
            only thing a teacher can contribute and stays indifferent to how the text was
            cut, which is what lets one recording pass serve a knowledge corpus and a
            question-and-answer set alike.
    !*/

// ----------------------------------------------------------------------------------------

    double distillation_bytes_per_window (
        long window_len,
        long top_k
    );
    /*!
        ensures
            - Returns the size one window occupies on disk, so that a report can warn before
              a corpus turns into a file nobody expected.
    !*/

// ----------------------------------------------------------------------------------------

    /*!
        DISTILLATION BETWEEN MODELS THAT DO NOT SHARE A TOKENIZER

        loss_distillation_per_token_ compares two distributions over the same vocabulary,
        position by position, which requires the teacher and the student to number their
        tokens identically. Most teachers worth distilling come with a tokenizer of their
        own, and a student may want a smaller vocabulary, another language balance or marks
        the teacher does not know. Nothing can then be compared token by token.

        What both models still share is the text. Two tokenizations of the same text agree
        on some byte offsets: wherever a token of the teacher and a token of the student
        end at the same byte. The run of text between two such offsets is a chunk that both
        models predict whole, each with its own tokens, and the probability of a chunk is
        the product of the probabilities of the tokens that write it. Those two numbers are
        comparable: they are the probabilities two models give the same piece of text after
        the same prefix. This is approximate likelihood matching (ALM), from Minixhofer,
        Vulic and Ponti, "Universal Cross-Tokenizer Distillation via Approximate Likelihood
        Matching", 2025.

        Two numbers per teacher token cross from the teacher to the student: the log
        probability the teacher gives the token the text holds, and the bytes of the text
        the token writes, which place its end. Neither the vocabulary of the teacher, nor
        its logits, nor any identifier of its tokens is needed, so a teacher served
        elsewhere, behind an interface that returns these numbers, can teach a student it
        never sees.

        THE OBJECTIVE

        For a chunk c of teacher probability p_T and student probability p_S, with
        a = p_T^(1/tau) and b = p_S^(1/tau), the chunk term is

            L_c = tau * ( a log(a/b) + (1-a) log((1-a)/(1-b)) )

        the Kullback-Leibler divergence between two binary events, "the model writes this
        chunk" and "it writes something else", each sharpened or flattened by the
        temperature tau. Large temperatures bring every probability close to one, so that
        the term compares log probabilities rather than probabilities: the gradient of L_c
        with respect to log p_S approaches (log p_T - log p_S) / log p_S, the relative error
        of the student on the chunk. The factor tau keeps the size of that gradient
        independent of the temperature, the role the normalization of gradient magnitudes
        plays in the paper, without its normalization at every step. The paper chose a
        temperature of 100 for its main experiments, the default here.

        The divergence grows without bound when the student is certain of a chunk the
        teacher is not, and the student of a near certain subword easily is. The weight of
        one chunk in the gradient, the derivative of L_c with respect to log p_S, is
        therefore bounded (set_weight_bound()), so that a single chunk cannot dominate a
        step.

        CHUNKS

        align_token_chunks() finds the chunks of a text from the byte offsets at which the
        tokens of each model end. By default a chunk ends where a word ends: at an offset
        that a space, a tab, a line end or an ASCII punctuation mark precedes or follows, or
        at the end of the text when the text ends a word, the byte that follows it in the
        text it was cut from being such a byte or none. The probability of a token that ends in the middle of a word
        counts against every longer token that continues the word, and the two tokenizers do
        not split those words alike, so that the probabilities of such chunks are biased in
        different ways for the two models. The paper debiases them with the distribution of
        the next token instead; that requires the whole distribution of the teacher at every
        chunk end, which a teacher behind an interface does not give. The alignment is the
        greedy one of the paper, without its threshold on the probability of a word
        boundary.

        Both probabilities of a chunk must be taken after the same text: a student that reads
        a window from its first token is compared with a teacher that read the same window,
        not the whole document before it.
    !*/

// ----------------------------------------------------------------------------------------

    struct token_chunk
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A run of text on which two tokenizations agree: the tokens
                [teacher_begin, teacher_end) of the teacher and the tokens
                [student_begin, student_end) of the student write the same bytes.
        !*/

        long teacher_begin = 0;
        long teacher_end = 0;
        long student_begin = 0;
        long student_end = 0;
    };

    std::vector<token_chunk> align_token_chunks (
        const std::string& text,
        const std::vector<long>& teacher_ends,
        const std::vector<long>& student_ends,
        bool whole_words = true,
        int next_byte = -1
    );
    /*!
        requires
            - Token k of a tokenization covers the bytes [ends[k-1], ends[k]) of text, the
              first one starting at byte 0.
            - next_byte is the byte that follows text in a longer text it was cut from, or
              -1 when text ends there: -1 <= next_byte <= 255.
        ensures
            - Returns the chunks of text, in the order of the text: the runs between two
              consecutive byte offsets at which a token of each tokenization ends (byte 0
              counting as such an offset), each given by the tokens of each tokenization
              that cover it.
            - With whole_words, only the offsets next to an ASCII space, tab, line end, form
              feed, vertical tab or punctuation byte on either side end a chunk, and the end
              of text when next_byte is -1 or such a byte: the runs between the others join
              the chunk that follows them, and a run after the last offset that ends a chunk
              belongs to no chunk. A text that ends in the middle of a word of a longer
              text thus keeps no chunk of the piece of the word it ends with. Its first chunk
              still starts at byte 0, whatever came before it: a caller that cuts a text in
              the middle of a word leaves out the chunk that starts there.
            - A chunk that holds a token of zero bytes, on either side, is left out, and so
              is the text beyond the end of the shorter tokenization.
        throws
            - dlib::error when the ends of either tokenization decrease, are negative or go
              beyond text.size(): those of another text, most likely.
    !*/

// ----------------------------------------------------------------------------------------

    struct chunk_target
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                One chunk of a window, as the positions of the window whose targets are
                the tokens of the student that write it: positions [begin, end), and the
                log of the probability the teacher gives the text of the chunk after the
                text before it.

                A chunk of the tokens [k, l) of a stream, in a window whose position p
                predicts token first + p + 1 of that stream, takes the positions
                [k - first - 1, l - first - 1).
        !*/

        long begin = 0;
        long end = 0;
        float teacher_log_prob = 0;
    };

    void serialize(const chunk_target& item, std::ostream& out);
    void deserialize(chunk_target& item, std::istream& in);
    /*!
        provides serialization support
    !*/

    struct cross_tokenizer_target
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The supervision of one window: hard(p) is the token of the student that
                follows position p, or the ignore index, and chunks lists the chunks of
                the window the teacher scored, inside the window. align_token_chunks()
                gives disjoint chunks; chunks that overlap each add their term.
        !*/

        matrix<unsigned long, 0, 1> hard;
        std::vector<chunk_target> chunks;
    };

    void serialize(const cross_tokenizer_target& item, std::ostream& out);
    void deserialize(cross_tokenizer_target& item, std::istream& in);
    /*!
        provides serialization support
    !*/

// ----------------------------------------------------------------------------------------

    template <typename const_label_iterator>
    double add_chunk_likelihood_gradient (
        const tensor& logits,
        const_label_iterator truth,
        double temperature,
        double weight,
        double weight_bound,
        long ignore_index,
        tensor& gradient,
        long* scored = nullptr
    );
    /*!
        requires
            - logits holds the logits of a network over the vocabulary of the student, laid
              out as (samples, 1, positions, vocabulary).
            - gradient has the shape of logits.
            - truth points to logits.num_samples() cross_tokenizer_target objects, the hard
              targets of each holding logits.nr() entries, below logits.nc() or equal to
              ignore_index, and each of its chunks c satisfying
              0 <= c.begin < c.end <= logits.nr().
            - temperature > 0, weight >= 0, weight_bound > 0.
        ensures
            - Scores every chunk of the batch whose teacher log probability is finite and
              whose positions all hold a hard target other than ignore_index, a negative
              ignore_index ignoring no target: the log probability of the student for the
              chunk is the sum, over its positions p, of the log softmax of the logits of p
              at hard(p). A positive teacher log probability counts as 0.
            - Returns the mean of the chunk terms L_c described above over the chunks scored,
              0 when there are none, and adds weight times its gradient with respect to the
              logits to gradient. The weight of each chunk in that gradient, the derivative
              of L_c with respect to the log probability of the student, is bounded to
              [-weight_bound, weight_bound]. Chunks that overlap each add their term.
            - #*scored, when scored is not null, is the number of chunks scored.
            - The rows of the positions of the chunks are read where the logits live, through
              tt::log_softmax_rows() and tt::add_softmax_rows_gradient(): with CUDA two values
              a row and the coefficients of the rows cross the bus, never the logits.
            - This lets a network keep the loss layer of its type, cross-entropy for instance,
              and add the chunk term to the gradient that loss wrote: call compute_loss(),
              then this function with the gradient input of the subnetwork, then
              back_propagate_error() and update_parameters().
    !*/

// ----------------------------------------------------------------------------------------

    class loss_cross_tokenizer_distillation_
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                This object implements the loss layer interface defined in
                loss_abstract.h. It trains a language model on its own targets and on the
                chunks a teacher of another tokenizer scored:

                    L = alpha * chunk term + (1 - alpha) * cross-entropy

                The cross-entropy is the mean over the positions whose hard target is not
                the ignore index, a negative ignore index ignoring none, the chunk term the
                mean of L_c over the chunks scored (add_chunk_likelihood_gradient()). The
                output of the network must be laid out as (samples, 1, positions,
                vocabulary). The softmax of a position serves both terms.

                The labels are cross_tokenizer_target objects and to_label() gives the
                most likely next token after the last position, as the other losses of
                language models do.
        !*/

    public:

        typedef cross_tokenizer_target training_label_type;
        typedef unsigned long output_label_type;

        loss_cross_tokenizer_distillation_ (
        );
        /*!
            ensures
                - #get_ignore_index() == -1
                - #get_temperature() == 100
                - #get_alpha() == 0.5
                - #get_weight_bound() == 8
        !*/

        void set_ignore_index (long idx);
        /*!
            ensures
                - #get_ignore_index() == idx: the positions whose hard target equals idx carry
                  no term, and a negative idx ignores none. A label such as 0xFFFFFFFF reads
                  as -1 where long holds 32 bits, Windows among them: an ignore label below
                  0x80000000 keeps its meaning everywhere.
        !*/
        long get_ignore_index () const;

        void set_temperature (double t);
        /*!
            requires
                - t > 0
        !*/
        double get_temperature () const;

        void set_alpha (double a);
        /*!
            requires
                - 0 <= a <= 1
        !*/
        double get_alpha () const;

        void set_weight_bound (double b);
        /*!
            requires
                - b > 0
        !*/
        double get_weight_bound () const;

        template <typename SUB_TYPE, typename label_iterator>
        void to_label (
            const tensor& input_tensor,
            const SUB_TYPE& sub,
            label_iterator iter
        ) const;
        /*!
            This function has the same interface as EXAMPLE_LOSS_LAYER_::to_label() except
            it has the additional calling requirements that:
                - sub.get_output().k() == 1
                - sub.get_output().num_samples() == input_tensor.num_samples()
            and the output label is the most likely token after the last position.
        !*/

        template <typename const_label_iterator, typename SUBNET>
        double compute_loss_value_and_gradient (
            const tensor& input_tensor,
            const_label_iterator truth,
            SUBNET& sub
        ) const;
        /*!
            This function has the same interface as
            EXAMPLE_LOSS_LAYER_::compute_loss_value_and_gradient() except it has the
            additional calling requirements that:
                - sub.get_output().k() == 1
                - sub.sample_expansion_factor() == 1
                - input_tensor.num_samples() == sub.get_output().num_samples()
                - each target of truth holds sub.get_output().nr() hard targets, below
                  sub.get_output().nc() or equal to the ignore index, and chunks as
                  add_chunk_likelihood_gradient() requires them.
        !*/
    };

    template <typename SUBNET>
    using loss_cross_tokenizer_distillation = add_loss_layer<loss_cross_tokenizer_distillation_, SUBNET>;

// ----------------------------------------------------------------------------------------

    template <typename engine_type>
    void score_text_tokens (
        engine_type& teacher,
        const std::vector<int>& ids,
        long window,
        std::vector<float>& log_probs,
        bool keep_first = false
    );
    /*!
        requires
            - engine_type offers set_context() and forward_prefill(), as for
              record_distillation_traces().
            - window >= 2, or window >= 3 when keep_first is true, and every value of ids
              is a token of the teacher.
        ensures
            - #log_probs.size() == ids.size(): log_probs[k] is the natural log of the
              probability the teacher gives ids[k] after the tokens before it, NaN for ids[0],
              which has no context.
            - A text of window tokens at most is read at once. A longer one is read in windows
              of window tokens whose runs of text overlap by half, every window after the
              first starting with ids[0] when keep_first is true, for a teacher whose opening
              token anchors its attention. Each token takes its score from the window that
              gives it the longest context, half a run at least past the first window: a
              text of any length is scored at about twice the cost of one reading.
            - These are what a chunk of the teacher sums (align_token_chunks()): give the teacher
              its opening token first when it expects one, and the first token of the text has a
              score as well.
            - The logits of a window are read where the engine leaves them, through
              tt::log_softmax_rows().
    !*/

// ----------------------------------------------------------------------------------------

}

#endif // DLIB_DISTILLATION_TRACES_ABSTRACT_H_
