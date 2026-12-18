// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#undef DLIB_LANGUAGE_MODEL_DATA_ABSTRACT_H_
#ifdef DLIB_LANGUAGE_MODEL_DATA_ABSTRACT_H_

#include <iostream>
#include <string>
#include <vector>
#include "../matrix.h"
#include "../serialize.h"

namespace dlib
{
    // ---------------------------------------------------------------------------------

    enum class file_content_type
    {
        /*!
            WHAT THIS ENUM REPRESENTS
                Enumeration of recognized file content types for classification purposes.
                Used by detect_file_type() to identify the nature of file contents.

            VALUES
                TEXT_PLAIN   - Plain text files (including CSV, source code, logs, etc.)
                TEXT_XML     - XML or HTML markup documents
                IMAGE        - Image formats (PNG, JPEG, GIF, TIFF, BMP, WEBP, etc.)
                VIDEO        - Video formats (MP4, AVI, MKV, etc.)
                AUDIO        - Audio formats (MP3, WAV, FLAC, OGG, etc.)
                EXECUTABLE   - Executable binary files (EXE, DLL, ELF, Mach-O)
                COMPRESSED   - Compressed archives (ZIP, GZIP, 7Z, RAR, etc.)
                PDF          - PDF documents
                OFFICE       - Office documents (DOCX, XLSX, PPTX)
                UNKNOWN      - File type could not be determined or is not recognized

            NOTES
                - Detection is based on file content analysis, not file extensions
                - Magic number signatures are checked first for binary formats
                - Entropy analysis and heuristics are used for text vs binary classification
        !*/
    };

    // ---------------------------------------------------------------------------------

    inline bool detect_file_type(
        const std::string& filename,
        file_content_type& detected_type
    );
    /*!
        ensures
            - Efficiently detects the content type of a file by analyzing its internal
              structure using magic number signatures and entropy-based heuristics
            - Opens and reads the first 8KB of the file for analysis
            - Returns true if file contains text-based content (TEXT_PLAIN or TEXT_XML)
            - Returns false if file contains binary content or cannot be opened
            - Sets detected_type to the most specific content type that could be identified
            - If file cannot be opened, returns false and sets detected_type to UNKNOWN

        FILE DETECTION METHODOLOGY
            The function uses a multi-stage detection process:

            Stage 1: magic number detection (Binary Formats)
                - Checks for ~30 common file format signatures (magic numbers)
                - Supported formats include:
                  * Images: PNG, JPEG (4 variants), GIF (87a/89a), TIFF (LE/BE), BMP, WEBP
                  * Documents: PDF
                  * Compressed: ZIP, GZIP, 7Z, RAR
                  * Executables: Windows PE (EXE/DLL), Unix ELF, macOS Mach-O (32/64-bit)
                  * Audio: MP3 (ID3/FF), WAV, FLAC, OGG
                  * Video: MP4, AVI, MKV
                - Special handling for container formats:
                  * RIFF containers (WAV/AVI/WEBP) are distinguished by format identifier
                  * ZIP files are checked against filename to detect Office documents (DOCX/XLSX/PPTX)
                - If magic number is found, returns false (binary) with appropriate type

            Stage 2: XML/HTML detection
                - Checks for XML declarations (<?xml) and HTML markers
                - Case-insensitive matching for robustness
                - Returns true with TEXT_XML if detected

            Stage 3: entropy analysis
                - Calculates Shannon entropy: H = -sum(p * log2(p))
                - Entropy ranges from 0 (completely uniform) to 8 (maximum randomness)
                - Used to distinguish text from compressed/encrypted content

            Stage 4: text content heuristics
                - Analyzes character distribution:
                  * Counts printable ASCII/UTF-8 characters
                  * Counts whitespace and control characters
                  * Supports multi-byte UTF-8 sequences
                - Text classification criteria:
                  * >90% printable characters
                  * <10% control characters
                  * Entropy < 5.5 (high confidence text)
                  * Entropy < 6.5 (text with special characters)
                  * Entropy >= 6.8 (likely binary/compressed/encrypted)

        TYPICAL USAGE
            file_content_type type;

            // Detect file type
            bool is_text = detect_file_type("document.pdf", type);

            if (type == file_content_type::PDF)
                std::cout << "PDF document detected\n";
            else if (type == file_content_type::IMAGE)
                std::cout << "Image file detected\n";
            else if (is_text)
                std::cout << "Text file detected\n";
            else
                std::cout << "Binary file or unknown format\n";

            // Filter text files for processing
            std::vector<std::string> filenames = get_file_list();
            for (const auto& fname : filenames)
            {
                file_content_type ftype;
                if (detect_file_type(fname, ftype))
                {
                    // Process text file
                    process_text_file(fname);
                }
            }
    !*/

    // ---------------------------------------------------------------------------------

    inline size_t edit_distance(
        const std::vector<int>& tokens1,
        const std::vector<int>& tokens2
    );
    /*!
        ensures
            - Computes the Levenshtein (edit) distance between two token sequences
            - Returns the minimum number of single-token edits (insertions, deletions,
              or substitutions) required to transform tokens1 into tokens2
            - Uses dynamic programming with O(n*m) time complexity and O(n*m) space
            - Returns tokens2.size() if tokens1 is empty
            - Returns tokens1.size() if tokens2 is empty
            - Returns 0 if both sequences are identical
    !*/

    inline double normalized_edit_similarity(
        const std::vector<int>& tokens1,
        const std::vector<int>& tokens2
    );
    /*!
        ensures
            - Computes a normalized similarity score based on edit distance
            - Returns a value in the range [0.0, 1.0] where:
              * 1.0 indicates identical sequences
              * 0.0 indicates completely different sequences
            - Formula: 1.0 - (edit_distance / max_length)
            - If both sequences are empty, returns 1.0 (considered identical)
            - This metric is order-sensitive: [1,2,3] vs [3,2,1] will have low similarity
    !*/

    // ---------------------------------------------------------------------------------

    struct token_overlap_metrics
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                Stores token-level evaluation metrics that treat sequences as
                bags of tokens (order-independent). Useful for assessing vocabulary
                overlap between reference and generated text.

            FIELDS
                precision   - Fraction of generated tokens that appear in the reference
                            Range: [0.0, 1.0]
                            Formula: matching_tokens / total_generated_tokens

                recall      - Fraction of reference tokens that appear in the generated text
                            Range: [0.0, 1.0]
                            Formula: matching_tokens / total_reference_tokens

                f1_score    - Harmonic mean of precision and recall
                            Range: [0.0, 1.0]
                            Formula: 2 * (precision * recall) / (precision + recall)

            INTERPRETATION
                - High precision: generated text uses vocabulary from reference
                - High recall: generated text covers reference vocabulary
                - High F1: good balance between precision and recall
                - Unlike edit distance, this metric ignores token order
        !*/

        double precision;
        double recall;
        double f1_score;

        void print() const;
        /*!
            ensures
                - Prints formatted metrics to standard output
                - Format: "Precision: XX.XX%\n  Recall: XX.XX%\n  F1-score: XX.XX%"
        !*/
    };

    inline token_overlap_metrics compute_token_overlap(
        const std::vector<int>& reference,
        const std::vector<int>& generated
    );
    /*!
        ensures
            - Computes token-level precision, recall, and F1-score between reference
              and generated token sequences
            - Treats sequences as multisets (bags) of tokens, ignoring order
            - Handles duplicate tokens correctly by matching each token at most once
            - Returns metrics with all values set to 0.0 if either sequence is empty
            - Precision = fraction of generated tokens found in reference
            - Recall = fraction of reference tokens found in generated
            - F1 = harmonic mean of precision and recall
    !*/

    // ---------------------------------------------------------------------------------

    inline double compute_ngram_overlap(
        const std::vector<int>& reference,
        const std::vector<int>& generated,
        int max_n = 4
    );
    /*!
        requires
            - max_n >= 1
        ensures
            - Computes n-gram overlap score similar to BLEU metric
            - Evaluates matching n-grams for n = 1, 2, 3, ..., max_n
            - Returns average n-gram precision across all n values
            - Score range: [0.0, 1.0] where 1.0 is perfect overlap
            - Returns 0.0 if either sequence is empty
            - Stops computing for n-values where n > sequence length

        COMPARISON TO BLEU
            - Similar to BLEU but simplified (no brevity penalty, no geometric mean)
            - Uses arithmetic mean instead of geometric mean for simplicity
            - Suitable for quick similarity assessment in language model evaluation
    !*/

    // ---------------------------------------------------------------------------------

    struct text_similarity_report
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                Comprehensive similarity report combining multiple metrics to evaluate
                how closely generated text matches reference text. Provides both
                order-sensitive and order-insensitive measures.

            FIELDS
                edit_similarity  - Normalized Levenshtein distance (order-sensitive)
                                 Range: [0.0, 1.0]
                                 Measures token-by-token match considering order

                overlap          - Token-level precision/recall/F1 metrics
                                 Order-insensitive bag-of-tokens comparison
                                 Useful for vocabulary coverage assessment

                ngram_score      - BLEU-like n-gram overlap score (order-aware locally)
                                 Range: [0.0, 1.0]
                                 Captures phrase-level similarity

            INTERPRETATION GUIDE
                Use edit_similarity when:
                    - Exact token order matters
                    - Evaluating sequence prediction tasks
                    - Need strict alignment measure

                Use overlap metrics when:
                    - Vocabulary coverage is important
                    - Order is less critical
                    - Want to know what fraction of tokens are correct

                Use ngram_score when:
                    - Local phrase structure matters
                    - Evaluating fluency and coherence
                    - Need metric between strict order and pure bag-of-words
        !*/

        double edit_similarity;
        token_overlap_metrics overlap;
        double ngram_score;

        void print() const;
        /*!
            ensures
                - Prints comprehensive formatted report to standard output
                - Displays all three metric categories with clear labels
                - Format optimized for readability with percentages and section headers
        !*/
    };

    inline text_similarity_report compute_text_similarity(
        const std::vector<int>& reference,
        const std::vector<int>& generated
    );
    /*!
        ensures
            - Computes comprehensive similarity metrics between reference and generated
              token sequences
            - Returns text_similarity_report containing:
              * edit_similarity: normalized Levenshtein distance
              * overlap: token-level precision/recall/F1 scores
              * ngram_score: BLEU-like n-gram overlap (up to 4-grams)
            - This is the primary function for evaluating text generation quality
            - Provides multiple complementary views of similarity
    !*/

    // ---------------------------------------------------------------------------------

    class inference_context
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                This class manages a token context for inference with language models.
                It maintains a full history context and provides a sliding window view
                for model input.

                Features:
                - Full context history with configurable capacity
                - Sliding window extraction for model input
                - Left padding when context not full
                - FIFO policy when context reaches capacity
                - Dynamic resizing without data loss

            TYPICAL USAGE
                inference_context ctx(256, 10, 0);  // window=256, capacity=2560, pad=0

                ctx.add_tokens({1, 2, 3, 4, 5});    // Add tokens
                auto input = ctx.get_input_window(); // Get last 256 tokens (padded if needed)

                // Feed to model, get prediction, add to context
                unsigned long next_token = model(input);
                ctx.add_token(next_token);
        !*/
    public:        
        inference_context(
            long window_size = 256,
            long context_multiplier = 10,
            long padding_token = 0
        );
        /*!
            requires
                - window_size > 0
                - context_multiplier > 0
            ensures
                - Constructs an inference context manager
                - context_capacity = window_size * context_multiplier
                - Context is initially empty (will be left-padded)
        !*/
        
        void add_token(unsigned long token);
        /*!
            ensures
                - Adds a single token to the context
                - If context is full, removes oldest token (FIFO)
                - New token is always added at the end
        !*/        

        void add_tokens(const std::vector<unsigned long>& tokens);
        void add_tokens(const std::vector<int>& tokens);
        /*!
            ensures
                - Adds multiple tokens to the context
                - Tokens are added in order
                - FIFO policy applies if capacity exceeded
        !*/

        matrix<int, 0, 1> get_input_window(long custom_window_size = -1) const;
        /*!
            ensures
                - Returns a window of tokens suitable for model input
                - Window size is custom_window_size if specified, otherwise window_size_
                - Window contains the last N tokens from context
                - Left-padded with padding_token if context has fewer than N tokens
                - Returns matrix<int,0,1> of shape (N, 1) compatible with Dlib
        !*/

        void reset();
        /*!
            ensures
                - Clears all tokens from context
                - Resets current_size to 0
                - Context capacity remains unchanged
        !*/

        void resize_context(long new_capacity);
        /*!
            requires
                - new_capacity > 0
            ensures
                - Resizes the context capacity
                - Preserves existing tokens (up to new capacity)
                - If new_capacity < current_size, keeps only the last new_capacity tokens
        !*/

        long size() const;
        /*!
            ensures
                - Returns the current number of tokens in context
        !*/

        long capacity() const;
        /*!
            ensures
                - Returns the maximum capacity of the context
        !*/

        long window_size() const;
        /*!
            ensures
                - Returns the default window size for model input
        !*/

        bool is_full() const;
        /*!
            ensures
                - Returns true if context is at full capacity
        !*/

        const std::vector<int>& get_full_context() const;
        /*!
            ensures
                - Returns a const reference to the full context vector
        !*/

        std::string to_string(bool show_all = false) const;
        /*!
            ensures
                - Returns a string representation of the context for debugging
        !*/

        friend void serialize(const inference_context& item, std::ostream& out);
        /*!
            ensures
                - Serializes the inference_context to an output stream
                - Saves all context data and configuration parameters
        !*/

        friend void deserialize(inference_context& item, std::istream& in);
        /*!
            ensures
                - Deserializes the inference_context from an input stream
                - Restores all context data and configuration parameters
        !*/

    private:
        std::vector<int> context_;      // Full context history
        long context_capacity_;          // Maximum context size
        long window_size_;               // Window size for model input
        long padding_token_;             // Token used for left padding
        long current_size_;              // Current number of tokens
    };

    inline void build_single_token_prediction_dataset(
        const std::vector<std::vector<int>>& token_sequences,
        long window_len,
        long padding_token,
        bool use_left_padding,
        std::vector<matrix<int, 0, 1>>& X,
        std::vector<unsigned long>& Y);
    /*!
        ensures
            - Constructs training samples for single next-token prediction using a sliding window approach
            - For each sequence, creates input windows of size window_len paired with the immediately following token
            - If use_left_padding is true:
                * Sequences shorter than window_len are left-padded with padding_token
                * Sequences >= window_len generate initial samples with progressive left padding
            - If use_left_padding is false:
                * Sequences shorter than window_len are skipped
            - Returns samples in X (input windows) and Y (target tokens)
            - X contains matrix<int,0,1> of shape (window_len, 1)
            - Y contains unsigned long values representing the next token
    !*/

    inline void build_multi_token_prediction_dataset(
        const std::vector<std::vector<int>>& source_sequences,
        const std::vector<std::vector<int>>& target_sequences,
        long src_window_len,
        long tgt_window_len,
        long padding_token,
        std::vector<matrix<int, 0, 1>>& X,
        std::vector<matrix<unsigned long, 0, 1>>& Y);
    /*!
        requires
            - source_sequences.size() == target_sequences.size()
            - src_window_len > 0
            - tgt_window_len > 0
        ensures
            - Constructs training samples for sequence-to-sequence prediction
            - For each (source, target) pair, creates aligned windows that slide synchronously
            - Source windows are left-padded with padding_token when source length < src_window_len
            - Target windows are right-padded with padding_token when insufficient tokens remain
            - Sliding continues while both windows contain at least one real (non-padding) token
            - Stops when both sequences are fully consumed (all tokens have appeared in windows)
            - Returns samples in X (source windows) and Y (target windows)
            - X contains matrix<int,0,1> of shape (src_window_len, 1)
            - Y contains matrix<unsigned long,0,1> of shape (tgt_window_len, 1)
    !*/

    template <typename sample_type, typename label_type>
    void shuffle_training_dataset(
        std::vector<sample_type>& samples,
        std::vector<label_type>& labels,
        unsigned long seed = 0
    );
    /*!
        requires
            - samples.size() == labels.size()
        ensures
            - Randomly shuffles the training dataset in-place
            - Applies the same permutation to both samples and labels to maintain correspondence
            - If seed == 0, uses a random seed based on current time
            - If seed != 0, uses the provided seed for reproducible shuffling
            - After shuffling, samples[i] still corresponds to labels[i]
            - Uses Fisher-Yates shuffle algorithm for uniform random permutation
    !*/

    enum class augmentation_mode
    {
        unk_token,       // Replace with a single fixed token (legacy behaviour)
        random_token     // Replace with a random non-special token from the vocabulary
    };

    template <typename sample_type, typename label_type>
    void augment_training_dataset(
        std::vector<sample_type>& samples,
        std::vector<label_type>& labels,
        int noise_token,
        int padding_token,
        double augmentation_ratio = 0.2,
        long min_noise_tokens = 1,
        long max_noise_tokens = 3,
        unsigned long seed = 0,
        augmentation_mode mode = augmentation_mode::unk_token,
        int random_token_min = 0,
        int random_token_max = -1
    );


// ----------------------------------------------------------------------------------------

    const char* const corpus_document_sentinel;
    const char* const corpus_record_sentinel;
    const char* const corpus_system_sentinel;
    const char* const corpus_user_sentinel;
    const char* const corpus_assistant_sentinel;
    /*!
        WHAT THESE CONSTANTS REPRESENT
            The line markers of the corpus exchange format. Corpora are sentinel
            separated UTF-8 text rather than JSON: the format survives inspection with a
            pager, a grep and a diff, which is what a corpus is actually looked at with,
            and it needs no parser beyond a line comparison.

            A sentinel is recognized only when it is the whole line, so a document
            quoting one inside a paragraph is kept verbatim.
    !*/

    struct chat_record
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                One untokenized supervised example as written by the corpus preparation
                stage: a system block, a user message and the reference answer. The
                system field may be empty, in which case the conversation template emits
                its own default when it has one.
        !*/
    };

    void load_document_corpus(
        const std::string& path,
        std::vector<std::string>& documents
    );
    /*!
        ensures
            - #documents holds the documents of the file, in order, with trailing blank
              lines trimmed and empty documents dropped.
            - Anything before the first sentinel is ignored, so a file may carry a header
              comment.
        throws
            - std::runtime_error when the file cannot be opened.
    !*/

    void read_document_corpus(
        std::istream& in,
        std::vector<std::string>& documents
    );
    /*!
        ensures
            - Reads the documents of a corpus from a stream, as load_document_corpus()
              reads them from a file, for a corpus held in memory or decrypted on the fly.
    !*/

    void write_corpus_document(
        std::ostream& out,
        const std::string& text
    );
    /*!
        ensures
            - Writes text as one document of the corpus format: the document sentinel on a
              line of its own, then the lines of text, each ended by '\n' and without the
              '\r' of a "\r\n" line end.
            - A line of text equal to a sentinel gets a trailing space, so that it stays a
              line of the document: read_document_corpus() and load_document_corpus() give
              back text with these spaces, without the blanks and line ends at its end.
    !*/

    struct text_quality
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The measures a corpus preparation stage filters documents on: noise from
                extraction (tables of numbers, encoded data) lowers the share of letters,
                and boilerplate repeats lines or word sequences.

                characters           - code points of the text, blanks included
                letters              - code points that are letters, of any script
                words                - runs of letters
                lines                - lines holding something else than blanks
                letter_share         - letters over the code points that are not blanks
                repeated_line_share  - code points of the lines equal to an earlier line,
                                       blanks collapsed, over the code points of all lines
                repeated_ngram_share - sequences of five words, in lower case, equal to an
                                       earlier one, over all such sequences
        !*/
        std::size_t characters = 0;
        std::size_t letters = 0;
        std::size_t words = 0;
        std::size_t lines = 0;
        double letter_share = 0;
        double repeated_line_share = 0;
        double repeated_ngram_share = 0;
    };

    text_quality measure_text_quality(
        const std::string& text
    );
    /*!
        requires
            - text is UTF-8; an invalid sequence counts as one character that is no letter.
        ensures
            - Returns the measures of text.
    !*/

    std::string identify_language(
        const std::string& text,
        double* confidence = nullptr
    );
    /*!
        requires
            - text is UTF-8.
        ensures
            - Returns the ISO 639-1 code of the official language of the European Union text
              is written in: "bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "ga",
              "hr", "hu", "it", "lt", "lv", "mt", "nl", "pl", "pt", "ro", "sk", "sl" or "sv".
            - Returns "" when the text is too short, mixes scripts, uses the letters of
              another Cyrillic language than Bulgarian, or when no language stands out.
            - The script decides Greek and Bulgarian. Among the languages written in Latin
              letters, each frequent function word of a language scores one point, shared
              among the languages that use it, and each letter proper to one language a
              quarter of a point; the language with the best score is returned when it scores
              2 points or more and 60 % or more of the two best scores together.
            - Reads the first 256 KiB of text.
            - When confidence is not null, #*confidence is the share of the best score in the
              two best scores, 0 when "" is returned.
    !*/

    void load_chat_records(
        const std::string& path,
        std::vector<chat_record>& records
    );
    /*!
        ensures
            - #records holds the records of the file, in order, with trailing blank lines
              trimmed on every field.
            - A record whose user or assistant field is empty is dropped rather than
              reported: the file is machine written, and a half-filled record is a
              truncation of the last line, not something a caller can act on.
        throws
            - std::runtime_error when the file cannot be opened.
    !*/

// ----------------------------------------------------------------------------------------

    const std::size_t minhash_size = 64;

    std::vector<std::uint16_t> text_minhash(
        const std::string& text,
        std::size_t shingle = 5
    );
    /*!
        requires
            - text is UTF-8.
        ensures
            - Returns the MinHash signature of text, minhash_size values of 16 bits: the
              words of text are its runs of letters and of the digits 0 to 9, letters in
              lower case, and each value names the sequence of shingle consecutive words
              (all the words when text holds fewer) that a hash function of its own ranks
              first.
            - Two texts agree on a value with the probability that a sequence of words
              drawn from those of both texts belongs to each: minhash_similarity() of two
              signatures estimates the Jaccard similarity of the sets of sequences of
              their texts, with a standard error of 0.0625 at most for 64 values.
            - The hash functions are fixed: the signature of a text is the same on every
              platform and from one release to the next, so that signatures may be kept
              and compared later.
            - A text without words returns minhash_size values of 0xFFFF, so that any two
              such texts have a similarity of 1: a caller that indexes texts sets aside those
              without words first. shingle 0 counts as 1.
            - The letters are those that the tables of unicode_text tell letters, which a
              release that extends those tables extends as well; the digits are the ten of
              ASCII.
            - Runs in a time linear in the length of text: shingle hashes and 64 products
              for each sequence of words.
    !*/

    double minhash_similarity(
        const std::vector<std::uint16_t>& a,
        const std::vector<std::uint16_t>& b
    );
    /*!
        ensures
            - Returns the share of the positions where a and b hold the same value, 0
              when their sizes differ or are 0.
    !*/

    class near_duplicate_index
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                Documents held by their signatures (text_minhash()), so that those of a
                similarity of threshold() or more to a signature are found. Above a
                threshold of 0.75 a signature is not compared to every other: the 64
                values of a signature form 16 bands of 4 (locality-sensitive hashing),
                and only the documents that share a band with it are compared on their
                whole signatures. Two texts of a similarity of 0.8 share a band with a
                probability above 0.999, two of 0.5 with a probability of 0.64, those
                last ones then set aside by the comparison. At 0.75 or below, find()
                compares every document held.

                Each document takes from 0.7 to 1 KB, more while the documents removed or
                replaced wait for the compaction of their slots, which comes once they
                outnumber the others and number more than 1,024. A move leaves the index
                moved from empty, of the same threshold. The object is not thread safe.
        !*/
    public:
        explicit near_duplicate_index(
            double threshold = 0.8
        );
        /*!
            ensures
                - #threshold() == threshold, brought within [0, 1].
                - #size() == 0.
        !*/

        double threshold() const;
        std::size_t size() const;
        /*!
            ensures
                - Returns the number of documents held.
        !*/

        bool contains(
            unsigned long id
        ) const;

        void add(
            unsigned long id,
            const std::vector<std::uint16_t>& signature
        );
        /*!
            requires
                - signature.size() == minhash_size
            ensures
                - Holds the document id with signature, in place of its former signature
                  when it held it already. The slots of the documents removed and replaced
                  are compacted first once they outnumber the others.
            throws
                - std::invalid_argument when signature has another size, std::length_error
                  beyond 268,435,454 documents, std::bad_alloc: the index then stays as it
                  was.
        !*/

        bool remove(
            unsigned long id
        );
        /*!
            ensures
                - Removes the document id; returns false when it was not held.
            throws
                - std::bad_alloc from the compaction of the slots, the document removed all
                  the same.
        !*/

        bool find(
            const std::vector<std::uint16_t>& signature,
            unsigned long& id,
            double* similarity = nullptr
        ) const;
        /*!
            ensures
                - Returns true when a document held agrees with signature on a share of
                  its values of threshold() or more: #id is the one that agrees most,
                  the earliest added among equals, and #*similarity, when given, that
                  share. Above a threshold of 0.75, the documents compared are those that
                  share a band with signature, all such documents among them; at 0.75 or
                  below, a document may disagree once in every band, and every document
                  held is compared.
                - Returns false otherwise, and for a signature of another size.
        !*/

        void clear(
        );
        /*!
            ensures
                - #size() == 0, threshold() unchanged.
        !*/
    };

// ----------------------------------------------------------------------------------------

    struct supervised_example
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                One already tokenized supervised example. The split between the two fields is
                the supervision mask: only the response positions are scored, the prompt being
                context the model conditions on rather than reproduces.

            FIELDS
                prompt   - Rendered turn markers, system block and user content
                response - Target tokens, terminator included when the caller wants the model
                           to learn to stop

            NOTE
                Callers tokenize with the model's own chat template rather than inventing a
                prompt layout: an instruction model already knows its turn markers, and
                reusing them keeps the fine-tuned model usable through the unchanged
                inference path.
        !*/
    };

    enum class sequence_overflow_policy
    {
        /*!
            WHAT THIS ENUM REPRESENTS
                What to do with an example longer than the window.

            VALUES
                skip                   - Drop the example (safe default)
                truncate_prompt_head   - Trim the head of the prompt, keeping the whole
                                         response and the most recent context
                truncate_response_tail - Trim the tail of the response, which teaches the
                                         model to stop mid-sentence and suits completion only
        !*/
    };

    struct dataset_report
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The accounting of a dataset build: how many examples survived the window and
                what fraction of positions carry a gradient. Both become invisible once the
                tensors exist, and both decide whether a run can work at all.

            METHODS
                supervision_ratio() - scored positions over total positions
                describe()          - human-readable summary
        !*/
    };

// ----------------------------------------------------------------------------------------

    dataset_report build_causal_lm_dataset(
        const std::vector<std::vector<int>>& documents,
        long window_len,
        long stride,
        int padding_token,
        unsigned long ignore_label,
        bool pack_documents,
        std::vector<matrix<int, 0, 1>>& X,
        std::vector<matrix<unsigned long, 0, 1>>& Y
    );
    /*!
        requires
            - window_len > 1
            - stride > 0
        ensures
            - Builds causal language-model windows for the knowledge-alignment stage: the
              label of position t is the token at t + 1, and every position is scored.
            - #X.size() == #Y.size(), each element holding window_len entries.
            - With pack_documents the documents are concatenated into one stream and cut into
              full windows, wasting no position on padding but letting a window straddle two
              documents; append a separator to each document when that matters. Without
              packing each document yields its own windows and the last one is padded, its
              padded positions carrying ignore_label.
            - stride below window_len overlaps consecutive windows; stride equal to
              window_len is the cheapest and the usual choice on a large corpus.
            - Returns the build accounting.
    !*/

    dataset_report build_supervised_finetuning_dataset(
        const std::vector<supervised_example>& examples,
        long window_len,
        int padding_token,
        unsigned long ignore_label,
        sequence_overflow_policy policy,
        std::vector<matrix<int, 0, 1>>& X,
        std::vector<matrix<unsigned long, 0, 1>>& Y
    );
    /*!
        requires
            - window_len > 1
        ensures
            - Builds one window per example for the task-alignment stage: prompt then
              response, with every prompt position labelled ignore_label so that only the
              answer contributes to the loss. Scoring the prompt would teach the model to
              reproduce the questions.
            - The label of position t is the token at t + 1, so the first scored position is
              the last token of the prompt, where the answer must begin.
            - Examples longer than window_len + 1 are handled according to policy; examples
              with an empty response are skipped.
            - The loss layer must be given ignore_label through set_ignore_index(), and
              padding_token should be an id no real token uses, or the tokenizer's pad id.
            - Returns the build accounting.
    !*/

    template <typename sample_type, typename label_type>
    void split_training_dataset(
        const std::vector<sample_type>& samples,
        const std::vector<label_type>& labels,
        double validation_fraction,
        unsigned long seed,
        std::vector<sample_type>& train_samples,
        std::vector<label_type>& train_labels,
        std::vector<sample_type>& validation_samples,
        std::vector<label_type>& validation_labels
    );
    /*!
        requires
            - samples.size() == labels.size()
            - 0 <= validation_fraction < 1
        ensures
            - Shuffles before cutting, so a corpus ordered by source, date or severity does
              not yield a validation set drawn from one end of it.
            - A non-zero seed makes the split stable across runs, which is what makes two
              training curves comparable.
            - #validation_samples.size() == samples.size() * validation_fraction, truncated.
    !*/

} // namespace dlib

#endif // DLIB_LANGUAGE_MODEL_DATA_ABSTRACT_H_