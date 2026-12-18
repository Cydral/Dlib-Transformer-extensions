// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef DLIB_LANGUAGE_MODEL_DATA_H_
#define DLIB_LANGUAGE_MODEL_DATA_H_

#include "language_model_data_abstract.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <unordered_map>
#include <unordered_set>
#include "../unicode/unicode_text.h"
#include "../matrix.h"
#include "../serialize.h"

namespace dlib
{

    // ---------------------------------------------------------------------------------

    enum class file_content_type
    {
        TEXT_PLAIN,      // Plain text file (including CSV, code, etc.)
        TEXT_XML,        // XML or HTML markup
        IMAGE,           // Image formats (PNG, JPEG, GIF, TIFF, BMP, etc.)
        VIDEO,           // Video formats (MP4, AVI, MKV, etc.)
        AUDIO,           // Audio formats (MP3, WAV, FLAC, etc.)
        EXECUTABLE,      // Executable files (EXE, DLL, ELF, Mach-O)
        COMPRESSED,      // Compressed archives (ZIP, GZIP, 7Z, RAR, etc.)
        PDF,             // PDF documents
        OFFICE,          // Office documents (DOCX, XLSX, PPTX, etc.)
        UNKNOWN          // Unknown or undetermined file type
    };

    // ---------------------------------------------------------------------------------

    namespace impl
    {
        // Magic number signature structure
        struct magic_signature
        {
            const unsigned char* bytes;
            size_t length;
            file_content_type type;
            size_t offset;  // Byte offset where signature should appear
        };

        // Common magic number signatures (ordered by frequency/priority)
        static const unsigned char sig_png[] = { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A };
        static const unsigned char sig_jpg1[] = { 0xFF, 0xD8, 0xFF, 0xE0 };
        static const unsigned char sig_jpg2[] = { 0xFF, 0xD8, 0xFF, 0xE1 };
        static const unsigned char sig_jpg3[] = { 0xFF, 0xD8, 0xFF, 0xDB };
        static const unsigned char sig_jpg4[] = { 0xFF, 0xD8, 0xFF, 0xEE };
        static const unsigned char sig_gif87[] = { 0x47, 0x49, 0x46, 0x38, 0x37, 0x61 };  // GIF87a
        static const unsigned char sig_gif89[] = { 0x47, 0x49, 0x46, 0x38, 0x39, 0x61 };  // GIF89a
        static const unsigned char sig_tiff_le[] = { 0x49, 0x49, 0x2A, 0x00 };  // Little endian
        static const unsigned char sig_tiff_be[] = { 0x4D, 0x4D, 0x00, 0x2A };  // Big endian
        static const unsigned char sig_bmp[] = { 0x42, 0x4D };
        static const unsigned char sig_webp[] = { 0x52, 0x49, 0x46, 0x46 };  // RIFF (check for WEBP at offset 8)

        static const unsigned char sig_pdf[] = { 0x25, 0x50, 0x44, 0x46 };  // %PDF

        static const unsigned char sig_zip[] = { 0x50, 0x4B, 0x03, 0x04 };
        static const unsigned char sig_gzip[] = { 0x1F, 0x8B };
        static const unsigned char sig_7z[] = { 0x37, 0x7A, 0xBC, 0xAF, 0x27, 0x1C };
        static const unsigned char sig_rar[] = { 0x52, 0x61, 0x72, 0x21, 0x1A, 0x07 };

        static const unsigned char sig_exe[] = { 0x4D, 0x5A };  // MZ (DOS/Windows executable)
        static const unsigned char sig_elf[] = { 0x7F, 0x45, 0x4C, 0x46 };  // ELF (Unix/Linux executable)
        static const unsigned char sig_macho_32[] = { 0xFE, 0xED, 0xFA, 0xCE };  // Mach-O 32-bit
        static const unsigned char sig_macho_64[] = { 0xFE, 0xED, 0xFA, 0xCF };  // Mach-O 64-bit

        static const unsigned char sig_mp3_id3[] = { 0x49, 0x44, 0x33 };  // ID3
        static const unsigned char sig_mp3_ff[] = { 0xFF, 0xFB };
        static const unsigned char sig_wav[] = { 0x52, 0x49, 0x46, 0x46 };  // RIFF (check for WAVE at offset 8)
        static const unsigned char sig_flac[] = { 0x66, 0x4C, 0x61, 0x43 };  // fLaC
        static const unsigned char sig_ogg[] = { 0x4F, 0x67, 0x67, 0x53 };  // OggS

        static const unsigned char sig_mp4[] = { 0x66, 0x74, 0x79, 0x70 };  // ftyp (at offset 4)
        static const unsigned char sig_avi[] = { 0x52, 0x49, 0x46, 0x46 };  // RIFF (check for AVI at offset 8)
        static const unsigned char sig_mkv[] = { 0x1A, 0x45, 0xDF, 0xA3 };

        static const magic_signature signatures[] = {
            // Images
            {sig_png, sizeof(sig_png), file_content_type::IMAGE, 0},
            {sig_jpg1, sizeof(sig_jpg1), file_content_type::IMAGE, 0},
            {sig_jpg2, sizeof(sig_jpg2), file_content_type::IMAGE, 0},
            {sig_jpg3, sizeof(sig_jpg3), file_content_type::IMAGE, 0},
            {sig_jpg4, sizeof(sig_jpg4), file_content_type::IMAGE, 0},
            {sig_gif87, sizeof(sig_gif87), file_content_type::IMAGE, 0},
            {sig_gif89, sizeof(sig_gif89), file_content_type::IMAGE, 0},
            {sig_tiff_le, sizeof(sig_tiff_le), file_content_type::IMAGE, 0},
            {sig_tiff_be, sizeof(sig_tiff_be), file_content_type::IMAGE, 0},
            {sig_bmp, sizeof(sig_bmp), file_content_type::IMAGE, 0},

            // PDF
            {sig_pdf, sizeof(sig_pdf), file_content_type::PDF, 0},

            // Compressed
            {sig_zip, sizeof(sig_zip), file_content_type::COMPRESSED, 0},
            {sig_gzip, sizeof(sig_gzip), file_content_type::COMPRESSED, 0},
            {sig_7z, sizeof(sig_7z), file_content_type::COMPRESSED, 0},
            {sig_rar, sizeof(sig_rar), file_content_type::COMPRESSED, 0},

            // Executables
            {sig_exe, sizeof(sig_exe), file_content_type::EXECUTABLE, 0},
            {sig_elf, sizeof(sig_elf), file_content_type::EXECUTABLE, 0},
            {sig_macho_32, sizeof(sig_macho_32), file_content_type::EXECUTABLE, 0},
            {sig_macho_64, sizeof(sig_macho_64), file_content_type::EXECUTABLE, 0},

            // Audio
            {sig_mp3_id3, sizeof(sig_mp3_id3), file_content_type::AUDIO, 0},
            {sig_mp3_ff, sizeof(sig_mp3_ff), file_content_type::AUDIO, 0},
            {sig_flac, sizeof(sig_flac), file_content_type::AUDIO, 0},
            {sig_ogg, sizeof(sig_ogg), file_content_type::AUDIO, 0},

            // Video
            {sig_mp4, sizeof(sig_mp4), file_content_type::VIDEO, 4},
            {sig_mkv, sizeof(sig_mkv), file_content_type::VIDEO, 0}
        };

        // Portable case-insensitive string comparison (C++14 compatible)
        inline bool iequals_n(const char* s1, const char* s2, size_t n)
        {
            for (size_t i = 0; i < n; ++i)
            {
                const char c1 = (s1[i] >= 'A' && s1[i] <= 'Z') ? s1[i] + 32 : s1[i];
                const char c2 = (s2[i] >= 'A' && s2[i] <= 'Z') ? s2[i] + 32 : s2[i];
                if (c1 != c2) return false;
            }
            return true;
        }

        // Case-insensitive check for file extension
        inline bool has_extension(const std::string& filename, const char* ext)
        {
            const size_t ext_len = std::strlen(ext);
            if (filename.length() < ext_len) return false;

            const size_t start = filename.length() - ext_len;
            for (size_t i = 0; i < ext_len; ++i)
            {
                const char fc = filename[start + i];
                const char ec = ext[i];
                const char fc_lower = (fc >= 'A' && fc <= 'Z') ? fc + 32 : fc;
                const char ec_lower = (ec >= 'A' && ec <= 'Z') ? ec + 32 : ec;
                if (fc_lower != ec_lower) return false;
            }
            return true;
        }

        // Calculate Shannon entropy for a buffer
        inline double calculate_entropy(const unsigned char* buffer, size_t length)
        {
            if (length == 0) return 0.0;

            // Count byte frequency
            std::array<size_t, 256> counts = {};
            for (size_t i = 0; i < length; ++i)
                counts[buffer[i]]++;

            // Calculate entropy using Shannon's formula: H = -sum(p * log2(p))
            double entropy = 0.0;
            const double length_d = static_cast<double>(length);

            for (size_t i = 0; i < 256; ++i)
            {
                if (counts[i] > 0)
                {
                    const double probability = static_cast<double>(counts[i]) / length_d;
                    entropy -= probability * std::log2(probability);
                }
            }

            return entropy;
        }

        // Check if buffer contains mostly printable ASCII/UTF-8 text
        inline bool is_text_content(const unsigned char* buffer, size_t length)
        {
            if (length == 0) return false;

            size_t printable_count = 0;
            size_t control_count = 0;

            for (size_t i = 0; i < length; ++i)
            {
                const unsigned char ch = buffer[i];

                // Common whitespace characters
                if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r')
                {
                    printable_count++;
                }
                // Printable ASCII range
                else if (ch >= 32 && ch <= 126)
                {
                    printable_count++;
                }
                // UTF-8 continuation bytes (10xxxxxx)
                else if ((ch & 0xC0) == 0x80)
                {
                    printable_count++;
                }
                // UTF-8 multi-byte sequence starts (110xxxxx, 1110xxxx, 11110xxx)
                else if ((ch & 0xE0) == 0xC0 || (ch & 0xF0) == 0xE0 || (ch & 0xF8) == 0xF0)
                {
                    printable_count++;
                }
                // Control characters (excluding common whitespace)
                else if (ch < 32)
                {
                    control_count++;
                }
            }

            // Consider as text if >90% printable and <10% control chars
            const double printable_ratio = static_cast<double>(printable_count) / length;
            const double control_ratio = static_cast<double>(control_count) / length;

            return printable_ratio > 0.90 && control_ratio < 0.10;
        }

        // Check for XML/HTML markers
        inline bool is_xml_content(const unsigned char* buffer, size_t length)
        {
            if (length < 5) return false;

            const char* str = reinterpret_cast<const char*>(buffer);

            // Check for "<?xml" (case-insensitive)
            if (length >= 5 && buffer[0] == '<' && buffer[1] == '?')
            {
                if (iequals_n(str + 2, "xml", 3))
                    return true;
            }

            // Check for HTML doctype (case-insensitive)
            if (length >= 9 && buffer[0] == '<' && buffer[1] == '!')
            {
                if (iequals_n(str + 2, "DOCTYPE", 7))
                    return true;
            }

            // Check for HTML tags (case-insensitive)
            if (length >= 6 && buffer[0] == '<')
            {
                if (iequals_n(str + 1, "html>", 5) || iequals_n(str + 1, "html ", 5))
                    return true;
            }

            return false;
        }

        // Special check for RIFF-based formats (WAV, AVI, WEBP)
        inline file_content_type check_riff_type(const unsigned char* buffer, size_t length)
        {
            if (length < 12) return file_content_type::UNKNOWN;

            // Verify RIFF header first
            if (std::memcmp(buffer, "RIFF", 4) != 0)
                return file_content_type::UNKNOWN;

            // RIFF format: "RIFF" + size (4 bytes) + format type (4 bytes)
            if (std::memcmp(buffer + 8, "WAVE", 4) == 0)
                return file_content_type::AUDIO;
            if (std::memcmp(buffer + 8, "AVI ", 4) == 0)
                return file_content_type::VIDEO;
            if (std::memcmp(buffer + 8, "WEBP", 4) == 0)
                return file_content_type::IMAGE;

            return file_content_type::UNKNOWN;
        }

        // Check if ZIP is actually an Office document (DOCX, XLSX, PPTX)
        inline file_content_type check_office_type(const std::string& filename)
        {
            if (has_extension(filename, ".docx") ||
                has_extension(filename, ".xlsx") ||
                has_extension(filename, ".pptx"))
            {
                return file_content_type::OFFICE;
            }

            return file_content_type::COMPRESSED;
        }
    }

    // ---------------------------------------------------------------------------------

    inline bool detect_file_type(
        const std::string& filename,
        file_content_type& detected_type
    )
    {
        detected_type = file_content_type::UNKNOWN;

        // Open file in binary mode
        std::ifstream file(filename, std::ios::binary);
        if (!file.is_open())
            return false;

        // Read initial bytes for analysis (8KB should be sufficient)
        constexpr size_t BUFFER_SIZE = 8192;
        std::array<unsigned char, BUFFER_SIZE> buffer;

        file.read(reinterpret_cast<char*>(buffer.data()), BUFFER_SIZE);
        const size_t bytes_read = static_cast<size_t>(file.gcount());
        file.close();

        if (bytes_read == 0)
            return false;

        // Step 1: Check for known magic number signatures
        for (const auto& sig : impl::signatures)
        {
            if (bytes_read >= sig.offset + sig.length)
            {
                if (std::memcmp(buffer.data() + sig.offset, sig.bytes, sig.length) == 0)
                {
                    detected_type = sig.type;

                    // Special handling for RIFF-based formats (WAV, AVI, WEBP share same header)
                    if (sig.length >= 4 && std::memcmp(sig.bytes, "RIFF", 4) == 0)
                    {
                        const auto riff_type = impl::check_riff_type(buffer.data(), bytes_read);
                        if (riff_type != file_content_type::UNKNOWN)
                            detected_type = riff_type;
                    }

                    // Special handling for ZIP (could be Office document)
                    if (detected_type == file_content_type::COMPRESSED &&
                        sig.bytes == impl::sig_zip)
                    {
                        detected_type = impl::check_office_type(filename);
                    }

                    // Binary types
                    return false;
                }
            }
        }

        // Step 2: Check for XML/HTML content
        if (impl::is_xml_content(buffer.data(), bytes_read))
        {
            detected_type = file_content_type::TEXT_XML;
            return true;
        }

        // Step 3: Calculate entropy to distinguish text from binary
        const double entropy = impl::calculate_entropy(buffer.data(), bytes_read);

        // Step 4: Use heuristics to classify content
        // Entropy thresholds:
        //   < 5.0  : Likely plain text
        //   5.0-6.8: Could be text or structured binary
        //   > 6.8  : Likely compressed/encrypted/random binary

        const bool is_text = impl::is_text_content(buffer.data(), bytes_read);

        if (is_text && entropy < 6.5)
        {
            // High probability of plain text (< 5.5)
            // Or could be text with some binary content (e.g., source code with special chars)
            detected_type = file_content_type::TEXT_PLAIN;
            return true;
        }
       
        // Likely binary content (no recognized format)
        detected_type = file_content_type::UNKNOWN;
        return false;
    }

    // ---------------------------------------------------------------------------------   

    // Compute Levenshtein (edit) distance between two token sequences
    inline size_t edit_distance(const std::vector<int>& tokens1, const std::vector<int>& tokens2)
    {
        const size_t len1 = tokens1.size();
        const size_t len2 = tokens2.size();

        if (len1 == 0) return len2;
        if (len2 == 0) return len1;

        // Ensure we iterate over the shorter sequence for memory efficiency
        const std::vector<int>& shorter = (len1 < len2) ? tokens1 : tokens2;
        const std::vector<int>& longer = (len1 < len2) ? tokens2 : tokens1;
        const size_t short_len = shorter.size();
        const size_t long_len = longer.size();

        // Two-row DP: only keep current and previous row
        std::vector<size_t> prev_row(short_len + 1);
        std::vector<size_t> curr_row(short_len + 1);

        // Initialize first row
        for (size_t j = 0; j <= short_len; ++j)
            prev_row[j] = j;

        // Fill DP table row by row
        for (size_t i = 1; i <= long_len; ++i)
        {
            curr_row[0] = i;

            for (size_t j = 1; j <= short_len; ++j)
            {
                if (longer[i - 1] == shorter[j - 1])
                {
                    curr_row[j] = prev_row[j - 1];
                }
                else
                {
                    curr_row[j] = 1 + std::min({
                        prev_row[j],        // Deletion
                        curr_row[j - 1],    // Insertion
                        prev_row[j - 1]     // Substitution
                        });
                }
            }

            std::swap(prev_row, curr_row);
        }

        return prev_row[short_len];
    }
    
    // Compute normalized edit distance as a similarity score between 0 and 1
    inline double normalized_edit_similarity(const std::vector<int>& tokens1, const std::vector<int>& tokens2)
    {
        if (tokens1.empty() && tokens2.empty())
            return 1.0;

        const size_t max_len = std::max(tokens1.size(), tokens2.size());
        if (max_len == 0)
            return 1.0;

        const size_t dist = edit_distance(tokens1, tokens2);
        return 1.0 - (static_cast<double>(dist) / max_len);
    }

    // Compute token-level precision, recall, and F1-score
    struct token_overlap_metrics
    {
        double precision;  // What fraction of generated tokens appear in reference
        double recall;     // What fraction of reference tokens appear in generated
        double f1_score;   // Harmonic mean of precision and recall

        void print() const
        {
            std::cout << "Token overlap metrics:\n"
                << "  Precision: " << std::fixed << std::setprecision(4) << (precision * 100.0) << "%\n"
                << "  Recall:    " << std::fixed << std::setprecision(4) << (recall * 100.0) << "%\n"
                << "  F1-score:  " << std::fixed << std::setprecision(4) << (f1_score * 100.0) << "%\n";
        }
    };

    inline token_overlap_metrics compute_token_overlap(
        const std::vector<int>& reference,
        const std::vector<int>& generated)
    {
        token_overlap_metrics metrics{ 0.0, 0.0, 0.0 };

        if (reference.empty() || generated.empty())
            return metrics;

        // Count matching tokens
        std::multiset<int> ref_tokens(reference.begin(), reference.end());
        std::multiset<int> gen_tokens(generated.begin(), generated.end());

        size_t matches = 0;
        for (int token : gen_tokens) {
            auto it = ref_tokens.find(token);
            if (it != ref_tokens.end()) {
                ++matches;
                ref_tokens.erase(it);  // Remove to handle duplicates correctly
            }
        }

        // Calculate precision and recall
        metrics.precision = static_cast<double>(matches) / generated.size();
        metrics.recall = static_cast<double>(matches) / reference.size();

        // Calculate F1-score
        if (metrics.precision + metrics.recall > 0.0) {
            metrics.f1_score = 2.0 * (metrics.precision * metrics.recall) /
                (metrics.precision + metrics.recall);
        }

        return metrics;
    }

    // Compute BLEU-like n-gram overlap score
    inline double compute_ngram_overlap(
        const std::vector<int>& reference,
        const std::vector<int>& generated,
        int max_n = 4)
    {
        if (reference.empty() || generated.empty())
            return 0.0;

        double total_score = 0.0;
        int valid_n_count = 0;

        // Compute overlap for n-grams of size 1 to max_n
        for (int n = 1; n <= max_n; ++n) {
            if (static_cast<size_t>(n) > reference.size() ||
                static_cast<size_t>(n) > generated.size())
                break;

            // Extract n-grams from reference
            std::map<std::vector<int>, size_t> ref_ngrams;
            for (size_t i = 0; i <= reference.size() - n; ++i) {
                std::vector<int> ngram(reference.begin() + i, reference.begin() + i + n);
                ref_ngrams[ngram]++;
            }

            // Count matching n-grams in generated
            size_t matches = 0;
            size_t total_gen_ngrams = 0;
            for (size_t i = 0; i <= generated.size() - n; ++i) {
                std::vector<int> ngram(generated.begin() + i, generated.begin() + i + n);
                total_gen_ngrams++;

                auto it = ref_ngrams.find(ngram);
                if (it != ref_ngrams.end() && it->second > 0) {
                    matches++;
                    it->second--;  // Decrement to handle multiple occurrences
                }
            }

            if (total_gen_ngrams > 0) {
                total_score += static_cast<double>(matches) / total_gen_ngrams;
                valid_n_count++;
            }
        }

        // Return average n-gram precision
        return valid_n_count > 0 ? total_score / valid_n_count : 0.0;
    }

    // Text similarity report
    struct text_similarity_report
    {
        double edit_similarity;         // Normalized Levenshtein distance
        token_overlap_metrics overlap;  // Token-level precision/recall/F1
        double ngram_score;             // N-gram overlap (BLEU-like)

        void print() const
        {
            std::cout << "\n=== Text similarity report ===\n";
            std::cout << "Edit similarity (order-sensitive): "
                << std::fixed << std::setprecision(4) << (edit_similarity * 100.0) << "%\n\n";

            overlap.print();

            std::cout << "\nN-gram overlap (BLEU-like): "
                << std::fixed << std::setprecision(4) << (ngram_score * 100.0) << "%\n";
            std::cout << "==============================\n\n";
        }
    };

    inline text_similarity_report compute_text_similarity(
        const std::vector<int>& reference,
        const std::vector<int>& generated)
    {
        text_similarity_report report;

        report.edit_similarity = normalized_edit_similarity(reference, generated);
        report.overlap = compute_token_overlap(reference, generated);
        report.ngram_score = compute_ngram_overlap(reference, generated, 4);

        return report;
    }

    class inference_context
    {
    public:
        inference_context(
            long window_size = 256,
            long context_multiplier = 10,
            long padding_token = 0
        ) : window_size_(window_size),
            context_capacity_(window_size * context_multiplier),
            padding_token_(padding_token),
            current_size_(0)
        {
            DLIB_CASSERT(window_size > 0, "Window size must be positive");
            DLIB_CASSERT(context_multiplier > 0, "Context multiplier must be positive");
            context_.reserve(context_capacity_);
        }

        void add_token(unsigned long token)
        {
            if (current_size_ == context_capacity_)
            {
                // FIFO: remove oldest, add newest
                context_.erase(context_.begin());
                context_.push_back(static_cast<int>(token));
            }
            else
            {
                // Still room in context
                context_.push_back(static_cast<int>(token));
                current_size_++;
            }
        }

        void add_tokens(const std::vector<unsigned long>& tokens)
        {
            for (unsigned long token : tokens) add_token(token);
        }

        void add_tokens(const std::vector<int>& tokens)
        {
            for (int token : tokens) add_token(static_cast<unsigned long>(token));
        }

        matrix<int, 0, 1> get_input_window(long custom_window_size = -1) const
        {
            long win_size = (custom_window_size > 0) ? custom_window_size : window_size_;

            // Validate custom_window_size
            DLIB_CASSERT(win_size > 0, "Window size must be positive");
            DLIB_CASSERT(win_size <= context_capacity_,
                "Requested window size (" << win_size << ") exceeds context capacity (" << context_capacity_ << ")");

            matrix<int, 0, 1> window(win_size, 1);

            if (current_size_ >= win_size)
            {
                // Context has enough tokens - take last win_size tokens
                for (long i = 0; i < win_size; ++i)
                    window(i) = context_[current_size_ - win_size + i];
            }
            else
            {
                // Context has fewer tokens - left pad
                long padding_needed = win_size - current_size_;

                for (long i = 0; i < padding_needed; ++i)
                    window(i) = padding_token_;
                for (long i = 0; i < current_size_; ++i)
                    window(padding_needed + i) = context_[i];
            }

            return window;
        }

        void reset()
        {
            context_.clear();
            current_size_ = 0;
        }

        void resize_context(long new_capacity)
        {
            DLIB_CASSERT(new_capacity > 0, "New capacity must be positive");

            if (new_capacity < current_size_)
            {
                // Keep only the last new_capacity tokens
                context_.erase(context_.begin(), context_.begin() + (current_size_ - new_capacity));
                current_size_ = new_capacity;
            }

            context_capacity_ = new_capacity;
            context_.reserve(context_capacity_);
        }

        long size() const { return current_size_; }
        long capacity() const { return context_capacity_; }
        long window_size() const { return window_size_; }
        bool is_full() const { return current_size_ >= context_capacity_; }
        const std::vector<int>& get_full_context() const { return context_; }

        std::string to_string(bool show_all = false) const
        {
            std::ostringstream ss;
            ss << "InferenceContext[size=" << current_size_
                << "/" << context_capacity_
                << ", window=" << window_size_ << "]\n";

            if (show_all && current_size_ > 0)
            {
                ss << "Tokens: [";
                long display_count = show_all ? current_size_ : std::min(20L, current_size_);
                for (long i = 0; i < display_count; ++i)
                {
                    ss << context_[i];
                    if (i < display_count - 1) ss << ", ";
                }
                if (current_size_ > display_count)
                {
                    ss << " ... +" << (current_size_ - display_count) << " more";
                }
                ss << "]";
            }

            return ss.str();
        }

        friend void serialize(const inference_context& item, std::ostream& out)
        {
            serialize("inference_context", out);
            serialize(item.window_size_, out);
            serialize(item.context_capacity_, out);
            serialize(item.padding_token_, out);
            serialize(item.current_size_, out);
            serialize(item.context_, out);
        }

        friend void deserialize(inference_context& item, std::istream& in)
        {
            std::string name;
            deserialize(name, in);
            if (name != "inference_context")
            {
                throw serialization_error("Error deserializing object of type 'inference_context': "
                    "expected 'inference_context' but got '" + name + "'");
            }

            deserialize(item.window_size_, in);
            deserialize(item.context_capacity_, in);
            deserialize(item.padding_token_, in);
            deserialize(item.current_size_, in);
            deserialize(item.context_, in);
        }

    private:
        std::vector<int> context_;      // Full context history
        long window_size_;               // Window size for model input
        long context_capacity_;          // Maximum context size
        long padding_token_;             // Token used for left padding
        long current_size_;              // Current number of tokens
    };

    inline void build_single_token_prediction_dataset(
        const std::vector<std::vector<int>>& token_sequences,
        long window_len,
        long padding_token,
        bool use_left_padding,
        std::vector<matrix<int, 0, 1>>& X,
        std::vector<unsigned long>& Y)
    {
        X.clear();
        Y.clear();

        for (const auto& seq : token_sequences)
        {
            const long len = static_cast<long>(seq.size());
            if (len <= 1) continue;

            long start = 0;
            if (len < window_len)
            {
                if (!use_left_padding) continue;
                start = (len - window_len);
            }

            // Generate initial padded samples for sequences >= window_len
            if (use_left_padding && len >= window_len)
            {
                for (long pos = 1; pos < window_len; ++pos)
                {
                    matrix<int, 0, 1> window(window_len, 1);
                    long pad = window_len - pos;

                    for (long i = 0; i < pad; ++i) window(i) = padding_token;
                    for (long i = 0; i < pos; ++i) window(pad + i) = seq[i];

                    X.push_back(window);
                    Y.push_back(seq[pos]);
                }
            }

            // Slide window through sequence
            for (long pos = start; pos < len - 1; ++pos)
            {
                matrix<int, 0, 1> window(window_len, 1);

                for (long i = 0; i < window_len; ++i)
                {
                    long idx = pos + i;
                    window(i) = (idx >= 0 && idx < len) ? seq[idx] : padding_token;
                }

                long target_idx = pos + window_len;
                if (target_idx >= 0 && target_idx < len)
                {
                    X.push_back(window);
                    Y.push_back(seq[target_idx]);
                }
            }
        }
    }

    inline void build_multi_token_prediction_dataset(
        const std::vector<std::vector<int>>& source_sequences,
        const std::vector<std::vector<int>>& target_sequences,
        long src_window_len,
        long tgt_window_len,
        long padding_token,
        std::vector<matrix<int, 0, 1>>& X,
        std::vector<matrix<unsigned long, 0, 1>>& Y)
    {
        DLIB_CASSERT(source_sequences.size() == target_sequences.size(),
            "Source and target must have same size");

        X.clear();
        Y.clear();

        for (size_t i = 0; i < source_sequences.size(); ++i)
        {
            const auto& src = source_sequences[i];
            const auto& tgt = target_sequences[i];

            const long src_len = static_cast<long>(src.size());
            const long tgt_len = static_cast<long>(tgt.size());

            if (src_len == 0 || tgt_len == 0) continue;

            long src_pos = (src_len < src_window_len) ? (src_len - src_window_len) : 0;
            long tgt_pos = 0;

            while (true)
            {
                // Build source window
                matrix<int, 0, 1> src_window(src_window_len, 1);
                long src_real = 0;

                for (long j = 0; j < src_window_len; ++j)
                {
                    long idx = src_pos + j;
                    if (idx >= 0 && idx < src_len)
                    {
                        src_window(j) = src[idx];
                        src_real++;
                    }
                    else
                    {
                        src_window(j) = padding_token;
                    }
                }

                // Build target window
                matrix<unsigned long, 0, 1> tgt_window(tgt_window_len, 1);
                long tgt_real = 0;

                for (long j = 0; j < tgt_window_len; ++j)
                {
                    long idx = tgt_pos + j;
                    if (idx < tgt_len)
                    {
                        tgt_window(j) = tgt[idx];
                        tgt_real++;
                    }
                    else
                    {
                        tgt_window(j) = padding_token;
                    }
                }

                // Stop if no real tokens in either window
                if (src_real == 0 || tgt_real == 0) break;

                X.push_back(src_window);
                Y.push_back(tgt_window);

                // Stop if both sequences fully consumed
                if (src_pos + src_window_len >= src_len &&
                    tgt_pos + tgt_window_len >= tgt_len) break;

                src_pos++;
                tgt_pos++;
            }
        }
    }

    template <typename sample_type, typename label_type>
    void shuffle_training_dataset(
        std::vector<sample_type>& samples,
        std::vector<label_type>& labels,
        unsigned long seed = 0)
    {
        DLIB_CASSERT(samples.size() == labels.size(),
            "samples and labels must have the same size");

        const size_t dataset_size = samples.size();
        if (dataset_size <= 1) return;

        dlib::rand rng;
        if (seed != 0) rng = dlib::rand(seed);

        // Fisher-Yates shuffle algorithm
        for (size_t i = dataset_size - 1; i > 0; --i)
        {
            size_t j = rng.get_random_32bit_number() % (i + 1);

            // Swap samples[i] with samples[j]
            std::swap(samples[i], samples[j]);

            // Swap labels[i] with labels[j]
            std::swap(labels[i], labels[j]);
        }
    }

    enum class augmentation_mode
    {
        unk_token,
        random_token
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
        int random_token_max = -1)
    {
        DLIB_CASSERT(samples.size() == labels.size(),
            "samples and labels must have the same size");
        DLIB_CASSERT(augmentation_ratio >= 0.0 && augmentation_ratio <= 2.0,
            "augmentation_ratio must be between 0.0 and 2.0");
        DLIB_CASSERT(min_noise_tokens >= 0 && max_noise_tokens >= min_noise_tokens,
            "Invalid noise token range: min=" << min_noise_tokens << ", max=" << max_noise_tokens);

        if (mode == augmentation_mode::random_token)
        {
            DLIB_CASSERT(random_token_min >= 0 && random_token_max > random_token_min,
                "Invalid random token range for random_token mode: ["
                << random_token_min << ", " << random_token_max << "]");
        }

        const size_t original_size = samples.size();
        if (original_size == 0 || augmentation_ratio == 0.0) return;

        const size_t num_augmented = static_cast<size_t>(original_size * augmentation_ratio);
        if (num_augmented == 0) return;

        samples.reserve(original_size + num_augmented);
        labels.reserve(original_size + num_augmented);

        dlib::rand rng;
        if (seed != 0) rng = dlib::rand(seed);

        // Helper to draw a random token in [random_token_min, random_token_max] while
        // avoiding both padding_token and noise_token. The exclusion is best-effort:
        // if the range is too narrow, we just retry a few times then return what we have.
        auto draw_random_token = [&]() -> int
            {
                const int range_size = random_token_max - random_token_min + 1;
                for (int attempt = 0; attempt < 8; ++attempt)
                {
                    const int candidate = random_token_min +
                        static_cast<int>(rng.get_random_32bit_number() % range_size);
                    if (candidate != padding_token && candidate != noise_token)
                        return candidate;
                }
                // Fallback: return any value in range, even if it collides
                return random_token_min +
                    static_cast<int>(rng.get_random_32bit_number() % range_size);
            };

        for (size_t aug_idx = 0; aug_idx < num_augmented; ++aug_idx)
        {
            const size_t source_idx = rng.get_random_32bit_number() % original_size;

            auto augmented_sample = samples[source_idx];
            auto augmented_label = labels[source_idx];

            std::vector<long> valid_positions;
            const long sample_length = augmented_sample.nr();

            for (long i = 0; i < sample_length; ++i)
            {
                if (augmented_sample(i) != padding_token)
                    valid_positions.push_back(i);
            }

            if (valid_positions.empty()) continue;

            const long num_valid = static_cast<long>(valid_positions.size());
            const long effective_max = std::min(max_noise_tokens, num_valid);
            const long effective_min = std::min(min_noise_tokens, effective_max);

            long num_noise = effective_min;
            if (effective_max > effective_min)
            {
                num_noise = effective_min +
                    (rng.get_random_32bit_number() % (effective_max - effective_min + 1));
            }

            const long max_reasonable = std::max(1L, static_cast<long>(num_valid * 0.3));
            num_noise = std::min(num_noise, max_reasonable);

            std::vector<long> noise_positions = valid_positions;
            for (long i = static_cast<long>(noise_positions.size()) - 1; i > 0; --i)
            {
                long j = rng.get_random_32bit_number() % (i + 1);
                std::swap(noise_positions[i], noise_positions[j]);
            }

            for (long i = 0; i < num_noise; ++i)
            {
                if (mode == augmentation_mode::unk_token)
                {
                    augmented_sample(noise_positions[i]) = noise_token;
                }
                else  // random_token mode: each replaced position gets its own random draw
                {
                    augmented_sample(noise_positions[i]) = draw_random_token();
                }
            }

            samples.push_back(std::move(augmented_sample));
            labels.push_back(std::move(augmented_label));
        }
    }

    // ---------------------------------------------------------------------------------
    // Corpus files
    // ---------------------------------------------------------------------------------

    /* Corpora are exchanged as sentinel-separated UTF-8 text rather than as JSON: the
       format survives inspection with a pager, a grep and a diff, which is what a corpus
       is actually looked at with, and it needs no parser beyond a line comparison. A
       sentinel is recognized only when it is the whole line, so a document quoting one
       inside a paragraph is kept verbatim. */
    const char* const corpus_document_sentinel  = "<<<doc>>>";
    const char* const corpus_record_sentinel    = "<<<record>>>";
    const char* const corpus_system_sentinel    = "<<<system>>>";
    const char* const corpus_user_sentinel      = "<<<user>>>";
    const char* const corpus_assistant_sentinel = "<<<assistant>>>";

    /* One untokenized supervised example, as written by the corpus preparation stage.
       The system block may be empty, in which case the conversation template emits its
       own default when it has one. */
    struct chat_record
    {
        std::string system;
        std::string user;
        std::string assistant;
    };

    namespace impl
    {
        inline std::string strip_eol(const std::string& line)
        {
            // Corpus files are routinely produced on one platform and consumed on
            // another; a trailing carriage return would otherwise become part of the
            // text and, worse, of a sentinel comparison.
            if (!line.empty() && line.back() == '\r') return line.substr(0, line.size() - 1);
            return line;
        }

        inline void trim_trailing_blanks(std::string& text)
        {
            size_t end = text.size();
            while (end > 0 && (text[end - 1] == '\n' || text[end - 1] == '\r'
                || text[end - 1] == ' ' || text[end - 1] == '\t')) --end;
            text.resize(end);
        }
    }

    /* Documents of a plain corpus file, for the knowledge-alignment stage. Anything
       before the first sentinel is ignored, which lets a file carry a header comment. */
    // ---------------------------------------------------------------------------------
    // Corpus writing and filters
    // ---------------------------------------------------------------------------------

    inline void write_corpus_document(
        std::ostream& out,
        const std::string& text)
    {
        static const char* const sentinels[] = {
            corpus_document_sentinel, corpus_record_sentinel, corpus_system_sentinel,
            corpus_user_sentinel, corpus_assistant_sentinel};
        out << corpus_document_sentinel << '\n';
        std::size_t begin = 0;
        while (begin < text.size())
        {
            std::size_t end = text.find('\n', begin);
            if (end == std::string::npos) end = text.size();
            std::string line = text.substr(begin, end - begin);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            for (const char* s : sentinels)
                if (line == s) line += ' ';
            out << line << '\n';
            begin = end + 1;
        }
    }

    inline void read_document_corpus(
        std::istream& in,
        std::vector<std::string>& documents)
    {
        documents.clear();
        std::string line, current;
        bool open = false;
        while (std::getline(in, line))
        {
            line = impl::strip_eol(line);
            if (line == corpus_document_sentinel)
            {
                if (open)
                {
                    impl::trim_trailing_blanks(current);
                    if (!current.empty()) documents.push_back(current);
                }
                current.clear();
                open = true;
                continue;
            }
            if (!open) continue;
            current += line;
            current += '\n';
        }
        if (open)
        {
            impl::trim_trailing_blanks(current);
            if (!current.empty()) documents.push_back(current);
        }
    }

    struct text_quality
    {
        std::size_t characters = 0;
        std::size_t letters = 0;
        std::size_t words = 0;
        std::size_t lines = 0;
        double letter_share = 0;
        double repeated_line_share = 0;
        double repeated_ngram_share = 0;
    };

    namespace impl
    {
        inline char32_t lower_letter(char32_t c)
        {
            if (c == 0x218 || c == 0x21A) return c + 1;
            return unicode_text::to_lower(c);
        }

        inline std::uint64_t fnv1a(const std::string& s)
        {
            std::uint64_t h = 1469598103934665603ull;
            for (unsigned char ch : s) h = (h ^ ch) * 1099511628211ull;
            return h;
        }
    }

    inline text_quality measure_text_quality(
        const std::string& text)
    {
        text_quality q;
        std::size_t non_blank = 0, line_chars = 0, repeated_chars = 0;
        std::unordered_set<std::string> lines_seen;
        std::string line, word;
        std::vector<std::uint64_t> words;
        auto end_word = [&]() {
            if (word.empty()) return;
            ++q.words;
            words.push_back(impl::fnv1a(word));
            word.clear();
        };
        auto end_line = [&]() {
            std::string key;
            std::size_t length = 0;
            bool blank = false;
            std::size_t i = 0;
            while (i < line.size())
            {
                const std::size_t start = i;
                const char32_t c = unicode_text::utf8_next(line, i);
                if (unicode_text::is_space(c))
                {
                    blank = true;
                    continue;
                }
                if (blank && !key.empty())
                {
                    key += ' ';
                    ++length;
                }
                blank = false;
                key.append(line, start, i - start);
                ++length;
            }
            line.clear();
            if (key.empty()) return;
            ++q.lines;
            line_chars += length;
            if (!lines_seen.insert(key).second) repeated_chars += length;
        };
        std::size_t i = 0;
        while (i < text.size())
        {
            const std::size_t start = i;
            const char32_t c = unicode_text::utf8_next(text, i);
            ++q.characters;
            if (c == '\n')
            {
                end_word();
                end_line();
                continue;
            }
            line.append(text, start, i - start);
            if (unicode_text::is_space(c))
            {
                end_word();
                continue;
            }
            ++non_blank;
            if (unicode_text::is_letter(c))
            {
                ++q.letters;
                unicode_text::utf8_append(word, impl::lower_letter(c));
            }
            else
            {
                end_word();
            }
        }
        end_word();
        end_line();
        q.letter_share = non_blank ? static_cast<double>(q.letters) / non_blank : 0;
        q.repeated_line_share = line_chars ? static_cast<double>(repeated_chars) / line_chars : 0;
        if (words.size() >= 5)
        {
            std::unordered_set<std::uint64_t> grams;
            std::size_t total = 0, repeated = 0;
            for (std::size_t k = 0; k + 5 <= words.size(); ++k)
            {
                std::uint64_t h = 1469598103934665603ull;
                for (std::size_t j = k; j < k + 5; ++j) h = (h ^ words[j]) * 1099511628211ull;
                ++total;
                if (!grams.insert(h).second) ++repeated;
            }
            q.repeated_ngram_share = static_cast<double>(repeated) / total;
        }
        return q;
    }

    namespace impl
    {
        struct language_tables
        {
            std::vector<std::string> codes;
            std::unordered_map<std::string, std::vector<int>> words;   // languages listing a word
            std::unordered_map<char32_t, int> letters;                  // letters proper to a language
            int greek = -1, cyrillic = -1;
        };

        inline const language_tables& european_languages()
        {
            static const char* const words[][2] = {
                {"bg", "\xD0\xB8 \xD0\xBD\xD0\xB0 \xD0\xB7\xD0\xB0 \xD0\xB4\xD0\xB0 \xD1\x81\xD0\xB5 "
                       "\xD0\xB2 \xD0\xBE\xD1\x82 \xD1\x81 \xD0\xB5 \xD0\xBD\xD0\xB5 \xD1\x87\xD0\xB5 "
                       "\xD1\x81\xD0\xB0 \xD0\xBF\xD0\xBE \xD0\xBA\xD0\xB0\xD1\x82\xD0\xBE \xD0\xB4\xD0\xBE "
                       "\xD1\x82\xD0\xBE\xD0\xB9 \xD1\x82\xD1\x8F \xD0\xBD\xD0\xBE \xD1\x89\xD0\xB5 "
                       "\xD1\x82\xD0\xBE\xD0\xB2\xD0\xB0 \xD1\x81\xD1\x8A\xD1\x81 \xD0\xBF\xD1\x80\xD0\xB8 "
                       "\xD0\xB8\xD0\xBB\xD0\xB8 \xD0\xBA\xD0\xBE\xD0\xB9\xD1\x82\xD0\xBE "
                       "\xD0\xBA\xD0\xBE\xD0\xB8\xD1\x82\xD0\xBE \xD0\xBA\xD0\xBE\xD0\xB5\xD1\x82\xD0\xBE "
                       "\xD0\xB1\xD0\xB5\xD1\x88\xD0\xB5 \xD0\xB8\xD0\xBC\xD0\xB0 "
                       "\xD0\xB1\xD1\x8A\xD0\xB4\xD0\xB5 \xD0\xB2\xD0\xB5\xD1\x87\xD0\xB5 "
                       "\xD1\x82\xD0\xB5\xD0\xB7\xD0\xB8 \xD0\xBA\xD0\xBE\xD1\x8F\xD1\x82\xD0\xBE"},
                {"cs", "a v se na je \xC5\xBE"
                       "e s z do o to k i jako by ale pro jsou jsem byl byla bylo jeho jej\xC3\xAD nebo tak "
                       "kter\xC3\xA9 kter\xC3\xBD kter\xC3\xA1 tak\xC3\xA9 u\xC5\xBE p\xC5\x99i od po jen "
                       "v\xC5\xA1"
                       "ak je\xC5\xA1t\xC4\x9B mezi podle toho t\xC3\xADm"},
                {"da", "og i at det er en til p\xC3\xA5 som de med af for ikke der den et har var han hun "
                       "om vi kan fra sig men eller skal v\xC3\xA6re blev ogs\xC3\xA5 efter denne dette ved "
                       "n\xC3\xA5r hvor deres"},
                {"de", "der die das und ist nicht zu den von mit sich des auf f\xC3\xBCr im dem ein eine "
                       "einer eines auch es an werden wird aus er sie wir bei oder nach sind wurde noch "
                       "\xC3\xBC"
                       "ber durch kann haben hat als wie zum zur dass"},
                {"el", "\xCE\xBA\xCE\xB1\xCE\xB9 \xCF\x84\xCE\xBF \xCF\x84\xCE\xB7\xCF\x82 "
                       "\xCF\x84\xCE\xB7\xCE\xBD \xCF\x84\xCE\xBF\xCF\x85 \xCF\x84\xCE\xB1 "
                       "\xCF\x84\xCF\x89\xCE\xBD \xCE\xB7 \xCE\xBF \xCE\xBF\xCE\xB9 \xCF\x83\xCE\xB5 "
                       "\xCE\xBD\xCE\xB1 \xCE\xBC\xCE\xB5 \xCE\xB3\xCE\xB9\xCE\xB1 \xCE\xB1\xCF\x80\xCF\x8C "
                       "\xCF\x80\xCE\xBF\xCF\x85 \xCF\x83\xCF\x84\xCE\xBF \xCF\x83\xCF\x84\xCE\xB7\xCE\xBD "
                       "\xCE\xB5\xCE\xAF\xCE\xBD\xCE\xB1\xCE\xB9 \xCE\xB8\xCE\xB1 \xCE\xB4\xCE\xB5\xCE\xBD "
                       "\xCF\x89\xCF\x82 \xCF\x83\xCF\x84\xCE\xB7 \xCF\x83\xCF\x84\xCE\xB9\xCF\x82 "
                       "\xCF\x83\xCF\x84\xCE\xBF\xCE\xBD \xCF\x84\xCE\xB9\xCF\x82 "
                       "\xCF\x84\xCE\xBF\xCF\x85\xCF\x82 \xCE\xAD\xCE\xBD\xCE\xB1 \xCE\xBC\xCE\xB9\xCE\xB1"},
                {"en", "the and of to is in that it for was with as on be by this are from at or which have "
                       "an not has were been their they will would there can also but its these we you he "
                       "she"},
                {"es", "el la los las de del y en que es un una por con para se no su sus al lo como "
                       "m\xC3\xA1s pero este esta son fue ha han entre tambi\xC3\xA9n sobre sin hay muy "
                       "cuando desde ya"},
                {"et", "ja on ei see et oli kui ka ta mis aga nagu v\xC3\xB5i siis ning kes oma seda selle "
                       "mida need nad olid olla ole veel k\xC3\xB5ik \xC3\xBCle p\xC3\xA4rast juba sest "
                       "v\xC3\xA4ga ainult peab kas tema meie teie kuid vaid"},
                {"fi", "ja on ei se ett\xC3\xA4 oli joka mutta kun tai kuin my\xC3\xB6s ovat h\xC3\xA4n "
                       "niin sen ole jos mit\xC3\xA4 voi vain t\xC3\xA4m\xC3\xA4 n\xC3\xA4m\xC3\xA4 olla "
                       "sek\xC3\xA4 sit\xC3\xA4 siit\xC3\xA4 jo jotka mukaan kanssa koska vaan "
                       "heid\xC3\xA4n olivat t\xC3\xA4ss\xC3\xA4 siin\xC3\xA4 ne eli"},
                {"fr", "le la les de des du et est une un en que qui dans pour pas sur au aux avec ce ces "
                       "il elle sont par plus ne se son sa ses nous vous ont \xC3\xAAtre mais ou cette "
                       "\xC3\xA9t\xC3\xA9 leur"},
                {"ga", "agus an na ar le is go a i do ag s\xC3\xA9 s\xC3\xAD n\xC3\xADl t\xC3\xA1 "
                       "bh\xC3\xAD \xC3\xB3 seo sin ach n\xC3\xB3 mar faoi chun leis as ina at\xC3\xA1 aige "
                       "aici iad sinn siad gach nach n\xC3\xAD c\xC3\xA9 freisin d\xC3\xA1 \xC3\xB3n"},
                {"hr", "i je u na za da se su koji s sa od ne to bi kao ili iz pri do o k jo\xC5\xA1 bio "
                       "bila bilo te mo\xC5\xBE"
                       "e me\xC4\x91u ve\xC4\x87 jer \xC5\xA1to kako ali a sve ih nije biti prema"},
                {"hu", "a az \xC3\xA9s hogy nem is egy van meg de csak ez el mint m\xC3\xA1r volt "
                       "m\xC3\xA9g ki azt ha vagy kell lesz nagyon ami amely sem ut\xC3\xA1n "
                       "k\xC3\xB6z\xC3\xB6tt pedig minden szerint \xC3\xADgy mert illetve valamint ezt "
                       "nincs lehet"},
                {"it", "il lo la i gli le di del della dei delle e \xC3\xA8 che un una per in con non si da "
                       "al alla sono come anche pi\xC3\xB9 ma nel nella questo questa essere ha hanno degli "
                       "sul"},
                {"lt", "ir yra kad su \xC4\xAF i\xC5\xA1 ne tai o bet kaip buvo jo jos u\xC5\xBE nuo per "
                       "apie d\xC4\x97l tik taip ar jau kuris kuri kurie savo n\xC4\x97ra gali b\xC5\xABti "
                       "bei tarp po prie iki labai jie mes j\xC5\xABs"},
                {"lv", "un ir ka uz no ar par kas bet k\xC4\x81 ar\xC4\xAB vai tas t\xC4\x81 to pie "
                       "l\xC4\xAB"
                       "dz p\xC4\x93"
                       "c bija b\xC5\xABt var vi\xC5\x86\xC5\xA1 vi\xC5\x86"
                       "a vi\xC5\x86i m\xC4\x93s j\xC5\xABs \xC4\xBCoti tikai v\xC4\x93l kur kad "
                       "kur\xC5\xA1 kura starp savu sava tiek tika"},
                {"mt", "il ta u li fl g\xC4\xA7"
                       "al ma minn f b x mill tal dan din dawn kien kienet huwa hija jew i\xC5\xBC"
                       "da wkoll b\xC4\xA7"
                       "ala fuq kull biex sa aktar anke hemm hekk g\xC4\xA7"
                       "ax meta ukoll lil mal bl sabiex"},
                {"nl", "de het een en van in is dat op te zijn voor met die niet aan er om ook als bij door "
                       "maar naar worden wordt werd kan deze dit zich nog uit hebben heeft wat was zal"},
                {"pl", "i w na z si\xC4\x99 nie do to \xC5\xBC"
                       "e jest o jak ale po co od za przez dla jego jej s\xC4\x85 by\xC4\x87 tak czy tylko "
                       "ju\xC5\xBC mo\xC5\xBC"
                       "e oraz kt\xC3\xB3ry kt\xC3\xB3ra kt\xC3\xB3re ich tak\xC5\xBC"
                       "e przy by\xC5\x82 by\xC5\x82"
                       "a by\xC5\x82o gdy ze"},
                {"pt", "o a os as de do da dos das e em que \xC3\xA9 um uma para com n\xC3\xA3o no na nos "
                       "nas por se mais ao aos como mas foi ser s\xC3\xA3o \xC3\xA0 tamb\xC3\xA9m pelo pela "
                       "seu sua ou isso este est\xC3\xA1"},
                {"ro", "\xC8\x99i \xC5\x9Fi \xC3\xAEn de la cu pe un o a al ale care c\xC4\x83 este sunt "
                       "din pentru nu se mai ca sau fost prin dup\xC4\x83 acest aceast\xC4\x83 aceasta lui "
                       "ei au va fi dar iar despre \xC3\xAEntre"},
                {"sk", "a v sa na je \xC5\xBE"
                       "e s z do o to k i ako by ale pre s\xC3\xBA som bol bola bolo jeho jej alebo tak "
                       "ktor\xC3\xA9 ktor\xC3\xBD ktor\xC3\xA1 tie\xC5\xBE u\xC5\xBE pri od po len v\xC5\xA1"
                       "ak e\xC5\xA1te medzi pod\xC4\xBE"
                       "a toho t\xC3\xBDm aj sme nie"},
                {"sl", "in je v na za da se so ki z s pa tudi ne to bi od po kot ali iz pri do o k \xC5\xA1"
                       "e bil bila bilo ter lahko med \xC5\xBE"
                       "e saj ker ve\xC4\x8D kar jih tega sem"},
                {"sv", "och i att det som en p\xC3\xA5 \xC3\xA4r av f\xC3\xB6r med till den har de inte om "
                       "ett var jag men s\xC3\xA5 kan fr\xC3\xA5n ska eller efter n\xC3\xA4r vid sig "
                       "ocks\xC3\xA5 under mot hade blev finns mycket detta denna alla"},
            };
            static const struct { const char* code; char32_t letters[8]; } hints[] = {
                {"cs", {0x159, 0x16F, 0x11B}},
                {"de", {0xDF}},
                {"da", {0xE6, 0xF8}},
                {"es", {0xF1}},
                {"hr", {0x111}},
                {"hu", {0x151, 0x171}},
                {"lt", {0x117, 0x12F, 0x173}},
                {"lv", {0x101, 0x113, 0x12B, 0x137, 0x13C, 0x146, 0x123}},
                {"mt", {0x127, 0x121, 0x10B}},
                {"pl", {0x105, 0x119, 0x142, 0x144, 0x15B, 0x17A}},
                {"pt", {0xE3, 0xF5}},
                {"ro", {0x219, 0x21B, 0x15F, 0x163, 0x103}},
                {"sk", {0x13E, 0x13A, 0x155}},
            };
            static const language_tables tables = [] {
                language_tables t;
                for (const auto& entry : words)
                {
                    const int index = static_cast<int>(t.codes.size());
                    t.codes.push_back(entry[0]);
                    if (t.codes.back() == "el") t.greek = index;
                    if (t.codes.back() == "bg") t.cyrillic = index;
                    std::istringstream list(entry[1]);
                    std::string w;
                    while (list >> w) t.words[w].push_back(index);
                }
                for (const auto& h : hints)
                {
                    int index = -1;
                    for (std::size_t k = 0; k < t.codes.size(); ++k)
                        if (t.codes[k] == h.code) index = static_cast<int>(k);
                    for (char32_t c : h.letters)
                        if (c && index >= 0) t.letters[c] = index;
                }
                return t;
            }();
            return tables;
        }
    }

    inline std::string identify_language(
        const std::string& text,
        double* confidence = nullptr)
    {
        const impl::language_tables& t = impl::european_languages();
        const int n = static_cast<int>(t.codes.size());
        if (confidence) *confidence = 0;
        const std::size_t limit = std::min<std::size_t>(text.size(), 256u << 10);
        std::size_t latin = 0, greek = 0, cyrillic = 0, foreign_cyrillic = 0;
        std::vector<std::string> words;
        std::vector<int> hint_count(n, 0);
        std::string word;
        std::size_t i = 0;
        while (i < limit)
        {
            const char32_t c = impl::lower_letter(unicode_text::utf8_next(text, i));
            if (!unicode_text::is_letter(c))
            {
                if (!word.empty()) words.push_back(word);
                word.clear();
                continue;
            }
            if ((c >= 0x370 && c <= 0x3FF) || (c >= 0x1F00 && c <= 0x1FFF)) ++greek;
            else if (c >= 0x400 && c <= 0x52F)
            {
                ++cyrillic;
                switch (c)
                {
                    case 0x44B: case 0x44D: case 0x451: case 0x456: case 0x457: case 0x454: case 0x491:
                    case 0x458: case 0x459: case 0x45A: case 0x45B: case 0x452: case 0x45F: case 0x45E:
                    case 0x453: case 0x45C: case 0x455:
                        ++foreign_cyrillic;
                        break;
                    default:
                        break;
                }
            }
            else if (c < 0x250 || (c >= 0x1E00 && c <= 0x1EFF)) ++latin;
            const auto h = t.letters.find(c);
            if (h != t.letters.end()) ++hint_count[h->second];
            unicode_text::utf8_append(word, c);
        }
        if (!word.empty()) words.push_back(word);
        const std::size_t letters = latin + greek + cyrillic;
        if (letters < 20) return "";

        std::vector<char> candidate(n, 0);
        if (2 * greek > letters)
        {
            candidate[t.greek] = 1;
        }
        else if (2 * cyrillic > letters)
        {
            if (100 * foreign_cyrillic > cyrillic) return "";
            candidate[t.cyrillic] = 1;
        }
        else
        {
            if (2 * latin <= letters) return "";
            for (int k = 0; k < n; ++k) candidate[k] = (k != t.greek && k != t.cyrillic);
        }

        std::vector<double> score(n, 0);
        for (const auto& w : words)
        {
            const auto it = t.words.find(w);
            if (it == t.words.end()) continue;
            int shared = 0;
            for (int k : it->second) shared += candidate[k];
            if (!shared) continue;
            for (int k : it->second)
                if (candidate[k]) score[k] += 1.0 / shared;
        }
        for (int k = 0; k < n; ++k)
            if (candidate[k]) score[k] += 0.25 * hint_count[k];

        int best = -1;
        double second = 0;
        for (int k = 0; k < n; ++k)
        {
            if (!candidate[k]) continue;
            if (best < 0 || score[k] > score[best])
            {
                if (best >= 0) second = std::max(second, score[best]);
                best = k;
            }
            else
            {
                second = std::max(second, score[k]);
            }
        }
        if (best < 0 || score[best] < 2) return "";
        const double sure = score[best] / (score[best] + second);
        if (sure < 0.6) return "";
        if (confidence) *confidence = sure;
        return t.codes[best];
    }

    inline void load_document_corpus(
        const std::string& path,
        std::vector<std::string>& documents)
    {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("load_document_corpus: cannot open " + path);
        read_document_corpus(in, documents);
    }

    /* Records of a supervised corpus file, for the task-alignment stage. A record whose
       user or assistant field is empty is dropped rather than reported: the file is
       machine-written, and a half-filled record is a truncation of the last line, not
       something a caller can act on. */
    inline void load_chat_records(
        const std::string& path,
        std::vector<chat_record>& records)
    {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("load_chat_records: cannot open " + path);

        records.clear();
        chat_record current;
        std::string* field = nullptr;
        bool open = false;

        auto flush = [&]()
        {
            if (!open) return;
            impl::trim_trailing_blanks(current.system);
            impl::trim_trailing_blanks(current.user);
            impl::trim_trailing_blanks(current.assistant);
            if (!current.user.empty() && !current.assistant.empty())
                records.push_back(current);
            current = chat_record();
            field = nullptr;
        };

        std::string line;
        while (std::getline(in, line))
        {
            line = impl::strip_eol(line);
            if (line == corpus_record_sentinel)     { flush(); open = true; continue; }
            if (!open) continue;
            if (line == corpus_system_sentinel)     { field = &current.system;    continue; }
            if (line == corpus_user_sentinel)       { field = &current.user;      continue; }
            if (line == corpus_assistant_sentinel)  { field = &current.assistant; continue; }
            if (!field) continue;
            *field += line;
            *field += '\n';
        }
        flush();
    }

    // ---------------------------------------------------------------------------------
    // Near duplicates
    // ---------------------------------------------------------------------------------

    const std::size_t minhash_size = 64;

    namespace impl
    {
        // The finalizer of splitmix64: a fixed mixing of the bits, the same on every platform.
        inline std::uint64_t mix64(std::uint64_t x)
        {
            x += 0x9E3779B97F4A7C15ull;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
            return x ^ (x >> 31);
        }

        // The hash functions of text_minhash(): an odd multiplier and an offset each, drawn once from fixed seeds.
        struct minhash_functions
        {
            std::uint64_t a[minhash_size];
            std::uint64_t b[minhash_size];
            minhash_functions()
            {
                for (std::size_t i = 0; i < minhash_size; ++i)
                {
                    a[i] = mix64(2 * i + 1) | 1;
                    b[i] = mix64(2 * i + 2);
                }
            }
        };

        inline const minhash_functions& minhash_table()
        {
            static const minhash_functions table;
            return table;
        }
    }

    inline std::vector<std::uint16_t> text_minhash(
        const std::string& text,
        std::size_t shingle = 5)
    {
        if (shingle == 0) shingle = 1;
        // The words of the text, runs of letters and digits in lower case, each hashed once.
        std::vector<std::uint64_t> words;
        std::string word;
        auto end_word = [&]() {
            if (word.empty()) return;
            words.push_back(impl::fnv1a(word));
            word.clear();
        };
        std::size_t i = 0;
        while (i < text.size())
        {
            const char32_t c = unicode_text::utf8_next(text, i);
            if (unicode_text::is_letter(c))
                unicode_text::utf8_append(word, impl::lower_letter(c));
            else if (unicode_text::is_ascii_digit(c))
                word += static_cast<char>(c);
            else
                end_word();
        }
        end_word();
        std::vector<std::uint16_t> out(minhash_size, 0xFFFF);
        if (words.empty()) return out;
        const std::size_t k = std::min(shingle, words.size());
        const impl::minhash_functions& f = impl::minhash_table();
        // For each function, the smallest value it gives a sequence of words and that sequence.
        std::uint64_t low[minhash_size], chosen[minhash_size];
        for (std::size_t j = 0; j < minhash_size; ++j)
        {
            low[j] = ~0ull;
            chosen[j] = 0;
        }
        for (std::size_t s = 0; s + k <= words.size(); ++s)
        {
            std::uint64_t h = 1469598103934665603ull;
            for (std::size_t j = s; j < s + k; ++j) h = (h ^ words[j]) * 1099511628211ull;
            h = impl::mix64(h);
            for (std::size_t j = 0; j < minhash_size; ++j)
            {
                const std::uint64_t v = f.a[j] * h + f.b[j];
                if (v < low[j])
                {
                    low[j] = v;
                    chosen[j] = h;
                }
            }
        }
        // Sixteen bits of the sequence each function chose: two texts agree there when they hold that sequence.
        for (std::size_t j = 0; j < minhash_size; ++j)
            out[j] = static_cast<std::uint16_t>(chosen[j] >> 48);
        return out;
    }

    inline double minhash_similarity(
        const std::vector<std::uint16_t>& a,
        const std::vector<std::uint16_t>& b)
    {
        if (a.empty() || a.size() != b.size()) return 0;
        std::size_t same = 0;
        for (std::size_t i = 0; i < a.size(); ++i)
            same += a[i] == b[i] ? 1 : 0;
        return static_cast<double>(same) / static_cast<double>(a.size());
    }

    class near_duplicate_index
    {
    public:
        explicit near_duplicate_index(
            double threshold = 0.8) :
            threshold_(std::min(1.0, std::max(0.0, threshold)))
        {
            needed_ = static_cast<std::size_t>(std::ceil(threshold_ * minhash_size - 1e-9));
            cells_.assign(1024, cell());
        }

        near_duplicate_index(const near_duplicate_index&) = default;

        // A copy that fails leaves the index assigned as it was.
        near_duplicate_index& operator=(
            const near_duplicate_index& other)
        {
            if (this != &other)
            {
                near_duplicate_index copy(other);
                swap(copy);
            }
            return *this;
        }

        // A move leaves the index moved from empty, of the same threshold.
        near_duplicate_index(
            near_duplicate_index&& other) :
            threshold_(other.threshold_), needed_(other.needed_)
        {
            swap(other);
        }

        near_duplicate_index& operator=(
            near_duplicate_index&& other)
        {
            if (this != &other)
            {
                near_duplicate_index taken(std::move(other));
                swap(taken);
            }
            return *this;
        }

        double threshold() const { return threshold_; }
        std::size_t size() const { return slot_of_.size(); }
        bool contains(unsigned long id) const { return slot_of_.count(id) != 0; }

        void clear()
        {
            near_duplicate_index fresh(threshold_);
            swap(fresh);
        }

        void add(
            unsigned long id,
            const std::vector<std::uint16_t>& signature)
        {
            if (signature.size() != minhash_size)
                throw std::invalid_argument("near_duplicate_index::add: a signature of text_minhash() is expected");
            if (cells_.empty())
                cells_.assign(1024, cell());
            /*
                The slots of removed and replaced documents go once they outnumber the others, as remove() decides, and
                the bound comes next, those slots given back if they make room: a refusal changes nothing.
            */
            if ((dead_ > 1024 && dead_ > slot_of_.size()) || (ids_.size() >= max_slots && dead_ > 0))
                compact();
            if (ids_.size() >= max_slots)
                throw std::length_error("near_duplicate_index::add: too many documents");
            // The table grown beforehand for the sixteen keys, so that linking them allocates nothing.
            while (4 * (used_ + bands) > 3 * cells_.size())
                grow();
            const std::uint32_t slot = static_cast<std::uint32_t>(ids_.size());
            const auto existing = slot_of_.find(id);
            const bool had = existing != slot_of_.end();
            const std::uint32_t former = had ? existing->second : 0;
            try
            {
                ids_.push_back(id);
                live_.push_back(true);
                values_.insert(values_.end(), signature.begin(), signature.end());
                next_.resize(next_.size() + bands, none);
                slot_of_[id] = slot;
            }
            catch (...)
            {
                // A memory that lacked: the slot goes whole, the index as it was.
                ids_.resize(slot);
                live_.resize(slot);
                values_.resize(static_cast<std::size_t>(slot) * minhash_size);
                next_.resize(static_cast<std::size_t>(slot) * bands);
                throw;
            }
            // The former signature of id leaves once nothing can fail any more.
            if (had)
            {
                live_[former] = false;
                ++dead_;
            }
            for (std::size_t b = 0; b < bands; ++b)
                link(band_key(signature.data(), b), static_cast<std::uint32_t>(slot * bands + b));
        }

        bool remove(
            unsigned long id)
        {
            const auto it = slot_of_.find(id);
            if (it == slot_of_.end()) return false;
            live_[it->second] = false;
            slot_of_.erase(it);
            ++dead_;
            // The slots of the documents removed go once they outnumber the others.
            if (dead_ > 1024 && dead_ > slot_of_.size()) compact();
            return true;
        }

        bool find(
            const std::vector<std::uint16_t>& signature,
            unsigned long& id,
            double* similarity = nullptr) const
        {
            if (signature.size() != minhash_size || cells_.empty()) return false;
            std::vector<std::uint32_t> candidates;
            if (needed_ + bands <= minhash_size)
            {
                // A threshold of 0.75 or less: a document may disagree once in every band and still pass it, so
                // that every document held is compared.
                for (std::size_t slot = 0; slot < ids_.size(); ++slot)
                    if (live_[slot]) candidates.push_back(static_cast<std::uint32_t>(slot));
            }
            else
            {
                for (std::size_t b = 0; b < bands; ++b)
                {
                    const std::size_t c = locate(band_key(signature.data(), b));
                    if (cells_[c].head == none) continue;
                    for (std::uint32_t e = cells_[c].head; e != none; e = next_[e])
                        if (e % bands == b && live_[e / bands])
                            candidates.push_back(static_cast<std::uint32_t>(e / bands));
                }
            }
            std::sort(candidates.begin(), candidates.end());
            candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
            std::size_t best = 0;
            std::uint32_t chosen = none;
            for (const std::uint32_t slot : candidates)
            {
                const std::uint16_t* v = &values_[static_cast<std::size_t>(slot) * minhash_size];
                std::size_t same = 0;
                for (std::size_t i = 0; i < minhash_size; ++i)
                    same += v[i] == signature[i] ? 1 : 0;
                // The most similar one, the earliest added among equals.
                if (same >= needed_ && same > best)
                {
                    best = same;
                    chosen = slot;
                }
            }
            if (chosen == none) return false;
            id = ids_[chosen];
            if (similarity) *similarity = static_cast<double>(best) / minhash_size;
            return true;
        }

    private:
        // Sixteen bands of four values: two texts of a similarity of 0.8 share one with a probability above 0.999.
        enum : std::size_t { bands = 16, rows = minhash_size / 16, max_slots = 0xFFFFFFFFu / 16 - 1 };
        enum : std::uint32_t { none = 0xFFFFFFFFu };

        struct cell
        {
            std::uint64_t key = 0;
            std::uint32_t head = none;
        };

        static std::uint64_t band_key(
            const std::uint16_t* values,
            std::size_t band)
        {
            std::uint64_t k = 0;
            for (std::size_t r = 0; r < rows; ++r)
                k = (k << 16) | values[band * rows + r];
            return impl::mix64(k ^ (static_cast<std::uint64_t>(band) << 58));
        }

        std::size_t locate(
            std::uint64_t key) const
        {
            const std::size_t mask = cells_.size() - 1;
            std::size_t c = static_cast<std::size_t>(key) & mask;
            while (cells_[c].head != none && cells_[c].key != key)
                c = (c + 1) & mask;
            return c;
        }

        void link(
            std::uint64_t key,
            std::uint32_t entry)
        {
            std::size_t c = locate(key);
            if (cells_[c].head == none)
            {
                // At most three cells in four taken, the table doubling beyond.
                if (4 * (used_ + 1) > 3 * cells_.size())
                {
                    grow();
                    c = locate(key);
                }
                cells_[c].key = key;
                ++used_;
            }
            next_[entry] = cells_[c].head;
            cells_[c].head = entry;
        }

        void grow()
        {
            std::vector<cell> old(2 * cells_.size(), cell());
            old.swap(cells_);
            for (const cell& c : old)
                if (c.head != none) cells_[locate(c.key)] = c;
        }

        void compact()
        {
            near_duplicate_index fresh(threshold_);
            for (std::size_t slot = 0; slot < ids_.size(); ++slot)
                if (live_[slot])
                    fresh.add(ids_[slot], std::vector<std::uint16_t>(values_.begin() + slot * minhash_size,
                        values_.begin() + (slot + 1) * minhash_size));
            swap(fresh);
        }

        void swap(
            near_duplicate_index& other)
        {
            std::swap(threshold_, other.threshold_);
            std::swap(needed_, other.needed_);
            cells_.swap(other.cells_);
            std::swap(used_, other.used_);
            next_.swap(other.next_);
            values_.swap(other.values_);
            ids_.swap(other.ids_);
            live_.swap(other.live_);
            slot_of_.swap(other.slot_of_);
            std::swap(dead_, other.dead_);
        }

        double threshold_ = 0.8;
        std::size_t needed_ = 0;
        std::vector<cell> cells_;
        std::size_t used_ = 0;
        std::vector<std::uint32_t> next_;
        std::vector<std::uint16_t> values_;
        std::vector<unsigned long> ids_;
        std::vector<bool> live_;
        std::unordered_map<unsigned long, std::uint32_t> slot_of_;
        std::size_t dead_ = 0;
    };

    // ---------------------------------------------------------------------------------
    // Fine-tuning datasets
    // ---------------------------------------------------------------------------------

    /* One supervised example, already tokenized. The split between the two fields is what
       carries the supervision mask: the model is scored on its prediction of the response
       tokens only, the prompt being context it must condition on, not reproduce. Callers
       tokenize with the model's own chat template rather than inventing a prompt layout:
       an instruction model already knows its turn markers, and reusing them means the
       fine-tuned model stays usable through the same inference path, unchanged. */
    struct supervised_example
    {
        std::vector<int> prompt;     // rendered turn markers, system block and user content
        std::vector<int> response;   // target tokens, terminator included when wanted
    };

    /* What to do with an example that does not fit the window. Dropping is the safe default;
       trimming the head of the prompt keeps the whole answer and the most recent context,
       which is what a conversation would naturally do; trimming the tail of the response
       teaches the model to stop mid-sentence and is only reasonable for pure completion. */
    enum class sequence_overflow_policy
    {
        skip,
        truncate_prompt_head,
        truncate_response_tail
    };

    /* Accounting of a dataset build. Reported rather than inferred, because the two numbers
       that decide whether a fine-tuning run can work at all, how many examples survived the
       window and what fraction of positions actually carry a gradient, are invisible once
       the tensors are built. */
    struct dataset_report
    {
        size_t examples_in = 0;
        size_t examples_kept = 0;
        size_t examples_skipped = 0;
        size_t examples_truncated = 0;
        size_t windows = 0;
        size_t supervised_positions = 0;
        size_t ignored_positions = 0;

        double supervision_ratio() const
        {
            const size_t total = supervised_positions + ignored_positions;
            return total ? static_cast<double>(supervised_positions) / total : 0.0;
        }

        std::string describe() const
        {
            std::ostringstream o;
            o << "examples      : " << examples_kept << " kept";
            if (examples_skipped)   o << ", " << examples_skipped << " skipped";
            if (examples_truncated) o << ", " << examples_truncated << " truncated";
            o << " (out of " << examples_in << ")\n"
              << "windows       : " << windows << "\n"
              << "supervision   : " << supervised_positions << " scored positions, "
              << ignored_positions << " ignored ("
              << static_cast<long>(100.0 * supervision_ratio() + 0.5) << "% scored)";
            return o.str();
        }
    };

    /* Causal language-model windows over a corpus, for the knowledge-alignment stage: the
       model is exposed to the domain's vocabulary and phrasing before being taught a task.
       Every position is scored, the label of position t being the token at t + 1.

       With pack_documents the documents are concatenated into one stream and cut into full
       windows, which wastes no position on padding but lets a window straddle two documents.
       Callers who care append a separator token to each document. Without packing each
       document yields its own windows and the last one is padded, its padded positions
       carrying ignore_label so they contribute no gradient.

       stride below window_len overlaps consecutive windows, which multiplies the number of
       samples and gives every token a chance to be predicted from a full context; stride
       equal to window_len is the cheapest and the usual choice on a large corpus. */
    inline dataset_report build_causal_lm_dataset(
        const std::vector<std::vector<int>>& documents,
        long window_len,
        long stride,
        int padding_token,
        unsigned long ignore_label,
        bool pack_documents,
        std::vector<matrix<int, 0, 1>>& X,
        std::vector<matrix<unsigned long, 0, 1>>& Y)
    {
        DLIB_CASSERT(window_len > 1, "window_len must be greater than 1");
        DLIB_CASSERT(stride > 0, "stride must be positive");

        X.clear();
        Y.clear();
        dataset_report rep;
        rep.examples_in = documents.size();

        auto emit_window = [&](const std::vector<int>& stream, long start)
        {
            matrix<int, 0, 1> x(window_len, 1);
            matrix<unsigned long, 0, 1> y(window_len, 1);
            const long len = static_cast<long>(stream.size());
            for (long t = 0; t < window_len; ++t)
            {
                const long i = start + t;
                x(t) = (i < len) ? stream[static_cast<size_t>(i)] : padding_token;
                if (i + 1 < len)
                {
                    y(t) = static_cast<unsigned long>(stream[static_cast<size_t>(i + 1)]);
                    rep.supervised_positions++;
                }
                else
                {
                    y(t) = ignore_label;
                    rep.ignored_positions++;
                }
            }
            X.push_back(std::move(x));
            Y.push_back(std::move(y));
            rep.windows++;
        };

        if (pack_documents)
        {
            std::vector<int> stream;
            size_t total = 0;
            for (const auto& d : documents) total += d.size();
            stream.reserve(total);
            for (const auto& d : documents)
            {
                if (d.empty()) { rep.examples_skipped++; continue; }
                stream.insert(stream.end(), d.begin(), d.end());
                rep.examples_kept++;
            }
            const long len = static_cast<long>(stream.size());
            for (long start = 0; start + 1 < len; start += stride)
            {
                emit_window(stream, start);
                if (start + window_len >= len) break;
            }
            return rep;
        }

        for (const auto& d : documents)
        {
            if (d.size() < 2) { rep.examples_skipped++; continue; }
            rep.examples_kept++;
            const long len = static_cast<long>(d.size());
            for (long start = 0; start + 1 < len; start += stride)
            {
                emit_window(d, start);
                if (start + window_len >= len) break;
            }
        }
        return rep;
    }


    /* Expands the single next-token label of build_single_token_prediction_dataset into
       the column of per-position targets it stands for.

       The loss reads one target per position. A dataset that carries one label per sample
       means, implicitly, that inside the window each position is supervised against the
       token that follows it and only the last position needs a label of its own. That was
       once left to the loss layer, which derived its targets from the input tokens; it is
       written out here instead, because a loss that invents its own targets cannot express
       a masked objective and silently scores prompts and padding when handed one. */
    inline void expand_next_token_labels(
        const std::vector<matrix<int, 0, 1>>& samples,
        const std::vector<unsigned long>& labels,
        std::vector<matrix<unsigned long, 0, 1>>& targets)
    {
        DLIB_CASSERT(samples.size() == labels.size(),
            "There must be exactly one next-token label per sample.");
        targets.clear();
        targets.resize(samples.size());
        for (size_t i = 0; i < samples.size(); ++i)
        {
            const long len = samples[i].nr();
            DLIB_CASSERT(len > 0, "A sample cannot be empty.");
            targets[i].set_size(len, 1);
            for (long t = 0; t + 1 < len; ++t)
                targets[i](t) = static_cast<unsigned long>(samples[i](t + 1));
            targets[i](len - 1) = labels[i];
        }
    }

    /* The causal dataset with its targets already laid out one per position, which is what
       the loss reads. Callers that also want the single next-token label, for an accuracy
       report over the last position say, take the scalar overload and expand it themselves.

       Keeping the next-token convention here rather than inside the loss is deliberate.
       What a label means belongs to the dataset that produced it. A loss that decides for
       itself what each position should predict cannot express a masked objective, and will
       quietly score prompts and padding when handed one, which is exactly how the fault
       this replaces stayed invisible for so long. */
    inline void build_single_token_prediction_dataset(
        const std::vector<std::vector<int>>& token_sequences,
        long window_len,
        long padding_token,
        bool use_left_padding,
        std::vector<matrix<int, 0, 1>>& X,
        std::vector<matrix<unsigned long, 0, 1>>& Y)
    {
        std::vector<unsigned long> next_token;
        build_single_token_prediction_dataset(token_sequences, window_len, padding_token,
            use_left_padding, X, next_token);
        expand_next_token_labels(X, next_token, Y);
    }

    /* Supervised fine-tuning windows, for the task-alignment stage. One window per example,
       prompt then response, with the prompt positions labelled ignore_label so that only the
       answer contributes to the loss. Scoring the prompt as well would teach the model to
       reproduce the questions, which is both wasted capacity and a source of parroting.

       The label of position t is the token at t + 1, so the first scored position is the last
       token of the prompt: that is where the model must start producing the answer. Set the
       loss layer's ignore index to ignore_label, and give the padding token an id that no
       real token uses, or reuse the tokenizer's pad id. */
    inline dataset_report build_supervised_finetuning_dataset(
        const std::vector<supervised_example>& examples,
        long window_len,
        int padding_token,
        unsigned long ignore_label,
        sequence_overflow_policy policy,
        std::vector<matrix<int, 0, 1>>& X,
        std::vector<matrix<unsigned long, 0, 1>>& Y)
    {
        DLIB_CASSERT(window_len > 1, "window_len must be greater than 1");

        X.clear();
        Y.clear();
        dataset_report rep;
        rep.examples_in = examples.size();

        /* A window of window_len inputs scores window_len targets, the last of them being the
           token just past the window, so window_len + 1 tokens fit without loss. */
        const long capacity = window_len + 1;

        for (const supervised_example& ex : examples)
        {
            if (ex.response.empty()) { rep.examples_skipped++; continue; }

            std::vector<int> prompt = ex.prompt;
            std::vector<int> response = ex.response;
            long total = static_cast<long>(prompt.size() + response.size());

            if (total > capacity)
            {
                switch (policy)
                {
                case sequence_overflow_policy::skip:
                    rep.examples_skipped++;
                    continue;

                case sequence_overflow_policy::truncate_prompt_head:
                {
                    const long room = capacity - static_cast<long>(response.size());
                    if (room <= 0) { rep.examples_skipped++; continue; }
                    prompt.erase(prompt.begin(), prompt.end() - room);
                    rep.examples_truncated++;
                    break;
                }

                case sequence_overflow_policy::truncate_response_tail:
                {
                    const long room = capacity - static_cast<long>(prompt.size());
                    if (room <= 0) { rep.examples_skipped++; continue; }
                    response.resize(static_cast<size_t>(room));
                    rep.examples_truncated++;
                    break;
                }
                }
                total = static_cast<long>(prompt.size() + response.size());
            }

            std::vector<int> full;
            full.reserve(static_cast<size_t>(total));
            full.insert(full.end(), prompt.begin(), prompt.end());
            full.insert(full.end(), response.begin(), response.end());

            /* Position t predicts full[t + 1]. The first response token lives at index
               prompt.size(), so it is predicted at t = prompt.size() - 1: everything before
               that is context and stays unscored. */
            const long first_scored = static_cast<long>(prompt.size()) - 1;

            matrix<int, 0, 1> x(window_len, 1);
            matrix<unsigned long, 0, 1> y(window_len, 1);
            for (long t = 0; t < window_len; ++t)
            {
                x(t) = (t < total) ? full[static_cast<size_t>(t)] : padding_token;
                if (t >= first_scored && t + 1 < total)
                {
                    y(t) = static_cast<unsigned long>(full[static_cast<size_t>(t + 1)]);
                    rep.supervised_positions++;
                }
                else
                {
                    y(t) = ignore_label;
                    rep.ignored_positions++;
                }
            }
            X.push_back(std::move(x));
            Y.push_back(std::move(y));
            rep.examples_kept++;
            rep.windows++;
        }
        return rep;
    }

    /* Deterministic split into a training and a validation set. The shuffle runs before the
       cut, so a corpus ordered by source, by date or by severity does not end up with a
       validation set drawn from one end of it. Pass a fixed seed to keep the split stable
       across runs, which is what makes two training curves comparable. */
    template <typename sample_type, typename label_type>
    void split_training_dataset(
        const std::vector<sample_type>& samples,
        const std::vector<label_type>& labels,
        double validation_fraction,
        unsigned long seed,
        std::vector<sample_type>& train_samples,
        std::vector<label_type>& train_labels,
        std::vector<sample_type>& validation_samples,
        std::vector<label_type>& validation_labels)
    {
        DLIB_CASSERT(samples.size() == labels.size(),
            "samples and labels must have the same size");
        DLIB_CASSERT(validation_fraction >= 0.0 && validation_fraction < 1.0,
            "validation_fraction must be in [0, 1)");

        const size_t n = samples.size();
        std::vector<size_t> order(n);
        for (size_t i = 0; i < n; ++i) order[i] = i;

        dlib::rand rng;
        if (seed != 0) rng = dlib::rand(seed);
        for (size_t i = n; i > 1; --i)
            std::swap(order[i - 1], order[rng.get_random_32bit_number() % i]);

        const size_t n_val = static_cast<size_t>(n * validation_fraction);
        train_samples.clear();      train_labels.clear();
        validation_samples.clear(); validation_labels.clear();
        train_samples.reserve(n - n_val);      train_labels.reserve(n - n_val);
        validation_samples.reserve(n_val);     validation_labels.reserve(n_val);

        for (size_t k = 0; k < n; ++k)
        {
            const size_t i = order[k];
            if (k < n_val)
            {
                validation_samples.push_back(samples[i]);
                validation_labels.push_back(labels[i]);
            }
            else
            {
                train_samples.push_back(samples[i]);
                train_labels.push_back(labels[i]);
            }
        }
    }

} // namespace dlib

#endif // DLIB_LANGUAGE_MODEL_DATA_H_