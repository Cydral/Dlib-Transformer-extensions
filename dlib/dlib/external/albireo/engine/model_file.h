// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_ENGINE_MODEL_FILE_H_
#define ALBIREO_ENGINE_MODEL_FILE_H_

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <dlib/data_io/gguf_reader.h>

#include "qkernels.h"

namespace albireo
{

    class mapped_file
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A file mapped read-only into the address space of the process.  The
                weights of a model are read in place from the mapping: the operating
                system loads the pages on first use, shares them between processes and
                drops them under memory pressure without writing anything back, which a
                copy in the heap would not allow.

                The path is UTF-8 on every platform.
        !*/
    public:
        explicit mapped_file(const std::string& utf8_path);
        ~mapped_file();
        mapped_file(const mapped_file&) = delete;
        mapped_file& operator=(const mapped_file&) = delete;

        const uint8_t* data() const { return data_; }
        uint64_t size() const { return size_; }

        // Asks the system to read a range ahead of its use.
        void prefetch(uint64_t offset, uint64_t length) const;

    private:
        const uint8_t* data_ = nullptr;
        uint64_t size_ = 0;
#if defined(_WIN32)
        void* file_ = nullptr;
        void* mapping_ = nullptr;
#endif
    };

    struct tensor_view
    {
        std::string name;
        dlib::ggml_type type = dlib::ggml_type::F32;
        std::vector<uint64_t> dims;   // ggml order, dims[0] contiguous
        const uint8_t* data = nullptr;
        uint64_t nbytes = 0;

        uint64_t elements() const
        {
            uint64_t n = 1;
            for (uint64_t d : dims) n *= d;
            return n;
        }
    };

    class model_file
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A GGUF model opened for inference: its metadata, parsed by
                dlib::gguf_reader from the mapping, and a view of every tensor pointing
                into the mapping.

            MODELS IN SEVERAL PARTS
                A model that llama.cpp split into parts (split.count greater than 1) is
                opened from its first part, whose header holds the metadata.  The other
                parts follow the first one in the same file, as the model manager of the
                host stores them, or lie beside it in the files of the same name with their
                own numbers (name-00001-of-00003.gguf, name-00002-of-00003.gguf...).  Each
                part ends where the data of its last tensor ends, and the tensors of all the
                parts make up the model.  A model that llama.cpp merged from its parts back
                into one file keeps the keys of the parts with split.count at 0, and opens as
                a model in one piece.
        !*/
    public:
        explicit model_file(const std::string& utf8_path);

        // The metadata of the model, with the tensors of its first part.
        const dlib::gguf_reader& reader() const { return *readers_.front(); }
        const std::string& path() const { return path_; }
        // The bytes of all the parts.
        uint64_t size() const;
        // The parts the model was split into, 1 for a model in one piece.
        size_t parts() const { return readers_.size(); }
        // The tensors of all the parts.
        const std::vector<tensor_view>& tensors() const { return tensors_; }

        const tensor_view* find(const std::string& name) const;
        bool has(const std::string& name) const { return find(name) != nullptr; }

        // The tensor of the given name as a matrix of rows x cols, rows being its outer
        // dimension.  Throws when the tensor is missing or has other dimensions.
        weight_matrix matrix(const std::string& name, long rows, long cols) const;
        // Same for an optional tensor, which yields an invalid matrix when absent.
        weight_matrix optional_matrix(const std::string& name, long rows, long cols) const;
        // A small tensor expanded to floats (norms, biases, frequency factors).  Throws
        // when it is missing or does not hold exactly count values.
        std::vector<float> floats(const std::string& name, size_t count) const;
        bool optional_floats(const std::string& name, size_t count, std::vector<float>& out) const;
        // Expert slice e of a 3D tensor holding n_experts matrices of rows x cols.
        weight_matrix expert_matrix(const std::string& name, long rows, long cols, long expert, long n_experts) const;

        // Reads the whole data section once so that the first token does not wait for the
        // disk, on a background thread when asynchronous is true.
        void warm_up(bool asynchronous) const;

    private:
        // The data of a part: a range of one of the mapped files.
        struct data_range
        {
            const mapped_file* file;
            uint64_t offset;
            uint64_t length;
        };

        // Parses the part that begins at offset in file, and returns the offset where it ends.
        uint64_t add_part(const mapped_file& file, uint64_t offset, long number, long count);

        std::string path_;
        std::vector<std::unique_ptr<mapped_file>> files_;
        std::vector<std::unique_ptr<dlib::gguf_reader>> readers_;
        std::vector<data_range> data_;
        std::vector<tensor_view> tensors_;
        std::unordered_map<std::string, size_t> index_;
    };

    /*!
        ensures
            - Returns the offset, from the start of the part read by g, where the part ends:
              the end of the data of its last tensor, rounded up to its alignment, or the end
              of its header for a part without tensors.
    !*/
    uint64_t gguf_part_end(const dlib::gguf_reader& g);

    /*!
        ensures
            - Returns the path of part number (from 1) of count of the model whose first part
              is first_part, named as llama.cpp names them (name-00001-of-00003.gguf), or an
              empty string when first_part is not named so.
    !*/
    std::string gguf_part_path(const std::string& first_part, long number, long count);

}

#endif // ALBIREO_ENGINE_MODEL_FILE_H_
