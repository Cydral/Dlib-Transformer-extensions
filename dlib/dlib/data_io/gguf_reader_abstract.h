// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#undef DLIB_GGUF_READER_ABSTRACT_H_
#ifdef DLIB_GGUF_READER_ABSTRACT_H_

#include <cstdint>
#include <string>
#include <vector>
#include <map>

namespace dlib
{
    // ---------------------------------------------------------------------------------

    enum class ggml_type : uint32_t
    {
        /*!
            WHAT THIS ENUM REPRESENTS
                The data type of a tensor stored in a GGUF file. The numeric values
                match the ggml enumeration used by the open-weight model ecosystem,
                so the on-disk 32-bit type field can be cast to this enum directly.

            VALUES
                F32, F16                      - Unquantized 32-bit and 16-bit floats
                Q4_0, Q4_1, Q5_0, Q5_1,
                Q8_0, Q8_1                    - Legacy block quantization, 32 values per
                                                block; "_0" forms are symmetric (scale
                                                only), "_1" forms are asymmetric
                                                (scale and minimum)
                Q2_K .. Q8_K                  - K-quant super-block quantization, 256
                                                values per super-block with 6-bit
                                                sub-block scales
                IQ4_NL                        - 4-bit quantization over a fixed
                                                non-linear value table, 32 values per
                                                block; used by converters when a tensor
                                                row is not a multiple of the k-quant
                                                super-block size
                BF16                          - Unquantized bfloat16, the upper half of
                                                an IEEE single-precision float

            NOTES
                - Quantization mixes such as Q4_K_M are file-level recipes, not tensor
                  types: every tensor in such a file carries one of the types above.
                - Grid-based i-quants (IQ1/IQ2/IQ3 and IQ4_XS) are not listed and are
                  rejected by get_ggml_type_traits().
        !*/
    };

    // ---------------------------------------------------------------------------------

    enum class gguf_type : uint32_t
    {
        /*!
            WHAT THIS ENUM REPRESENTS
                The type of a GGUF metadata value. The numeric values match the GGUF
                specification, so the on-disk 32-bit type field can be cast directly.

            VALUES
                UINT8, INT8, UINT16, INT16,
                UINT32, INT32, UINT64, INT64  - Integer scalars
                FLOAT32, FLOAT64              - Floating-point scalars
                BOOL                          - Boolean scalar (stored as one byte)
                STRING                        - Length-prefixed UTF-8 string
                ARRAY                         - Homogeneous array of any scalar type
        !*/
    };

    // ---------------------------------------------------------------------------------

    struct ggml_type_traits
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The block geometry of a ggml tensor type: how many logical elements
                one quantization block holds and how many bytes that block occupies
                on disk. For unquantized types the block size is 1 and type_size is
                the element size in bytes.

            FIELDS
                block_size - Number of logical elements per block
                type_size  - Number of bytes per block on disk

            NOTES
                The on-disk byte size of a tensor is
                    n_elements / block_size * type_size
                where the first (contiguous) dimension is guaranteed block-aligned
                by the GGUF format.
        !*/

        uint32_t block_size;
        uint32_t type_size;
    };

    ggml_type_traits get_ggml_type_traits(
        ggml_type t
    );
    /*!
        ensures
            - Returns the block geometry (elements per block, bytes per block) of the
              given ggml tensor type.
        throws
            - std::runtime_error if t is not one of the supported types listed in the
              ggml_type documentation (in particular the grid-based i-quants).
    !*/

    const char* ggml_type_name(
        ggml_type t
    );
    /*!
        ensures
            - Returns the name of the given ggml tensor type as the tools of the GGUF
              ecosystem write it ("F32", "Q4_K", "BF16"...), or "unknown" for a value that
              is none of the types of ggml_type.
    !*/

    // ---------------------------------------------------------------------------------

    struct gguf_value
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A parsed GGUF metadata value. Only the field matching `type` (or
                `array_type` for arrays) is populated. To keep the interface small,
                all integers and booleans are widened to int64_t and all floats to
                double during parsing.

            FIELDS
                type       - The declared GGUF type of the value
                array_type - The element type when type == gguf_type::ARRAY
                i          - Any integer or boolean scalar
                d          - Any floating-point scalar
                s          - String scalar
                arr_str    - Elements of a STRING array
                arr_int    - Elements of an integer or boolean array
                arr_float  - Elements of a FLOAT32/FLOAT64 array
        !*/

        gguf_type type;
        gguf_type array_type;

        int64_t     i;
        double      d;
        std::string s;

        std::vector<std::string> arr_str;
        std::vector<int64_t>     arr_int;
        std::vector<double>      arr_float;

        bool is_array(
        ) const;
        /*!
            ensures
                - Returns true if and only if type == gguf_type::ARRAY.
        !*/

        int64_t as_int(
        ) const;
        /*!
            ensures
                - Returns the scalar as an integer.
                - Floating-point scalars are truncated toward zero.
        !*/

        double as_double(
        ) const;
        /*!
            ensures
                - Returns the scalar as a double.
                - Integer and boolean scalars are converted exactly.
        !*/

        const std::string& as_string(
        ) const;
        /*!
            ensures
                - Returns the string scalar (empty if the value is not a string).
        !*/
    };

    // ---------------------------------------------------------------------------------

    struct gguf_tensor_info
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The descriptor of one tensor inside a GGUF file: its name, data type,
                dimensions, and location inside the tensor-data section. It describes
                the tensor without holding its data; the bytes are read lazily with
                gguf_reader::read_tensor_raw().

            FIELDS
                name   - Tensor name (e.g. "blk.0.attn_q.weight")
                type   - ggml data type of the stored bytes
                dims   - Dimensions in ggml order: dims[0] is the contiguous
                         dimension. A 2D weight of logical shape [out, in] is
                         therefore stored with dims[0] == in and dims[1] == out.
                offset - Byte offset of the tensor data, relative to the start of the
                         aligned tensor-data section (not to the start of the file)
                nbytes - Size of the tensor data on disk, computed from the type's
                         block geometry
        !*/

        std::string name;
        ggml_type type;
        std::vector<uint64_t> dims;
        uint64_t offset;
        uint64_t nbytes;

        uint64_t n_elements(
        ) const;
        /*!
            ensures
                - Returns the product of all dimensions, i.e. the number of logical
                  elements of the tensor.
        !*/

        bool is_quantized(
        ) const;
        /*!
            ensures
                - Returns true if and only if the tensor type is neither F32, F16 nor
                  BF16.
        !*/
    };

    // ---------------------------------------------------------------------------------

    class gguf_reader
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A read-only parser for the GGUF container format used to distribute
                open-weight language models. On construction it parses:
                  - the header (magic, version, tensor count, metadata count),
                  - every metadata key/value pair,
                  - every tensor descriptor (name, type, dimensions, data offset).
                The tensor data blob itself is not loaded: individual tensors are
                read on demand with read_tensor_raw(), so arbitrarily large model
                files can be inspected with a small memory footprint.

                This class returns raw, possibly quantized tensor bytes. Conversion
                to float is the responsibility of gguf_dequantize.h, and repacking
                into Dlib network layouts is the responsibility of
                gguf_weight_loader.h.

            SUPPORTED FILES
                - GGUF versions 2 and 3.
                - A little-endian host is assumed, which matches the GGUF on-disk
                  byte order (this is the case on x86/x64 with MSVC and GCC).

            THREAD SAFETY
                All const accessors are safe to call concurrently. read_tensor_raw()
                seeks the underlying stream and must not be called from several
                threads at once on the same object.
        !*/

    public:

        explicit gguf_reader(
            const std::string& path
        );
        /*!
            ensures
                - Opens the file and parses its header, all metadata key/value pairs,
                  and all tensor descriptors.
                - #version() returns the GGUF container version of the file.
                - #metadata() and #tensors() are fully populated.
                - The tensor data section is located (honoring the general.alignment
                  metadata key, defaulting to 32 bytes) but not read.
            throws
                - std::runtime_error if the file cannot be opened, is not a GGUF file,
                  uses an unsupported container version, is truncated, or contains a
                  tensor whose element count or first dimension is not a multiple of
                  its type's block size.
                - std::runtime_error if a metadata key or a tensor name appears twice, or
                  if the data of a tensor does not start on the alignment of the file.
                - std::runtime_error if a count, a string length, an array length, a
                  dimension or a tensor extent read from the header exceeds the size of
                  the file, which only a damaged file produces; the check comes before
                  any allocation of that size.
        !*/

        gguf_reader(
            const void* data,
            uint64_t size
        );
        /*!
            requires
                - data points to size readable bytes holding a GGUF container, and stays
                  valid for the lifetime of this object.
            ensures
                - Parses the container in memory exactly as the file constructor parses a
                  file.  A program that maps a model file into its address space can
                  then read the metadata with this object and the tensors in place, at
                  data + data_offset() + t.offset, without copying them.
                - Blocks of any size are read, those of 2 GiB and more included, with
                  every standard library: the stream over the block never exposes more
                  than 1 GiB of it at a time.
                - read_tensor_raw() copies tensors out of the memory block.
            throws
                - std::runtime_error under the same conditions as the file constructor.
        !*/

        uint64_t size(
        ) const;
        /*!
            ensures
                - Returns the size in bytes of the container, the file or the memory block.
        !*/

        uint32_t version(
        ) const;
        /*!
            ensures
                - Returns the GGUF container version (2 or 3).
        !*/

        uint64_t alignment(
        ) const;
        /*!
            ensures
                - Returns the alignment of the tensor data section, the general.alignment
                  metadata value or 32 when the file does not declare one.
        !*/

        uint64_t data_offset(
        ) const;
        /*!
            ensures
                - Returns the position in the file, in bytes, of the tensor data section.
                  The bytes of a tensor t start at data_offset() + t.offset, which lets a
                  program map the file into memory and read the tensors in place.
        !*/

        const std::map<std::string, gguf_value>& metadata(
        ) const;
        /*!
            ensures
                - Returns all metadata key/value pairs of the file.
        !*/

        const std::vector<gguf_tensor_info>& tensors(
        ) const;
        /*!
            ensures
                - Returns the descriptors of all tensors, in file order.
        !*/

        bool has(
            const std::string& key
        ) const;
        /*!
            ensures
                - Returns true if and only if the metadata contains the given key.
        !*/

        const gguf_value& at(
            const std::string& key
        ) const;
        /*!
            ensures
                - Returns the metadata value stored under the given key.
            throws
                - std::runtime_error if the key is absent.
        !*/

        std::string get_str(
            const std::string& key,
            const std::string& def = ""
        ) const;
        /*!
            ensures
                - Returns at(key).as_string() if the key is present, def otherwise.
        !*/

        int64_t get_int(
            const std::string& key,
            int64_t def = 0
        ) const;
        /*!
            ensures
                - Returns at(key).as_int() if the key is present, def otherwise.
        !*/

        double get_double(
            const std::string& key,
            double def = 0.0
        ) const;
        /*!
            ensures
                - Returns at(key).as_double() if the key is present, def otherwise.
        !*/

        const gguf_tensor_info* find_tensor(
            const std::string& name
        ) const;
        /*!
            ensures
                - Returns a pointer to the descriptor of the tensor with the given
                  name, or nullptr if no such tensor exists.
                - The pointer remains valid for the lifetime of this object.
            notes
                - The lookup goes through an index of the names, built when the header
                  is parsed: its cost grows with the logarithm of the number of tensors.
        !*/

        void read_tensor_raw(
            const gguf_tensor_info& t,
            std::vector<uint8_t>& dst
        );
        /*!
            requires
                - t was obtained from this object (via tensors() or find_tensor())
            ensures
                - #dst.size() == t.nbytes
                - #dst holds the raw on-disk bytes of the tensor, still in the
                  quantized representation described by t.type.
            throws
                - std::runtime_error if the read fails (truncated or corrupt file).
        !*/
    };

    // ---------------------------------------------------------------------------------

    int64_t gguf_bounded_int(
        const gguf_reader& g,
        const std::string& key,
        int64_t def,
        int64_t lo,
        int64_t hi
    );
    /*!
        ensures
            - Returns the integer the metadata key holds, def when the key is absent or
              holds an array (some architectures give a value per layer).
            - A floating point value is accepted when it is a whole number.
        throws
            - std::runtime_error when the value is a string, or a number outside
              lo .. hi, which only a damaged or forged file holds.
    !*/

    double gguf_bounded_double(
        const gguf_reader& g,
        const std::string& key,
        double def,
        double lo,
        double hi
    );
    /*!
        ensures
            - Returns the number the metadata key holds, def when the key is absent or
              holds an array.
        throws
            - std::runtime_error when the value is a string, not a finite number, or a
              number outside lo .. hi.
    !*/

    std::string gguf_quantization_name(
        const gguf_reader& g
    );
    /*!
        ensures
            - Returns the format the file is known by:
                - the name of the file type its header declares in general.file_type, as
                  the tools that quantize number and name it ("Q4_K_M", "Q5_K_M", "Q6_K",
                  "Q8_0", "BF16"...), when that value is an integer that names a type and
                  the file holds at least one tensor in the base format of that type;
                - else the name of the ggml type that holds most of the bytes of its
                  tensors (ggml_type_name());
                - an empty string for a file without tensors.
            - A file of a mixed recipe, whose embeddings or sensitive matrices keep a
              wider format than its base format, is thereby named after its base format.
    !*/


    // ---------------------------------------------------------------------------------

    uint16_t gguf_float_to_half(float f);
    uint16_t gguf_float_to_bf16(float f);
    /*!
        ensures
            - returns f in IEEE half precision, or in bfloat16, rounded to the nearest
              value with ties to even; values beyond the range of half precision become
              infinities and NaN stays NaN. They invert the readings of gguf_dequantize.h.
    !*/

    void gguf_encode_floats(const float* src, size_t count, ggml_type type, std::vector<uint8_t>& dst);
    /*!
        requires
            - type is F32, F16, BF16 or Q8_0
            - count is a multiple of 32 for Q8_0
        ensures
            - #dst holds the count values of src encoded in type, as a tensor of that type
              stores them: Q8_0 in blocks of 32 values sharing a scale in half precision,
              amax / 127, each value rounded to the nearest integer, as ggml quantizes it.
        throws
            - std::runtime_error for another type.
    !*/

    class gguf_writer
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The writer of a GGUF container, version 3: typed metadata, then tensors,
                gathered in memory and written in one pass. A value keeps the type it is
                given, so a container read by gguf_reader and copied through
                copy_metadata() and add_tensor() is written back with the same types,
                the same tensors and the same alignment.

                It serves to save a model trained or fine-tuned by the library in the
                container the runtimes of the ecosystem import, export_gguf_weights() and
                runtime_transformer::write_merged_gguf() among them.
        !*/

    public:
        void set_alignment(uint64_t a);
        uint64_t alignment() const;
        /*!
            requires
                - a is a power of two from 1 to 65536
            ensures
                - the tensor data and every tensor start on a multiple of a, 32 by default.
        !*/

        void set(const std::string& key, const gguf_value& value);
        void set_string(const std::string& key, const std::string& s);
        void set_uint32(const std::string& key, uint32_t x);
        void set_int32(const std::string& key, int32_t x);
        void set_float32(const std::string& key, float x);
        void set_bool(const std::string& key, bool x);
        void set_string_array(const std::string& key, const std::vector<std::string>& a);
        void set_int32_array(const std::string& key, const std::vector<int32_t>& a);
        void set_float32_array(const std::string& key, const std::vector<float>& a);
        /*!
            ensures
                - sets the metadata value of key, replacing a previous one. general.alignment
                  sets the alignment instead.
            throws
                - std::runtime_error for an array of arrays.
        !*/

        bool has(const std::string& key) const;
        void erase(const std::string& key);

        void copy_metadata(const gguf_reader& source);
        /*!
            ensures
                - sets every metadata value of source, and its alignment.
        !*/

        void add_tensor(const std::string& name, ggml_type type, const std::vector<uint64_t>& dims,
            std::vector<uint8_t> bytes);
        /*!
            requires
                - dims holds 1 to 8 positive dimensions, dims[0] the contiguous one and a
                  multiple of the block size of type
                - bytes holds the tensor as stored in type
            ensures
                - appends the tensor, written in the order of the calls.
            throws
                - std::runtime_error for a name given twice, an empty name, or bytes that do
                  not match the shape and the type.
        !*/

        void add_tensor(const std::string& name, const std::vector<uint64_t>& dims, const float* values,
            ggml_type type = ggml_type::F32);
        /*!
            requires
                - values holds the product of dims floats, dims[0] contiguous
            ensures
                - appends the tensor encoded in type by gguf_encode_floats().
        !*/

        size_t num_tensors() const;

        void write(std::ostream& out) const;
        void write(const std::string& path) const;
        /*!
            ensures
                - writes the container. The second form writes it next to path under a
                  temporary name and renames it over path once complete, so that a reader
                  never meets a partial container under the final name.
            throws
                - std::runtime_error when the stream or the file fails.
        !*/
    };

}

#endif // DLIB_GGUF_READER_ABSTRACT_H_
