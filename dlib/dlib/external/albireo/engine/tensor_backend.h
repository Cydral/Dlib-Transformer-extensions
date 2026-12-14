// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_ENGINE_TENSOR_BACKEND_H_
#define ALBIREO_ENGINE_TENSOR_BACKEND_H_

#include <functional>
#include <memory>
#include <string>

#include "../common/json.h"
#include "offload.h"

namespace albireo
{
    class thread_pool;

    class tensor_device
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The device of an engine built on the tensors of dlib, and the products it
                takes from the processor runtime of every model the engine loads:
                    - a graphics processor of NVIDIA, when dlib is built with CUDA;
                    - the NPU and the integrated graphics processor of an Intel processor,
                      when dlib is built with OpenVINO (DLIB_USE_NPU);
                    - the processor itself otherwise, through the host code of dlib, a
                      configuration that serves to validate this code on any machine.

                A product runs on the device with a copy of its weight matrix: the blocks of
                its GGUF format for the formats of dlib/cuda/gguf_blocks.h, which the kernels
                of dlib read in place (tt::gguf_matvec()) or expand by tiles that cuBLAS
                multiplies (tt::gguf_gemm()), and single precision floats for the other
                formats and with OpenVINO.  A new copy in a GGUF format serves once its first
                rows give, on probe activations, the products of the processor, and their
                expansion its rows: a format the device would decode wrongly keeps its
                matrices in single precision.  The
                copies are made the first time the device takes a matrix and kept while they
                fit in a budget shared by the models.  A model that lacks room takes it from the
                models without requests, the least recently used first, each giving the
                room asked and keeping its other copies; the copies that leave come back
                when their model needs them again.  The copies of a model with requests in
                progress or waiting stay, so that the requests of several models are served
                together, each model keeping the room it holds.  Beyond the budget, a matrix
                is left to the processor (OpenVINO, and CUDA for a product of fewer than
                staged_min_tokens tokens, a generated token among them), or crosses the bus
                for the product alone (CUDA, a long prompt), until a model has no more
                requests or copies leave.

                Where a product runs is measured, shape by shape: the first products of a
                shape run on the device and on the processor in turn, the faster place keeps
                the shape, and the choice is checked again at growing intervals.  With
                OpenVINO, the routing of dlib makes these measures itself, against the
                processor kernels of the engine.

                With CUDA and with the host code of dlib, the runtime of a dense model also
                hands its layers to the device (matmul_offload::make_layer_pass()): the
                hidden states of a pass stay on the device, which attends the tokens itself
                from its copies of the keys and values, those of a generation one by one and
                those of a chunk of a prompt together, with matrix products, so that a pass
                crosses the bus at its start and at its end.  A pass the device cannot attend,
                for lack of room or because it holds the tokens of several sequences, exchanges
                the inputs and outputs of its attention with the processor once per layer.

                The products of the longer passes expand the weights by tiles that cuBLAS
                multiplies (dlib::tt::gguf_gemm()), in the arithmetic the card computes
                fastest among those it has, which the first such product times: single
                precision, the single precision of the tensor cores (TF32) or half precision
                with sums in single precision.  A pass whose values exceed the halves is
                computed again by the processor, and the passes that follow leave the halves.

                On a CUDA device, the blocks of a copy cross the bus from the mapping of the
                file, and a copy in single precision from a buffer of the host of bounded
                size, neither with an image in the memory of the host; their budget is the
                memory of the card that the extended memory of dlib (V²RAM)
                manages, less a reserve for the products, the matrices that cross the bus
                and cuBLAS: a model whose copies exceed it computes the products of the
                matrices left out on the processor, from its quantized weights.  A size
                given to the file of the extended memory (v2ram_max_mb) lets the copies go
                beyond the card into it, the blocks that do not fit moving to the memory of
                the host or to that file and coming back ahead of their use; once the copies
                exceed the memory of the card, the products of fewer than
                qk_float_product_tokens tokens stay on the processor.  Only the rows of a
                product cross the bus, each way.

            CONFIGURATION
                The object the engine receives at its creation (engine_api.h), of which this
                object reads:
                    device        CUDA: the index of the card, empty for the one with the
                                  most memory.  OpenVINO: the devices, "NPU", "GPU", "GPU.1"
                                  or a list such as "NPU,GPU".
                    v2ram         true (the default) to start the extended memory (CUDA).
                    v2ram_max_mb  the size of its file in megabytes, 0 for automatic.
                    offload_mb    the most the copies of the weights may occupy, in
                                  megabytes, 0 for automatic.
                    offload_min_tokens
                                  products over fewer tokens stay on the processor, 1 by
                                  default.
                    routing       "auto" (the default) measures where each shape runs
                                  faster, "device" sends every product to the device and
                                  "host" none, for tests and diagnostics.
                    timed_passes  true (the default) for the runtime to time the layers of
                                  the device against the processor, for the passes of a
                                  generation and for those of the prompts, and to keep for
                                  the device those it computes faster; false keeps every
                                  pass the device computes right on the device.  The
                                  routing "device" keeps them there too.
                    gemm_precision
                                  "auto" (the default) for the arithmetic of the products of
                                  the longer passes that the card computes fastest, or
                                  "single", "tf32" or "half" to impose one (CUDA), which the
                                  card must have.
                    cache_dir     the folder of the compiled graphs (OpenVINO) and of the
                                  file of the extended memory.
                    benchmark     true when the engine is being measured: the graphs then
                                  compile on their first use instead of in the background.
        !*/
    public:
        typedef std::function<void(int level, const std::string& message)> log_function;

        tensor_device(const json& config, thread_pool& pool, log_function log);
        ~tensor_device();

        tensor_device(const tensor_device&) = delete;
        tensor_device& operator=(const tensor_device&) = delete;

        // The offload of one model, named for the messages; it must be destroyed before
        // this object.
        std::unique_ptr<matmul_offload> make_offload(const std::string& model = std::string());

        /*!
            ensures
                - Makes the device of the engine the current one of the calling thread, for
                  the backends that keep one per thread (CUDA); returns false when the
                  runtime refuses it.  The products bind their thread themselves.
        !*/
        bool bind_thread();

        // The counters of the device, for the statistics of the engine.
        json stats() const;

        // The counters of the extended memory, or null when it does not run.
        json memory() const;

        /*!
            ensures
                - Returns the devices this build can use on this machine, in the form of the
                  "devices" of engine_api.h, and sets reason when there is none, with its
                  code and the values of the code in args (engine_api.h, "reason_code").
                - When devices are found, sets reason, without a code, to why the other
                  devices the backend looks for were left out (engine_api.h, "missing"), or
                  leaves it empty.
                - Fills backend with the name of the backend ("cuda", "openvino", "dlib")
                  and runtime with the version of its runtime, when known.
        !*/
        static json describe(std::string& backend, std::string& runtime, std::string& reason, std::string& code,
            json& args);

        // The name of the backend of this build: "cuda", "openvino" or "dlib".
        static const char* backend_name();

    private:
        struct impl;
        std::unique_ptr<impl> impl_;
        friend class tensor_offload;
    };

}

#endif // ALBIREO_ENGINE_TENSOR_BACKEND_H_
