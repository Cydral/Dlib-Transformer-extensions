// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_HOST_MODEL_FIT_H_
#define ALBIREO_HOST_MODEL_FIT_H_

#include <cstdint>
#include <vector>

#include "../common/json.h"

namespace albireo
{

    /*!
        The rules by which a model suits the hardware of the computer that runs the service.
        The window of the models of the tray shows the models that suit in bold and in blue,
        whatever their origin: the catalog, the models that come with Albireo and the imports.
        A model suits when a device holds its files whole with room for its work, and reads
        the weights of each token fast enough for an answer of fit_tokens_per_second tokens
        per second:

            - a CUDA card holds the files and the work memory (fit_work_memory()) within the
              room of its memory (fit_card_room()), and its memory reads the weights fast
              enough by itself;
            - otherwise the memory of the computer holds them within fit_memory_share of its
              size, and the engines read the weights of a token (fit_token_bytes())
              fit_tokens_per_second times per second at the throughput of the memory: the
              one the measure of the engines gives, else fit_default_throughput.

        The rules read the sizes and the parameters of a model alone, so that a model added
        to the catalog is rated as the others.
    !*/

    // The tokens per second of an answer that a model must reach from the memory of the computer.
    const double fit_tokens_per_second = 10.0;
    // The bytes per second the engines read from the memory of a computer whose engines were not measured.
    const double fit_default_throughput = 20e9;
    // The share of the memory of the computer that a model may take, the rest going to Windows and the programs.
    const double fit_memory_share = 0.5;

    struct fit_hardware
    {
        uint64_t memory = 0;            // the physical memory of the computer, in bytes
        std::vector<uint64_t> cards;    // the memory of each card the CUDA engine computes on
        double throughput = 0;          // the bytes per second the engines read from the memory, 0 when not measured
    };

    struct fit_model
    {
        uint64_t files = 0;             // the bytes of its files, the decoder and the projector of a model of images
        uint64_t decoder = 0;           // the bytes of the decoder
        uint64_t parameters = 0;        // the parameters of the decoder
        uint64_t active_parameters = 0; // those that compute a token in a mixture of experts, 0 when all of them do
    };

    // The memory the work of a model takes beside its files, its keys and values and its buffers: 1 GiB and 5 %.
    uint64_t fit_work_memory(uint64_t files);

    /*
        The memory of a card that a model may take: what the driver, the display and the other
        programs leave, 1 GiB or a tenth of the card, the larger of the two.
    */
    uint64_t fit_card_room(uint64_t card);

    // The bytes of the weights a token reads: the decoder, or its share of the active parameters.
    uint64_t fit_token_bytes(const fit_model& m);

    /*!
        ensures
            - Returns {"suited", "code", "memory"} for the model m on the hardware h: the code
              "card" when a card holds it, "memory" when the memory of the computer holds it
              and reads it fast enough, "too_slow" when the memory holds it but reads it
              slower, "too_large" when no device holds it.  "memory" gives the bytes of the
              device the code names: the largest card that holds the model, else the memory
              of the computer.
    !*/
    json model_fit(const fit_model& m, const fit_hardware& h);

}

#endif // ALBIREO_HOST_MODEL_FIT_H_
