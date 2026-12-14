// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_CHANNEL_H_
#define ALBIREO_TRAINING_CORE_CHANNEL_H_

#include <atomic>
#include <cstddef>
#include <functional>
#include <string>

/*
    The frames the processes of the component exchange through their pipes: a length on four
    bytes, little endian, then the payload. A frame longer than the bound of the channel ends the
    channel: neither side allocates for a length it did not accept.
*/

namespace albireo
{
namespace training
{
    // The bound of a data frame of the worker (core/compute.h), and of every frame on its pipes.
    const size_t data_frame_bytes = 1u << 20;
    // The bound of a frame of JSON on the pipes of the worker: a command, an answer or a report.
    const size_t control_frame_bytes = 1u << 16;

    class channel
    {
    public:
        // Reads at most n bytes into data; returns the number read, 0 at the end of the stream.
        using reader = std::function<size_t(char* data, size_t n)>;
        // Writes the n bytes of data; returns false when the stream is closed.
        using writer = std::function<bool(const char* data, size_t n)>;

        channel(reader read, writer write, size_t max_frame = 1u << 20);
        channel(channel&& other);

        // One thread may send while another receives.

        // Sends one frame; false once the stream is closed or the payload exceeds the bound.
        bool send(const std::string& payload);

        // Receives one frame; false at the end of the stream, on a truncated frame or on a length
        // beyond the bound, after which the channel stays closed.
        bool receive(std::string& payload);

        bool closed() const { return closed_; }
        size_t max_frame() const { return max_frame_; }

    private:
        bool read_exact(char* data, size_t n);
        reader read_;
        writer write_;
        size_t max_frame_;
        std::atomic<bool> closed_;
    };

    // A channel over the descriptors or handles of a pipe: in is read, out is written.
#if defined(_WIN32)
    channel handle_channel(void* in, void* out, size_t max_frame = 1u << 20);
#else
    channel fd_channel(int in, int out, size_t max_frame = 1u << 20);
#endif
}
}

#endif // ALBIREO_TRAINING_CORE_CHANNEL_H_
