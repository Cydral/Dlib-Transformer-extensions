// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_COLLECTOR_H_
#define ALBIREO_TRAINING_CORE_COLLECTOR_H_

#include <cstdint>
#include <functional>
#include <string>
#include "channel.h"
#include "corpus.h"
#include "inventory.h"
#include "policy.h"

/*
    The collector (section 6, steps 1 and 2): the process that walks the folders of an account and
    reads its documents, under the token of that account with a low integrity, without network
    and without any right to write. It is the only process that parses a document. The service
    sends it requests through its standard input and reads its answers on its standard output,
    each a frame of a channel:
        {"type":"inventory","roots":[...],"excluded":[...],"policy":{...},"now":t[,"max_files":n]
         [,"resume":{"root":r,"path":p}]}
            -> {"type":"file",...,"root":r} per file, with the rank of its root, then {"type":"end",...} with the
               counts; n files at most, and a walk that resumes (0.15.0) lists only what follows the file p of the
               root of rank r;
        {"type":"read","path":...,"family":...,"max_bytes":n[,"size":s,"modified":t]}
            -> {"type":"text","reason":...,"format":...,"bytes":n}, then the text in frames of
               64 KiB at most; the size and the time of writing the walk listed, when given, are
               those the file must still hold, elsewhere than on Windows;
        {"type":"probe","write":[...],"read":[...],"connect":"host:port"}
            -> what the collector could do (core/probe.h), for the checks of the confinement;
        {"type":"long_paths","paths":[...]}
            -> {"type":"long_paths","paths":[...],"unlisted":[...]}, each folder under the long names of
               its folders (long_path(), D20), listed under the token of the account, and whether a folder of
               it could not be listed;
        {"type":"quit"}.
    The service reads every answer as untrusted: a collector that a document took over can lie
    about a file, but it cannot make the service read, write or send anything else.
*/

namespace albireo
{
namespace training
{
    const size_t collector_text_frame = 64u << 10;

    /*!
        ensures
            - Reads the regular file path whole, without following a link at its last name and,
              on Windows, without recalling a file on demand: false, with the reason "link",
              "on_demand", "not_regular", "too_large" or "unreadable", when it cannot, and
              "changing" when its size or its times moved during the reading (0.14.0), elsewhere
              than on Windows when its size or its time of writing differ from those of walked,
              and on Windows when another program holds it open for writing, so that no text cut
              or mixed enters a corpus.
    !*/
    bool read_document_bytes(const std::string& path, uint64_t max_bytes, std::string& bytes, std::string& reason,
        const file_facts* walked = nullptr);

    // Answers the requests of the channel until it closes or receives "quit"; returns 0 then.
    int run_collector(channel& ch);

    class collector_client
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The service side of a collector: the walk and the reading of the documents of an
                account through the channel of its collector, every answer checked against its
                schema, its bounds and the request it answers. A collector that breaks the
                protocol closes the client, and every later call fails.
        !*/
    public:
        explicit collector_client(channel& ch, size_t max_text = 256u << 20);

        inventory_counts inventory(const inventory_scope& scope, const effective_policy& policy, int64_t now,
            const std::function<bool(const file_facts&, const std::string&)>& visit);

        extraction read(const file_facts& f, uint64_t max_bytes);

        /*!
            ensures
                - Returns paths (256 at most), each under the long names of its folders as the collector lists them
                  with the token of the account (long_path(), D20), in the same order, and in *unlisted, when
                  given, whether a folder of each could not be listed. A collector that changes a folder other than one
                  named with a "~", the drive or the number of the folders of a path breaks the protocol: what it
                  answers can only write out the short names the account gave.
        !*/
        std::vector<std::string> long_paths(const std::vector<std::string>& paths,
            std::vector<bool>* unlisted = nullptr);

        void quit();
        bool broken() const { return broken_; }

    private:
        channel& ch_;
        size_t max_text_;
        bool broken_ = false;
    };
}
}

#endif // ALBIREO_TRAINING_CORE_COLLECTOR_H_
