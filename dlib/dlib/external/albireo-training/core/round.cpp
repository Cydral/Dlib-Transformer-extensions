// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "round.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <limits>
#include <queue>
#include <stdexcept>
#include <cstring>
#include <sstream>
#include <tuple>

#include "../../albireo/host/crypto.h"
#include "dialogue.h"

namespace albireo
{
namespace training
{
    namespace
    {
        // The scope of this thread (set_thread_scope()), null on any other thread.
        thread_local stop_scope* thread_scope_of = nullptr;
    }

    void stop_scope::stop()
    {
        stopped_ = true;
        std::function<void()> end;
        {
            std::lock_guard<std::mutex> lock(m_);
            end = held_;
        }
        if (end)
            end();
    }

    void stop_scope::hold(const std::function<void()>& end_request)
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            held_ = end_request;
        }
        // Either stop() finds the request, or the request finds the stop.
        if (stopped_ && end_request)
            end_request();
    }

    void stop_scope::release()
    {
        std::lock_guard<std::mutex> lock(m_);
        held_ = nullptr;
    }

    void set_thread_scope(stop_scope* scope)
    {
        thread_scope_of = scope;
    }

    stop_scope* thread_scope()
    {
        return thread_scope_of;
    }

    bool thread_stopped()
    {
        return thread_scope_of && thread_scope_of->stopped();
    }

    const std::atomic<bool>* thread_stop_flag()
    {
        return thread_scope_of ? &thread_scope_of->flag() : nullptr;
    }


    // ---------------------------------------------------------------------------------------

    namespace
    {
        /*
            The refusals an engine keeps in memory between two checkpoints: the last half of max_refusals_kept once
            they pass it, so that a long run keeps a bounded list, as its checkpoint keeps the last ones.
        */
        void keep_last_refusals(std::vector<std::string>& refusals)
        {
            const size_t max_refusals_kept = 1024;
            if (refusals.size() > max_refusals_kept)
                refusals.erase(refusals.begin(), refusals.end() - max_refusals_kept / 2);
        }

        // A refusal of the relay in memory for lack of room.
        class memory_full : public relay_unavailable
        {
        public:
            explicit memory_full(long long retry_after)
                : relay_unavailable("the relay holds its quota"), retry_after_(retry_after) {}
            bool transient() const override { return false; }
            bool full() const override { return true; }
            long long retry_after() const override { return retry_after_; }
            bool answered() const override { return true; }
        private:
            long long retry_after_;
        };
    }

    void memory_relay::set_quota(long long bytes, long long retry_after)
    {
        std::lock_guard<std::mutex> lock(m_);
        quota_ = bytes;
        retry_after_ = retry_after;
    }

    long long memory_relay::stored_locked(const std::string& session) const
    {
        const std::string prefix = session + "/";
        long long bytes = 0;
        for (auto it = boxes_.lower_bound(prefix);
             it != boxes_.end() && it->first.compare(0, prefix.size(), prefix) == 0; ++it)
            for (const auto& b : it->second)
                bytes += static_cast<long long>(b.second.size());
        for (auto it = chunks_.lower_bound(prefix);
             it != chunks_.end() && it->first.compare(0, prefix.size(), prefix) == 0; ++it)
            bytes += static_cast<long long>(it->second.size());
        return bytes;
    }

    void memory_relay::check_room(const std::string& session, long long bytes) const
    {
        if (quota_ > 0 && bytes > 0 && stored_locked(session) + bytes > quota_)
            throw memory_full(retry_after_);
    }

    relay_poll_answer relay::poll(const std::string& session, const relay_poll_request& q)
    {
        relay_poll_answer a;
        for (size_t i = 0; i < q.boxes.size(); ++i)
        {
            bool refused = false;
            std::vector<std::pair<long long, std::string>> messages;
            if (i == 0)
                messages = collect(session, q.boxes[i].first, q.boxes[i].second);
            else
            {
                try
                {
                    messages = collect(session, q.boxes[i].first, q.boxes[i].second);
                }
                catch (const unavailable& e)
                {
                    // A box the relay refuses for good is no failure of the poll.
                    if (e.transient() || e.full() || !e.answered() || e.closed())
                        throw;
                    refused = true;
                }
            }
            a.messages.push_back(std::move(messages));
            a.refused.push_back(refused);
            a.more.push_back(false);
        }
        if (q.space)
            a.space = space(session);
        return a;
    }

    long long memory_relay::stored(const std::string& session)
    {
        std::lock_guard<std::mutex> lock(m_);
        return stored_locked(session);
    }

    size_t memory_relay::held(const std::string& session, const std::string& box)
    {
        std::lock_guard<std::mutex> lock(m_);
        const auto it = boxes_.find(session + "/" + box);
        return it == boxes_.end() ? 0 : it->second.size();
    }

    relay_space memory_relay::space(const std::string& session)
    {
        std::lock_guard<std::mutex> lock(m_);
        relay_space out;
        if (quota_ <= 0)
            return out;
        const long long room = std::max<long long>(0, quota_ - stored_locked(session));
        out.objects = out.messages = out.members = room;
        out.member_limit = quota_;
        out.retry_after = retry_after_;
        return out;
    }

    void memory_relay::acknowledge(const std::string& session, const std::string& box, long long through)
    {
        std::lock_guard<std::mutex> lock(m_);
        const auto it = boxes_.find(session + "/" + box);
        if (it == boxes_.end())
            return;
        auto& v = it->second;
        v.erase(std::remove_if(v.begin(), v.end(), [through](const std::pair<long long, std::string>& b)
            { return b.first <= through; }), v.end());
    }

    long long memory_relay::deposit(const std::string& session, const std::string& box, const std::string& blob)
    {
        std::lock_guard<std::mutex> lock(m_);
        check_room(session, static_cast<long long>(blob.size()));
        const long long position = next_++;
        boxes_[session + "/" + box].push_back(std::make_pair(position, blob));
        return position;
    }

    std::vector<std::pair<long long, std::string>> memory_relay::collect(const std::string& session,
        const std::string& box, long long after)
    {
        std::lock_guard<std::mutex> lock(m_);
        std::vector<std::pair<long long, std::string>> out;
        auto it = boxes_.find(session + "/" + box);
        if (it != boxes_.end())
            for (const auto& b : it->second)
                if (b.first > after)
                    out.push_back(b);
        return out;
    }

    void memory_relay::put_chunk(const std::string& session, const std::string& object_id, size_t index,
        const std::string& bytes)
    {
        std::lock_guard<std::mutex> lock(m_);
        const std::string key = session + "/" + object_id + "/" + std::to_string(index);
        const auto old = chunks_.find(key);
        check_room(session, static_cast<long long>(bytes.size()) -
            (old == chunks_.end() ? 0 : static_cast<long long>(old->second.size())));
        chunks_[key] = bytes;
    }

    bool memory_relay::get_chunk(const std::string& session, const std::string& object_id, size_t index,
        std::string& bytes)
    {
        std::lock_guard<std::mutex> lock(m_);
        auto it = chunks_.find(session + "/" + object_id + "/" + std::to_string(index));
        if (it == chunks_.end())
            return false;
        bytes = it->second;
        return true;
    }

    void memory_relay::drop_object(const std::string& session, const std::string& object_id)
    {
        std::lock_guard<std::mutex> lock(m_);
        const std::string prefix = session + "/" + object_id + "/";
        for (auto it = chunks_.lower_bound(prefix);
             it != chunks_.end() && it->first.compare(0, prefix.size(), prefix) == 0;)
            it = chunks_.erase(it);
    }

    size_t memory_relay::objects(const std::string& session)
    {
        std::lock_guard<std::mutex> lock(m_);
        const std::string prefix = session + "/";
        std::set<std::string> ids;
        for (auto it = chunks_.lower_bound(prefix);
             it != chunks_.end() && it->first.compare(0, prefix.size(), prefix) == 0; ++it)
        {
            const size_t end = it->first.find('/', prefix.size());
            ids.insert(it->first.substr(prefix.size(), end - prefix.size()));
        }
        return ids.size();
    }

    namespace
    {
        /*
            The chunks of an object, each checked against its manifest as it arrives (0.12.0): a chunk of another
            size than its place in the object, or that differs from its digest, stops the reading before the next
            one is fetched, so that a sender that declares small chunks and stores large ones makes its reader
            hold no more than one chunk beyond what the manifest bounds. Each chunk is its part of the object
            and the tag of the AEAD that seals it.
        */
        std::vector<std::string> fetch_chunks(relay& from, const std::string& session, const object_manifest& m)
        {
            std::vector<std::string> chunks(m.chunks.size());
            for (size_t i = 0; i < chunks.size(); ++i)
            {
                if (!from.get_chunk(session, m.object_id, i, chunks[i]))
                    throw schema_error("chunk missing");
                const long long start = static_cast<long long>(i) * m.chunk_size;
                const long long part = std::min<long long>(m.chunk_size, std::max<long long>(0, m.size - start));
                if (static_cast<long long>(chunks[i].size()) != part + 16 || to_hex(sha256(chunks[i])) != m.chunks[i])
                    throw schema_error("object: chunk " + std::to_string(i) + " differs from its manifest");
            }
            return chunks;
        }

        // A count rounded down to a power of two, 2^49 at most: within the bound of the schemas.
        long long magnitude(long long n)
        {
            if (n <= 0)
                return 0;
            if (n >= (1LL << 49))
                return 1LL << 49;
            long long p = 1;
            while (p <= n / 2)
                p *= 2;
            return p;
        }
    }

    // ---------------------------------------------------------------------------------------

    void relay_outbox::deposit(const std::string& box, const std::string& blob, const std::string& tag)
    {
        // The latest deposit of a tag wins: those still held, outside any operation, go.
        if (!tag.empty())
            for (size_t k = 0; k < items_.size();)
            {
                if (items_[k].k == kind::deposit && items_[k].group == 0 && items_[k].tag == tag)
                    items_.erase(items_.begin() + static_cast<std::ptrdiff_t>(k));
                else
                    ++k;
            }
        item i;
        i.k = kind::deposit;
        i.name = box;
        i.bytes = blob;
        i.tag = tag;
        i.group = group_;
        items_.push_back(std::move(i));
        ++revision_;
    }

    void relay_outbox::deposit_many(std::vector<std::pair<std::string, std::string>> records)
    {
        if (records.empty())
            return;
        item i;
        i.k = kind::batch;
        i.records = std::move(records);
        i.group = group_;
        items_.push_back(std::move(i));
        ++revision_;
    }

    void relay_outbox::put_chunk(const std::string& object_id, size_t index, const std::string& bytes)
    {
        item i;
        i.k = kind::chunk;
        i.name = object_id;
        i.bytes = bytes;
        i.index = index;
        i.group = group_;
        items_.push_back(std::move(i));
        ++revision_;
    }

    void relay_outbox::drop_object(const std::string& object_id)
    {
        item i;
        i.k = kind::drop;
        i.name = object_id;
        i.group = group_;
        items_.push_back(std::move(i));
        ++revision_;
    }

    void relay_outbox::acknowledge(const std::string& box, long long through)
    {
        // An acknowledgment reaches as far as the latest: those of the same box still held go.
        for (size_t k = 0; k < items_.size();)
        {
            if (items_[k].k == kind::ack && items_[k].name == box)
            {
                through = std::max(through, items_[k].through);
                items_.erase(items_.begin() + static_cast<std::ptrdiff_t>(k));
            }
            else
            {
                ++k;
            }
        }
        item i;
        i.k = kind::ack;
        i.name = box;
        i.through = through;
        items_.push_back(std::move(i));
        ++revision_;
    }

    long long relay_outbox::begin_group(long long expires)
    {
        group_ = next_group_++;
        if (expires > 0)
            expires_[group_] = expires;
        ++revision_;
        return group_;
    }

    void relay_outbox::end_group()
    {
        group_ = 0;
    }

    void relay_outbox::take_finished(std::vector<long long>& sent, std::vector<long long>& withdrawn,
        std::vector<long long>* uncertain)
    {
        sent.swap(sent_);
        withdrawn.swap(withdrawn_);
        sent_.clear();
        withdrawn_.clear();
        if (uncertain)
            uncertain->swap(uncertain_);
        uncertain_.clear();
    }

    void relay_outbox::join(const std::string& key_id)
    {
        item i;
        i.k = kind::join;
        i.name = key_id;
        items_.push_back(std::move(i));
        ++revision_;
    }

    void relay_outbox::leave(const std::string& key_id)
    {
        item i;
        i.k = kind::leave;
        i.name = key_id;
        items_.push_back(std::move(i));
        ++revision_;
    }

    long long relay_outbox::pause(long long retry_after)
    {
        // Between half and one and a half of the pause given: students refused together come back apart.
        const long long base = std::max<long long>(1, std::min<long long>(retry_after > 0 ? retry_after : 60, 3600));
        random_ ^= random_ << 13;
        random_ ^= random_ >> 7;
        random_ ^= random_ << 17;
        const double f = 0.5 + static_cast<double>(random_ % 1000) / 1000.0;
        return std::max<long long>(1, static_cast<long long>(static_cast<double>(base) * f));
    }

    void relay_outbox::clear()
    {
        items_.clear();
        group_ = 0;
        stored_.clear();
        expires_.clear();
        sent_.clear();
        withdrawn_.clear();
        uncertain_.clear();
        unanswered_.clear();
        admitted_.clear();
        waiting_until_ = 0;
        quota_until_ = 0;
        ++revision_;
    }

    void relay_outbox::withdraw(long long group)
    {
        // An operation refused in part goes as a whole: its other sendings are dropped, and the objects
        // of which it already stored chunks are removed next.
        for (size_t k = 0; k < items_.size();)
        {
            if (items_[k].group == group)
                items_.erase(items_.begin() + static_cast<std::ptrdiff_t>(k));
            else
                ++k;
        }
        const auto stored = stored_.find(group);
        if (stored != stored_.end())
        {
            for (const std::string& object : stored->second)
            {
                item d;
                d.k = kind::drop;
                d.name = object;
                items_.push_front(std::move(d));
            }
            stored_.erase(stored);
        }
        expires_.erase(group);
        withdrawn_.push_back(group);
        if (unanswered_.erase(group))
            uncertain_.push_back(group);
        ++groups_refused_;
    }

    std::vector<std::string> relay_outbox::flush(relay& r, const std::string& session, long long* position_of_all,
        long long now)
    {
        std::vector<std::string> refused;
        // The operations past their expiry go whole, wherever they stand in the order, before or between
        // their sendings.
        if (now > 0 && !expires_.empty())
        {
            std::vector<long long> past;
            for (const auto& e : expires_)
                if (now >= e.second)
                    past.push_back(e.first);
            for (long long g : past)
            {
                if (!items_.empty() && items_.front().group == g)
                    waiting_until_ = 0;
                refused.push_back("an operation was not sent before its expiry");
                withdraw(g);
            }
        }
        // A batch of deposits the relay refused for good is sent again one deposit at a time.
        bool one_by_one = false;
        while (!items_.empty())
        {
            const long long group = items_.front().group;
            // A sending that waits for room is not tried before its pause; the removals and the
            // acknowledgments held go meanwhile, since they give room back.
            if (now > 0 && now < waiting_until_)
            {
                // The sending that waits is the first that is neither a removal nor an acknowledgment.
                const auto waiting_one = [this]() {
                    for (const item& f : items_)
                        if (f.k != kind::drop && f.k != kind::ack)
                            return std::to_string(static_cast<int>(f.k)) + "/" + f.name + "/" +
                                std::to_string(f.index) + "/" + std::to_string(f.group);
                    return std::string();
                };
                const std::string waiting = waiting_one();
                free_held(r, session, 0, refused);
                // A sending that went with the object it belonged to waits no more.
                if (waiting_one() != waiting)
                    waiting_until_ = 0;
                if (now < waiting_until_)
                    return refused;
                continue;
            }
            const item& i = items_.front();
            size_t taken = 1;
            // An object counts as stored by its operation before its first chunk is tried: a chunk whose
            // answer is lost may have reached the relay, which the withdrawal of the operation then cleans.
            if (group != 0 && i.k == kind::chunk)
                stored_[group].insert(i.name);
            /*
                A run of deposits to the boxes of members and of removals of keys, outside any operation, leaves in
                two requests (0.10.0): its deposits in one batch, then its removals, so that each key reads what
                tells it its removal before it goes. The run ends at any other sending, a message to all among them,
                at 512 messages or 2 MiB. Deposits sent and removals refused, the deposits leave the queue.
            */
            const size_t run = one_by_one ? 0 : member_run();
            if (run > 1)
            {
                try
                {
                    std::vector<std::pair<std::string, std::string>> records;
                    std::vector<std::string> keys;
                    for (size_t k = 0; k < run; ++k)
                        if (items_[k].k == kind::deposit)
                            records.push_back(std::make_pair(items_[k].name, items_[k].bytes));
                        else
                            keys.push_back(items_[k].name);
                    if (!records.empty())
                    {
                        if (records.size() == 1)
                            r.deposit(session, records[0].first, records[0].second);
                        else
                            r.deposit_many(session, records);
                        for (size_t k = run; k-- > 0;)
                            if (items_[k].k == kind::deposit)
                                items_.erase(items_.begin() + static_cast<std::ptrdiff_t>(k));
                    }
                    if (!keys.empty())
                    {
                        r.leave_many(session, keys);
                        items_.erase(items_.begin(), items_.begin() + static_cast<std::ptrdiff_t>(keys.size()));
                    }
                    waiting_until_ = 0;
                    continue;
                }
                catch (const unavailable& ex)
                {
                    if (ex.closed() || ex.transient())
                        throw;
                    if (ex.full())
                    {
                        if (wait_for_room_)
                        {
                            if (free_held(r, session, 1, refused))
                                continue;
                            throw;
                        }
                        if (now > 0)
                        {
                            waiting_until_ = now + pause(ex.retry_after());
                            return refused;
                        }
                    }
                    // Refused for good: each sending of the run goes on its own, so that one refused takes no
                    // other with it.
                    one_by_one = true;
                    continue;
                }
                catch (const std::invalid_argument&)
                {
                    // A batch out of the form of the relay: each sending goes on its own as well.
                    one_by_one = true;
                    continue;
                }
            }
            try
            {
                switch (i.k)
                {
                    case kind::deposit:
                    {
                        const long long position = r.deposit(session, i.name, i.bytes);
                        if (position_of_all && i.name == "all")
                            *position_of_all = position;
                        break;
                    }
                    case kind::batch: r.deposit_many(session, i.records); break;
                    case kind::chunk:
                    {
                        /*
                            The bytes of every chunk of the object still held, before the first of them that
                            this process tries: a relay bounded by the quota of a day of its computer refuses
                            the object whole rather than a part of it (D31).
                        */
                        if (!admitted_.count(i.name))
                        {
                            long long total = 0;
                            for (const item& f : items_)
                                if (f.k == kind::chunk && f.name == i.name)
                                    total += static_cast<long long>(f.bytes.size());
                            r.admit_object(session, total);
                            admitted_.insert(i.name);
                        }
                        r.put_chunk(session, i.name, i.index, i.bytes);
                        bool rest = false;
                        for (size_t k = 1; k < items_.size() && !rest; ++k)
                            rest = items_[k].k == kind::chunk && items_[k].name == i.name;
                        if (!rest)
                            admitted_.erase(i.name);
                        break;
                    }
                    case kind::drop:
                    {
                        // Consecutive removals outside any operation leave in one request.
                        std::vector<std::string> ids(1, i.name);
                        if (group == 0)
                            while (taken < items_.size() && ids.size() < 256 && items_[taken].k == kind::drop &&
                                   items_[taken].group == 0)
                                ids.push_back(items_[taken++].name);
                        if (ids.size() == 1)
                            r.drop_object(session, ids[0]);
                        else
                            r.drop_objects(session, ids);
                        break;
                    }
                    case kind::ack: r.acknowledge(session, i.name, i.through); break;
                    case kind::join: r.join(session, i.name); break;
                    case kind::leave: r.leave(session, i.name); break;
                }
            }
            catch (const unavailable& ex)
            {
                // A session the relay closed takes nothing more: the runner of the engine ends (0.10.0).
                if (ex.closed())
                    throw;
                /*
                    The quota of the day of this computer refused the sending (D31): its operation goes now, its
                    values back to its engine, and the sendings behind it leave, its messages first of all. The outbox
                    of a master, which waits for room, keeps its sendings instead, a refusal of the transfers of its
                    day being transient there: the members never read the manifest of chunks it dropped (0.10.0).
                */
                if (ex.quota() && !wait_for_room_)
                {
                    refused.push_back(std::string("the quota of a day of this computer refused a sending: ") +
                        ex.what());
                    if (now > 0)
                        quota_until_ = std::max(quota_until_, now + std::max<long long>(60, ex.retry_after()));
                    if (i.k == kind::chunk)
                        admitted_.erase(i.name);
                    if (group != 0)
                        withdraw(group);
                    else
                        items_.pop_front();
                    continue;
                }
                if (ex.transient())
                {
                    // A deposit of an operation left without an answer may have reached the relay.
                    if (group != 0 && i.k == kind::deposit && !ex.answered())
                        unanswered_.insert(group);
                    throw;
                }
                if (ex.full())
                {
                    if (wait_for_room_)
                    {
                        // The removals held behind give room back: they go first, and the sending that
                        // waits is tried again.
                        if (free_held(r, session, 1, refused))
                            continue;
                        throw;
                    }
                    if (now > 0)
                    {
                        // Kept until the pause the relay gave, the engine reading meanwhile; its
                        // operation goes at its expiry.
                        waiting_until_ = now + pause(ex.retry_after());
                        return refused;
                    }
                }
                refused.push_back(std::string("the relay refused a sending: ") + ex.what());
                if (group != 0)
                    withdraw(group);
                else
                    items_.pop_front();
                continue;
            }
            waiting_until_ = 0;
            if (group != 0)
            {
                bool more = false;
                for (size_t k = 1; k < items_.size() && !more; ++k)
                    more = items_[k].group == group;
                if (!more)
                {
                    stored_.erase(group);
                    expires_.erase(group);
                    unanswered_.erase(group);
                    sent_.push_back(group);
                }
            }
            items_.erase(items_.begin(), items_.begin() + static_cast<std::ptrdiff_t>(taken));
        }
        return refused;
    }

    size_t relay_outbox::member_run() const
    {
        size_t count = 0, records = 0, bytes = 0;
        for (const item& f : items_)
        {
            const bool member_box = f.k == kind::deposit && f.group == 0 && f.tag.empty() && f.name.size() > 2 &&
                f.name.compare(0, 2, "s.") == 0;
            const bool removal = f.k == kind::leave && f.group == 0;
            if (!member_box && !removal)
                break;
            if (member_box)
            {
                // A message a batch cannot carry (empty, or beyond the 1 MiB of a message) goes alone, refused
                // there with its reason.
                if (records + 1 > 512 || bytes + f.bytes.size() > (2u << 20) || f.bytes.empty() ||
                        f.bytes.size() > (1u << 20))
                    break;
                ++records;
                bytes += f.bytes.size();
            }
            else if (count - records >= 256)
                break;
            ++count;
        }
        return count;
    }

    bool relay_outbox::free_held(relay& r, const std::string& session, size_t from, std::vector<std::string>& refused)
    {
        bool freed = false;
        for (size_t at = from; at < items_.size();)
        {
            const kind k = items_[at].k;
            if (k != kind::ack && k != kind::drop)
            {
                ++at;
                continue;
            }
            const std::string name = items_[at].name;
            try
            {
                if (k == kind::ack)
                    r.acknowledge(session, name, items_[at].through);
                else
                    r.drop_object(session, name);
                freed = true;
            }
            catch (const unavailable& ex)
            {
                if (ex.transient())
                    throw;
                // Refused for good: it goes with its reason, and the others are tried.
                refused.push_back(std::string("the relay refused a sending: ") + ex.what());
            }
            if (k == kind::ack)
            {
                items_.erase(items_.begin() + static_cast<std::ptrdiff_t>(at));
                continue;
            }
            // The chunks of an object removed are sent no more: they would bring it back.
            size_t removed_before = 0;
            for (size_t j = 0; j < items_.size();)
            {
                if ((items_[j].k == kind::chunk || items_[j].k == kind::drop) && items_[j].name == name)
                {
                    removed_before += j < at ? 1 : 0;
                    items_.erase(items_.begin() + static_cast<std::ptrdiff_t>(j));
                }
                else
                {
                    ++j;
                }
            }
            at = at - removed_before;
        }
        return freed;
    }

    // ---------------------------------------------------------------------------------------

    namespace
    {
        // A seed drawn from the system, so that the outboxes of thousands of students draw their pauses apart.
        unsigned long long system_seed(unsigned long long mix)
        {
            const std::string b = random_bytes(8);
            unsigned long long v = mix * 0x9E3779B97F4A7C15ULL;
            for (int i = 0; i < 8; ++i)
                v ^= static_cast<unsigned long long>(static_cast<unsigned char>(b[i])) << (8 * i);
            return v ? v : 1;
        }

        std::string digest_hex(const std::vector<float>& v)
        {
            const dlib::uint64 d = dlib::parameter_digest(v);
            std::string bytes(8, '\0');
            for (int i = 0; i < 8; ++i)
                bytes[i] = static_cast<char>((d >> (56 - 8 * i)) & 0xff);
            return to_hex(bytes);
        }

        std::string floats_to_bytes(const std::vector<float>& v)
        {
            std::string out(v.size() * sizeof(float), '\0');
            if (!v.empty())
                std::memcpy(&out[0], v.data(), out.size());
            return out;
        }

        template <typename T>
        std::string serialized(const T& item)
        {
            std::ostringstream out;
            dlib::serialize(item, out);
            return out.str();
        }

        template <typename T>
        void read_serialized(const std::string& bytes, T& item)
        {
            std::istringstream in(bytes);
            dlib::deserialize(item, in);
            if (in.peek() != std::char_traits<char>::eof())
                throw schema_error("object longer than what it holds");
        }

        json number_array(const std::vector<double>& v)
        {
            json a = json::array();
            for (double x : v)
                a.push_back(x);
            return a;
        }

        envelope new_envelope(const std::string& session, const std::string& type, long long epoch, long long seq,
            const std::string& to, long long now, const json& body)
        {
            envelope e;
            e.session = session;
            e.type = type;
            e.epoch = epoch;
            e.seq = seq;
            e.to = to;
            e.time = now;
            e.body = body;
            return e;
        }

        long long clock_now(long long now)
        {
            return now > 0 ? now : 1;
        }

        // A loss as a message carries it: finite, within the bounds of the schema, never -0.
        double sendable(double v)
        {
            if (!std::isfinite(v)) return 1e30;
            if (v == 0) return 0.0;
            return std::max(-1e30, std::min(1e30, v));
        }

        // The index of the lowest loss, the first of equal ones.
        size_t lowest(const std::vector<double>& losses)
        {
            size_t best = 0;
            for (size_t i = 1; i < losses.size(); ++i)
                if (losses[i] < losses[best]) best = i;
            return best;
        }
    }

    long long delta_bound(const dlib::parameter_layout& layout)
    {
        // Every value of a delta may be kept with its index and its code, each of the variable
        // length integers of dlib, plus the scales of its groups and the sizes of its blocks.
        return static_cast<long long>(layout.size()) * 16 + static_cast<long long>(layout.num_blocks()) * 64 + 4096;
    }

    long long curvature_bound(const dlib::parameter_layout& layout)
    {
        long long values = 0;
        for (const auto& b : layout.blocks())
            values += b.is_matrix() ? b.rows + b.cols : static_cast<long long>(b.size);
        return values * 16 + static_cast<long long>(layout.num_blocks()) * 64 + 4096;
    }

    json stop_conditions::to_json(long long max_rounds) const
    {
        json j = json::object();
        j["max_rounds"] = max_rounds;
        j["max_days"] = max_days;
        j["max_local_steps"] = max_local_steps;
        j["max_tokens"] = max_tokens;
        j["tokens_per_step"] = tokens_per_step;
        j["target_loss"] = target_loss;
        j["plateau_fraction"] = plateau_fraction;
        j["plateau_rounds"] = plateau_rounds;
        j["rejected_rounds"] = rejected_rounds;
        j["divergence_fraction"] = divergence_fraction;
        j["divergence_rounds"] = divergence_rounds;
        j["empty_days"] = empty_days;
        j["quorum_days"] = quorum_days;
        return j;
    }

    stop_conditions stop_conditions::from_json(const json& value)
    {
        stop_conditions c;
        strict_object o(value, "stop", 16);
        if (o.has("max_rounds"))
            o.integer("max_rounds", 0, 1000000000);
        c.max_days = o.number("max_days", 0, 3650, c.max_days);
        c.max_local_steps = o.integer("max_local_steps", 0, 1LL << 50, c.max_local_steps);
        c.max_tokens = o.integer("max_tokens", 0, 1LL << 60, c.max_tokens);
        c.tokens_per_step = o.number("tokens_per_step", 0, 1e9, c.tokens_per_step);
        c.target_loss = o.number("target_loss", 0, 1e6, c.target_loss);
        c.plateau_fraction = o.number("plateau_fraction", 0, 1, c.plateau_fraction);
        c.plateau_rounds = o.integer("plateau_rounds", 0, 100000, c.plateau_rounds);
        c.rejected_rounds = o.integer("rejected_rounds", 0, 100000, c.rejected_rounds);
        c.divergence_fraction = o.number("divergence_fraction", 0, 1000, c.divergence_fraction);
        c.divergence_rounds = o.integer("divergence_rounds", 0, 100000, c.divergence_rounds);
        c.empty_days = o.number("empty_days", 0, 3650, c.empty_days);
        c.quorum_days = o.number("quorum_days", 0, 3650, c.quorum_days);
        o.done();
        return c;
    }

    namespace
    {
        // The bytes of a delta under a codec: the values kept in each block with their codes, the gaps of
        // their indices on one to three bytes, the scales of their groups.
        double delta_bytes(const dlib::parameter_layout& layout, const dlib::delta_codec_options& c)
        {
            double bytes = 4096;
            for (const auto& b : layout.blocks())
            {
                const double size = static_cast<double>(b.size);
                const double kept = c.keep_fraction < 1 ? std::max(1.0, std::ceil(c.keep_fraction * size)) : size;
                bytes += c.bits == 32 ? 4 * kept : c.bits == 8 ? kept : std::ceil(kept / 2);
                if (c.bits != 32)
                    bytes += 4 * std::ceil(kept / 32);
                if (kept < size)
                {
                    const double gap = size / kept;
                    bytes += kept * (gap < 128 ? 1 : gap < 16384 ? 2 : 3);
                }
                bytes += 32;
            }
            return bytes;
        }
    }

    long long expected_delta_bytes(const dlib::parameter_layout& layout, const dlib::delta_codec_options& codec)
    {
        return std::min(delta_bound(layout), static_cast<long long>(std::ceil(1.25 * delta_bytes(layout, codec))));
    }

    long long expected_update_bytes(const dlib::parameter_layout& layout, const session_settings& settings,
        bool curvature)
    {
        // The delta under the codec of the students, or the masked input of a secure aggregation, four bytes for each
        // value it sends, then the sealing of each chunk of 8 MiB, which the relay counts as 4 KiB at least, and the
        // message of the update.
        const double stride = settings.uplink.keep_fraction > 0 && settings.uplink.keep_fraction < 1 ?
            std::max(1.0, std::round(1.0 / settings.uplink.keep_fraction)) : 1.0;
        const double bytes = settings.secure_aggregation ?
            4.0 * std::ceil(static_cast<double>(layout.size()) / stride) : delta_bytes(layout, settings.uplink);
        const auto stored = [](double object) {
            const double chunks = std::max(1.0, std::ceil(object / (8 << 20)));
            return std::max(object + 64 * chunks, 4096 * chunks);
        };
        double total = stored(bytes) + 2048;
        if (curvature)
            total += stored(static_cast<double>(curvature_bound(layout)) / 4);
        return static_cast<long long>(std::ceil(1.25 * total));
    }

    namespace
    {
        // The coordinates a round of secure aggregation sends: one in stride from offset, in the blocks it trains.
        std::vector<size_t> secure_coordinates(const dlib::parameter_layout& layout, const std::vector<bool>& trained,
            size_t stride, size_t offset)
        {
            std::vector<size_t> out;
            for (size_t b = 0; b < layout.blocks().size(); ++b)
            {
                if (!trained[b])
                    continue;
                const dlib::parameter_block& block = layout.blocks()[b];
                size_t first = block.offset + (offset + stride - block.offset % stride) % stride;
                for (size_t g = first; g < block.offset + block.size; g += stride)
                    out.push_back(g);
            }
            return out;
        }

        /*
            The bound of the values a member encodes: its clipped update, at most the clipping norm in any
            coordinate, plus eight standard deviations of the largest noise the session allows its members
            (secure_noise_limit) spread over the threshold of survivors.
        */
        double secure_bound(double clip_norm, size_t threshold, double noise_limit)
        {
            return clip_norm * (1.0 + 8.0 * noise_limit / std::sqrt(static_cast<double>(threshold)));
        }

        std::string bytes_of(const std::vector<uint32_t>& values)
        {
            std::string out(4 * values.size(), '\0');
            for (size_t k = 0; k < values.size(); ++k)
                for (int b = 0; b < 4; ++b)
                    out[4 * k + static_cast<size_t>(b)] = static_cast<char>((values[k] >> (8 * b)) & 0xff);
            return out;
        }

        std::vector<uint32_t> values_of(const std::string& bytes)
        {
            std::vector<uint32_t> out(bytes.size() / 4);
            for (size_t k = 0; k < out.size(); ++k)
                for (int b = 0; b < 4; ++b)
                    out[k] |= static_cast<uint32_t>(static_cast<unsigned char>(bytes[4 * k + static_cast<size_t>(b)]))
                        << (8 * b);
            return out;
        }

        // Pairs of a rank and a secret in base64, as the schema of their message checked them.
        std::vector<std::pair<size_t, std::string>> ranked_secrets(const json& items, const char* rank,
            const char* value)
        {
            std::vector<std::pair<size_t, std::string>> out;
            for (const json& item : items.elements())
                out.push_back(std::make_pair(static_cast<size_t>(item[rank].as_int()),
                    base64_decode(item[value].as_string())));
            return out;
        }

        json ranked_json(const std::vector<std::pair<size_t, std::string>>& items, const char* rank, const char* value)
        {
            json out = json::array();
            for (const auto& item : items)
            {
                json o = json::object();
                o[rank] = static_cast<long long>(item.first);
                o[value] = base64_encode(item.second);
                out.push_back(o);
            }
            return out;
        }

        std::vector<size_t> ranks_of(const json& items)
        {
            std::vector<size_t> out;
            for (const json& v : items.elements())
                out.push_back(static_cast<size_t>(v.as_int()));
            return out;
        }

        json ranks_json(const std::vector<size_t>& ranks)
        {
            json out = json::array();
            for (size_t r : ranks)
                out.push_back(static_cast<long long>(r));
            return out;
        }
    }

    session_settings session_settings::from_description(const json& body)
    {
        // The body is checked by its schema when the description is opened: what follows reads it.
        session_settings s;
        s.min_students = body["quorum"]["min_students"].as_int();
        s.round_seconds = body["quorum"]["round_seconds"].as_int();
        s.inner_steps = body["inner_steps"].as_int();
        if (body.contains("training"))
        {
            const json& t = body["training"];
            s.uplink.keep_fraction = t["uplink"]["keep_fraction"].as_double();
            s.uplink.bits = static_cast<int>(t["uplink"]["bits"].as_int());
            s.downlink.keep_fraction = t["downlink"]["keep_fraction"].as_double();
            s.downlink.bits = static_cast<int>(t["downlink"]["bits"].as_int());
            s.clip_norm = t["clip_norm"].as_double();
            s.clip_quantile = t["clip_quantile"].as_double(0);
            s.clip_step = t["clip_step"].as_double(s.clip_step);
            s.clip_noise = t["clip_noise"].as_double(s.clip_noise);
            s.curvature_every = t["curvature_every"].as_int();
            s.consolidation.step_multipliers.clear();
            for (const json& v : t["steps"].elements())
                s.consolidation.step_multipliers.push_back(v.as_double());
            if (t.contains("secure"))
            {
                s.secure_aggregation = true;
                s.secure_stage_seconds = t["secure"]["stage_seconds"].as_int();
                s.secure_noise_limit = t["secure"]["noise_limit"].as_double();
            }
            if (t.contains("fragments"))
            {
                s.fragments = t["fragments"]["count"].as_int();
                s.fragment_mixing = t["fragments"]["mixing"].as_double();
            }
        }
        if (body.contains("stop"))
        {
            s.stop = stop_conditions::from_json(body["stop"]);
            s.rounds = body["stop"]["max_rounds"].as_int(s.rounds);
        }
        if (body.contains("adapters"))
            s.block_groups = alternating_groups(body["adapters"]);
        s.teachers = body.contains("distillation");
        s.check();
        return s;
    }

    long long session_settings::group_count() const
    {
        long long count = 0;
        for (unsigned char g : block_groups)
            count = std::max<long long>(count, static_cast<long long>(g) + 1);
        return count;
    }

    std::vector<bool> session_settings::trained_blocks(long long group, size_t blocks) const
    {
        if (block_groups.empty())
            return std::vector<bool>(blocks, true);
        if (block_groups.size() != blocks)
            throw std::invalid_argument("session settings: groups of another number of blocks than the layout");
        std::vector<bool> trained(blocks);
        for (size_t b = 0; b < blocks; ++b)
            trained[b] = block_groups[b] == group;
        return trained;
    }

    dlib::parameter_fragments session_settings::fragments_of(const dlib::parameter_layout& layout) const
    {
        if (fragments <= 1 || layout.num_blocks() == 0)
            return dlib::parameter_fragments();
        return dlib::parameter_fragments(layout, static_cast<size_t>(fragments));
    }

    long long session_settings::round_fragment(const dlib::parameter_layout& layout, long long round) const
    {
        const dlib::parameter_fragments f = fragments_of(layout);
        if (f.count() <= 1 || round < 0)
            return 0;
        return static_cast<long long>(f.scheduled(static_cast<dlib::uint64>(round)));
    }

    std::vector<bool> session_settings::fragment_blocks(const dlib::parameter_layout& layout, long long round) const
    {
        const dlib::parameter_fragments f = fragments_of(layout);
        if (f.count() <= 1)
            return std::vector<bool>(layout.num_blocks(), true);
        return f.blocks(f.scheduled(static_cast<dlib::uint64>(std::max(0LL, round))));
    }

    std::vector<unsigned char> alternating_groups(const json& adapters)
    {
        if (!adapters.is_object() || !adapters["alternate"].as_bool(false))
            return std::vector<unsigned char>();
        // A, B for LoRA; A, B and the norms of the columns for DoRA, adapter by adapter.
        const bool norms = adapters["method"].as_string() == "dora";
        const size_t period = norms ? 3 : 2;
        const std::vector<json>& blocks = adapters["blocks"].elements();
        if (blocks.empty() || blocks.size() % period != 0)
            throw std::invalid_argument("adapters: blocks that do not make whole adapters of the method");
        std::vector<unsigned char> groups(blocks.size());
        for (size_t b = 0; b < blocks.size(); ++b)
            groups[b] = b % period == 0 ? 1 : 0;
        return groups;
    }

    void session_settings::check() const
    {
        const auto fail = [](const std::string& what) { throw std::invalid_argument("session settings: " + what); };
        const auto& c = consolidation;
        if (inner_steps < 1 || inner_steps > 1000000) fail("inner_steps out of [1, 1000000]");
        if (curvature_every < 1) fail("curvature_every below 1");
        if (round_seconds < 1 || round_seconds > (1LL << 30)) fail("round_seconds out of range");
        if (rounds < 0 || rounds > 1000000000) fail("rounds out of range");
        if (min_students < 1 || min_students > 100000) fail("min_students out of [1, 100000]");
        if (max_cohort < 0) fail("max_cohort below 0");
        if (round_memory_bytes < (1LL << 20)) fail("round_memory_bytes below 1 MiB");
        if (!(min_contribution >= 0 && min_contribution <= 0.9)) fail("min_contribution out of [0, 0.9]");
        if (contribution_rounds < 1 || contribution_rounds > 1000) fail("contribution_rounds out of [1, 1000]");
        if (!(relay_requests_per_second > 0 && relay_requests_per_second <= 1000))
            fail("relay_requests_per_second out of (0, 1000]");
        // The stop conditions within the bounds of their schema.
        stop_conditions::from_json(stop.to_json(rounds));
        if (!(clip_norm > 0) || !std::isfinite(clip_norm)) fail("clip_norm must be positive");
        if (!(clip_quantile >= 0 && clip_quantile <= 1)) fail("clip_quantile out of [0, 1]");
        if (!(clip_step > 0 && clip_step <= 1)) fail("clip_step out of (0, 1]");
        if (!(clip_noise >= 0 && clip_noise <= 100)) fail("clip_noise out of [0, 100]");
        if (c.step_multipliers.size() > 8) fail("more than 8 step multipliers");
        if (!(c.trust_ratio >= 0 && c.trust_ratio <= 1000)) fail("trust_ratio out of [0, 1000]");
        if (!(c.trim_fraction >= 0 && c.trim_fraction < 0.5)) fail("trim_fraction out of [0, 0.5)");
        double largest = 1;
        for (double m : c.step_multipliers)
        {
            if (!(m > 0) || !std::isfinite(m)) fail("a step multiplier is not positive");
            largest = std::max(largest, m);
        }
        const double rate = c.method == dlib::consolidation_method::average ? 1.0 : c.outer_learning_rate;
        if (!(rate > 0) || rate * largest > 1000) fail("the largest step exceeds 1000");
        // A momentum would move in a round the blocks it does not train, which the exact aggregation forbids.
        if (!block_groups.empty() && c.outer_momentum != 0)
            fail("the exact aggregation of adapters takes no outer momentum");
        if (!block_groups.empty() && group_count() < 2)
            fail("the exact aggregation of adapters needs two groups of blocks");
        if (fragments < 1 || fragments > 64) fail("fragments out of [1, 64]");
        if (!(fragment_mixing >= 0 && fragment_mixing <= 1)) fail("fragment_mixing out of [0, 1]");
        if (fragments > 1 && !block_groups.empty())
            fail("the exact aggregation of adapters trains its groups in turn, which the fragments would cross");
        /*
            A sum that hides each update needs three members a round at least, and holds 255 at most. The
            clipping norm stays where the session opened it, since what each member answers on it is read only
            within the sum, where one member could move it alone; it keeps the scale of the values above a
            sixteenth of a unit for the largest round, and each stage leaves four polls of the members.
        */
        if (secure_aggregation && (min_students < 3 || max_cohort < 0 || max_cohort > 255 || clip_quantile > 0 ||
                secure_stage_seconds < 120 || secure_stage_seconds > 86400 || !(secure_noise_limit >= 0) ||
                secure_noise_limit > 100))
            fail("the secure aggregation needs min_students of 3 at least, max_cohort within [0, 255], no "
                "clip_quantile, stages of 120 seconds to a day and a noise limit within [0, 100]");
        if (secure_aggregation)
        {
            namespace sa = secure_aggregation;
            const double bound = secure_bound(clip_norm, sa::threshold_for(sa::degree_for(sa::max_members)),
                secure_noise_limit);
            if (!(16.0 * bound * static_cast<double>(sa::max_members) <= 2147483647.0 - sa::max_members))
                fail("a clipping norm too large for the secure aggregation of a round of 255 members");
        }
    }

    namespace
    {
        // The draw of a member into the cohort of a round: the first 53 bits of the hash of the seed of
        // the round and of its key, which the master and the member compute alike.
        long long cohort_rank(const std::string& seed, const std::string& key_id)
        {
            const std::string h = sha256_hex(seed + "\n" + key_id);
            return static_cast<long long>(std::strtoull(h.substr(0, 16).c_str(), nullptr, 16) >> 11);
        }
    }

    master_engine::master_engine(relay& r, const std::string& session, const dlib::parameter_layout& layout,
        const std::vector<float>& initial, const session_settings& settings)
        : relay_(r), outbox_(true, system_seed(0)), session_(session), layout_(layout), state_(initial),
          settings_(settings), sign_(key_pair::generate()), agree_(key_pair::generate()),
          content_key_(random_bytes(32)),
          consolidator_(layout, settings.consolidation), downlink_(settings.downlink)
    {
        DLIB_CASSERT(initial.size() == layout.size());
        settings_.check();
        set_clip_bounds(settings_.clip_norm);
        tag_ = to_hex(random_bytes(4));
    }

    /*
        The bounds the clipping norm of a session stays between: a hundredth and a hundred times the norm
        the session opened with, inside what a round message carries, so that a norm at a bound is one the
        master can publish. The opening norm goes into the checkpoint: bounds taken from the norm of the
        moment would travel with it, and a master restored again and again would let its norm walk away.
    */
    void master_engine::set_clip_bounds(double opening)
    {
        opening_clip_norm_ = opening > 0 ? opening : 0;
        clip_norm_floor_ = std::max(min_clip_norm, opening_clip_norm_ / 100);
        clip_norm_ceiling_ = std::max(clip_norm_floor_, std::min(max_clip_norm, opening_clip_norm_ * 100));
    }

    void master_engine::set_identity(const std::string& identity_private_pem)
    {
        const key_pair identity = key_pair::from_private_pem(identity_private_pem);
        identity_pem_ = identity_private_pem;
        identity_der_ = identity.public_der();
    }

    std::string master_engine::description(const session_description& d) const
    {
        if (identity_pem_.empty())
            throw std::runtime_error("a session is described by the identity of its master, which is not set");
        json body = json::object();
        body["title"] = d.title;
        body["objective"] = d.objective;
        json architecture = json::object();
        architecture["id"] = d.architecture;
        architecture["fingerprint"] = d.fingerprint.empty() ? to_hex(sha256(serialized(layout_))) : d.fingerprint;
        body["architecture"] = architecture;
        json requirements = json::object();
        requirements["memory_mb"] = d.memory_mb;
        requirements["gpu"] = d.gpu;
        requirements["tokens_per_second"] = d.tokens_per_second;
        body["requirements"] = requirements;
        // The rules say whether the session brings data, and the data says how much a share holds at most. A
        // secure aggregation takes no student whose noise exceeds its limit, which the rules may not ask of all.
        if (settings_.secure_aggregation && d.rules.privacy.noise_multiplier > settings_.secure_noise_limit)
            throw std::runtime_error("the rules ask every student a noise beyond the limit of the secure "
                "aggregation of the session");
        master_rules rules = d.rules;
        rules.master_data = !data_.empty();
        // A distillation whose students write their dialogues: the rule and the number of its teachers, never
        // their models, beside what the host describes of the generation.
        rules.generated = !teachers_.empty();
        if (rules.generated != d.distillation.is_object())
            throw std::runtime_error("a session whose students write their dialogues describes its distillation, and "
                "only such a session");
        if (rules.generated && rules.master_data)
            throw std::runtime_error("a session whose students write their dialogues brings no data of its master");
        // The students write examples on their documents as well when the description says so (D30), and the texts
        // of a foundation take a share of what they learn (D18).
        rules.generated_documents = rules.generated && d.distillation["documents"].as_bool(false);
        rules.generated_share = rules.generated_documents && d.distillation["texts"].as_bool(false) ?
            d.distillation["share"].as_double(0.25) : 0;
        if (rules.generated)
        {
            json distillation = d.distillation;
            distillation["rule"] = teacher_rule_;
            distillation["teachers"] = static_cast<long long>(teachers_.size());
            body["distillation"] = distillation;
        }
        body["rules"] = rules.to_json();
        if (!data_.empty())
        {
            // The size of a share as its object holds it: its documents and the lengths that frame them.
            long long largest = 0;
            bool scores = false;
            for (const data_share& share : data_)
            {
                long long bytes = 0;
                for (const std::string& document : share.documents)
                {
                    bytes += 8 + static_cast<long long>(document.size());
                    scores = scores || carries_scores(document);
                }
                largest = std::max(largest, bytes);
            }
            json data = json::object();
            data["shares"] = static_cast<long long>(data_.size());
            data["largest_mb"] = (largest + (1LL << 20) - 1) >> 20;
            /*
                Dialogues with the probabilities of their teachers (0.17.0): a member of an earlier release reads a
                description with a member it does not know as out of form, and so leaves the session rather than learn
                their scores as text.
            */
            if (scores)
                data["scores"] = true;
            body["data"] = data;
        }
        if (d.base_model.is_object())
        {
            body["base_model"] = d.base_model;
            body["adapters"] = d.adapters;
        }
        if (d.schema.is_object())
            body["schema"] = d.schema;
        if (!tokenizer_.empty())
        {
            // The tokenizer each member receives beside the state, named by its SHA-256.
            json tokenizer = json::object();
            tokenizer["digest"] = tokenizer_digest_;
            tokenizer["bytes"] = static_cast<long long>(tokenizer_.size());
            body["tokenizer"] = tokenizer;
        }
        json quorum = json::object();
        quorum["min_students"] = settings_.min_students;
        quorum["round_seconds"] = settings_.round_seconds;
        body["quorum"] = quorum;
        body["inner_steps"] = settings_.inner_steps;
        json training = json::object();
        const auto codec = [](const dlib::delta_codec_options& c) {
            json o = json::object();
            o["keep_fraction"] = c.keep_fraction;
            o["bits"] = static_cast<long long>(c.bits);
            return o;
        };
        training["uplink"] = codec(settings_.uplink);
        training["downlink"] = codec(settings_.downlink);
        training["clip_norm"] = settings_.clip_norm;
        if (settings_.clip_quantile > 0)
        {
            training["clip_quantile"] = settings_.clip_quantile;
            training["clip_step"] = settings_.clip_step;
            training["clip_noise"] = settings_.clip_noise;
        }
        training["curvature_every"] = settings_.curvature_every;
        training["steps"] = number_array(settings_.consolidation.step_multipliers);
        if (settings_.secure_aggregation)
        {
            json secure = json::object();
            secure["stage_seconds"] = settings_.secure_stage_seconds;
            secure["noise_limit"] = settings_.secure_noise_limit;
            training["secure"] = secure;
        }
        if (settings_.fragments > 1)
        {
            json fragments = json::object();
            fragments["count"] = settings_.fragments;
            fragments["mixing"] = settings_.fragment_mixing;
            training["fragments"] = fragments;
        }
        body["training"] = training;
        body["stop"] = settings_.stop.to_json(settings_.rounds);
        json keys = json::object();
        keys["sign"] = base64_encode(sign_.public_der());
        keys["agree"] = base64_encode(agree_.public_der());
        body["keys"] = keys;
        /*
            The identity of the master signs the keys of the session, and the description carries that
            signature with the public half of the identity: a student checks the fingerprint of that half
            against the one it pinned, then the signature, so that a host able to write to the relay
            cannot publish a session of its own in the name of this master.
        */
        const key_pair identity = key_pair::from_private_pem(identity_pem_);
        json named = json::object();
        named["key"] = base64_encode(identity_der_);
        named["signature"] = base64_encode(identity.sign(description_attestation(session_,
            sign_.public_der(), agree_.public_der())));
        body["identity"] = named;
        if (!d.terms.empty())
            body["terms"] = d.terms;
        // The description every student checks, checked here first: a master publishes none they would refuse.
        check_body("description", body);
        return sign_envelope(new_envelope(session_, "description", epoch_, 1, "*", now_, body), sign_);
    }

    void master_engine::refuse(const std::string& why)
    {
        refusals_.push_back("round " + std::to_string(round_) + ": " + why);
    }

    void master_engine::discard(const std::string& student, const envelope& e)
    {
        // The objects of an update the round does not take go at once: they count against the
        // quota of their student on the relay until they are dropped. An identifier that names an
        // object of the master, which a member knows, stays: no member has the master drop it, nor
        // the input of a round of secure aggregation that the master keeps. The objects of one such
        // update per student and per round go, so that a member sending updates to be refused cannot
        // spend the requests of the master on removals.
        if (e.type != "update" && e.type != "secure_input")
            return;
        const auto last = discarded_.find(student);
        if (last != discarded_.end() && last->second == round_)
            return;
        discarded_[student] = round_;
        for (const char* member : {"delta", "curvature", "input"})
        {
            const std::string id = e.body[member]["object_id"].as_string();
            bool kept = false;
            for (const auto& i : secure_inputs_)
                kept = kept || i.second.manifest.object_id == id;
            if (id.size() == 32 && id.find_first_not_of("0123456789abcdef") == std::string::npos && !own_object(id) &&
                    !kept)
                outbox_.drop_object(id);
        }
    }

    bool master_engine::own_object(const std::string& object_id) const
    {
        if (std::find(directions_.begin(), directions_.end(), object_id) != directions_.end())
            return true;
        for (const admission& a : admissions_)
            if (a.object_id == object_id || (!a.tokenizer_object_id.empty() && a.tokenizer_object_id == object_id))
                return true;
        if (!secure_roster_object_.empty() && secure_roster_object_ == object_id)
            return true;
        for (const data_share& d : data_)
            if (d.object_id == object_id || (!d.former_id.empty() && d.former_id == object_id))
                return true;
        return false;
    }

    int storage_rank(const std::string& state)
    {
        return state == "full" ? 2 : state == "low" ? 1 : 0;
    }

    std::string pack_documents(const std::vector<std::string>& documents)
    {
        size_t total = 0;
        for (const std::string& d : documents)
            total += 8 + d.size();
        std::string out;
        out.reserve(total);
        for (const std::string& d : documents)
        {
            unsigned long long n = d.size();
            for (int i = 0; i < 8; ++i)
                out.push_back(static_cast<char>((n >> (8 * i)) & 0xff));
            out += d;
        }
        return out;
    }

    std::vector<std::string> unpack_documents(const std::string& bytes, size_t max_documents, bool as_text,
        bool* rewritten)
    {
        std::vector<std::string> documents;
        size_t at = 0;
        while (at < bytes.size())
        {
            if (bytes.size() - at < 8 || documents.size() >= max_documents)
                throw schema_error("documents out of their form");
            unsigned long long n = 0;
            for (int i = 0; i < 8; ++i)
                n |= static_cast<unsigned long long>(static_cast<unsigned char>(bytes[at + i])) << (8 * i);
            at += 8;
            if (n > bytes.size() - at)
                throw schema_error("a document longer than the bytes that hold it");
            documents.push_back(bytes.substr(at, static_cast<size_t>(n)));
            // A document is text: a share that holds a binary stream comes from no collector, and is refused whole.
            if (!utf8_text(documents.back()))
            {
                if (!as_text)
                    throw schema_error("a document that is no text: bytes outside UTF-8 or a NUL character");
                documents.back() = text_form(documents.back());
                if (rewritten)
                    *rewritten = true;
            }
            at += static_cast<size_t>(n);
        }
        return documents;
    }

    std::vector<std::vector<std::string>> split_documents(std::vector<std::string> documents, size_t shares)
    {
        shares = std::max<size_t>(1, std::min(shares, documents.size()));
        std::vector<std::vector<std::string>> out(documents.empty() ? 0 : shares);
        std::vector<size_t> order(documents.size());
        for (size_t i = 0; i < order.size(); ++i)
            order[i] = i;
        // The largest first, ties in the order given, so that the same documents always give the same shares.
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return documents[a].size() > documents[b].size();
        });
        // The share with the fewest bytes, then the fewest documents, then the lowest index, so that empty
        // documents leave no share empty: a heap of the shares by that order.
        typedef std::tuple<long long, size_t, size_t> load;
        std::priority_queue<load, std::vector<load>, std::greater<load>> shares_by_load;
        for (size_t k = 0; k < out.size(); ++k)
            shares_by_load.push(load(0, 0, k));
        for (size_t i : order)
        {
            load least = shares_by_load.top();
            shares_by_load.pop();
            out[std::get<2>(least)].push_back(std::move(documents[i]));
            std::get<0>(least) += static_cast<long long>(out[std::get<2>(least)].back().size());
            ++std::get<1>(least);
            shares_by_load.push(least);
        }
        return out;
    }

    void master_engine::set_data(std::vector<std::vector<std::string>> shares)
    {
        if (started_ != 0 || !data_.empty())
            throw std::logic_error("master_engine: the data is given once, before the first step");
        for (const auto& share : shares)
        {
            if (share.empty())
                throw std::invalid_argument("master_engine: a share of data without documents");
            // Each document is text, as each student checks it (unpack_documents(), 0.19.0).
            for (const std::string& d : share)
                if (!utf8_text(d))
                    throw std::invalid_argument("master_engine: a document of the data that is no text: bytes "
                        "outside UTF-8 or a NUL character");
        }
        for (auto& share : shares)
        {
            data_share d;
            d.documents = std::move(share);
            d.digest = sha256_hex(pack_documents(d.documents));
            data_.push_back(std::move(d));
        }
    }

    void master_engine::set_tokenizer(std::string serialized)
    {
        if (started_ != 0 || !tokenizer_.empty())
            throw std::logic_error("master_engine: the tokenizer is given once, before the first step");
        if (serialized.empty() || static_cast<long long>(serialized.size()) > max_session_tokenizer_bytes)
            throw std::invalid_argument("master_engine: a tokenizer of a size out of bounds");
        tokenizer_digest_ = sha256_hex(serialized);
        tokenizer_ = std::move(serialized);
    }

    void master_engine::assign_share(member& m)
    {
        // The share the fewest members hold, those joining included, the lowest first: the shares of the
        // members that went are given again before any other is held twice.
        if (data_.empty() || m.share >= 0)
            return;
        std::vector<long long> held(data_.size(), 0);
        for (const auto* group : {&members_, &joining_})
            for (const auto& g : *group)
                if (g.second.share >= 0 && g.second.share < static_cast<long long>(data_.size()))
                    ++held[static_cast<size_t>(g.second.share)];
        m.share = static_cast<long long>(std::min_element(held.begin(), held.end()) - held.begin());
    }

    void master_engine::send_data(const std::string& id, member& m)
    {
        if (data_.empty())
            return;
        assign_share(m);
        data_share& d = data_[static_cast<size_t>(m.share)];
        if (d.object_id.empty() || now_ - d.posted_at > data_refresh_seconds)
        {
            // The share goes on the relay under a key of its own, which each member that receives it receives
            // wrapped with its own key of agreement. A member that needs it a week after it went receives it
            // again under a new key, before the retention of the relay removes it; the former object stays
            // for the members that still fetch it, and the one before leaves.
            if (!d.former_id.empty())
                outbox_.drop_object(d.former_id);
            d.former_id = d.object_id;
            d.object_id = new_identifier();
            d.key = random_bytes(32);
            d.posted_at = now_;
            const sealed_object so = seal_object(pack_documents(d.documents), "corpus", d.object_id, d.key);
            for (size_t i = 0; i < so.chunks.size(); ++i)
                outbox_.put_chunk(d.object_id, i, so.chunks[i]);
            d.manifest = so.manifest.to_json();
        }
        json body = json::object();
        body["student"] = id;
        body["share"] = m.share;
        body["digest"] = d.digest;
        body["object"] = d.manifest;
        body["key"] = base64_encode(wrap_for(m.agree_der, d.key, "data\n" + session_ + "\n" + d.object_id));
        send_to(id, m.agree_der, "data", body);
    }

    void master_engine::set_teachers(const std::string& rule, const std::vector<teacher_entry>& teachers)
    {
        if (started_ != 0)
            throw std::invalid_argument("the teachers of a session are set before it runs");
        if (rule != "draw" && rule != "assigned")
            throw std::invalid_argument("the rule of the teachers is \"draw\" or \"assigned\"");
        if (teachers.empty() || teachers.size() > 8)
            throw std::invalid_argument("a distillation lists one to eight teachers");
        for (size_t k = 0; k < teachers.size(); ++k)
        {
            const std::string& model = teachers[k].model;
            bool ok = !model.empty() && model.size() <= 128 && model[0] != '-' && model[0] != '_' && model[0] != '.' &&
                teachers[k].weight >= 0.01 && teachers[k].weight <= 100;
            for (char c : model)
                ok = ok && ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' ||
                    c == '_' || c == '.');
            for (size_t i = 0; i < k; ++i)
                ok = ok && teachers[i].model != model;
            if (!ok)
                throw std::invalid_argument("teacher " + std::to_string(k + 1) + ": a model of Albireo given once, "
                    "with a weight from 0.01 to 100, is expected");
        }
        teacher_rule_ = rule;
        teachers_ = teachers;
        settings_.teachers = true;
    }

    void master_engine::send_teacher(const std::string& id, const member& m)
    {
        if (teachers_.empty())
            return;
        // Under the assignment, the teacher its master chose for the member alone; the list otherwise, which the
        // member draws from.
        json list = json::array();
        for (size_t k = 0; k < teachers_.size(); ++k)
        {
            if (m.teacher >= 0 && static_cast<size_t>(m.teacher) != k)
                continue;
            json t = json::object();
            t["model"] = teachers_[k].model;
            t["weight"] = teachers_[k].weight;
            list.push_back(t);
        }
        json body = json::object();
        body["student"] = id;
        body["revision"] = m.teacher_revision;
        body["rule"] = teacher_rule_;
        body["teachers"] = list;
        send_to(id, m.agree_der, "teacher", body);
    }

    void master_engine::send_managed(const std::string& id, member& m)
    {
        if (!managed_.is_object())
            return;
        json body = json::object();
        body["student"] = id;
        body["revision"] = managed_["revision"];
        body["configuration"] = managed_["configuration"];
        send_to(id, m.agree_der, "managed", body);
        // Each sending counts for the resending a report may ask for (read_report()).
        m.managed_sent_at = now_;
    }

    json master_engine::checked_managed(const json& managed)
    {
        strict_object o(managed, "managed", 2);
        const long long revision = o.integer("revision", 1, 1LL << 53);
        const json& configuration = o.raw("configuration");
        o.done();
        // The schema the members check, so that no member refuses what its master sends.
        const managed_configuration c = managed_configuration::from_json(configuration);
        json held = json::object();
        held["revision"] = revision;
        held["configuration"] = c.to_json();
        return held;
    }

    void master_engine::set_managed(const json& managed)
    {
        const json held = checked_managed(managed);
        if (managed_.is_object() && held["revision"].as_int() <= managed_["revision"].as_int())
            return;
        // Kept once it left for a member: a configuration no message could carry stays out, the former one held.
        const json before = managed_;
        managed_ = held;
        try
        {
            // The members receive it now; a computer about to enter at its admission, with the state.
            for (auto& m : members_)
                send_managed(m.first, m.second);
        }
        catch (...)
        {
            managed_ = before;
            throw;
        }
    }

    void master_engine::assign_teacher(const std::string& key_id, long long rank)
    {
        if (teacher_rule_ != "assigned")
            throw std::invalid_argument("the teachers of this session are drawn by its students");
        if (rank < -1 || rank >= static_cast<long long>(teachers_.size()))
            throw std::invalid_argument("a rank of the list of the teachers, or -1 for the draw, is expected");
        member* m = nullptr;
        const auto it = members_.find(key_id);
        if (it != members_.end())
            m = &it->second;
        const auto joining = joining_.find(key_id);
        if (!m && joining != joining_.end())
            m = &joining->second;
        if (!m)
            throw std::invalid_argument("no member or computer about to enter holds this key");
        if (m->teacher == rank)
            return;
        m->teacher = rank;
        m->teacher_revision = ++teacher_revision_;
        // A member receives it at once; a computer about to enter at its admission, with the state.
        if (it != members_.end())
            send_teacher(key_id, *m);
    }

    void master_engine::read_report(const std::string& id, member& m, const json& body)
    {
        // What a member tells of its generation, kept for the window of its master: nothing a round reads.
        if (body.contains("teacher") && !teachers_.empty())
            m.teacher_report = body["teacher"];
        // And of the configuration of the students (0.14.0), which the wire checked.
        if (body.contains("managed"))
        {
            m.managed_report = body["managed"];
            /*
                A computer that follows its master and applied an older revision than the one held may have lost the
                message to the relay: it receives the revision again, once a day at most.
            */
            const json& told = m.managed_report;
            /*
                A master restored since the last sending, whose time it does not keep, counts it a day less an hour
                before this report: a member that lags receives the revision within the hour, once per restore.
            */
            if (m.managed_sent_at < 0)
                m.managed_sent_at = now_ - 86400 + 3600;
            if (managed_.is_object() && told["follow"].as_bool(false) &&
                    told["revision"].as_int(0) < managed_["revision"].as_int() && now_ - m.managed_sent_at >= 86400)
            {
                send_managed(id, m);
            }
        }
        // And of its storage (0.10.0), which the wire checked: the window of the master marks a computer short of
        // room.
        if (body.contains("storage"))
            m.storage = body["storage"].as_string();
    }

    std::string master_engine::digest() const
    {
        return digest_hex(state_);
    }

    void master_engine::flush()
    {
        // Nothing decided leaves before a checkpoint holds it.
        if (store_ && (!saved_ || outbox_.revision() != saved_revision_))
            checkpoint(*store_);
        for (const std::string& why : outbox_.flush(relay_, session_, &last_position_, now_))
            refuse(why);
    }

    void master_engine::flush_quietly()
    {
        // The decisions of a batch of orders leave with the step that follows it (defer_sendings()).
        if (deferred_)
            return;
        try
        {
            flush();
        }
        catch (const unavailable&)
        {
            // Held for a later step.
        }
    }

    void master_engine::publish(const std::string& type, const json& body)
    {
        rekey();
        // Any message to all renews the lease of the members (0.10.0), but an idle one, which a member of an
        // earlier version does not read.
        if (type != "idle")
            published_at_ = now_;
        const std::string blob = sign_envelope(new_envelope(session_, type, epoch_, ++seq_, "*", now_, body), sign_);
        outbox_.deposit("all", seal_for_session(blob, session_, epoch_, content_key_));
    }

    void master_engine::remember_removed(const std::string& key_id)
    {
        removed_.insert(key_id);
        while (removed_.size() > 4096)
            removed_.erase(removed_.begin());
    }

    void master_engine::send_to(const std::string& id, const std::string& agree_der, const std::string& type,
        const json& body)
    {
        const std::string blob = sign_envelope(new_envelope(session_, type, epoch_, ++seq_, id, now_, body), sign_);
        outbox_.deposit("s." + id, seal_for_key(blob, agree_der, session_));
    }

    void master_engine::send_exclusion(const std::string& id, const std::string& agree_der, const json& body)
    {
        // A key whose agreement key is no point of P-256, which a request read before 0.12.0 could hold, leaves
        // without the word: the decision on it holds all the same, rather than fail at each step.
        if (!is_public_key(agree_der))
            return;
        send_to(id, agree_der, "exclusion", body);
    }

    void master_engine::post_object(const std::string& kind, const std::string& data, json& manifest, std::string* id)
    {
        rekey();
        const std::string object_id = new_identifier();
        const sealed_object so = seal_object(data, kind, object_id, object_key_for(content_key_, object_id));
        for (size_t i = 0; i < so.chunks.size(); ++i)
            outbox_.put_chunk(object_id, i, so.chunks[i]);
        manifest = so.manifest.to_json();
        if (id)
            *id = object_id;
    }

    void master_engine::admit(const std::string& student_sign_der, const std::string& student_agree_der)
    {
        const std::string id = key_id_of(student_sign_der);
        if (members_.count(id) || joining_.count(id) || removed_.count(id))
            return;
        member m;
        m.sign_der = student_sign_der;
        m.agree_der = student_agree_der;
        assign_share(m);
        joining_[id] = m;
    }

    bool master_engine::accept(const std::string& key_id_given)
    {
        // A copy: the caller may pass the key of a request this function erases.
        const std::string key_id = key_id_given;
        for (size_t i = 0; i < pending_.size(); ++i)
        {
            if (pending_[i].key_id != key_id)
                continue;
            if (members_.size() + joining_.size() >= rules_.max_students)
                return false;
            member m;
            m.sign_der = pending_[i].sign_der;
            m.agree_der = pending_[i].agree_der;
            m.identity = pending_[i].identity;
            m.name = pending_[i].name;
            m.seq = pending_seq_[key_id];
            assign_share(m);
            joining_[key_id] = m;
            pending_.erase(pending_.begin() + static_cast<std::ptrdiff_t>(i));
            pending_seq_.erase(key_id);
            return true;
        }
        return false;
    }

    bool master_engine::decline(const std::string& key_id_given)
    {
        // A copy: the caller may pass the key of a request this function erases.
        const std::string key_id = key_id_given;
        for (size_t i = 0; i < pending_.size(); ++i)
        {
            if (pending_[i].key_id != key_id)
                continue;
            // A request moved to another session of the pool is told where to go.
            send_exclusion(key_id, pending_[i].agree_der,
                exclusion_body(key_id, moved_to_.count(key_id) ? "moved" : "excluded"));
            moved_to_.erase(key_id);
            outbox_.leave(key_id);
            remember_removed(key_id);
            pending_.erase(pending_.begin() + static_cast<std::ptrdiff_t>(i));
            pending_seq_.erase(key_id);
            flush_quietly();
            return true;
        }
        return false;
    }

    /*
        The pool of a master: the members of its session and those it has accepted, oldest first, with
        what the round under way has heard of each and the computer its request named. The window lists
        them and asks the master to exclude one of them; none of this leaves this computer.
    */
    void master_engine::teacher_of(const member& from, member_state& to)
    {
        // What its computer tells of the configuration of the students (0.14.0), beside its generation.
        to.managed = from.managed_report;
        to.teacher = from.teacher;
        if (from.teacher_report.is_object())
        {
            to.teacher_state = from.teacher_report["state"].as_string();
            to.teacher_reason = from.teacher_report["reason"].as_string();
            to.teacher_dialogues = from.teacher_report["dialogues"].as_int(0);
        }
    }

    double master_engine::contribution_score(double reliability, double validity, double alignment,
        long long aligned)
    {
        const double factor = aligned > 0 && alignment < 0 ? std::max(0.0, 1.0 + 2.0 * alignment) : 1.0;
        return std::max(0.0, std::min(1.0, reliability * validity * factor));
    }

    namespace
    {
        // The contribution of a member, as the pool tells it (D31).
        template <typename member_type>
        void contribution_of(const member_type& from, master_engine::member_state& to)
        {
            to.drawn = from.drawn;
            to.taken = from.taken;
            to.refused = from.refused;
            to.aligned = from.aligned;
            to.reliability = from.reliability;
            to.validity = from.validity;
            to.alignment = from.alignment;
            to.score = master_engine::contribution_score(from.reliability, from.validity, from.alignment,
                from.aligned);
        }

        // A moving average that gives a fifth of its weight to each new value (D31).
        double moving(double average, double value)
        {
            return 0.8 * average + 0.2 * value;
        }
    }

    std::vector<master_engine::member_state> master_engine::pool() const
    {
        std::vector<member_state> out;
        out.reserve(members_.size() + joining_.size());
        for (const auto& entry : members_)
        {
            member_state m;
            m.key_id = entry.first;
            m.identity = entry.second.identity;
            m.name = entry.second.name;
            m.leaving = leaving_.count(entry.first) != 0;
            m.heard_at = entry.second.heard_at;
            m.share = entry.second.share;
            m.resyncs = entry.second.resyncs;
            m.in_cohort = cohort_all_ || cohort_rank(cohort_seed_, entry.first) < cohort_below_;
            m.contributed = heard_.count(entry.first) != 0;
            m.storage = entry.second.storage;
            teacher_of(entry.second, m);
            contribution_of(entry.second, m);
            out.push_back(m);
        }
        for (const auto& entry : joining_)
        {
            member_state m;
            m.key_id = entry.first;
            m.identity = entry.second.identity;
            m.name = entry.second.name;
            m.heard_at = entry.second.heard_at;
            m.share = entry.second.share;
            m.joining = true;
            teacher_of(entry.second, m);
            contribution_of(entry.second, m);
            out.push_back(m);
        }
        std::stable_sort(out.begin(), out.end(), [](const member_state& a, const member_state& b) {
            return a.heard_at < b.heard_at;
        });
        return out;
    }

    bool master_engine::exclude(const std::string& key_id_given, const std::string& reason)
    {
        // A copy: the caller may pass the key of an entry this function erases.
        const std::string key_id = key_id_given;
        const auto j = joining_.find(key_id);
        if (j != joining_.end())
        {
            // Not a member yet: it never held the content key, the epoch stays.
            send_exclusion(key_id, j->second.agree_der, exclusion_body(key_id, reason));
            moved_to_.erase(key_id);
            outbox_.leave(key_id);
            remember_removed(key_id);
            joining_.erase(j);
            flush_quietly();
            return true;
        }
        for (const subscription_request& q : pending_)
            if (q.key_id == key_id)
                return decline(key_id);
        const auto m = members_.find(key_id);
        if (m == members_.end())
            return false;
        if (phase_ == phase::updates && selected_.count(key_id) && !heard_.count(key_id))
        {
            /*
                Drawn for the round under way, its update not arrived yet: the member is asked to leave with
                what it computed, so that its update of the round is consolidated with the others, and it goes
                once heard, once it leaves, or when the round opens again or extends. The other members keep
                the epoch until it goes, the member holding the content key of the round it is computing.
            */
            if (!leaving_.count(key_id))
            {
                json body = exclusion_body(key_id, reason);
                body["results"] = true;
                send_exclusion(key_id, m->second.agree_der, body);
                leaving_[key_id] = reason;
                flush_quietly();
            }
            return true;
        }
        remove_member(key_id, reason, true);
        flush_quietly();
        return true;
    }

    json master_engine::exclusion_body(const std::string& key, const std::string& reason) const
    {
        json body = json::object();
        body["student"] = key;
        body["reason"] = reason;
        const auto to = moved_to_.find(key);
        if (reason == "moved" && to != moved_to_.end())
            body["to"] = to->second;
        return body;
    }

    bool master_engine::move(const std::string& key_id_given, const std::string& session)
    {
        // A copy: the caller may pass the key of an entry exclude() erases.
        const std::string key_id = key_id_given;
        if (session.size() != 32 || session.find_first_not_of("0123456789abcdef") != std::string::npos ||
                session == session_)
            throw std::invalid_argument("a move names another session of the pool");
        moved_to_[key_id] = session;
        if (exclude(key_id, "moved"))
            return true;
        moved_to_.erase(key_id);
        return false;
    }

    void master_engine::remove_member(const std::string id, const std::string& reason, bool notify)
    {
        // id is a copy: the caller may pass the key of the entry this function erases.
        const auto it = members_.find(id);
        if (it == members_.end())
            return;
        if (notify)
            send_exclusion(id, it->second.agree_der, exclusion_body(id, reason));
        members_.erase(it);
        leaving_.erase(id);
        moved_to_.erase(id);
        lowest_loss_.erase(id);
        faults_.erase(id);
        remember_removed(id);
        // A stage of secure aggregation waits no more for it.
        const auto ranked = secure_rank_.find(id);
        if (ranked != secure_rank_.end())
            secure_waiting_.erase(ranked->second);
        outbox_.leave(id);
        for (admission& a : admissions_)
            a.waiting.erase(std::remove(a.waiting.begin(), a.waiting.end(), id), a.waiting.end());
        contributed(std::string());
        // A new epoch before the next content sent to all, which stays closed to the member that left.
        rekey_ = true;
    }

    void master_engine::member_left(const std::string id, const envelope& e)
    {
        // id is a copy, as for remove_member(). A member that its master asked to leave, moved or excluded,
        // leaves at its request: no departure of its own will.
        const auto it = members_.find(id);
        const std::string reason = e.body["reason"].as_string();
        if (it != members_.end() && !leaving_.count(id) && reason != "moved" && reason != "excluded")
        {
            departure d;
            d.number = ++departures_count_;
            d.identity = it->second.identity;
            d.reason = reason;
            d.at = now_;
            departures_.push_back(d);
            while (departures_.size() > 64)
                departures_.pop_front();
        }
        remove_member(id, std::string(), false);
    }

    void master_engine::rekey()
    {
        // The members that left since the last content sent to all lead to one new epoch, before that
        // content: its key goes to each member that stays, in its own box, by batches of the relay, so
        // that each member reads its own copy alone and a change costs the relay in proportion to the
        // cohort.
        if (!rekey_)
            return;
        rekey_ = false;
        const std::string next_key = random_bytes(32);
        std::vector<std::pair<std::string, std::string>> records;
        size_t bytes = 0;
        for (const auto& m : members_)
        {
            json key = json::object();
            key["student"] = m.first;
            key["key"] = base64_encode(wrap_for(m.second.agree_der, next_key, "content\n" + session_));
            json keys = json::array();
            keys.push_back(key);
            json body = json::object();
            body["epoch"] = epoch_ + 1;
            body["keys"] = keys;
            const std::string blob = sign_envelope(new_envelope(session_, "epoch", epoch_, ++seq_, m.first, now_,
                body), sign_);
            records.push_back(std::make_pair("s." + m.first, seal_for_key(blob, m.second.agree_der, session_)));
            bytes += records.back().second.size() + 40;
            if (records.size() >= 512 || bytes >= (2u << 20))
            {
                outbox_.deposit_many(std::move(records));
                records.clear();
                bytes = 0;
            }
        }
        outbox_.deposit_many(std::move(records));
        content_key_ = next_key;
        ++epoch_;
    }

    bool master_engine::choose_cohort(bool ignore_room, size_t at_most)
    {
        // As many members as the room the relay leaves them, the memory of a round, the pace at which
        // this master folds updates and max_cohort allow, a tenth of the room kept; ignore_room leaves out
        // the room of the relay, and at_most, when not 0, bounds the cohort.
        const long long members = static_cast<long long>(members_.size());
        double target = static_cast<double>(members);
        if (settings_.max_cohort > 0)
            target = std::min(target, static_cast<double>(settings_.max_cohort));
        if (at_most > 0)
            target = std::min(target, static_cast<double>(at_most));
        const double update = static_cast<double>(std::max(update_bytes_,
            expected_update_bytes(layout_, settings_, true)));
        target = std::min(target, std::floor(static_cast<double>(settings_.round_memory_bytes) / update));
        if (fold_seconds_ > 0)
            target = std::min(target, std::floor(0.8 * static_cast<double>(settings_.round_seconds) / fold_seconds_));
        room_wait_ = 0;
        if (!ignore_room)
        {
            const double before_room = target;
            // The room the poll of this step read, else asked now.
            const relay_space room = polled_room_ ? polled_space_ : relay_.space(session_);
            polled_room_ = false;
            if (room.members >= 0)
                target = std::min(target, std::floor(0.9 * static_cast<double>(room.members) / update));
            if (room.member_limit >= 0 && static_cast<double>(room.member_limit) < update)
                target = 0;
            // A room too small for the round: the pause the relay gave, a minute when it gave none (0.10.0).
            if (target < before_room && static_cast<long long>(std::max(0.0, target)) < settings_.min_students &&
                    static_cast<long long>(before_room) >= settings_.min_students)
                room_wait_ = room.retry_after > 0 ? std::min<long long>(room.retry_after, 3600) : 60;
        }
        const long long count = static_cast<long long>(std::max(0.0, target));
        if (count < settings_.min_students)
            return false;
        selected_.clear();
        cohort_all_ = count >= members;
        if (cohort_all_)
        {
            for (const auto& m : members_)
                selected_.insert(m.first);
            return true;
        }
        cohort_seed_ = to_hex(random_bytes(8));
        std::vector<std::pair<long long, std::string>> ranks;
        for (const auto& m : members_)
            ranks.push_back(std::make_pair(cohort_rank(cohort_seed_, m.first), m.first));
        std::sort(ranks.begin(), ranks.end());
        // The bound lies just above the rank of the last member drawn: the members below it are drawn,
        // with any other of the same rank.
        cohort_below_ = ranks[static_cast<size_t>(count - 1)].first + 1;
        for (const auto& r : ranks)
            if (r.first < cohort_below_)
                selected_.insert(r.second);
        return true;
    }

    long long master_engine::poll_bound() const
    {
        long long bound = std::max<long long>(10, std::min<long long>(3600, settings_.round_seconds / 4));
        // Four polls in each stage of a secure aggregation too.
        if (settings_.secure_aggregation)
            bound = std::max<long long>(10, std::min<long long>(bound, settings_.secure_stage_seconds / 4));
        return bound;
    }

    long long master_engine::poll_seconds() const
    {
        // Two requests at each poll of a member, within the rate given for the relay, and four polls in a
        // round at least, so that no member misses a phase; a cohort of the size the room allows keeps
        // both bounds for the sessions the relay holds. A member of this version polls in one request where
        // the relay has its route (http_relay::poll()), one of an earlier version in two: the pace counts two.
        const double seconds = 2 * static_cast<double>(members_.size()) / settings_.relay_requests_per_second;
        const long long bound = poll_bound();
        return std::max<long long>(std::min<long long>(60, bound),
            std::min<long long>(bound, static_cast<long long>(std::ceil(seconds))));
    }

    void master_engine::tell_idle(const std::string& reason, long long now)
    {
        /*
            A session that opens no round for a while, paused, below its quorum or without room on the relay, tells
            its members to read their boxes at the slowest pace that still gives four polls in a round (0.10.0): once
            it waited the pace of the rounds, again when its reason changes, ten minutes apart at least, never while
            its sendings wait for room. The next round brings the pace of the rounds back.
        */
        if (idle_since_ == 0)
            idle_since_ = now;
        if (blocked_ || reason == idle_told_ || now - idle_since_ < poll_seconds() ||
                (idle_told_at_ > 0 && now - idle_told_at_ < 600))
            return;
        json body = json::object();
        body["poll"] = poll_bound();
        body["reason"] = reason;
        publish("idle", body);
        idle_told_ = reason;
        idle_told_at_ = now;
    }

    std::string master_engine::stop_reason(long long now) const
    {
        const stop_conditions& c = settings_.stop;
        // The budgets: rounds decided, local steps and tokens of the updates taken, days.
        if (round_ >= settings_.rounds)
            return "objective_reached";
        const long long local_steps = contributions_ * settings_.inner_steps;
        if (c.max_local_steps > 0 && local_steps >= c.max_local_steps)
            return "objective_reached";
        if (c.max_tokens > 0 && c.tokens_per_step > 0 &&
            static_cast<double>(local_steps) * c.tokens_per_step >= static_cast<double>(c.max_tokens))
            return "objective_reached";
        if (c.max_days > 0 && started_ > 0 && static_cast<double>(now - started_) >= c.max_days * 86400)
            return "time_limit";
        if (c.quorum_days > 0 && below_quorum_since_ > 0 &&
            static_cast<double>(now - below_quorum_since_) >= c.quorum_days * 86400)
            return "quorum_lost";
        // No update taken for days, once a round started.
        if (c.empty_days > 0 && last_taken_at_ > 0 &&
            static_cast<double>(now - last_taken_at_) >= c.empty_days * 86400)
            return "no_contributions";
        // The rounds decided, the latest last; a round in progress has not ended.
        const size_t done = history_.size() - (phase_ == phase::updates || phase_ == phase::evaluations ? 1 : 0);
        if (done == 0)
            return std::string();
        // Rounds in a row whose every step the students rejected.
        long long rejected = 0;
        for (size_t k = done; k > 0 && !history_[k - 1].accepted && history_[k - 1].evaluations > 0; --k)
            ++rejected;
        if (c.rejected_rounds > 0 && rejected >= c.rejected_rounds)
            return "converged";
        // Most evaluations of the latest round evaluated gave a loss that is not finite.
        for (size_t k = done; k > 0; --k)
            if (history_[k - 1].evaluations > 0 || std::isfinite(history_[k - 1].validated) ||
                    history_[k - 1].diverging)
            {
                if (history_[k - 1].diverging)
                    return "diverged";
                break;
            }
        // The validated losses, their upper medians.
        std::vector<double> high;
        for (size_t k = 0; k < done; ++k)
            if (std::isfinite(history_[k].validated))
                high.push_back(history_[k].validated);
        if (c.target_loss > 0 && !high.empty() && high.back() <= c.target_loss)
            return "target_reached";
        const bool evaluated = !settings_.consolidation.step_multipliers.empty();
        if (c.divergence_rounds > 0)
        {
            // The losses at the state of the rounds well above the lowest each student measured, in the
            // rounds that measured them, rounds in a row.
            long long above = 0;
            for (size_t k = done; k > 0; --k)
            {
                const double r = history_[k - 1].rise;
                if (!std::isfinite(r))
                    continue;
                if (r <= 1 + c.divergence_fraction)
                    break;
                if (++above >= c.divergence_rounds)
                    return "diverged";
            }
        }
        if (c.plateau_rounds > 0)
        {
            if (evaluated)
            {
                // The gains each student measured at the steps taken, which compare the same data, over the
                // last rounds the students evaluated.
                std::vector<double> gains;
                for (size_t k = done; k > 0 && static_cast<long long>(gains.size()) < c.plateau_rounds; --k)
                    if (std::isfinite(history_[k - 1].gain))
                        gains.push_back(history_[k - 1].gain);
                if (static_cast<long long>(gains.size()) >= c.plateau_rounds)
                {
                    double total = 0;
                    for (double g : gains)
                        total += g;
                    if (total < c.plateau_fraction)
                        return "converged";
                }
            }
            else if (static_cast<long long>(high.size()) > c.plateau_rounds)
            {
                const auto split = high.end() - static_cast<std::ptrdiff_t>(c.plateau_rounds);
                const double before = *std::min_element(high.begin(), split);
                const double recent = *std::min_element(split, high.end());
                if (before - recent < c.plateau_fraction * std::abs(before))
                    return "converged";
            }
        }
        return std::string();
    }

    void master_engine::acknowledge_read()
    {
        // The messages read leave the relay once none of them waits to be read again: the database keeps
        // what remains to be read. One acknowledgment goes for 256 positions, or between two rounds.
        if (inbox_.empty() && after_ > acked_master_ && (after_ - acked_master_ >= 256 || phase_ == phase::train))
        {
            outbox_.acknowledge("master", after_);
            acked_master_ = after_;
        }
    }

    void master_engine::contributed(const std::string& id)
    {
        // A state of admission goes once every member joining with it has contributed, or has left.
        for (size_t i = 0; i < admissions_.size();)
        {
            std::vector<std::string>& w = admissions_[i].waiting;
            w.erase(std::remove(w.begin(), w.end(), id), w.end());
            if (w.empty())
            {
                // The tokenizer posted beside that state goes with it (0.12.0), as when an admission gives way.
                outbox_.drop_object(admissions_[i].object_id);
                if (!admissions_[i].tokenizer_object_id.empty())
                    outbox_.drop_object(admissions_[i].tokenizer_object_id);
                admissions_.erase(admissions_.begin() + static_cast<std::ptrdiff_t>(i));
            }
            else
                ++i;
        }
    }

    void master_engine::join_members()
    {
        // The members admitted at this boundary alone (announce_round(), 0.10.0).
        admitted_.clear();
        // A key whose agreement key is no key of P-256, which a request read before 0.12.0 could hold, joins
        // nothing: it leaves without a word, so that the others join at this boundary.
        for (auto j = joining_.begin(); j != joining_.end();)
        {
            if (is_public_key(j->second.agree_der))
            {
                ++j;
                continue;
            }
            refuse("a key whose agreement key is no key of P-256 does not join");
            outbox_.leave(j->first);
            remember_removed(j->first);
            j = joining_.erase(j);
        }
        if (joining_.empty() && resyncing_.empty())
            return;
        // The key a joining member receives is the one of the epoch the next contents go under.
        rekey();
        // The state of this round boundary, posted once for every member that joins on it while the
        // content key that seals it stays the key of the epoch.
        const std::string digest = digest_hex(state_);
        if (admissions_.empty() || admissions_.back().digest != digest || admissions_.back().epoch != epoch_)
        {
            // A member still waiting on an older state has fetched it or will never contribute. The
            // oldest goes before the new one is posted, so that the share of the master on the relay
            // never has to hold one more than it keeps.
            while (admissions_.size() >= 4)
            {
                outbox_.drop_object(admissions_.front().object_id);
                if (!admissions_.front().tokenizer_object_id.empty())
                    outbox_.drop_object(admissions_.front().tokenizer_object_id);
                admissions_.erase(admissions_.begin());
            }
            admission a;
            a.digest = digest;
            a.epoch = epoch_;
            post_object("state", floats_to_bytes(state_), a.manifest, &a.object_id);
            // The tokenizer of the session goes beside the state, under the same key of the epoch.
            if (!tokenizer_.empty())
                post_object("tokenizer", tokenizer_, a.tokenizer_manifest, &a.tokenizer_object_id);
            admissions_.push_back(a);
        }
        admission& a = admissions_.back();
        for (const auto& j : joining_)
        {
            json body = json::object();
            body["student"] = j.first;
            body["epoch"] = epoch_;
            body["key"] = base64_encode(wrap_for(j.second.agree_der, content_key_, "content\n" + session_));
            body["after"] = last_position_;
            send_to(j.first, j.second.agree_der, "acceptance", body);
            json state = json::object();
            state["round"] = round_;
            state["digest"] = digest;
            state["object"] = a.manifest;
            if (!tokenizer_.empty())
            {
                state["tokenizer"] = a.tokenizer_manifest;
                state["tokenizer_digest"] = tokenizer_digest_;
            }
            send_to(j.first, j.second.agree_der, "state", state);
            member m = j.second;
            m.heard_at = now_;
            send_data(j.first, m);
            send_teacher(j.first, m);
            send_managed(j.first, m);
            members_[j.first] = m;
            a.waiting.push_back(j.first);
            admitted_.insert(j.first);
        }
        joining_.clear();
        // A member that asked for the state again receives it the same way, with the key of the epoch and
        // the position from which to read the box of all again.
        for (const std::string& id : resyncing_)
        {
            const auto it = members_.find(id);
            if (it == members_.end())
                continue;
            json body = json::object();
            body["student"] = id;
            body["epoch"] = epoch_;
            body["key"] = base64_encode(wrap_for(it->second.agree_der, content_key_, "content\n" + session_));
            body["after"] = last_position_;
            send_to(id, it->second.agree_der, "acceptance", body);
            json state = json::object();
            state["round"] = round_;
            state["digest"] = digest;
            state["object"] = a.manifest;
            if (!tokenizer_.empty())
            {
                state["tokenizer"] = a.tokenizer_manifest;
                state["tokenizer_digest"] = tokenizer_digest_;
            }
            send_to(id, it->second.agree_der, "state", state);
            // A member that asks for the state again may have lost its share of the data too.
            send_data(id, it->second);
            send_teacher(id, it->second);
            send_managed(id, it->second);
            it->second.resynced_at = now_;
            ++it->second.resyncs;
            if (std::find(a.waiting.begin(), a.waiting.end(), id) == a.waiting.end())
                a.waiting.push_back(id);
        }
        resyncing_.clear();
        if (a.waiting.empty())
            contributed(std::string());
    }

    bool master_engine::withdrawn(const std::string& signer, const std::string& inner)
    {
        // The signing key of a computer that asked to join, or that joins, as its request gave it.
        std::string der;
        for (const subscription_request& q : pending_)
            if (q.key_id == signer)
                der = q.sign_der;
        const auto j = joining_.find(signer);
        if (der.empty() && j != joining_.end())
            der = j->second.sign_der;
        if (der.empty())
            return false;
        const envelope e = open_signed(inner, der);
        if (e.type != "unsubscribe")
            return false;
        if (e.session != session_ || e.to != sign_.key_id())
            throw schema_error("message for another session or another recipient");
        /*
            It leaves before it became a member (0.10.0): its request goes, or its acceptance with what waited to
            reach it, no exclusion following it, and its key comes back no more; the administrator no longer sees a
            request that the computer withdrew.
        */
        moved_to_.erase(signer);
        outbox_.leave(signer);
        remember_removed(signer);
        for (size_t i = 0; i < pending_.size(); ++i)
            if (pending_[i].key_id == signer)
            {
                pending_.erase(pending_.begin() + static_cast<std::ptrdiff_t>(i));
                break;
            }
        pending_seq_.erase(signer);
        if (j != joining_.end())
            joining_.erase(j);
        return true;
    }

    void master_engine::on_subscription(const std::string& inner)
    {
        const std::string der = subscription_key_of(inner);
        if (der.empty())
            throw schema_error("message of a key that is no member");
        const envelope e = open_signed(inner, der);
        if (e.session != session_ || e.to != sign_.key_id() || e.type != "subscribe")
            throw schema_error("request of subscription for another session or another recipient");
        const std::string id = e.from;
        if (joining_.count(id) || pending_seq_.count(id))
            return;
        if (removed_.count(id))
            throw schema_error("request of subscription of a key removed from the session");
        subscription_request r;
        r.key_id = id;
        r.sign_der = der;
        r.agree_der = base64_decode(e.body["agree"].as_string());
        {
            // The computer behind the request, which signs its keys: what the administrator decided for that
            // computer holds whatever key it subscribes with.
            const std::string identity_der = base64_decode(e.body["identity"]["key"].as_string());
            // Keys that are no points of P-256 are refused here: every later word to the key would fail, and
            // with it the decision of the administrator on the request (0.12.0).
            if (!is_public_key(r.agree_der) || !is_public_key(identity_der))
                throw schema_error("request of subscription whose keys are no keys of P-256");
            if (!verify(identity_der, subscription_attestation(session_, der, r.agree_der),
                    base64_decode(e.body["identity"]["signature"].as_string())))
                throw schema_error("request of subscription whose identity does not sign its keys");
            r.identity = fingerprint_of(identity_der);
            r.name = e.body["identity"]["name"].as_string();
        }
        // A key the master answers at once, with the reason it goes: the end of the session, a computer its
        // administrator turned away, or a request the session cannot take.
        const auto turn_away = [&](const std::string& reason) {
            json body = json::object();
            body["student"] = id;
            body["reason"] = reason;
            send_exclusion(id, r.agree_der, body);
            outbox_.leave(id);
            remember_removed(id);
        };
        if (phase_ == phase::done)
        {
            turn_away(end_reason_.empty() ? std::string("master_stopped") : end_reason_);
            return;
        }
        if (barred_.count(r.identity))
        {
            // Without a word in the window: the decision of the administrator stands until it readmits it.
            turn_away("excluded");
            return;
        }
        r.memory_mb = e.body["hardware"]["memory_mb"].as_int();
        r.gpu_mb = e.body["hardware"]["gpu_mb"].as_int();
        r.tokens_per_second = e.body["hardware"]["tokens_per_second"].as_double();
        r.documents = e.body["volumes"]["documents"].as_int();
        r.tokens = e.body["volumes"]["tokens"].as_int();
        // The place this computer holds already, by another key: the request takes it once it is taken.
        std::string former_pending, former_member, former_joining;
        for (const subscription_request& q : pending_)
            if (q.identity == r.identity)
                former_pending = q.key_id;
        for (const auto& m : members_)
            if (m.second.identity == r.identity)
                former_member = m.first;
        for (const auto& j : joining_)
            if (j.second.identity == r.identity)
                former_joining = j.first;
        // An agreement key belongs to one member: a copy would cancel the masks of a secure aggregation.
        bool copied = false;
        for (const auto& m : members_)
            copied = copied || (m.second.agree_der == r.agree_der && m.first != former_member);
        for (const auto& j : joining_)
            copied = copied || (j.second.agree_der == r.agree_der && j.first != former_joining);
        for (const subscription_request& q : pending_)
            copied = copied || (q.agree_der == r.agree_der && q.key_id != former_pending);
        if (copied)
            throw schema_error("request of subscription with the agreement key of another member");
        const bool fits = r.memory_mb >= rules_.min_memory_mb && r.tokens_per_second >= rules_.min_tokens_per_second &&
            (!rules_.gpu || r.gpu_mb > 0);
        const size_t taken = members_.size() + joining_.size() - (former_member.empty() ? 0 : 1) -
            (former_joining.empty() ? 0 : 1);
        if (!fits || taken >= rules_.max_students)
        {
            turn_away("excluded");
            throw schema_error(fits ? "request of subscription beyond the size of the cohort"
                                    : "request of subscription below the requirements of the session");
        }
        if (!rules_.automatic && former_pending.empty() && pending_.size() >= rules_.max_pending)
            throw schema_error("request of subscription beyond the requests kept");
        /*
            One place per computer: a computer that subscribes again, its former key lost with its
            checkpoint, takes the place of that key, which is told so and leaves the relay.
        */
        const auto tell_former = [&](const std::string& former, const std::string& agree_der) {
            json body = json::object();
            body["student"] = former;
            body["reason"] = "student_left";
            send_exclusion(former, agree_der, body);
            outbox_.leave(former);
            remember_removed(former);
        };
        for (size_t i = 0; i < pending_.size(); ++i)
            if (pending_[i].key_id == former_pending)
            {
                tell_former(former_pending, pending_[i].agree_der);
                pending_seq_.erase(former_pending);
                pending_.erase(pending_.begin() + static_cast<std::ptrdiff_t>(i));
                break;
            }
        if (!former_member.empty())
            remove_member(former_member, "student_left", true);
        if (!former_joining.empty())
        {
            tell_former(former_joining, joining_[former_joining].agree_der);
            joining_.erase(former_joining);
        }
        if (rules_.automatic)
        {
            member m;
            m.sign_der = der;
            m.agree_der = r.agree_der;
            m.identity = r.identity;
            m.name = r.name;
            m.seq = e.seq;
            assign_share(m);
            joining_[id] = m;
            return;
        }
        pending_.push_back(r);
        pending_seq_[id] = e.seq;
    }

    bool master_engine::read_inbox()
    {
        bool moved = false;
        /*
            The box of the master, and in the train phase, when a round may open at this step, the room of the relay
            for its cohort, read in one poll where the relay has the route (0.10.0).
        */
        relay_poll_request q;
        q.boxes.push_back(std::make_pair(std::string("master"), after_));
        q.space = phase_ == phase::train && !paused_ && !blocked_ && room_retry_at_ <= now_ &&
            static_cast<long long>(members_.size()) >= settings_.min_students;
        const relay_poll_answer polled = relay_.poll(session_, q);
        if (polled.messages.size() != 1 || polled.more.size() != 1)
            throw relay_unavailable("the relay answered a poll outside its form");
        polled_space_ = polled.space;
        polled_room_ = q.space;
        moved = polled.more[0];
        for (const auto& b : polled.messages[0])
        {
            if (b.first <= after_)
                continue;
            after_ = b.first;
            moved = true;
            // The member whose signature a message carries, once checked: a refusal of it counts against it.
            std::string signed_by, inner;
            try
            {
                inner = open_for_key(b.second, agree_, session_);
                const std::string signer = signer_of(inner);
                const auto m = members_.find(signer);
                if (m == members_.end())
                {
                    // A key the session removed may still have messages on their way, refused as its own.
                    if (removed_.count(signer))
                        throw schema_error("message of a key removed from the session");
                    // A computer that asked to join, or that joins, and leaves before it became a member (0.10.0).
                    if (withdrawn(signer, inner))
                        continue;
                    on_subscription(inner);
                    continue;
                }
                /*
                    The signature of the member verified, what it sent out of form counts against it: a text out of
                    canonical form, a body out of its schema, a message signed for another sender, session or
                    recipient. A version of the protocol or a type this program does not know does not count, as an
                    honest program of another version sends them.
                */
                const std::string text = verified_text(inner, m->second.sign_der);
                signed_by = m->first;
                bool other_version = false;
                envelope e;
                try
                {
                    e = read_signed(text, m->second.sign_der, &other_version);
                }
                catch (...)
                {
                    if (other_version)
                        signed_by.clear();
                    throw;
                }
                if (e.session != session_ || e.to != sign_.key_id())
                    throw schema_error("message for another session or another recipient");
                if (e.seq <= m->second.seq)
                {
                    // A member restored from a checkpoint older than its last sendings sends them again, the
                    // objects of an update stored anew: they go as those of an update the round does not take,
                    // unless the update itself still waits in the inbox (a deposit the relay holds twice).
                    bool waiting = false;
                    for (const auto& item : inbox_)
                        waiting = waiting || (item.first == m->first && item.second.seq == e.seq);
                    if (!waiting)
                        discard(m->first, e);
                    // A replay counts against no one: the relay, which holds the sealed messages of a member, could
                    // replay them, and a member restored from an older checkpoint sends some again.
                    signed_by.clear();
                    throw schema_error("message replayed or out of order");
                }
                m->second.seq = e.seq;
                m->second.heard_at = now_;
                if (e.type == "update" || e.type == "evaluation" || e.type == "secure_boxes" ||
                        e.type == "secure_input" || e.type == "secure_reveal")
                    inbox_.push_back(std::make_pair(m->first, e));
                else if (e.type == "unsubscribe")
                {
                    // An update of this member that waits to be read goes first, or a message of its round of
                    // secure aggregation: the member leaves after it.
                    bool update_waiting = false;
                    for (const auto& item : inbox_)
                        update_waiting = update_waiting || (item.first == m->first && (item.second.type == "update" ||
                            item.second.type.compare(0, 7, "secure_") == 0));
                    if (update_waiting)
                        inbox_.push_back(std::make_pair(m->first, e));
                    else
                        member_left(m->first, e);
                }
                else if (e.type == "resync")
                    resync(m->first);
                else if (e.type == "report")
                    read_report(m->first, m->second, e.body);
                else if (e.type != "subscribe")
                    throw schema_error("unexpected " + e.type);
            }
            catch (const std::exception& ex)
            {
                refuse(ex.what());
                if (phase_ == phase::updates || phase_ == phase::evaluations)
                    ++history_.back().refused;
                if (!signed_by.empty())
                    count_fault(signed_by, sha256(inner));
            }
        }
        return moved;
    }

    void master_engine::count_fault(const std::string& key_id, const std::string& digest)
    {
        if (!members_.count(key_id) || leaving_.count(key_id))
            return;
        fault_hour& f = faults_[key_id];
        if (f.texts.empty() || now_ - f.start >= 3600)
        {
            f.start = now_;
            f.texts.clear();
        }
        // A text counts once in its hour: the relay, which holds the sealed messages of a member, could bring it again.
        if (!f.texts.insert(digest).second || f.texts.size() <= static_cast<size_t>(max_member_faults))
            return;
        refuse("member " + key_id + " excluded: more than " + std::to_string(max_member_faults) +
            " messages refused within an hour");
        // Excluded first: a failure keeps the count, and the next refusal excludes it again.
        exclude(key_id, "excluded");
        faults_.erase(key_id);
    }

    bool master_engine::all_heard() const
    {
        // A phase waits for the members it expects that are still there: the cohort of the round, then
        // those whose update it took. A round whose members all left waits for no one.
        for (const std::string& id : expected_)
            if (members_.count(id) && !heard_.count(id))
                return false;
        return true;
    }

    void master_engine::end_closed(const std::string& reason)
    {
        if (phase_ == phase::done)
            return;
        end_reason_ = reason;
        phase_ = phase::done;
        outbox_.clear();
    }

    void master_engine::dissolve(const std::string& reason)
    {
        if (phase_ == phase::done)
            return;
        json body = json::object();
        body["reason"] = reason;
        publish("dissolve", body);
        turn_away_waiting(reason);
        end_reason_ = reason;
        phase_ = phase::done;
        flush_quietly();
    }

    bool master_engine::step(long long now)
    {
        keep_last_refusals(refusals_);
        now = clock_now(now);
        now_ = now;
        if (started_ == 0)
            started_ = now;
        // What earlier steps decided leaves first, and a relay still failing stops this step here;
        // what this step decides leaves at its end, or at a later step. A relay that refuses for lack of
        // room stops no reading: the master still takes the updates, drops what it refuses and
        // acknowledges what it read, which give room back, and starts no round until room comes back.
        blocked_ = false;
        polled_room_ = false;
        try
        {
            flush();
        }
        catch (const unavailable& e)
        {
            if (e.transient() || !e.full())
                throw;
            blocked_ = true;
        }
        const bool moved = advance(now);
        acknowledge_read();
        flush_quietly();
        return moved;
    }

    bool master_engine::advance(long long now)
    {
        if (lease_at_ == 0)
            lease_at_ = now;
        // A day without a message to all renews the lease of the members: the rounds renew it otherwise (0.10.0).
        if (phase_ != phase::done && now - std::max(lease_at_, published_at_) >= lease_seconds)
        {
            json body = json::object();
            body["until"] = now + lease_days * 86400;
            publish("lease", body);
            lease_at_ = now;
        }
        // The quorum, once a round ran.
        if (phase_ != phase::done && static_cast<long long>(members_.size()) < settings_.min_students &&
            !history_.empty())
        {
            if (below_quorum_since_ == 0)
                below_quorum_since_ = now;
        }
        else
        {
            below_quorum_since_ = 0;
        }
        switch (phase_)
        {
            case phase::train:
            {
                const bool moved = read_inbox();
                // What members sent for a round already decided; a member that left after it goes.
                for (const auto& item : inbox_)
                    if (item.second.type == "unsubscribe")
                        member_left(item.first, item.second);
                    else
                        discard(item.first, item.second);
                inbox_.clear();
                // A member silent for the lease of the master is removed; a member that joins is heard.
                std::vector<std::string> silent;
                for (const auto& m : members_)
                    if (now - m.second.heard_at > master_lease_days * 86400)
                        silent.push_back(m.first);
                for (const std::string& id : silent)
                    remove_member(id, "inactive", true);
                // The members asked to leave whose update did not come with their round go before the next one.
                release_leaving();
                join_members();
                // A session its administrator paused opens no round and ends on none of its conditions; its
                // members keep their place, and the conditions apply again from its resumption.
                if (paused_)
                {
                    tell_idle("paused", now);
                    return moved;
                }
                // The conditions that end the session.
                const std::string why = stop_reason(now);
                if (!why.empty())
                {
                    end_session(why);
                    return true;
                }
                if (static_cast<long long>(members_.size()) < settings_.min_students || blocked_)
                {
                    if (!blocked_)
                        tell_idle("quorum", now);
                    return moved;
                }
                // A relay that left no room for a round is asked again at the pause it gave (0.10.0).
                if (room_retry_at_ > now)
                {
                    tell_idle("room", now);
                    return moved;
                }
                // A relay without room for the smallest round starts none: the room comes back as the
                // retention and the members free it. The size of the largest update of the last round
                // sizes the next cohort, within what the codec of the session gives.
                if (update_bytes_round_ > 0)
                    update_bytes_ = std::min(update_bytes_round_, expected_update_bytes(layout_, settings_, true));
                update_bytes_round_ = 0;
                if (!choose_cohort())
                {
                    if (!waiting_room_)
                        refuse("the relay leaves no room for the updates of a round: the round waits");
                    waiting_room_ = true;
                    room_retry_at_ = room_wait_ > 0 ? now + room_wait_ : 0;
                    tell_idle("room", now);
                    return moved;
                }
                waiting_room_ = false;
                room_retry_at_ = 0;
                floors_.push_back(std::make_pair(round_, last_position_));
                if (last_taken_at_ == 0)
                    last_taken_at_ = now;
                heard_.clear();
                before_.clear();
                rises_.clear();
                consolidator_.clear_contributions();
                taken_.clear();
                taken_members_.clear();
                history_.push_back(round_record());
                history_.back().round = round_;
                announce_round(now);
                phase_ = phase::updates;
                return true;
            }
            case phase::updates:
                return take_updates(now);
            case phase::evaluations:
                return take_evaluations(now);
            case phase::done:
            {
                const bool moved = read_inbox();
                for (const auto& item : inbox_)
                    if (item.second.type == "unsubscribe")
                        member_left(item.first, item.second);
                    else
                        discard(item.first, item.second);
                inbox_.clear();
                return moved;
            }
        }
        return false;
    }

    void master_engine::announce_round(long long now)
    {
        // A round ends the wait an idle message told: the round gives its pace.
        idle_told_.clear();
        idle_since_ = 0;
        // The command to train, to the cohort drawn, until the deadline.
        json body = json::object();
        body["round"] = round_;
        body["digest"] = digest_hex(state_);
        body["inner_steps"] = settings_.inner_steps;
        deadline_ = now + settings_.round_seconds;
        body["deadline"] = deadline_;
        if (!cohort_all_)
        {
            json cohort = json::object();
            cohort["seed"] = cohort_seed_;
            cohort["below"] = cohort_below_;
            body["cohort"] = cohort;
        }
        body["poll"] = poll_seconds();
        /*
            The factor of the adapters this round trains, when the session aggregates them exactly, or the fragment it
            synchronizes, in a session by fragments (0.16.0), with the norm of that part when the norm follows the
            updates.
        */
        if (!settings_.block_groups.empty())
            body["group"] = round_group();
        else if (part_count() > 1)
            body["fragment"] = round_part();
        if (part_count() > 1 && settings_.clip_quantile > 0)
        {
            if (group_clip_norms_.size() != static_cast<size_t>(part_count()))
                group_clip_norms_.assign(static_cast<size_t>(part_count()), settings_.clip_norm);
            settings_.clip_norm = group_clip_norms_[static_cast<size_t>(round_part())];
        }
        // The norm of this round, which the students clip their updates to; it moves with the rounds.
        if (settings_.clip_quantile > 0)
            body["clip_norm"] = settings_.clip_norm;
        if (settings_.secure_aggregation)
            open_secure(body);
        publish("round", body);
        expected_ = selected_;
        for (const std::string& id : resyncing_)
            expected_.erase(id);
        /*
            A member admitted at this boundary reads its acceptance and the state before it trains (0.10.0): the
            round waits for it only when it waits for no other member, its update taken if it comes in time.
        */
        size_t others = 0;
        for (const std::string& id : expected_)
            others += admitted_.count(id) ? 0 : 1;
        if (others > 0)
            for (const std::string& id : admitted_)
                expected_.erase(id);
        admitted_.clear();
        sent_.clear();
    }

    void master_engine::end_session(const std::string& reason)
    {
        json body = json::object();
        body["reason"] = reason;
        publish("close", body);
        turn_away_waiting(reason);
        end_reason_ = reason;
        phase_ = phase::done;
    }

    void master_engine::turn_away_waiting(const std::string& reason)
    {
        // A key that holds no content key reads only its own box: the end of the session reaches it there.
        const auto tell = [&](const std::string& id, const std::string& agree_der) {
            json body = json::object();
            body["student"] = id;
            body["reason"] = reason;
            send_exclusion(id, agree_der, body);
            outbox_.leave(id);
            remember_removed(id);
        };
        for (const subscription_request& q : pending_)
            tell(q.key_id, q.agree_der);
        for (const auto& j : joining_)
            tell(j.first, j.second.agree_der);
        pending_.clear();
        pending_seq_.clear();
        joining_.clear();
    }

    void master_engine::release_leaving()
    {
        while (!leaving_.empty())
        {
            const std::string id = leaving_.begin()->first, reason = leaving_.begin()->second;
            remove_member(id, reason, false);
            leaving_.erase(id);
        }
    }

    void master_engine::pause()
    {
        if (paused_)
            return;
        paused_ = true;
        paused_since_ = now_;
    }

    void master_engine::resume()
    {
        if (!paused_)
            return;
        /*
            The days of the pause count in no condition that measures how long the session went without
            rounds: the last update taken moves by the length of the pause, and a quorum lost during the
            pause counts from now.
        */
        const long long length = std::max<long long>(0, now_ - paused_since_);
        if (last_taken_at_ > 0)
            last_taken_at_ += length;
        if (below_quorum_since_ > paused_since_)
            below_quorum_since_ = now_;
        else if (below_quorum_since_ > 0)
            below_quorum_since_ += length;
        paused_ = false;
        paused_since_ = 0;
    }

    void master_engine::resync(const std::string& id)
    {
        // A member that no longer holds the state of the session receives it again at the next round
        // boundary, or at the next extension of a round no update reached, with the key of the epoch,
        // twice a day at most (it asks once a day at most); it takes no part in the round in progress
        // meanwhile. A member that asks a fourth time without an update taken in between cannot follow
        // the session: it is excluded, which a signature of the master decides.
        member& m = members_[id];
        if (resyncing_.count(id) || (m.resynced_at > 0 && now_ - m.resynced_at < lease_seconds / 2))
            return;
        if (m.resyncs >= max_resyncs)
        {
            remove_member(id, "out_of_sync", true);
            return;
        }
        resyncing_.insert(id);
        expected_.erase(id);
    }

    void master_engine::open_secure(json& body)
    {
        namespace sa = secure_aggregation;
        // A new attempt of the round: what an earlier one kept goes, and every secret derives from its seed.
        end_secure();
        secure_attempt_ = random_bytes(16);
        /*
            The members of the cohort by rank, 255 at most: those the cohort draws first, or, when it takes them
            all, those the seed of the attempt ranks first, so that no member is left out round after round. A
            member that waits for the state of the session takes part in no round, and of two members that hold
            one key of agreement the first alone takes part, since the masks of their pairs would cancel.
        */
        std::vector<std::pair<long long, std::string>> drawn;
        for (const std::string& id : selected_)
            if (members_.count(id) && !resyncing_.count(id))
                drawn.push_back(std::make_pair(cohort_rank(cohort_all_ ? to_hex(secure_attempt_) : cohort_seed_, id),
                    id));
        std::sort(drawn.begin(), drawn.end());
        secure_roster_.clear();
        secure_rank_.clear();
        std::set<std::string> keys;
        json members = json::array();
        for (const auto& d : drawn)
        {
            if (secure_roster_.size() == sa::max_members)
                break;
            const std::string& agree = members_[d.second].agree_der;
            if (!keys.insert(agree).second)
                continue;
            secure_rank_[d.second] = secure_roster_.size();
            secure_roster_.push_back(d.second);
            json m = json::object();
            m["id"] = d.second;
            m["agree"] = base64_encode(agree);
            members.push_back(m);
        }
        json roster = json::object();
        roster["members"] = members;
        // The roster of the round before is of use to no one: a member that reads its round late leaves it.
        if (!secure_roster_object_.empty())
            outbox_.drop_object(secure_roster_object_);
        json manifest;
        post_object("roster", roster.dump(), manifest, &secure_roster_object_);
        const std::vector<bool> trained = round_blocks();
        const sa::coordinates c = sa::coordinates_for(layout_.size(), settings_.uplink.keep_fraction, secure_attempt_);
        secure_stride_ = c.stride;
        secure_coordinates_ = secure_coordinates(layout_, trained, c.stride, c.offset);
        const size_t members_count = std::max(sa::min_members, secure_roster_.size());
        secure_bound_ = secure_bound(settings_.clip_norm, sa::threshold_for(sa::degree_for(members_count)),
            settings_.secure_noise_limit);
        secure_ = secure_roster_.size() >= sa::min_members ? sa::master_round(secure_roster_.size(),
            secure_coordinates_.size(), session_, round_, secure_attempt_) : sa::master_round();
        secure_open_ = true;
        secure_stage_ = 0;
        secure_deadline_ = deadline_;
        if (secure_.active())
            for (size_t r = 0; r < secure_roster_.size(); ++r)
                secure_waiting_.insert(r);
        json secure = json::object();
        secure["roster"] = manifest;
        secure["seed"] = to_hex(secure_attempt_);
        secure["stride"] = static_cast<long long>(c.stride);
        secure["offset"] = static_cast<long long>(c.offset);
        secure["bound"] = secure_bound_;
        body["secure"] = secure;
    }

    std::string master_engine::read_masked(const object_manifest& m, const std::string& key)
    {
        std::string plain = open_object(m, fetch_chunks(relay_, session_, m), key);
        if (plain.size() != 4 * secure_coordinates_.size())
            throw schema_error("a masked input of another dimension than its round");
        return plain;
    }

    void master_engine::end_secure()
    {
        for (const auto& i : secure_inputs_)
            outbox_.drop_object(i.second.manifest.object_id);
        secure_inputs_.clear();
        secure_noise_.clear();
        secure_waiting_.clear();
        secure_boxed_.clear();
        secure_reported_ = 0;
        secure_ = secure_aggregation::master_round();
    }

    void master_engine::report_secure()
    {
        // What the members of the round did against the protocol, each told once among the refusals, a conflict
        // naming both members.
        const auto& faults = secure_.faults();
        const auto name = [this](size_t rank) {
            return rank < secure_roster_.size() ? secure_roster_[rank] : std::to_string(rank);
        };
        for (; secure_reported_ < faults.size(); ++secure_reported_)
        {
            const secure_aggregation::fault& f = faults[secure_reported_];
            refuse("member " + name(f.rank) + (f.other < secure_roster_.size() ? " (the other member " +
                name(f.other) + ")" : std::string()) + ": " + f.what);
            // A fault imputed to its author counts against its contribution; a conflict of two members, where
            // nothing tells which of them failed, names neither (D31).
            if (!f.conflict && f.rank < secure_roster_.size())
                note_refusal(secure_roster_[f.rank]);
        }
    }

    long long master_engine::round_group() const
    {
        if (settings_.block_groups.empty())
            return 0;
        long long accepted = 0;
        for (const round_record& r : history_)
            if (r.accepted && r.round != round_)
                ++accepted;
        return accepted % settings_.group_count();
    }

    long long master_engine::round_part() const
    {
        if (!settings_.block_groups.empty())
            return round_group();
        return settings_.round_fragment(layout_, round_);
    }

    long long master_engine::part_count() const
    {
        if (!settings_.block_groups.empty())
            return settings_.group_count();
        return std::max<long long>(1, static_cast<long long>(settings_.fragments_of(layout_).count()));
    }

    std::vector<bool> master_engine::fragment_selection() const
    {
        if (!settings_.block_groups.empty() || part_count() <= 1)
            return std::vector<bool>();
        return round_blocks();
    }

    std::vector<bool> master_engine::round_blocks() const
    {
        if (!settings_.block_groups.empty())
            return settings_.trained_blocks(round_group(), layout_.blocks().size());
        return settings_.fragment_blocks(layout_, round_);
    }

    void master_engine::reject_round(const std::string& why)
    {
        refuse(why);
        // A round rejected for what one of its members did is a round that drew them all (D31): a member whose
        // faults sink every round falls under the bound as surely as one whose updates are refused.
        if (settings_.secure_aggregation && !secure_roster_.empty())
            score_round();
        end_secure();
        decide(false, 0, std::vector<float>(), json());
    }

    bool master_engine::take_secure(long long now)
    {
        namespace sa = secure_aggregation;
        // A master started again in the middle of the round lost its roster and its stages: the round goes, the
        // next one comes.
        if (!secure_open_)
        {
            reject_round("the secure aggregation of the round stopped with the master");
            return true;
        }
        bool moved = read_inbox();
        std::vector<std::pair<std::string, envelope>> items;
        items.swap(inbox_);
        for (size_t k = 0; k < items.size(); ++k)
        {
            const std::string& id = items[k].first;
            const envelope& e = items[k].second;
            moved = true;
            try
            {
                if (!members_.count(id))
                {
                    discard(id, e);
                    continue;
                }
                if (e.type == "evaluation")
                    continue;
                if (e.type == "unsubscribe")
                {
                    member_left(id, e);
                    continue;
                }
                const auto at = secure_rank_.find(id);
                if (e.body["round"].as_int() != round_ || at == secure_rank_.end() || !secure_.active() ||
                        e.body["attempt"].as_string() != to_hex(secure_attempt_))
                    throw schema_error("a message of secure aggregation of another round or attempt, or of a member "
                        "outside its roster");
                const size_t rank = at->second;
                if (e.type == "secure_boxes")
                {
                    if (secure_stage_ != 0 || !secure_.take_boxes(rank, ranked_secrets(e.body["boxes"], "to", "box"),
                            base64_decode(e.body["commit"].as_string()), ranked_secrets(e.body["pairs"], "with",
                            "commit")))
                        throw schema_error("boxes of shares refused: late, repeated, or not one per neighbour");
                    secure_waiting_.erase(rank);
                    secure_boxed_.insert(rank);
                }
                else if (e.type == "secure_input")
                {
                    if (secure_stage_ != 1 || e.body["digest"].as_string() != digest_hex(state_))
                        throw schema_error("a masked input late, or of another state");
                    // A noise beyond the limit of the session would widen the check of the sum for every member.
                    if (e.body["noise"].as_double() > settings_.secure_noise_limit)
                        throw schema_error("a masked input declaring a noise beyond the limit of the session");
                    const object_manifest m = object_manifest::from_json(e.body["input"],
                        static_cast<long long>(4 * secure_coordinates_.size() + 4096), "input");
                    if (own_object(m.object_id))
                        throw schema_error("an input that names an object of the master");
                    std::string key;
                    if (!unwrap_with(agree_, base64_decode(m.wrapped_key), "object\n" + session_ + "\n" + m.object_id,
                            key))
                        throw schema_error("object whose key this master cannot open");
                    const std::string plain = read_masked(m, key);
                    if (!secure_.take_input(rank, values_of(plain), ranks_of(e.body["complaints"])))
                        throw schema_error("a masked input refused: repeated, from outside u2, or with complaints on "
                            "members that are no neighbours of it in u2");
                    // Kept on the relay until the round ends, with the digest of what was read: an input left out
                    // of the sum is read again, and has to be the same; the checkpoint names it, so that a master
                    // started again drops it.
                    secure_inputs_[rank] = kept_input{m, key, sha256(plain)};
                    secure_noise_[rank] = e.body["noise"].as_double();
                    saved_ = false;
                    secure_waiting_.erase(rank);
                    // A member whose masked input came sent its update: what leaves it out of the sum afterwards
                    // may be owed to another member, and its own faults count against its validity (D31).
                    sent_.insert(id);
                    update_bytes_round_ = std::max(update_bytes_round_, m.size + 64 *
                        static_cast<long long>(m.chunks.size()) + 2048);
                }
                else if (e.type == "secure_reveal")
                {
                    const auto keys = ranked_secrets(e.body["keys"], "of", "key");
                    const auto seeds = ranked_secrets(e.body["seeds"], "with", "seed");
                    if (secure_stage_ != 2 || !secure_.take_reveal(rank, keys, seeds))
                        throw schema_error("an answer of a survivor refused: late, repeated, or not the one asked");
                    secure_waiting_.erase(rank);
                }
                else
                    throw schema_error("unexpected " + e.type + " in a session of secure aggregation");
            }
            catch (const unavailable& ex)
            {
                if (!ex.transient())
                {
                    refuse(ex.what());
                    ++history_.back().refused;
                    discard(id, e);
                    continue;
                }
                inbox_.insert(inbox_.begin(), items.begin() + static_cast<std::ptrdiff_t>(k), items.end());
                throw;
            }
            catch (const std::exception& ex)
            {
                refuse(ex.what());
                ++history_.back().refused;
                discard(id, e);
            }
        }
        // A stage waits for the members it expects that are still there (remove_member()), until its deadline;
        // a roster of fewer than three members waits for the deadline of the round, which draws it again.
        if ((!secure_waiting_.empty() || !secure_.active()) && now < secure_deadline_)
            return moved;
        if (!secure_.active())
            return close_round(now, moved);
        if (secure_stage_ == 0)
        {
            // The boxes are in: none tells of a round its members were away from, which waits on as any other.
            const std::vector<size_t> u2 = secure_.close_boxes();
            report_secure();
            /*
                A member whose boxes came, left out of the round for lack of neighbours whose boxes came, had no
                input to send: it counts as sending (D31). One left out by a conflict counts as absent, so that a
                member cannot spare its input by breaking its pairs.
            */
            std::set<size_t> conflicted;
            for (const secure_aggregation::fault& f : secure_.faults())
                if (f.conflict)
                    conflicted.insert(f.rank);
            for (size_t r : secure_boxed_)
                if (!std::binary_search(u2.begin(), u2.end(), r) && !conflicted.count(r) &&
                        r < secure_roster_.size())
                    sent_.insert(secure_roster_[r]);
            if (u2.empty())
                return close_round(now, moved);
            for (size_t r : u2)
            {
                const auto m = members_.find(secure_roster_[r]);
                if (m == members_.end())
                    continue;
                json body = json::object();
                body["round"] = round_;
                body["attempt"] = to_hex(secure_attempt_);
                body["members"] = ranks_json(u2);
                body["boxes"] = ranked_json(secure_.routed_to(r), "from", "box");
                send_to(m->first, m->second.agree_der, "secure_inbox", body);
                secure_waiting_.insert(r);
            }
            secure_stage_ = 1;
        }
        else if (secure_stage_ == 1)
        {
            // Each complaint leaves one of its two members out, then each survivor keeps a threshold of surviving
            // neighbours; the inputs of those left out go out of the sum, read again from the relay, a read the
            // relay fails being taken again at the next step.
            std::vector<size_t> survivors, dropped, removed;
            secure_.close_inputs(survivors, dropped, removed);
            report_secure();
            if (survivors.empty())
            {
                reject_round("too few masked inputs came, or too few of their members can reveal what a sum needs");
                return true;
            }
            for (size_t r : removed)
            {
                // A read the relay fails for a while comes back at the next step; an input gone or changed since
                // the master read it stops the round, which names its member.
                const auto i = secure_inputs_.find(r);
                std::string plain;
                try
                {
                    if (i != secure_inputs_.end())
                        plain = read_masked(i->second.manifest, i->second.key);
                }
                catch (const unavailable& ex)
                {
                    if (ex.transient())
                        throw;
                }
                catch (const std::exception&)
                {
                }
                if (i == secure_inputs_.end() || plain.empty() || sha256(plain) != i->second.digest ||
                        !secure_.subtract_input(r, values_of(plain)))
                {
                    // A member that left the session took its objects with it; any other is named for its input,
                    // which counts as no update and as a fault of its own (D31).
                    const std::string& id = secure_roster_[r];
                    if (members_.count(id))
                    {
                        sent_.erase(id);
                        note_refusal(id);
                    }
                    reject_round(members_.count(id) ? "the input of member " + id + ", left out of the sum, is gone "
                        "or changed since it was read" : "the input of member " + id + ", left out of the sum, went "
                        "with the member when it left the session");
                    return true;
                }
            }
            json body = json::object();
            body["round"] = round_;
            body["attempt"] = to_hex(secure_attempt_);
            body["survivors"] = ranks_json(survivors);
            body["dropped"] = ranks_json(dropped);
            publish("secure_unmask", body);
            secure_stage_ = 2;
            for (size_t r : survivors)
                if (members_.count(secure_roster_[r]))
                    secure_waiting_.insert(r);
        }
        else
        {
            std::vector<uint32_t> sum;
            const bool unmasked = secure_.unmask(sum);
            report_secure();
            if (!unmasked)
            {
                // The survivors whose answers did not come by the deadline are named: one of them sinks the sum, and
                // counts as absent from the round (D31).
                for (size_t r : secure_.silent())
                {
                    refuse("member " + secure_roster_[r] + ": no answer of a survivor before the deadline");
                    sent_.erase(secure_roster_[r]);
                }
                reject_round("the sum of the round cannot be unmasked: a survivor did not answer, or what one "
                    "revealed does not match its commitment");
                return true;
            }
            std::vector<size_t> survivors, dropped, removed;
            secure_.close_inputs(survivors, dropped, removed);
            const std::vector<double> read = sa::decode_sum(sum, secure_bound_, secure_roster_.size());
            /*
                A sum beyond what its survivors can send is refused rather than consolidated: each clipped update
                holds the clipping norm at most, and the noise each survivor declared, of multiplier z spread over
                the threshold t, puts the norm of the noise of the sum within six standard deviations above
                sqrt(m) times the clipping norm times the square root of the sum of z^2 / t, over the m values;
                the rounding adds one unit of the scale per value of each survivor at most.
            */
            double square = 0, noise = 0;
            for (double v : read)
                square += v * v;
            for (size_t r : survivors)
            {
                const auto z = secure_noise_.find(r);
                noise += z == secure_noise_.end() ? 0.0 : z->second * z->second;
            }
            const double values = static_cast<double>(read.size());
            const double count = static_cast<double>(survivors.size());
            const double sigma = settings_.clip_norm * std::sqrt(noise / static_cast<double>(secure_.threshold()));
            const double unit = 1.0 / sa::scale_for(secure_bound_, secure_roster_.size());
            const double limit = count * settings_.clip_norm + sigma * (std::sqrt(values) + 6.0) +
                count * std::sqrt(values) * unit;
            // Each value alike: a spike in a few of them, which the norm would let through, is refused too.
            double largest = 0;
            for (double v : read)
                largest = std::max(largest, std::abs(v));
            if (!(std::sqrt(square) <= limit) || !(largest <= count * settings_.clip_norm + 8.0 * sigma +
                    count * unit))
            {
                reject_round("a sum beyond what its survivors can send, which one of them made out of its bounds");
                return true;
            }
            for (size_t r : survivors)
            {
                heard_[secure_roster_[r]] = true;
                if (members_.count(secure_roster_[r]))
                {
                    contributed(secure_roster_[r]);
                    member& m = members_[secure_roster_[r]];
                    m.resyncs = 0;
                    ++m.taken;
                    m.validity = moving(m.validity, 1.0);
                }
            }
            // The mean of the survivors, every one weighed alike, is the one update the consolidator takes.
            std::vector<float> mean(layout_.size(), 0.0f);
            for (size_t k = 0; k < secure_coordinates_.size(); ++k)
                mean[secure_coordinates_[k]] = static_cast<float>(read[k] / count);
            dlib::delta_codec_options exact;
            exact.bits = 32;
            exact.keep_fraction = std::min(1.0, 2.0 / static_cast<double>(secure_stride_));
            dlib::delta_encoder encoder(exact);
            dlib::compressed_delta packed;
            encoder.encode(layout_, mean, packed);
            consolidator_.add(packed, 1.0, dlib::curvature_summary(), round_);
            {
                std::ostringstream taken;
                dlib::serialize(serialized(packed), taken);
                dlib::serialize(std::string(), taken);
                taken_.push_back(std::make_pair(round_, taken.str()));
                // A sum, of no member by itself.
                taken_members_.push_back(std::string());
            }
            end_secure();
            return close_round(now, true);
        }
        secure_deadline_ = now + settings_.secure_stage_seconds;
        return true;
    }

    bool master_engine::take_updates(long long now)
    {
        if (settings_.secure_aggregation)
            return take_secure(now);
        bool moved = read_inbox();
        std::vector<std::pair<std::string, envelope>> items;
        items.swap(inbox_);
        for (size_t k = 0; k < items.size(); ++k)
        {
            const std::string& id = items[k].first;
            const envelope& e = items[k].second;
            moved = true;
            // An update of the round from its cohort, whose refusal tells of its member (D31): a late one or a
            // second one tells nothing.
            bool current = false;
            try
            {
                if (!members_.count(id))
                {
                    discard(id, e);
                    continue;   // left since
                }
                if (e.type == "evaluation")
                    continue;   // of an earlier round
                if (e.type == "unsubscribe")
                {
                    member_left(id, e);
                    continue;   // after its update, read before
                }
                if (e.type != "update")
                    throw schema_error("unexpected " + e.type);
                if (e.body["round"].as_int() != round_ || e.body["digest"].as_string() != digest_hex(state_))
                    throw schema_error("update of another round or another state");
                if (heard_.count(id))
                    throw schema_error("second update of the round");
                if (!selected_.count(id))
                    throw schema_error("update of a member outside the cohort of the round");
                current = true;
                sent_.insert(id);
                const auto started = std::chrono::steady_clock::now();
                // An update is read within the size the codec of the session gives, before any chunk.
                const object_manifest dm = object_manifest::from_json(e.body["delta"],
                    expected_delta_bytes(layout_, settings_.uplink), "delta");
                // An object of the master, whose key a member holds, is no update of that member.
                if (own_object(dm.object_id))
                    throw schema_error("an update that names an object of the master");
                std::string key;
                if (!unwrap_with(agree_, base64_decode(dm.wrapped_key),
                        "object\n" + session_ + "\n" + dm.object_id, key))
                    throw schema_error("object whose key this master cannot open");
                dlib::compressed_delta packed;
                const std::string delta_plain = open_object(dm, fetch_chunks(relay_, session_, dm), key);
                read_serialized(delta_plain, packed);
                if (packed.dimension() != layout_.size())
                    throw schema_error("update of another dimension");
                /*
                    An exact aggregation takes the factor of its round alone, a session by fragments the fragment of
                    its round (0.16.0): values of the other parts are refused.
                */
                if (part_count() > 1)
                {
                    const std::vector<bool> trained = round_blocks();
                    std::vector<float> values;
                    dlib::decode_delta(packed, values);
                    for (size_t b = 0; b < trained.size(); ++b)
                    {
                        const dlib::parameter_block& block = layout_.blocks()[b];
                        for (size_t i = block.offset; !trained[b] && i < block.offset + block.size; ++i)
                            if (values[i] != 0)
                                throw schema_error(settings_.fragments > 1 ? "an update that moves a fragment its "
                                    "round does not synchronize" : "an update that moves the factor its round does "
                                    "not train");
                    }
                }
                dlib::curvature_summary curvature;
                std::string curvature_plain;
                if (e.body.contains("curvature"))
                {
                    const object_manifest cm = object_manifest::from_json(e.body["curvature"],
                        curvature_bound(layout_), "curvature");
                    if (own_object(cm.object_id))
                        throw schema_error("an update that names an object of the master");
                    std::string ckey;
                    if (!unwrap_with(agree_, base64_decode(cm.wrapped_key), "object\n" + session_ + "\n" + cm.object_id,
                            ckey))
                        throw schema_error("object whose key this master cannot open");
                    curvature_plain = open_object(cm, fetch_chunks(relay_, session_, cm), ckey);
                    read_serialized(curvature_plain, curvature);
                    if (!curvature.matches(layout_))
                        throw schema_error("curvature of another layout");
                    outbox_.drop_object(cm.object_id);
                }
                // Both objects are read: a failure of the relay before this point reads the update again.
                outbox_.drop_object(dm.object_id);
                // Every student weighs alike, whatever it declares.
                consolidator_.add(packed, 1.0, curvature, round_);
                // The consolidator saves no contribution: the checkpoint keeps what it took.
                {
                    std::ostringstream taken;
                    dlib::serialize(delta_plain, taken);
                    dlib::serialize(curvature_plain, taken);
                    taken_.push_back(std::make_pair(round_, taken.str()));
                    taken_members_.push_back(id);
                }
                /*
                    What the student said of its update against the norm, which moves the norm.  A
                    session that does not move it reads nothing: the answer of a student of another
                    version then changes nothing here.
                */
                if (settings_.clip_quantile > 0 && e.body.contains("under"))
                    under_.push_back(e.body["under"].as_double());
                heard_[id] = true;
                contributed(id);
                members_[id].resyncs = 0;
                ++members_[id].taken;
                members_[id].validity = moving(members_[id].validity, 1.0);
                // The pace of this master and the size of the updates, which size the next cohorts.
                const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
                fold_seconds_ = fold_seconds_ > 0 ? 0.8 * fold_seconds_ + 0.2 * took : took;
                long long stored = dm.size + 64 * static_cast<long long>(dm.chunks.size()) + 2048;
                if (e.body.contains("curvature"))
                    stored += e.body["curvature"]["size"].as_int(0) + 64;
                update_bytes_round_ = std::max(update_bytes_round_, stored);
                // A student on the documents of its computer sends no loss; one that is not finite arrives
                // as 1e30.
                if (e.body.contains("loss"))
                {
                    const double loss = e.body["loss"].as_double();
                    before_.push_back(std::isfinite(loss) ? loss : 1e30);
                    // Against the lowest this member measured before, which no other member's data
                    // changes.
                    if (loss < 1e29)
                    {
                        const auto lowest = lowest_loss_.find(id);
                        if (lowest != lowest_loss_.end() && lowest->second > 0)
                            rises_.push_back(loss / lowest->second);
                        if (lowest == lowest_loss_.end() || loss < lowest->second)
                            lowest_loss_[id] = loss;
                    }
                }
                // A member asked to leave with its update goes once the update is taken.
                const auto leaving = leaving_.find(id);
                if (leaving != leaving_.end())
                {
                    const std::string why = leaving->second;
                    remove_member(id, why, false);
                }
            }
            catch (const unavailable& ex)
            {
                // The relay failed for a while: this update and the next ones are read again later.
                if (!ex.transient())
                {
                    refuse(ex.what());
                    ++history_.back().refused;
                    discard(id, e);
                    continue;
                }
                inbox_.insert(inbox_.begin(), items.begin() + static_cast<std::ptrdiff_t>(k), items.end());
                throw;
            }
            catch (const std::exception& ex)
            {
                refuse(ex.what());
                ++history_.back().refused;
                if (current)
                    note_refusal(id);
                discard(id, e);
            }
        }
        if (!all_heard() && now < deadline_)
            return moved;
        return close_round(now, moved);
    }

    bool master_engine::close_round(long long now, bool moved)
    {
        // A round whose expected members all left before any update waits for its deadline as well, unless members
        // wait to join or for the state, whom its extension takes at once: a round no member can take, drawn again
        // at each step, would announce itself without end.
        if (heard_.empty() && now < deadline_ && joining_.empty() && resyncing_.empty())
            return moved;
        if (heard_.empty())
        {
            // No update reached the round by its deadline: the members of its cohort are away, or busy. The
            // round waits on, its deadline moved and its cohort drawn again among all the members, so that
            // a day when the members are busy spends no round; the conditions that end the session apply.
            // The members waiting to join, or for the state again, are taken here as at a round boundary:
            // a cohort gone silent, such as a computer whose checkpoint was lost and which subscribes again,
            // would otherwise hold them out of the session until one of its stop conditions ends it.
            const std::string why = stop_reason(now);
            if (!why.empty())
            {
                end_session(why);
                return true;
            }
            // A member asked to leave whose update did not come goes before the cohort is drawn again.
            release_leaving();
            join_members();
            // The cohort is drawn within the room of the relay, or else within its other bounds and the size of the
            // cohort the round published, min_students at least. With fewer members than min_students for any
            // draw, the round keeps the cohort it published: the members it names, those admitted meanwhile
            // included, are the ones whose updates the round takes. A relay that fails meanwhile leaves the
            // extension due at the next step, so that the members admitted wait for no deadline.
            try
            {
                if (!choose_cohort(false) && !choose_cohort(true, std::max<size_t>(
                        static_cast<size_t>(settings_.min_students), selected_.size())))
                {
                    selected_.clear();
                    for (const auto& m : members_)
                        if (cohort_all_ || cohort_rank(cohort_seed_, m.first) < cohort_below_)
                            selected_.insert(m.first);
                }
            }
            catch (...)
            {
                deadline_ = std::min(deadline_, now);
                throw;
            }
            ++history_.back().extensions;
            announce_round(now);
            return true;
        }

        round_record& rec = history_.back();
        rec.updates = heard_.size();
        score_round();
        /*
            The clipping norm of the next round: the students that stayed under it, against the quantile
            the session targets, move it by a step of its own size.  The median of their answers decides,
            and a round that heard fewer than least_under_reports of them moves nothing, so that no
            student carries the norm on its own.  One round moves it by a factor of exp(clip_step) at
            most, and the norm is held between a hundredth and a hundred times the one the session
            opened with.
        */
        if (settings_.clip_quantile > 0)
        {
            // What this round clipped its updates to, kept before the norm moves for the next one.
            rec.clip_norm = settings_.clip_norm;
            if (static_cast<long long>(under_.size()) >= least_under_reports)
            {
                std::sort(under_.begin(), under_.end());
                const double under = under_[under_.size() / 2];
                const double distance = std::max(-1.0, std::min(1.0, under - settings_.clip_quantile));
                const double target = settings_.clip_norm * std::exp(-settings_.clip_step * distance);
                if (std::isfinite(target))
                    settings_.clip_norm = std::max(clip_norm_floor_, std::min(clip_norm_ceiling_, target));
            }
            if (part_count() > 1 && group_clip_norms_.size() == static_cast<size_t>(part_count()))
                group_clip_norms_[static_cast<size_t>(round_part())] = settings_.clip_norm;
        }
        under_.clear();
        contributions_ += static_cast<long long>(heard_.size());
        last_taken_at_ = now;
        // The losses the students measured at the state of the round: their median, their rise against the
        // lowest each student measured, and, in a session that evaluates no step, the validated loss of the
        // round before, from enough students; most of them not finite tell a session that diverges.
        std::vector<double> finite;
        for (double l : before_)
            if (l < 1e29)
                finite.push_back(l);
        std::sort(finite.begin(), finite.end());
        rec.loss = finite.empty() ? 0 : finite[(finite.size() - 1) / 2];
        std::sort(rises_.begin(), rises_.end());
        if (!rises_.empty() && static_cast<long long>(rises_.size()) >= std::min<long long>(3, settings_.min_students))
            rec.rise = rises_[(rises_.size() - 1) / 2];
        if (!before_.empty() && 2 * (before_.size() - finite.size()) > before_.size())
            rec.diverging = true;
        if (settings_.consolidation.step_multipliers.empty() && !before_.empty() && history_.size() >= 2)
        {
            round_record& previous = history_[history_.size() - 2];
            if (static_cast<long long>(finite.size()) >= std::min<long long>(3, settings_.min_students))
            {
                previous.validated = finite[finite.size() / 2];
                previous.validated_low = finite[(finite.size() - 1) / 2];
            }
        }
        bool consolidated = false;
        // A session by fragments consolidates the fragment of the round, with its own momentum (0.16.0).
        try { consolidated = !heard_.empty() && consolidator_.consolidate(fragment_selection()); }
        catch (const std::exception& ex) { refuse(ex.what()); }
        if (!consolidated)
        {
            decide(false, 0, std::vector<float>(), json());
            return true;
        }
        // The direction every replica applies is the one decoded from what is published.
        const dlib::delta_encoder before_encoding = downlink_;
        dlib::compressed_delta packed;
        try
        {
            ++downlink_rev_;
            ++direction_rev_;
            downlink_.encode(layout_, consolidator_.proposal(), round_blocks(), packed);
            dlib::decode_delta(packed, direction_);
        }
        catch (const std::exception& ex)
        {
            downlink_ = before_encoding;
            refuse(ex.what());
            decide(false, 0, std::vector<float>(), json());
            return true;
        }
        align_round();
        // The oldest direction kept goes before the new one is posted: the share of the master on the
        // relay never has to hold one more than it keeps.
        while (directions_.size() >= kept_directions)
        {
            outbox_.drop_object(directions_.front());
            directions_.pop_front();
        }
        std::string direction_object;
        post_object("delta", serialized(packed), direction_manifest_, &direction_object);
        directions_.push_back(direction_object);
        direction_posted_ = true;
        if (settings_.consolidation.step_multipliers.empty())
        {
            decide(true, consolidator_.step_size(1.0), direction_, direction_manifest_);
            return true;
        }
        steps_.clear();
        for (double m : settings_.consolidation.step_multipliers)
            steps_.push_back(consolidator_.step_size(m));
        json body = json::object();
        body["round"] = round_;
        body["digest"] = digest_hex(state_);
        body["inner_steps"] = settings_.inner_steps;
        deadline_ = now + settings_.round_seconds;
        body["deadline"] = deadline_;
        body["direction"] = direction_manifest_;
        body["steps"] = number_array(steps_);
        body["trust"] = settings_.consolidation.trust_ratio;
        body["poll"] = poll_seconds();
        publish("round", body);
        // The evaluations come from the members whose update the round took.
        expected_.clear();
        for (const auto& h : heard_)
            expected_.insert(h.first);
        heard_.clear();
        losses_.clear();
        votes_.clear();
        phase_ = phase::evaluations;
        // The downlink keeps the residual of this direction only if the round takes it.
        downlink_saved_ = before_encoding;
        ++saved_downlink_rev_;
        return true;
    }

    bool master_engine::take_evaluations(long long now)
    {
        bool moved = read_inbox();
        std::vector<std::pair<std::string, envelope>> items;
        items.swap(inbox_);
        for (const auto& item : items)
        {
            const std::string& id = item.first;
            const envelope& e = item.second;
            moved = true;
            try
            {
                if (!members_.count(id))
                {
                    discard(id, e);
                    continue;   // left since
                }
                if (e.type == "unsubscribe")
                {
                    member_left(id, e);
                    continue;
                }
                if (e.type != "evaluation" || e.body["round"].as_int() != round_)
                {
                    discard(id, e);
                    throw schema_error("unexpected " + e.type);
                }
                if (heard_.count(id))
                    throw schema_error("second evaluation of the round");
                if (!expected_.count(id))
                    throw schema_error("evaluation of a member whose update the round did not take");
                std::vector<double> l;
                if (e.body.contains("vote"))
                {
                    const long long vote = e.body["vote"].as_int();
                    if (vote < 0 || vote > static_cast<long long>(steps_.size()))
                        throw schema_error("vote for a candidate the round does not have");
                    votes_.push_back(static_cast<size_t>(vote));
                }
                else
                {
                    for (const json& v : e.body["losses"].elements())
                        l.push_back(v.as_double());
                    if (l.size() != steps_.size() + 1)
                        throw schema_error("evaluation of another number of steps");
                    losses_.push_back(l);
                }
                heard_[id] = true;
            }
            catch (const std::exception& ex)
            {
                refuse(ex.what());
                ++history_.back().refused;
            }
        }
        if (!all_heard() && now < deadline_)
            return moved;
        history_.back().evaluations = losses_.size() + votes_.size();
        // Votes and losses decide together once each evaluation is read as a vote: a loss of 0 for
        // the candidate a student prefers and of 1 for the others.
        if (!votes_.empty())
        {
            for (const auto& l : losses_)
                votes_.push_back(lowest(l));
            losses_.clear();
            for (size_t v : votes_)
            {
                std::vector<double> row(steps_.size() + 1, 1.0);
                row[v] = 0.0;
                losses_.push_back(row);
            }
        }
        size_t best = 0;
        if (!losses_.empty())
            best = dlib::delta_consolidator::choose_multiplier(losses_, std::vector<double>(losses_.size(), 1.0));
        // When the students sent losses and not votes: the validated loss, the upper and the lower median of
        // the losses at the state the round reaches, and the median of the gains each student measured at
        // the step taken, from enough students; most losses at the state of the round not finite tell a
        // session that diverges.
        if (votes_.empty() && !losses_.empty())
        {
            round_record& rec = history_.back();
            const long long enough = std::min<long long>(3, settings_.min_students);
            std::vector<double> at, gains;
            size_t lost = 0;
            for (const auto& l : losses_)
            {
                if (!(l[0] < 1e29))
                {
                    ++lost;
                    continue;
                }
                if (l[best] < 1e29)
                    at.push_back(l[best]);
                if (l[0] > 0 && l[best] < 1e29)
                    gains.push_back(best == 0 ? 0.0 : (l[0] - l[best]) / l[0]);
            }
            rec.diverging = rec.diverging || 2 * lost > losses_.size();
            std::sort(at.begin(), at.end());
            if (static_cast<long long>(at.size()) >= enough)
            {
                rec.validated = at[at.size() / 2];
                rec.validated_low = at[(at.size() - 1) / 2];
            }
            std::sort(gains.begin(), gains.end());
            // The upper median: a minority of students that claim no gain cannot end the session.
            if (static_cast<long long>(gains.size()) >= enough)
                rec.gain = gains[gains.size() / 2];
        }
        if (best == 0)
        {
            downlink_ = downlink_saved_;
            ++downlink_rev_;
            decide(false, 0, std::vector<float>(), json());
        }
        else
            decide(true, steps_[best - 1], direction_, json());
        return true;
    }

    void master_engine::decide(bool accepted, double step, const std::vector<float>& direction, const json& manifest)
    {
        round_record& rec = history_.back();
        if (accepted)
        {
            dlib::apply_consolidated_step(layout_, state_, direction, step, settings_.consolidation.trust_ratio);
            consolidator_.commit();
            ++state_rev_;
        }
        else
            consolidator_.reject(fragment_selection());
        ++consolidator_rev_;
        taken_.clear();
        taken_members_.clear();
        rec.accepted = accepted;
        rec.step = step;
        json body = json::object();
        body["round"] = round_;
        body["accepted"] = accepted;
        body["step"] = step;
        body["trust"] = settings_.consolidation.trust_ratio;
        body["digest"] = digest_hex(state_);
        if (accepted && !manifest.is_null())
            body["direction"] = manifest;
        publish("decision", body);
        // A rejected direction is of no use to anyone; an accepted one stays for the members that are
        // behind, for the last rounds.
        if (!accepted && direction_posted_)
        {
            outbox_.drop_object(directions_.back());
            directions_.pop_back();
        }
        direction_posted_ = false;
        while (directions_.size() > kept_directions)
        {
            outbox_.drop_object(directions_.front());
            directions_.pop_front();
        }
        // The messages to all before the oldest round a member can still follow are of use to no one.
        const long long oldest = round_ + 1 - static_cast<long long>(kept_directions);
        long long through = 0;
        while (!floors_.empty() && floors_.front().first <= oldest)
        {
            through = floors_.front().second;
            floors_.pop_front();
        }
        if (through > acked_all_)
        {
            outbox_.acknowledge("all", through);
            acked_all_ = through;
        }
        ++round_;
        phase_ = phase::train;
        exclude_weak();
    }

    void master_engine::score_round()
    {
        /*
            The members the round asked for an update, and whether each sent one, taken or refused (D31): outside
            a secure aggregation, the cohort the round still waits for, a member that waits for the state of the
            session being asked nothing; in a secure aggregation, the members of its roster, each counted as
            sending once its masked input came, or once its boxes came when too few neighbours of its boxes came
            to leave it an input to send, and as absent when, a survivor, its answer did not come. A refused
            update lowers the validity alone.
        */
        std::set<std::string> asked;
        if (settings_.secure_aggregation)
            asked.insert(secure_roster_.begin(), secure_roster_.end());
        else
            asked = expected_;
        for (const std::string& id : asked)
        {
            const auto m = members_.find(id);
            if (m == members_.end())
                continue;
            ++m->second.drawn;
            m->second.reliability = moving(m->second.reliability, sent_.count(id) ? 1.0 : 0.0);
        }
        sent_.clear();
    }

    void master_engine::note_refusal(const std::string& id)
    {
        const auto m = members_.find(id);
        if (m == members_.end())
            return;
        ++m->second.refused;
        m->second.validity = moving(m->second.validity, 0.0);
    }

    void master_engine::align_round()
    {
        /*
            The cosine of each update the round took with the direction it publishes (D31), outside a secure
            aggregation, whose sum is of no member: the updates of the round, as the checkpoint keeps them, read
            again one at a time.
        */
        if (settings_.secure_aggregation || taken_members_.size() != taken_.size())
            return;
        double direction_norm = 0;
        for (float v : direction_)
            direction_norm += static_cast<double>(v) * v;
        if (!(direction_norm > 0))
            return;
        for (size_t k = 0; k < taken_.size(); ++k)
        {
            const auto m = members_.find(taken_members_[k]);
            if (taken_[k].first != round_ || m == members_.end())
                continue;
            try
            {
                std::istringstream in(taken_[k].second);
                std::string delta_plain;
                dlib::deserialize(delta_plain, in);
                dlib::compressed_delta packed;
                read_serialized(delta_plain, packed);
                std::vector<float> values;
                dlib::decode_delta(packed, values);
                if (values.size() != direction_.size())
                    continue;
                double dot = 0, norm = 0;
                for (size_t i = 0; i < values.size(); ++i)
                {
                    dot += static_cast<double>(values[i]) * direction_[i];
                    norm += static_cast<double>(values[i]) * values[i];
                }
                if (!(norm > 0) || !std::isfinite(dot))
                    continue;
                const double cosine = std::max(-1.0, std::min(1.0, dot / std::sqrt(norm * direction_norm)));
                m->second.alignment = m->second.aligned == 0 ? cosine : moving(m->second.alignment, cosine);
                ++m->second.aligned;
            }
            catch (const std::exception&)
            {
                // An update the consolidator took reads again; one that does not is aligned with nothing.
            }
        }
    }

    void master_engine::exclude_weak()
    {
        // The members whose score stays under min_contribution once enough rounds drew them (D31).
        if (!(settings_.min_contribution > 0) || phase_ == phase::done)
            return;
        std::vector<std::string> weak;
        for (const auto& m : members_)
            if (m.second.drawn >= settings_.contribution_rounds && !leaving_.count(m.first) &&
                    contribution_score(m.second.reliability, m.second.validity, m.second.alignment,
                        m.second.aligned) < settings_.min_contribution)
                weak.push_back(m.first);
        for (const std::string& id : weak)
        {
            const auto m = members_.find(id);
            if (m == members_.end())
                continue;
            /*
                A member whose updates the rounds took and followed falls under the bound by its absences alone:
                it leaves as inactive, as at the end of its lease, its computer free to join again, since nothing
                tells a pause of its protection from a free rider. Updates refused, faults of the protocol, or
                updates against the direction of the rounds make it leave for its harmful updates, its computer
                turned away by this session and, through contribution_bars(), kept out of the pool by the host of
                its master until its administrator readmits it.
            */
            const bool absent = contribution_score(1.0, m->second.validity, m->second.alignment,
                m->second.aligned) >= settings_.min_contribution;
            const std::string reason = absent ? "inactive" : "harmful_updates";
            char told[160];
            std::snprintf(told, sizeof(told), "member %s excluded: its contribution scores %.2f, under %.2f",
                id.c_str(), contribution_score(m->second.reliability, m->second.validity, m->second.alignment,
                    m->second.aligned), settings_.min_contribution);
            refuse(told);
            if (!absent && !m->second.identity.empty())
            {
                barred_.insert(m->second.identity);
                contribution_bars_[m->second.identity] = now_;
            }
            exclude(id, reason);
        }
    }

    // ---------------------------------------------------------------------------------------

    namespace
    {
        /*
            The epsilon of the vote of a student whose budget is bounded: what it was given, within what an
            update of its noise spends, 1 / noise_multiplier, which randomized response of that epsilon spends
            at every order as the Gaussian of the update does; 1 for an update without noise, which no budget
            lets go anyway.
        */
        double bounded_vote_epsilon(const student_privacy& p)
        {
            if (!(p.max_epsilon > 0))
                return p.vote_epsilon;
            const double most = p.noise_multiplier > 0 ? 1.0 / p.noise_multiplier : 1.0;
            return p.vote_epsilon > 0 && std::isfinite(p.vote_epsilon) ? std::min(p.vote_epsilon, most) : most;
        }
    }

    student_engine::student_engine(relay& r, const std::string& session, const std::string& master_sign_der,
        const std::string& master_agree_der, trainable& model, const session_settings& settings,
        const student_privacy& privacy, unsigned long seed)
        : student_engine(r, session, master_sign_der, master_agree_der, model, model.layout(), settings, privacy, seed)
    {
    }

    student_engine::student_engine(relay& r, const std::string& session, const std::string& master_sign_der,
        const std::string& master_agree_der, trainable& model, const dlib::parameter_layout& layout,
        const session_settings& settings, const student_privacy& privacy, unsigned long seed)
        : relay_(r), session_(session), master_sign_(master_sign_der), master_agree_(master_agree_der),
          model_(model), settings_(settings), sign_(key_pair::generate()), agree_(key_pair::generate()),
          layout_(layout), uplink_(settings.uplink), privacy_(privacy)
    {
        settings_.check();
        opening_clip_norm_ = settings_.clip_norm;
        outbox_ = relay_outbox(false, system_seed(seed));
        privacy_.vote_epsilon = bounded_vote_epsilon(privacy_);
        tag_ = to_hex(random_bytes(4));
    }

    double student_engine::epsilon_spent() const
    {
        return spent_.epsilon(privacy_.delta);
    }

    void student_engine::set_prior_spending(const std::string& serialized)
    {
        if (serialized.empty())
            return;
        dlib::privacy_accountant prior;
        try
        {
            std::istringstream in(serialized);
            deserialize(prior, in);   // found with the class, where dlib declares it
        }
        catch (const std::exception&)
        {
            throw schema_error("the privacy spent earlier on this schema cannot be read");
        }
        spent_ = prior;
    }

    std::string student_engine::spending() const
    {
        std::ostringstream out;
        serialize(spent_, out);   // found with the class, where dlib declares it
        return out.str();
    }

    double student_engine::clip_norm() const
    {
        return settings_.clip_norm;
    }

    std::string student_engine::digest() const
    {
        return digest_hex(state_);
    }

    void student_engine::flush()
    {
        if (store_ && (!saved_ || outbox_.revision() != saved_revision_))
            checkpoint(*store_);
        for (const std::string& why : outbox_.flush(relay_, session_, nullptr, now_))
            refusals_.push_back(why);
        settle();
    }

    void student_engine::settle()
    {
        // An update stored whole is delivered; one withdrawn returns to the residual of the compression,
        // so that the work of the round reaches a later one, and its round is evaluated by others only; in a
        // session by fragments, while its round is under way, the fragment of the round goes back to the state
        // of the session in the own state of the member, the residual alone holding that work (0.16.0).
        // An update whose message may have reached the relay, its answer lost, stays out of the residual:
        // its master may have taken it, and the student still evaluates its round when asked.
        std::vector<long long> sent, withdrawn, uncertain;
        outbox_.take_finished(sent, withdrawn, &uncertain);
        // An update, an evaluation or an input of a secure aggregation reached the relay for the master: the master
        // heard this member, which needs no report of the day to keep its place (0.10.0).
        if (!sent.empty())
            told_master_at_ = now_;
        for (long long g : sent)
            unsent_.erase(g);
        for (long long g : withdrawn)
        {
            const auto it = unsent_.find(g);
            if (it == unsent_.end())
                continue;
            if (std::find(uncertain.begin(), uncertain.end(), g) != uncertain.end())
            {
                refusals_.push_back("round " + std::to_string(it->second.first) +
                    ": the update may have reached the relay; its values stay out of the residual");
                unsent_.erase(it);
                continue;
            }
            uplink_.reinstate(it->second.second);
            ++uplink_rev_;
            /*
                A member of a session by fragments whose round is still under way sets its fragment back to the state
                of the session in its own state (0.16.0): the work of the round then lives in the residual alone,
                which the update of the round trained again, or a later update of the fragment, sends once. A round
                decided already merged its fragment as a round delivered does.
            */
            if (settings_.fragments_of(layout_).count() > 1 && own_.size() == state_.size() &&
                round_ == it->second.first)
            {
                const std::vector<bool> blocks = settings_.fragment_blocks(layout_, it->second.first);
                for (size_t b = 0; b < blocks.size(); ++b)
                    if (blocks[b])
                    {
                        const dlib::parameter_block& block = layout_.blocks()[b];
                        std::copy(state_.begin() + static_cast<std::ptrdiff_t>(block.offset),
                            state_.begin() + static_cast<std::ptrdiff_t>(block.offset + block.size),
                            own_.begin() + static_cast<std::ptrdiff_t>(block.offset));
                    }
                ++own_rev_;
            }
            withdrawn_round_ = it->second.first;
            refusals_.push_back("round " + std::to_string(it->second.first) +
                ": the update could not be stored in time; its values return to the residual");
            unsent_.erase(it);
        }
    }

    long long student_engine::poll_after(long long now) const
    {
        long long wait = poll_;
        /*
            A member outside the cohort of a round reads its boxes at the pace of the session, a minute at least,
            and never after the end of the round (0.10.0): a next round that comes early reaches it in time.
        */
        if (skipped_round_ == round_ && deadline_ > now)
            wait = std::min<long long>(deadline_ - now, std::max<long long>(poll_, 60));
        /*
            A request its master has not answered for a day reads its box once a quarter of a round, once an hour when
            rounds last longer (0.10.0): its acceptance comes with the state of a boundary, which a master keeps for
            four admissions; a state already dropped is asked again at once.
        */
        if (keys_.empty() && subscribed_at_ > 0 && now - subscribed_at_ > 86400)
            wait = std::max(wait, std::max<long long>(10, std::min<long long>(3600, settings_.round_seconds / 4)));
        // A download the quota of the day of this computer refused waits for the day that takes it.
        if (quota_until_ > now)
            wait = std::max(wait, std::min<long long>(quota_until_ - now, 6 * 3600));
        // An update that waits for room is tried again at the pause the relay gave.
        const long long until = outbox_.waiting_until();
        if (until > now)
            wait = wait > 0 ? std::min(wait, until - now) : until - now;
        return wait;
    }

    void student_engine::set_storage(const std::string& state)
    {
        if (state == "ok" || state == "low" || state == "full")
            storage_ = state;
    }

    void student_engine::flush_quietly()
    {
        try
        {
            flush();
        }
        catch (const unavailable&)
        {
            // Held for a later step.
        }
    }

    void student_engine::send(const std::string& type, const json& body, const std::string& tag)
    {
        const long long epoch = keys_.empty() ? 0 : keys_.rbegin()->first;
        const std::string blob = sign_envelope(new_envelope(session_, type, epoch, ++seq_, key_id_of(master_sign_),
            now_, body), sign_);
        outbox_.deposit("master", seal_for_key(blob, master_agree_, session_), tag);
    }

    void student_engine::subscribe(const subscription_offer& offer)
    {
        // The membership on the relay is taken at once: a relay that refuses it tells the caller, which
        // may try again later; the request then follows the sendings of the engine.
        relay_.join(session_, sign_.key_id());
        json body = json::object();
        body["sign"] = base64_encode(sign_.public_der());
        body["agree"] = base64_encode(agree_.public_der());
        {
            // The durable identity of the computer signs the keys of this subscription; an engine given none
            // draws one for this subscription alone, which its master then knows only for it.
            const key_pair identity = offer.identity_pem.empty() ? key_pair::generate() :
                key_pair::from_private_pem(offer.identity_pem);
            json named = json::object();
            named["key"] = base64_encode(identity.public_der());
            named["signature"] = base64_encode(identity.sign(subscription_attestation(session_, sign_.public_der(),
                agree_.public_der())));
            named["name"] = offer.name.substr(0, 64);
            body["identity"] = named;
        }
        json hardware = json::object();
        hardware["memory_mb"] = offer.memory_mb;
        hardware["gpu_mb"] = offer.gpu_mb;
        hardware["tokens_per_second"] = offer.tokens_per_second;
        body["hardware"] = hardware;
        // The volumes go as their order of magnitude: the master learns no exact count of documents.
        json volumes = json::object();
        volumes["documents"] = magnitude(offer.documents);
        volumes["tokens"] = magnitude(offer.tokens);
        body["volumes"] = volumes;
        send("subscribe", body);
        subscribed_ = true;
        flush_quietly();
    }

    void student_engine::restrict_privacy(const privacy_rules& floor)
    {
        const student_privacy before = privacy_;
        if (floor.noise_multiplier > privacy_.noise_multiplier)
            privacy_.noise_multiplier = floor.noise_multiplier;
        if (floor.max_epsilon > 0)
            privacy_.max_epsilon = privacy_.max_epsilon > 0 ? std::min(privacy_.max_epsilon, floor.max_epsilon) :
                floor.max_epsilon;
        if (floor.delta > 0 && floor.delta < privacy_.delta)
            privacy_.delta = floor.delta;
        privacy_.vote_epsilon = bounded_vote_epsilon(privacy_);
        // The next sending checkpoints the stricter privacy.
        if (privacy_.noise_multiplier != before.noise_multiplier || privacy_.max_epsilon != before.max_epsilon ||
            privacy_.delta != before.delta || privacy_.vote_epsilon != before.vote_epsilon)
            saved_ = false;
    }

    void student_engine::failed_training()
    {
        // A student whose training fails for good three rounds in a row leaves the session, so that no
        // round waits for its update until the deadline.
        if (++failed_rounds_ >= 3)
        {
            refusals_.push_back("round " + std::to_string(round_) + ": the training fails round after round");
            unsubscribe("abandoned");
        }
    }

    bool student_engine::admits_update()
    {
        if (outbox_.quota_until() > now_)
        {
            refusals_.push_back("round " + std::to_string(round_) + ": left to the others, the quota of the day "
                "of this computer refusing what it sends");
            return false;
        }
        try
        {
            relay_.admit_object(session_, expected_update_bytes(layout_, settings_, !privacy_.local_data &&
                !settings_.secure_aggregation));
            return true;
        }
        catch (const unavailable& ex)
        {
            if (!ex.quota())
                throw;
            if (!ex.transient())
            {
                refusals_.push_back(std::string("the daily quota of this computer cannot take an update of the "
                    "session: ") + ex.what());
                unsubscribe("policy_changed");
                return false;
            }
            refusals_.push_back("round " + std::to_string(round_) + ": left to the others, the quota of the day "
                "of this computer cannot store its update: " + ex.what());
            return false;
        }
    }

    void student_engine::note_quota(const std::string& what)
    {
        if (now_ / 86400 == quota_noted_day_)
            return;
        quota_noted_day_ = now_ / 86400;
        refusals_.push_back(std::string("a message of the master waits for the quota of a later day of this "
            "computer: ") + what);
    }

    void student_engine::unsubscribe(const std::string& reason)
    {
        if (stopped_)
            return;
        json body = json::object();
        body["reason"] = reason;
        send("unsubscribe", body);
        outbox_.leave(sign_.key_id());
        stopped_ = true;
        end_reason_ = reason;
        flush_quietly();
    }

    const std::string& student_engine::epoch_key(long long epoch) const
    {
        const auto it = keys_.find(epoch);
        if (it == keys_.end())
            throw schema_error("no content key for epoch " + std::to_string(epoch));
        return it->second;
    }

    std::string student_engine::fetch_object(const object_manifest& m, const std::string& key)
    {
        /*
            The bytes of the whole object, its chunks sealed, admitted before its first chunk (D31): a computer
            that bounds what it exchanges in a day downloads no part of an object that its day cannot take, and
            waits for the next day. An object that the quota of a whole day cannot take ends the membership, as
            a policy that cannot hold the session does.
        */
        try
        {
            relay_.admit_object(session_, m.size + 64 * static_cast<long long>(m.chunks.size()));
        }
        catch (const unavailable& ex)
        {
            if (ex.quota() && !ex.transient())
            {
                refusals_.push_back(std::string("the daily quota of this computer cannot take an object of the "
                    "session: ") + ex.what());
                unsubscribe("policy_changed");
            }
            throw;
        }
        return open_object(m, fetch_chunks(relay_, session_, m), key);
    }

    json student_engine::seal_object_for_master(const std::string& kind, const std::string& data)
    {
        const std::string id = new_identifier();
        const std::string key = random_bytes(32);
        sealed_object so = seal_object(data, kind, id, key);
        so.manifest.wrapped_key = base64_encode(wrap_for(master_agree_, key, "object\n" + session_ + "\n" + id));
        for (size_t i = 0; i < so.chunks.size(); ++i)
            outbox_.put_chunk(id, i, so.chunks[i]);
        return so.manifest.to_json();
    }

    bool student_engine::read_own_box(bool& held, const std::vector<std::pair<long long, std::string>>& messages)
    {
        bool moved = false;
        held = false;
        for (const auto& b : messages)
        {
            // A member that left the session on a message reads none after it.
            if (stopped_)
                break;
            if (b.first <= after_own_)
                continue;
            const long long previous_position = after_own_, previous_seq = master_seq_own_;
            const bool moved_before = moved;
            after_own_ = b.first;
            moved = true;
            std::string type;
            try
            {
                const envelope e = open_signed(open_for_key(b.second, agree_, session_), master_sign_);
                type = e.type;
                if (e.session != session_ || e.to != sign_.key_id())
                    throw schema_error("message for another session or another student");
                if (e.seq <= master_seq_own_)
                    throw schema_error("message replayed or out of order");
                master_seq_own_ = e.seq;
                if (e.type == "acceptance")
                {
                    if (e.body["student"].as_string() != sign_.key_id())
                        throw schema_error("acceptance of another student");
                    std::string key;
                    if (!unwrap_with(agree_, base64_decode(e.body["key"].as_string()), "content\n" + session_, key))
                        throw schema_error("content key that this student cannot open");
                    keys_[e.body["epoch"].as_int()] = key;
                    heard_at_ = now_;
                    // What the master sent to all before this member joined is none of its business. A
                    // member that asked for the state again reads the box of all again from that position,
                    // the messages sent after this one: what it passed over while it waited follows the
                    // state it receives.
                    if (syncing_ && e.body.contains("after"))
                    {
                        after_all_ = e.body["after"].as_int();
                        master_seq_ = e.seq;
                    }
                    else if (e.body.contains("after"))
                        after_all_ = std::max(after_all_, e.body["after"].as_int());
                }
                else if (e.type == "epoch")
                {
                    if (e.body["epoch"].as_int() != e.epoch + 1)
                        throw schema_error("key of an epoch that does not follow");
                    for (const json& k : e.body["keys"].elements())
                    {
                        if (k["student"].as_string() != sign_.key_id())
                            continue;
                        std::string key;
                        if (!unwrap_with(agree_, base64_decode(k["key"].as_string()), "content\n" + session_, key))
                            throw schema_error("content key that this student cannot open");
                        keys_[e.body["epoch"].as_int()] = key;
                    }
                }
                else if (e.type == "state")
                    on_state(e);
                else if (e.type == "data")
                    on_data(e);
                else if (e.type == "teacher")
                    on_teacher(e);
                else if (e.type == "managed")
                    on_managed(e);
                else if (e.type == "secure_inbox")
                    on_secure_inbox(e);
                else if (e.type == "exclusion")
                {
                    if (e.body["student"].as_string() != sign_.key_id())
                        throw schema_error("exclusion of another student");
                    // Asked to leave with what it computed: its update of the round, sent before, reaches the
                    // master ahead of the unsubscription, which the master reads after it.
                    if (e.body["results"].as_bool(false))
                        unsubscribe(e.body["reason"].as_string());
                    stopped_ = true;
                    end_reason_ = e.body["reason"].as_string();
                    // Moved to another session of the pool of its master, which its host joins next.
                    if (end_reason_ == "moved")
                        moved_to_ = e.body["to"].as_string();
                    return true;
                }
                else
                    throw schema_error("unexpected " + e.type);
            }
            catch (const unavailable& ex)
            {
                if (ex.transient())
                {
                    /*
                        Read again at the next step. A download that the quota of the day of this computer holds
                        back keeps this message and those behind it for a later day, and the step goes on (D31).
                    */
                    after_own_ = previous_position;
                    master_seq_own_ = previous_seq;
                    if (!ex.quota())
                        throw;
                    moved = moved_before;
                    held = true;
                    quota_until_ = now_ + std::max<long long>(60, ex.retry_after());
                    note_quota(ex.what());
                    break;
                }
                refusals_.push_back(ex.what());
                // The first state that cannot be read for good, as one whose object the master dropped meanwhile,
                // is asked again at once rather than a day later (0.10.0), unless the subscription ended on it.
                if (type == "state" && !have_state_ && !stopped_)
                    ask_resync("the state of the session cannot be read");
            }
            catch (const std::exception& ex)
            {
                refusals_.push_back(ex.what());
                if (type == "state" && !have_state_ && !stopped_)
                    ask_resync("the state of the session cannot be read");
            }
        }
        // What this member read of its own box leaves the relay. The engine keeps nothing on disk yet:
        // once it does, this acknowledgment follows the writing of what the messages brought.
        if (after_own_ > acked_own_)
        {
            outbox_.acknowledge("s." + sign_.key_id(), after_own_);
            acked_own_ = after_own_;
        }
        return moved;
    }

    void student_engine::on_state(const envelope& e)
    {
        // A state at the start of the membership, and one again when this member asked for it: a master
        // cannot set the model a student evaluates otherwise.
        if (have_state_ && !syncing_)
            throw schema_error("a state replaces the model of a student only before its first round or when it asks");
        if (have_state_ && e.body["round"].as_int() < round_)
            throw schema_error("a state of a round before the one this student holds");
        const long long size = static_cast<long long>(layout_.size() * sizeof(float));
        const object_manifest m = object_manifest::from_json(e.body["object"], size, "object");
        if (m.size != size)
            throw schema_error("state of another size");
        const std::string bytes = fetch_object(m, object_key_for(epoch_key(e.epoch), m.object_id));
        std::vector<float> s(layout_.size());
        if (!s.empty())
            std::memcpy(s.data(), bytes.data(), bytes.size());
        if (digest_hex(s) != e.body["digest"].as_string())
            throw schema_error("state that differs from its digest");
        for (float v : s)
            if (!std::isfinite(v))
                throw schema_error("state with a value that is not finite");
        // The tokenizer of the session comes beside the state, the one its description publishes: it is taken
        // before the state, so that a state never goes without it.
        if (e.body.contains("tokenizer") || !expected_tokenizer_.empty())
        {
            const std::string digest = e.body["tokenizer_digest"].as_string();
            if (!e.body.contains("tokenizer") || digest.empty())
                throw schema_error("a state without the tokenizer of the session");
            // A tokenizer that the description does not name is not even fetched.
            if (expected_tokenizer_.empty())
                throw schema_error("a tokenizer that the description of the session does not name");
            if (digest != expected_tokenizer_)
                throw schema_error("a tokenizer other than the one the description of the session gives");
            if (!tokenizer_ || digest != tokenizer_digest_)
            {
                const object_manifest t = object_manifest::from_json(e.body["tokenizer"],
                    max_session_tokenizer_bytes, "tokenizer");
                if (t.kind != "tokenizer")
                    throw schema_error("a tokenizer of another kind of object");
                std::string bytes = fetch_object(t, object_key_for(epoch_key(e.epoch), t.object_id));
                if (sha256_hex(bytes) != digest)
                    throw schema_error("a tokenizer that differs from its digest");
                tokenizer_ = std::make_shared<const std::string>(std::move(bytes));
                tokenizer_digest_ = digest;
                ++tokenizer_rev_;
                if (tokenizer_receiver_)
                    tokenizer_receiver_(tokenizer_);
            }
        }
        state_ = s;
        ++state_rev_;
        // A member of a session by fragments starts its own state from the one of the session (0.16.0).
        if (settings_.fragments_of(layout_).count() > 1)
            own_ = s;
        else
            own_.clear();
        ++own_rev_;
        round_ = e.body["round"].as_int();
        have_state_ = true;
        if (syncing_)
        {
            // The residual of the compression and the rounds in progress belong to the state left behind.
            syncing_ = false;
            stuck_since_ = 0;
            uplink_ = dlib::delta_encoder(settings_.uplink);
            secure_residual_.clear();
            secure_member_ = secure_aggregation::member_round();
            secure_input_.clear();
            ++uplink_rev_;
            unsent_.clear();
            direction_round_ = trained_round_ = evaluated_round_ = skipped_round_ = withdrawn_round_ = -1;
            deadline_ = 0;
            refusals_.push_back("round " + std::to_string(round_) +
                ": this student holds the state of the session again");
        }
    }

    void student_engine::on_data(const envelope& e)
    {
        if (e.body["student"].as_string() != sign_.key_id())
            throw schema_error("data of another student");
        if (data_limit_ <= 0)
        {
            refusals_.push_back("the policy of this computer refuses the data of the master");
            return;
        }
        // The share this student holds already, sent again with the state or under a new key: nothing to fetch.
        const std::string digest = e.body["digest"].as_string();
        if (data_ && digest == data_digest_)
            return;
        // A share whose documents were refused, a document that is no text among them, is not fetched again
        // (0.19.0): its digest names the same bytes.
        if (!refused_data_digest_.empty() && digest == refused_data_digest_)
        {
            refusals_.push_back("the share of the master, whose documents were refused, is not fetched again");
            return;
        }
        // The documents of the share, within the bound of the policy and the lengths that frame them.
        const object_manifest m = object_manifest::from_json(e.body["object"], data_limit_, "object");
        if (m.kind != "corpus")
            throw schema_error("data of another kind of object than a corpus");
        std::string key;
        struct wiped
        {
            std::string& secret;
            ~wiped() { std::fill(secret.begin(), secret.end(), '\0'); }
        } wipe_key{key};
        if (!unwrap_with(agree_, base64_decode(e.body["key"].as_string()), "data\n" + session_ + "\n" + m.object_id,
                key))
            throw schema_error("data whose key this student cannot open");
        const std::string packed = fetch_object(m, key);
        if (sha256_hex(packed) != digest)
            throw schema_error("a share of data that differs from its digest");
        std::vector<std::string> documents;
        try
        {
            documents = unpack_documents(packed);
        }
        catch (const schema_error&)
        {
            /*
                The bytes are those the master sealed, their digest checked: a member that trains on the share of its
                master alone leaves the session, which sends it no other share (0.19.0).
            */
            refused_data_digest_ = digest;
            if (expects_data_)
                unsubscribe("abandoned");
            throw;
        }
        if (documents.empty())
            throw schema_error("a share of data without documents");
        data_ = std::make_shared<const std::vector<std::string>>(std::move(documents));
        data_digest_ = digest;
        ++data_revision_;
        ++data_rev_;
        if (data_receiver_)
            data_receiver_(data_);
    }

    json student_engine::report_body()
    {
        json body = json::object();
        body["tokens"] = magnitude(trained_tokens_);
        body["seconds"] = 0.0;
        body["pauses"] = 0;
        const double spent = epsilon_spent();
        body["epsilon"] = std::isfinite(spent) && spent < 1e6 ? spent : 1e6;
        body["storage"] = storage_;
        storage_told_ = storage_;
        if (teacher_state_.is_object())
        {
            body["teacher"] = teacher_state_;
            teacher_told_ = teacher_state_;
        }
        if (managed_state_.is_object())
        {
            body["managed"] = managed_state_;
            managed_told_ = managed_state_;
        }
        return body;
    }

    void student_engine::on_managed(const envelope& e)
    {
        if (e.body["student"].as_string() != sign_.key_id())
            throw schema_error("a configuration of another student");
        // A revision this member holds already, sent again with the state, or an older one the relay gave late,
        // changes nothing.
        const json& held = managed_body_;
        if (held.is_object() && e.body["revision"].as_int() <= held["revision"].as_int())
            return;
        managed_body_ = e.body;
    }

    void student_engine::set_managed_state(const json& state)
    {
        // The member as the wire reads it in a report, so that its master never refuses the report for it.
        if (!managed_report_form(state))
            throw schema_error("a state of the configuration of the students out of the schema of a report");
        managed_state_ = state;
    }

    void student_engine::on_teacher(const envelope& e)
    {
        if (e.body["student"].as_string() != sign_.key_id())
            throw schema_error("teachers of another student");
        if (!settings_.teachers)
            throw schema_error("teachers in a session whose students write no dialogue");
        // A revision this member holds already, sent again with the state, or an older one the relay gave late,
        // changes nothing.
        const json& held = teacher_body_;
        if (held.is_object() && e.body["revision"].as_int() <= held["revision"].as_int())
            return;
        teacher_body_ = e.body;
    }

    std::string student_engine::teacher() const
    {
        return drawn_teacher(teacher_body_, sign_.key_id());
    }

    void student_engine::set_teacher_state(const std::string& state, const std::string& reason, long long dialogues)
    {
        const std::vector<std::string>& reasons = teacher_unavailable_reasons();
        const bool known_reason = std::find(reasons.begin(), reasons.end(), reason) != reasons.end();
        if (!((state == "generating" || state == "ready") && reason.empty()) && !(state == "unavailable" &&
                known_reason))
            throw std::invalid_argument("a state of the generation out of its list");
        json t = json::object();
        t["state"] = state;
        if (state == "unavailable")
            t["reason"] = reason;
        // Rounded down to a power of two: the master sees how far the generation went, never a count to the unit.
        long long rounded = 0;
        if (dialogues > 0)
        {
            rounded = 1;
            while (rounded <= dialogues / 2 && rounded < (1LL << 40))
                rounded *= 2;
        }
        t["dialogues"] = rounded;
        teacher_state_ = t;
    }

    void student_engine::ask_resync(const std::string& why)
    {
        // A member that no longer holds the state of the others asks its master for the state of the
        // session, once a day at most, and takes part in no round until it comes: its update would not
        // count. It leaves nothing on its own: only its master, by a signed exclusion, or its lease ends
        // its membership, so that a relay that loses messages costs rounds and never a purge.
        if (!syncing_)
            refusals_.push_back("round " + std::to_string(round_) + ": " + why +
                "; this student asks its master for the state of the session");
        syncing_ = true;
        if (resync_at_ > 0 && now_ - resync_at_ < lease_seconds)
            return;
        json body = json::object();
        body["round"] = round_;
        send("resync", body);
        resync_at_ = now_;
    }

    bool student_engine::step(long long now)
    {
        keep_last_refusals(refusals_);
        now_ = clock_now(now);
        if (subscribed_at_ == 0)
            subscribed_at_ = now_;
        // What earlier steps decided leaves first, after the end of the membership too, and a relay
        // still failing stops this step here; what this step decides leaves at its end, or later. An
        // update that waits for room stops nothing: the member keeps reading meanwhile.
        const size_t before = outbox_.size();
        flush();
        const bool sent = outbox_.size() < before;
        bool moved = false;
        try
        {
            moved = advance();
        }
        catch (const unavailable&)
        {
            // What the step decided before the failure leaves all the same: a report, a request of the state, the
            // boxes of a secure aggregation.
            flush_quietly();
            throw;
        }
        flush_quietly();
        return moved || sent;
    }

    bool student_engine::advance()
    {
        if (stopped_)
            return false;
        // Nothing signed by the master for the length of the lease: the session is over here, whatever the
        // relay answers.
        if (!keys_.empty() && now_ - heard_at_ > lease_days * 86400)
        {
            stopped_ = true;
            end_reason_ = "lease_expired";
            return true;
        }
        bool held = false;
        bool moved = false;
        /*
            One poll reads the box of this member and, once it is accepted, the box of all (0.10.0): one request where
            the relay has the route, two otherwise. The box of all is read again in this step when the box of this
            member changed what it reads from: an acceptance read now, or the state of a resynchronization that moves
            back the position it reads all after.
        */
        relay_poll_request q;
        q.boxes.push_back(std::make_pair("s." + sign_.key_id(), after_own_));
        const bool asked_all = !keys_.empty();
        const long long all_after = after_all_;
        if (asked_all)
            q.boxes.push_back(std::make_pair(std::string("all"), after_all_));
        relay_poll_answer polled;
        /*
            A box the relay cut (more) asks the next step at once only once this step read what the poll gave of it:
            a message held for a later day, or a box that waits for a key or a state, leaves the pace as it is
            (0.10.0).
        */
        const auto read_through = [](long long cursor, const std::vector<std::pair<long long, std::string>>& got) {
            return got.empty() || cursor >= got.back().first;
        };
        try
        {
            polled = relay_.poll(session_, q);
            if (polled.messages.size() != q.boxes.size() || polled.refused.size() != q.boxes.size() ||
                    polled.more.size() != q.boxes.size())
                throw relay_unavailable("the relay answered a poll outside its form");
            moved = read_own_box(held, polled.messages[0]);
            if (polled.more[0] && !held && read_through(after_own_, polled.messages[0]))
                moved = true;
        }
        catch (const unavailable& e)
        {
            /*
                The relay forgot a request of subscription (0.10.0): a key that did not write to the box of its master
                within the grace of the relay, its service stopped or the relay full meanwhile, is no member there
                any more, and its own box is refused for good. The request ends here, as one its master left without
                an answer, nothing sent; the computer may look again with keys of its own.
            */
            if (!keys_.empty() || !e.forgotten())
                throw;
            refusals_.push_back("the relay forgot the request of subscription of this computer");
            stopped_ = true;
            end_reason_ = "lease_expired";
            return true;
        }
        if (stopped_)
            return moved;
        if (keys_.empty())
        {
            // A request that its master leaves without an answer for the length of the lease is
            // withdrawn: a master attaches its students one by one, and may attach none.
            if (now_ - subscribed_at_ > lease_days * 86400)
            {
                refusals_.push_back("the master did not answer the request of subscription");
                unsubscribe("student_left");
                return true;
            }
            return moved;
        }
        // A member that waits for the state of the session asks again every day, unless the state waits for the
        // quota of a later day in its box.
        if (syncing_ && !held && now_ - resync_at_ >= lease_seconds)
            ask_resync("the state of the session has not come");
        // The session ends here past the days its description announced, a day of grace given, whatever
        // its master does.
        if (settings_.stop.max_days > 0 &&
            static_cast<double>(now_ - subscribed_at_) > settings_.stop.max_days * 86400 + 86400)
        {
            refusals_.push_back("the session runs past the days it announced");
            unsubscribe("time_limit");
            return true;
        }
        /*
            A report every day keeps the membership alive with the master, rounds stopped included: the tokens
            trained, which the master can count from the rounds, and the privacy spent. In a distillation whose
            students write their dialogues, a change of the state or of the reason of the generation leaves at once
            in a report of its own once the member is accepted, and a change of its count alone at most once each
            ten minutes, besides the daily report.
        */
        const json& told = teacher_told_;
        const json& current = teacher_state_;
        const bool new_state = current["state"].as_string() != told["state"].as_string() ||
            current["reason"].as_string() != told["reason"].as_string();
        const bool teacher_changed = teacher_state_.is_object() && teacher_state_.dump() != teacher_told_.dump() &&
            !keys_.empty() && (teacher_told_at_ == 0 || new_state || now_ - teacher_told_at_ >= 600);
        /*
            The storage of the computer (0.10.0): once the member is accepted, a state worse than the one its master
            last read leaves at once in a report of its own, a better one ten minutes after the last such report at
            the soonest, besides the daily report; a member restored, whose checkpoint keeps no time of that report,
            sends a better one at once until its first such report.
        */
        const bool storage_changed = !keys_.empty() && storage_ != storage_told_ &&
            (storage_rank(storage_) > storage_rank(storage_told_) || now_ - storage_told_at_ >= 600);
        /*
            The configuration of the students (0.14.0): once the member is accepted, a new revision applied or a change
            of whether the computer follows it leaves at once in a report of its own, any other change (what differs,
            the folders that read nothing) ten minutes after the last such report at the soonest, besides the daily
            report.
        */
        const json& managed_now = managed_state_;
        const json& managed_before = managed_told_;
        const bool managed_turn = managed_now["revision"].as_int() != managed_before["revision"].as_int() ||
            managed_now["follow"].as_bool() != managed_before["follow"].as_bool();
        const bool managed_changed = managed_state_.is_object() && managed_state_.dump() != managed_told_.dump() &&
            !keys_.empty() && (managed_told_at_ == 0 || managed_turn || now_ - managed_told_at_ >= 600);
        /*
            A member short of room reports every day whatever else it sent: a master started again, which keeps the
            storage of its members in memory alone, learns it within a day (0.10.0). So does a member restored until
            its first report: the state it restored, taken for told, may be one its master never read.
        */
        const long long heard_by_master = storage_ == "ok" && !unreported_ ? std::max(reported_at_, told_master_at_) :
            reported_at_;
        if (reported_at_ == 0 && !teacher_changed && !storage_changed && !managed_changed)
            reported_at_ = now_;
        else if (now_ - heard_by_master >= lease_seconds || teacher_changed || storage_changed || managed_changed)
        {
            // The latest report replaces one still waiting: a relay that refuses for lack of room keeps
            // one report of each member.
            send("report", report_body(), "report");
            reported_at_ = now_;
            ++reports_sent_;
            unreported_ = false;
            if (teacher_changed)
                teacher_told_at_ = now_;
            if (storage_changed)
                storage_told_at_ = now_;
            if (managed_changed)
                managed_told_at_ = now_;
        }
        // The messages of the box of this member come before those to all: one that waits for the quota of a later
        // day holds the rounds back with it.
        if (held)
            return moved;
        // The box of all as the poll read it, unless the box of this member changed where it reads from.
        std::vector<std::pair<long long, std::string>> again;
        const bool read_again = !asked_all || after_all_ < all_after;
        if (read_again)
            again = relay_.collect(session_, "all", after_all_);
        else if (polled.refused[1])
        {
            refusals_.push_back("the relay refuses the box of all to this member");
            return moved;
        }
        bool stuck = false;   // the master writes in an epoch whose key, or to a state, this member lacks
        bool day_held = false;   // a message whose download waits for the quota of a later day
        for (const auto& b : read_again ? again : polled.messages[1])
        {
            // An acceptance moves the position of the box of all forward: what it passed is no business of this
            // member.
            if (b.first <= after_all_)
                continue;
            long long epoch = 0;
            std::string inner;
            try
            {
                inner = open_for_session(b.second, session_, [this](long long ep)
                    {
                        auto it = keys_.find(ep);
                        return it == keys_.end() ? std::string() : it->second;
                    }, epoch);
            }
            catch (const std::exception& ex)
            {
                // The key of a later epoch is on its way through the box of this student: the
                // message is read again once it has come. A message of an epoch before this member
                // joined is none of its business.
                if (epoch > keys_.rbegin()->first)
                {
                    stuck = true;
                    break;
                }
                after_all_ = b.first;
                moved = true;
                if (epoch >= keys_.begin()->first)
                    refusals_.push_back(ex.what());
                continue;
            }
            envelope e;
            try
            {
                e = open_signed(inner, master_sign_);
            }
            catch (const std::exception& ex)
            {
                after_all_ = b.first;
                moved = true;
                refusals_.push_back(ex.what());
                continue;
            }
            // The state of a member comes through its own box before any round it takes part in: a
            // round read before it waits for it.
            if (!have_state_ && e.type != "close" && e.type != "dissolve" && e.type != "idle")
            {
                stuck = true;
                break;
            }
            const long long previous_position = after_all_, previous_seq = master_seq_;
            const bool moved_before = moved;
            after_all_ = b.first;
            moved = true;
            try
            {
                if (e.session != session_ || e.epoch != epoch)
                    throw schema_error("message of another session or epoch");
                if (e.seq <= master_seq_)
                    throw schema_error("message replayed or out of order");
                master_seq_ = e.seq;
                heard_at_ = now_;
                if (e.type == "round")
                    on_round(e);
                else if (e.type == "decision")
                    on_decision(e);
                else if (e.type == "secure_unmask")
                    on_secure_unmask(e);
                else if (e.type == "idle")
                    poll_ = e.body["poll"].as_int();   // until the next round, which gives its own (0.10.0)
                else if (e.type == "close" || e.type == "dissolve")
                {
                    stopped_ = true;
                    end_reason_ = e.body["reason"].as_string();
                    break;
                }
            }
            catch (const unavailable& ex)
            {
                if (ex.transient())
                {
                    // Read again at the next step; one whose download the quota of the day holds back waits for a
                    // later day, the step going on (D31).
                    after_all_ = previous_position;
                    master_seq_ = previous_seq;
                    if (!ex.quota())
                        throw;
                    moved = moved_before;
                    quota_until_ = now_ + std::max<long long>(60, ex.retry_after());
                    note_quota(ex.what());
                    day_held = true;
                    break;
                }
                refusals_.push_back(ex.what());
            }
            catch (const std::exception& ex)
            {
                refusals_.push_back(ex.what());
            }
            // A member that left on a message reads no further.
            if (stopped_)
                break;
        }
        // The rest of a box of all that the relay cut is read at once, once this step read what it gave.
        if (!read_again && polled.more[1] && !stuck && !day_held && !stopped_ &&
                read_through(after_all_, polled.messages[1]))
            moved = true;
        // A member that its master keeps writing to, but that waits for a key or a state that does not
        // come, asks for the state of the session after a day, with the key of its epoch.
        if (!stuck || stopped_)
            stuck_since_ = 0;
        else if (stuck_since_ == 0)
            stuck_since_ = now_;
        else if (now_ - stuck_since_ > lease_seconds)
        {
            ask_resync("the key or the state of this student does not come");
            stuck_since_ = now_;
            moved = true;
        }
        return moved;
    }

    bool student_engine::join_secure(const envelope& e)
    {
        namespace sa = secure_aggregation;
        secure_member_ = sa::member_round();
        secure_input_.clear();
        // A protection that asks more noise than the session allows, which a policy made stricter after a restore
        // can do: this member leaves, rather than send what its master refuses.
        if (privacy_.local_data && privacy_.noise_multiplier > settings_.secure_noise_limit)
        {
            refusals_.push_back("round " + std::to_string(round_) + ": the protection of this computer asks a noise "
                "beyond the limit of the secure aggregation of the session");
            unsubscribe("policy_changed");
            return false;
        }
        const json& s = e.body["secure"];
        // The roster: the members of the round by rank, with the keys they agree with.
        const object_manifest m = object_manifest::from_json(s["roster"], 512 * 1024, "roster");
        const json roster = parse_canonical(fetch_object(m, object_key_for(epoch_key(e.epoch), m.object_id)),
            512 * 1024, 4, 1024);
        strict_object r(roster, "roster", 1);
        const json& members = r.array("members", sa::max_members);
        r.done();
        std::vector<std::string> keys;
        std::set<std::string> seen;
        size_t rank = sa::max_members;
        for (size_t k = 0; k < members.size(); ++k)
        {
            strict_object o(members[k], "roster.members[" + std::to_string(k) + "]", 2);
            const std::string id = o.hex("id", 16);
            const std::string agree = base64_decode(o.token("agree", 1024, "+/="));
            o.done();
            if (agree.empty() || !seen.insert(id).second)
                throw schema_error("roster: a member twice, or without its key");
            // A key that is no point of P-256 would fail the agreement after the training (0.12.0).
            if (!is_public_key(agree))
                throw schema_error("roster: a key that is no point of P-256");
            if (id == sign_.key_id())
            {
                if (agree != agree_.public_der())
                    throw schema_error("roster: another key than the one of this member");
                rank = k;
            }
            keys.push_back(agree);
        }
        if (rank == sa::max_members)
            return false;
        if (keys.size() < sa::min_members)
            throw schema_error("a round of secure aggregation of fewer than three members");
        // The coordinates follow from the seed of the attempt, and the bound may not hide the noise of this
        // member; a roster that names one key twice is refused (member_round).
        const std::string attempt = from_hex(s["seed"].as_string());
        /*
            An attempt of the round whose input this member released already: its pair seeds and the keys of its
            boxes would serve twice (0.12.0). The seeds released are kept with the checkpoint; an attempt read again
            before its release, after a stop of the worker, is trained again.
        */
        if (secure_answered_round_ != round_)
        {
            secure_answered_round_ = round_;
            secure_answered_.clear();
        }
        if (secure_answered_.count(attempt))
            throw schema_error("an attempt of the round whose input this member released already");
        const sa::coordinates c = sa::coordinates_for(layout_.size(), settings_.uplink.keep_fraction, attempt);
        if (s["stride"].as_int() != static_cast<long long>(c.stride) ||
                s["offset"].as_int() != static_cast<long long>(c.offset))
            throw schema_error("coordinates of the round other than its seed gives");
        sa::member_round member(session_, round_, rank, keys, attempt);
        // A bound that hides the noise of the members, and that leaves the values a scale: refused before the
        // training otherwise.
        if (s["bound"].as_double() < secure_bound(settings_.clip_norm, member.threshold(),
                settings_.secure_noise_limit))
            throw schema_error("a bound of the values below the one the noise of the members needs");
        sa::scale_for(s["bound"].as_double(), member.members());
        secure_member_ = member;
        secure_attempt_ = s["seed"].as_string();
        return true;
    }

    namespace
    {
        // The sendings decided in its scope form one operation of the outbox, which expires at the time given.
        class outbox_operation
        {
        public:
            outbox_operation(relay_outbox& out, long long expires) : out_(out), id_(out.begin_group(expires)) {}
            ~outbox_operation() { out_.end_group(); }
            long long id() const { return id_; }

        private:
            outbox_operation(const outbox_operation&);
            outbox_operation& operator=(const outbox_operation&);
            relay_outbox& out_;
            long long id_;
        };
    }

    double student_engine::released_multiplier() const
    {
        if (!settings_.secure_aggregation)
            return privacy_.noise_multiplier;
        return privacy_.noise_multiplier / std::sqrt(static_cast<double>(secure_member_.threshold()));
    }

    void student_engine::release_secure(const envelope& e, std::vector<float>& delta, const std::vector<bool>& trained)
    {
        namespace sa = secure_aggregation;
        const json& s = e.body["secure"];
        const sa::coordinates c = sa::coordinates_for(layout_.size(), settings_.uplink.keep_fraction,
            from_hex(s["seed"].as_string()));
        const std::vector<size_t> sent = secure_coordinates(layout_, trained, c.stride, c.offset);
        /*
            A value that is not finite anywhere in the update would turn the clipping off, or wait in the residual
            for a later round: the release is refused and the residual cleared under a revision of its own, which
            the checkpoint keeps, as the encoder of a plain update refuses such a value (0.12.0).
        */
        for (const float v : delta)
            if (!std::isfinite(v))
            {
                secure_residual_.assign(delta.size(), 0.0f);
                ++uplink_rev_;
                throw schema_error("an update that holds a value that is not finite");
            }
        /*
            The boxes of the shares of the self seed, the commitment to it and those to the seeds of the pairs,
            before anything of the release changes: an agreement that fails leaves the residual and the budget as
            they were.
        */
        const json boxes = ranked_json(secure_member_.boxes(agree_), "to", "box");
        const std::string commit = base64_encode(secure_member_.commitment());
        const json pairs = ranked_json(secure_member_.pair_commitments(agree_), "with", "commit");
        /*
            What a round released by every member: its update plus what the rounds before left out, on the
            coordinates of the round, clipped to the norm of the round. What the clipping took and the
            coordinates the round leaves out wait in the residual. The noise of the policy is spread over the
            threshold of survivors below which no sum is read, so that the sum carries that noise whole.
        */
        if (secure_residual_.size() != delta.size())
            secure_residual_.assign(delta.size(), 0.0f);
        for (size_t i = 0; i < delta.size(); ++i)
            secure_residual_[i] += delta[i];
        std::vector<float> released(sent.size());
        double norm = 0;
        for (size_t k = 0; k < sent.size(); ++k)
        {
            released[k] = secure_residual_[sent[k]];
            norm += static_cast<double>(released[k]) * static_cast<double>(released[k]);
        }
        norm = std::sqrt(norm);
        // A sum of squares beyond the range of a double: refused as a value that is not finite.
        if (!std::isfinite(norm))
        {
            secure_residual_.assign(delta.size(), 0.0f);
            ++uplink_rev_;
            throw schema_error("an update that holds a value that is not finite");
        }
        const double clip = norm > settings_.clip_norm ? settings_.clip_norm / norm : 1.0;
        const double noise = privacy_.local_data ? released_multiplier() * settings_.clip_norm : 0.0;
        for (size_t k = 0; k < sent.size(); ++k)
        {
            released[k] = static_cast<float>(released[k] * clip);
            secure_residual_[sent[k]] -= released[k];
            if (noise > 0)
                released[k] += static_cast<float>(noise * noise_.get_random_gaussian());
        }
        ++uplink_rev_;
        // The budget counts the noise this member adds itself: a master that also holds the other keys of its
        // roster reads this input alone, with that noise (0.12.0).
        if (privacy_.local_data)
            spent_.add_gaussian(released_multiplier());
        secure_input_ = sa::encode(released, s["bound"].as_double(), secure_member_.members(), noise_);
        json body = json::object();
        body["round"] = round_;
        body["attempt"] = secure_attempt_;
        body["boxes"] = boxes;
        body["commit"] = commit;
        body["pairs"] = pairs;
        // The seed of the attempt is answered: no roster of the round takes it again (join_secure()).
        if (secure_answered_round_ != round_)
        {
            secure_answered_round_ = round_;
            secure_answered_.clear();
        }
        secure_answered_.insert(from_hex(s["seed"].as_string()));
        send("secure_boxes", body);
    }

    void student_engine::on_secure_inbox(const envelope& e)
    {
        if (!secure_member_.active() || e.body["round"].as_int() != secure_member_.round() ||
                e.body["attempt"].as_string() != secure_attempt_ || secure_input_.empty())
            throw schema_error("boxes of a round of secure aggregation this member is not in");
        // The neighbours whose boxes do not open go back to the master, which leaves one of each pair out.
        std::vector<size_t> complaints;
        if (!secure_member_.take_boxes(agree_, ranks_of(e.body["members"]), ranked_secrets(e.body["boxes"], "from",
                "box"), complaints))
        {
            secure_member_ = secure_aggregation::member_round();
            secure_input_.clear();
            throw schema_error("the members of the round out of form, or fewer neighbours among them than the "
                "threshold: this member leaves the round");
        }
        json body = json::object();
        body["round"] = round_;
        body["attempt"] = secure_attempt_;
        body["digest"] = digest_hex(state_);
        body["complaints"] = ranks_json(complaints);
        // The noise multiplier of this release, against which the master bounds the norm of the sum.
        body["noise"] = privacy_.local_data ? privacy_.noise_multiplier : 0.0;
        {
            // The masked input and its message go as one operation, until the end of the stage: a part refused,
            // the quota of the day of this computer included, or not stored in time, takes the whole with it, so
            // that no message names an input the relay does not hold.
            outbox_operation whole(outbox_, now_ + std::max<long long>(60, settings_.secure_stage_seconds));
            body["input"] = seal_object_for_master("masked", bytes_of(secure_member_.mask(agree_, secure_input_)));
            send("secure_input", body);
            // The input of the secure aggregation stands for the update of the round, which no summary of curvature
            // goes with (0.12.0).
            ++upload_count_;
            upload_round_ = round_;
            upload_bytes_ = body["input"]["size"].as_int(0);
            upload_curvature_bytes_ = 0;
        }
        secure_input_.clear();
    }

    void student_engine::on_secure_unmask(const envelope& e)
    {
        // The first lists of its round this member reads are the ones it answers, or none: one that names it among
        // the dropped, or that it refuses, ends its part in the round (member_round::reveal()).
        if (!secure_member_.active() || e.body["round"].as_int() != secure_member_.round() ||
                e.body["attempt"].as_string() != secure_attempt_)
            return;
        const std::vector<size_t> survivors = ranks_of(e.body["survivors"]);
        std::vector<std::pair<size_t, std::string>> keys, seeds;
        if (!secure_member_.reveal(agree_, survivors, ranks_of(e.body["dropped"]), keys, seeds))
        {
            // Left out of the sum, this member has no update in the round: it evaluates nothing of the round and
            // spends no budget on it, as a member outside the cohort.
            if (!std::binary_search(survivors.begin(), survivors.end(), secure_member_.rank()))
            {
                skipped_round_ = round_;
                return;
            }
            throw schema_error("survivors and dropped that this member does not answer");
        }
        json body = json::object();
        body["round"] = round_;
        body["attempt"] = secure_attempt_;
        body["keys"] = ranked_json(keys, "of", "key");
        body["seeds"] = ranked_json(seeds, "with", "seed");
        send("secure_reveal", body);
    }

    void student_engine::on_round(const envelope& e)
    {
        // A member that waits for the state of the session takes part in no round.
        if (!have_state_ || syncing_)
            return;
        if (e.body["round"].as_int() > round_)
        {
            // The messages of the rounds this member missed left the relay: it no longer holds the
            // state of the others.
            ask_resync("a round after rounds this student missed");
            return;
        }
        if (e.body["round"].as_int() != round_)
            return;
        if (e.body.contains("poll"))
            poll_ = e.body["poll"].as_int();
        if (e.body["digest"].as_string() != digest_hex(state_))
        {
            ask_resync("a round on a state this student does not hold");
            return;
        }
        /*
            The clipping norm of this round, which the master moves from one round to the next, taken
            after the round is one this student holds the state of and inside the bounds the session
            opened with: a master that sends another norm clips nothing, or clips everything, and the
            noise of every update follows that norm.
        */
        if (e.body.contains("clip_norm") && settings_.clip_quantile > 0)
        {
            const double told = e.body["clip_norm"].as_double();
            if (told >= opening_clip_norm_ / 100 && told <= opening_clip_norm_ * 100)
                settings_.clip_norm = told;
            else
                refusals_.push_back("round " + std::to_string(round_) + ": a clipping norm outside the "
                    "bounds of this session");
        }
        // A session on the data of its master: a member without its share asks for it with the state.
        if (expects_data_ && !data_)
        {
            ask_resync("a round without the share of the data of the master");
            return;
        }
        if (!e.body.contains("direction"))
        {
            // A round that took no update by its deadline waits on, its deadline moved: a member whose
            // update the relay could not store in time trains it again.
            const long long deadline = e.body["deadline"].as_int();
            if (trained_round_ == round_ && !(withdrawn_round_ == round_ && deadline > deadline_))
                throw schema_error("second training of the round");
            // No round beyond those the session announced.
            if (round_ >= settings_.rounds)
            {
                unsubscribe("objective_reached");
                throw schema_error("round beyond the rounds the session announced");
            }
            if (e.body["inner_steps"].as_int() != settings_.inner_steps)
                throw schema_error("round of another number of local steps than the session");
            // The factor of the adapters the round trains, one of the groups of a session that aggregates them
            // exactly, and no other session names one.
            if (settings_.block_groups.empty() ? e.body.contains("group") :
                    !e.body["group"].is_integer() || e.body["group"].as_int() >= settings_.group_count())
                throw schema_error("round of a factor of the adapters the session does not train");
            // The fragment the round synchronizes, the one its number names in a session by fragments (0.16.0).
            const bool by_fragments = settings_.fragments_of(layout_).count() > 1;
            const bool named = by_fragments ? e.body["fragment"].is_integer() &&
                e.body["fragment"].as_int() == settings_.round_fragment(layout_, round_) : !e.body.contains("fragment");
            if (!named)
                throw schema_error("round of a fragment that its number does not name");
            deadline_ = deadline;
            skipped_round_ = -1;
            // A round whose cohort leaves this member out: nothing to train or send before its end. A
            // round read past its deadline is left to the others, since its update would come late.
            if ((e.body.contains("cohort") && cohort_rank(e.body["cohort"]["seed"].as_string(), sign_.key_id()) >=
                    e.body["cohort"]["below"].as_int()) || now_ >= deadline_)
            {
                skipped_round_ = round_;
                return;
            }
            if (exhausted_)
                return;
            /*
                An update that the quota of a day of this computer cannot store leaves its round to the others
                before any training (D31): no work of the worker and no release of the privacy budget goes to
                an update the relay would refuse, and a round its master extends trains again once a later day
                can store its update.
            */
            if (!admits_update())
            {
                skipped_round_ = round_;
                return;
            }
            // A round of secure aggregation names its members: one that leaves this member out is left to them.
            if (settings_.secure_aggregation != e.body.contains("secure"))
                throw schema_error("a round whose secure aggregation differs from the one of the session");
            if (settings_.secure_aggregation && !join_secure(e))
            {
                skipped_round_ = round_;
                return;
            }
            // What this round releases must fit the budget: the update, with the noise this member adds itself,
            // which a secure round spreads over its threshold (0.12.0), and, on local documents, the vote of its
            // evaluation; a student whose budget is bounded gives no answer on the clipping norm.
            if (privacy_.local_data && privacy_.max_epsilon > 0)
            {
                dlib::privacy_accountant next = spent_;
                next.add_gaussian(released_multiplier());
                if (!settings_.consolidation.step_multipliers.empty())
                    next.add_pure(privacy_.vote_epsilon);
                if (next.epsilon(privacy_.delta) > privacy_.max_epsilon)
                {
                    // The student contributes no more: it leaves, so that no round waits for it.
                    exhausted_ = true;
                    refusals_.push_back("round " + std::to_string(round_) + ": the privacy budget is reached");
                    unsubscribe("privacy_budget");
                    return;
                }
            }
            try
            {
                // The data that came since the last round reach the model now, before its computation (0.11.0).
                model_.begin_computation();
                model_.set_parameters(state_);
                // The blocks this round trains: the factor of the round when the adapters aggregate exactly.
                const std::vector<bool> trained = settings_.trained_blocks(e.body["group"].as_int(0),
                    layout_.blocks().size());
                /*
                    The blocks this round sends: the factor it trains, or in a session by fragments the fragment it
                    synchronizes, the member training every block from the state of its own (0.16.0).
                */
                const bool by_fragments = settings_.fragments_of(layout_).count() > 1;
                const std::vector<bool> sent = by_fragments ? settings_.fragment_blocks(layout_, round_) : trained;
                if (by_fragments && own_.size() != state_.size())
                {
                    own_ = state_;
                    ++own_rev_;
                }
                model_.select_blocks(trained);
                // On the documents of the computer the loss at the state of the round stays here, for the
                // window of the student alone; on the data of the master it goes with the update.
                const double measured = model_.evaluation_loss();
                const double before = privacy_.local_data ? 0.0 : measured;
                if (by_fragments)
                    model_.set_parameters(own_);
                std::vector<float> squares(layout_.size(), 0.0f);
                const long long steps = settings_.inner_steps;
                model_.train_steps(steps, settings_.curvature_every, privacy_.local_data ? nullptr : &squares);
                // Asked before the release is counted: a worker that fails here trains the round again.
                const double tokens_per_step = model_.tokens_per_step();
                std::vector<float> local;
                model_.get_parameters(local);
                std::vector<float> delta(local.size());
                if (by_fragments)
                {
                    /*
                        The outer gradient of the fragment of the round; the member keeps what it trained. A training
                        that diverged anywhere leaves nothing of it: the member starts again from the state of the
                        session, as a member without fragments does at each round, and the round fails.
                    */
                    for (float x : local)
                        if (!std::isfinite(x))
                        {
                            own_ = state_;
                            ++own_rev_;
                            throw std::runtime_error("the training of the round diverged");
                        }
                    dlib::outer_delta(layout_, sent, state_, local, delta);
                    own_ = local;
                    ++own_rev_;
                }
                else
                {
                    for (size_t i = 0; i < local.size(); ++i)
                        delta[i] = state_[i] - local[i];
                }
                if (settings_.secure_aggregation)
                {
                    // The update goes through the secure aggregation: its master reads it only within the sum. A
                    // block the round leaves as it is keeps nothing for a later round, whatever the worker did.
                    for (size_t b = 0; b < sent.size(); ++b)
                        if (!sent[b])
                        {
                            const dlib::parameter_block& block = layout_.blocks()[b];
                            std::fill(delta.begin() + static_cast<std::ptrdiff_t>(block.offset),
                                delta.begin() + static_cast<std::ptrdiff_t>(block.offset + block.size), 0.0f);
                        }
                    local_loss_ = measured;
                    local_round_ = round_;
                    trained_tokens_ += static_cast<long long>(tokens_per_step) * steps;
                    release_secure(e, delta, sent);
                    trained_round_ = round_;
                    withdrawn_round_ = -1;
                    if (!by_fragments)
                        model_.set_parameters(state_);
                    failed_rounds_ = 0;
                    return;
                }
                // Clipped always, noised as the policy asks, before compression: what leaves the
                // computer, the residual of the compression included, derives from the noisy update. A
                // round that trains one factor releases that factor alone, its norm and its noise taken on it.
                double norm = 0;
                if (settings_.block_groups.empty() && !by_fragments)
                    norm = dlib::privatize_delta(delta, settings_.clip_norm,
                        privacy_.local_data ? privacy_.noise_multiplier : 0.0, noise_);
                else
                {
                    // The part the round sends alone, its norm and its noise taken on it.
                    std::vector<float> released;
                    for (size_t b = 0; b < sent.size(); ++b)
                        if (sent[b])
                        {
                            const dlib::parameter_block& block = layout_.blocks()[b];
                            released.insert(released.end(), delta.begin() + static_cast<std::ptrdiff_t>(block.offset),
                                delta.begin() + static_cast<std::ptrdiff_t>(block.offset + block.size));
                        }
                    norm = dlib::privatize_delta(released, settings_.clip_norm,
                        privacy_.local_data ? privacy_.noise_multiplier : 0.0, noise_);
                    std::fill(delta.begin(), delta.end(), 0.0f);
                    size_t at = 0;
                    for (size_t b = 0; b < sent.size(); ++b)
                        if (sent[b])
                        {
                            const dlib::parameter_block& block = layout_.blocks()[b];
                            std::copy(released.begin() + static_cast<std::ptrdiff_t>(at),
                                released.begin() + static_cast<std::ptrdiff_t>(at + block.size),
                                delta.begin() + static_cast<std::ptrdiff_t>(block.offset));
                            at += block.size;
                        }
                }
                if (privacy_.local_data)
                    spent_.add_gaussian(privacy_.noise_multiplier);
                /*
                    What this update says of the norm of the session, so that the master can move it: one
                    when it stayed under the norm, nothing else, noised on the documents of this computer
                    and counted in what this student spends. A student whose budget is bounded spends it on
                    its updates and its votes alone: an answer noised as the session asks would cost it more
                    than an update does, and the master moves the norm with the answers of the others.
                */
                const bool answers_on_the_norm = settings_.clip_quantile > 0 &&
                    !(privacy_.local_data && privacy_.max_epsilon > 0);
                double under = 0;
                if (answers_on_the_norm)
                {
                    under = norm <= settings_.clip_norm ? 1.0 : 0.0;
                    if (privacy_.local_data)
                    {
                        under += settings_.clip_noise * noise_.get_random_gaussian();
                        // Counted as the update is, and a noise of zero leaves the budget unbounded, so
                        // that an exact answer on the documents of this computer never passes for free.
                        spent_.add_gaussian(settings_.clip_noise);
                    }
                    under = std::max(-4.0, std::min(5.0, under));
                }
                local_loss_ = measured;
                local_round_ = round_;
                trained_tokens_ += static_cast<long long>(tokens_per_step) * steps;
                dlib::compressed_delta packed;
                uplink_.encode(layout_, delta, sent, packed);
                ++uplink_rev_;
                json body = json::object();
                body["round"] = round_;
                body["digest"] = digest_hex(state_);
                // The master weighs every student alike: on local documents nothing else is sent.
                if (!privacy_.local_data)
                    body["weight"] = tokens_per_step * static_cast<double>(steps);
                // Only a session that moves its norm carries an answer on it: a peer of another version
                // reads a body it knows.
                if (answers_on_the_norm)
                    body["under"] = under;
                {
                    // The chunks of the update and its message go as one operation, until the deadline
                    // of the round: refused for good in part, or not stored in time, the update goes
                    // whole, its stored chunks removed, so that no object it left holds the share of
                    // this member on the relay, and its values return to the residual.
                    outbox_operation whole(outbox_, std::max(deadline_, now_ + 60));
                    body["delta"] = seal_object_for_master("delta", serialized(packed));
                    if (!privacy_.local_data)
                    {
                        // The curvature of the part the round sends alone in a session by fragments (0.16.0).
                        dlib::curvature_summary curvature;
                        if (by_fragments)
                            curvature.build(layout_, squares, sent);
                        else
                            curvature.build(layout_, squares);
                        body["loss"] = sendable(before);
                        body["curvature"] = seal_object_for_master("curvature", serialized(curvature));
                    }
                    send("update", body);
                    unsent_[whole.id()] = std::make_pair(round_, packed);
                    ++upload_count_;
                    upload_round_ = round_;
                    upload_bytes_ = body["delta"]["size"].as_int(0);
                    upload_curvature_bytes_ = body.contains("curvature") ? body["curvature"]["size"].as_int(0) : 0;
                }
                trained_round_ = round_;
                withdrawn_round_ = -1;
                // A member of a session by fragments keeps its own state in the model, until its next round.
                if (!by_fragments)
                    model_.set_parameters(state_);
            }
            catch (const unavailable& ex)
            {
                // A worker that fails for a while computes the round at a later step.
                if (!ex.transient())
                    failed_training();
                throw;
            }
            catch (const std::exception&)
            {
                failed_training();
                throw;
            }
            failed_rounds_ = 0;
            return;
        }
        if (settings_.consolidation.step_multipliers.empty())
            throw schema_error("evaluation in a session that evaluates no step");
        const std::vector<json>& steps = e.body["steps"].elements();
        if (steps.size() != settings_.consolidation.step_multipliers.size())
            throw schema_error("evaluation of another number of step lengths than the session");
        // The direction is kept for the decision, even by a member that does not evaluate it. One its master
        // dropped already tells of a round it rejected: the decision follows, which needs no direction.
        if (direction_round_ != round_)
        {
            const object_manifest m = object_manifest::from_json(e.body["direction"],
                expected_delta_bytes(layout_, settings_.downlink), "direction");
            dlib::compressed_delta packed;
            std::string bytes;
            try
            {
                bytes = fetch_object(m, object_key_for(epoch_key(e.epoch), m.object_id));
            }
            catch (const schema_error&)
            {
                return;
            }
            read_serialized(bytes, packed);
            if (packed.dimension() != layout_.size())
                throw schema_error("direction of another dimension");
            dlib::decode_delta(packed, direction_);
            ++direction_rev_;
            direction_round_ = round_;
        }
        // The others evaluate a round whose cohort left this member out, or whose update it could not store.
        if (skipped_round_ == round_ || withdrawn_round_ == round_)
            return;
        if (trained_round_ != round_)
            throw schema_error("evaluation of a round this student did not train");
        if (evaluated_round_ == round_)
            throw schema_error("second evaluation of the round");
        std::vector<double> losses;
        model_.set_parameters(state_);
        losses.push_back(sendable(model_.evaluation_loss()));
        for (const json& s : steps)
        {
            std::vector<float> candidate = state_;
            dlib::apply_consolidated_step(layout_, candidate, direction_, s.as_double(), e.body["trust"].as_double());
            model_.set_parameters(candidate);
            losses.push_back(sendable(model_.evaluation_loss()));
        }
        // The steps are measured on the state of the session; a member of a session by fragments goes back to its own.
        model_.set_parameters(own_.size() == state_.size() && settings_.fragments_of(layout_).count() > 1 ? own_ :
            state_);
        json body = json::object();
        body["round"] = round_;
        if (privacy_.local_data)
        {
            // A vote, randomized with the budget: the true preference with probability
            // e^eps / (e^eps + k), each other candidate with probability 1 / (e^eps + k).
            size_t vote = lowest(losses);
            if (privacy_.max_epsilon > 0)
            {
                const double k = static_cast<double>(losses.size() - 1);
                const double keep = std::exp(privacy_.vote_epsilon) / (std::exp(privacy_.vote_epsilon) + k);
                if (noise_.get_random_double() >= keep)
                {
                    size_t other = static_cast<size_t>(noise_.get_random_32bit_number() % (losses.size() - 1));
                    vote = other >= vote ? other + 1 : other;
                }
                spent_.add_pure(privacy_.vote_epsilon);
            }
            else
            {
                spent_.add_pure(std::numeric_limits<double>::infinity());
            }
            body["vote"] = static_cast<long long>(vote);
        }
        else
        {
            body["losses"] = number_array(losses);
        }
        {
            // An evaluation the relay cannot store before the deadline of the evaluations is of no use.
            const long long expires = std::max(e.body["deadline"].as_int(), now_ + 60);
            outbox_.begin_group(expires);
            send("evaluation", body);
            outbox_.end_group();
        }
        evaluated_round_ = round_;
    }

    void student_engine::on_decision(const envelope& e)
    {
        // The decision ends the secure aggregation of its round, whatever this member did of it.
        secure_member_ = secure_aggregation::member_round();
        secure_input_.clear();
        if (!have_state_ || syncing_)
            return;
        if (e.body["round"].as_int() > round_)
        {
            ask_resync("a decision after rounds this student missed");
            return;
        }
        if (e.body["round"].as_int() != round_)
            return;
        // A member that cannot reach the state of the master asks for it.
        if (e.body["accepted"].as_bool())
        {
            if (e.body.contains("direction"))
            {
                const object_manifest m = object_manifest::from_json(e.body["direction"],
                    expected_delta_bytes(layout_, settings_.downlink), "direction");
                dlib::compressed_delta packed;
                try
                {
                    read_serialized(fetch_object(m, object_key_for(epoch_key(e.epoch), m.object_id)), packed);
                }
                catch (const schema_error&)
                {
                    ask_resync("the direction of the decision is out of reach");
                    return;
                }
                if (packed.dimension() != layout_.size())
                    throw schema_error("direction of another dimension");
                dlib::decode_delta(packed, direction_);
                ++direction_rev_;
                direction_round_ = round_;
            }
            if (direction_round_ != round_)
            {
                ask_resync("a decision without its direction");
                return;
            }
            std::vector<float> next = state_;
            dlib::apply_consolidated_step(layout_, next, direction_, e.body["step"].as_double(),
                e.body["trust"].as_double());
            if (digest_hex(next) != e.body["digest"].as_string())
            {
                ask_resync("the state reached differs from the one of the master");
                return;
            }
            state_ = next;
            ++state_rev_;
        }
        else if (digest_hex(state_) != e.body["digest"].as_string())
        {
            ask_resync("the state kept differs from the one of the master");
            return;
        }
        /*
            A member of a session by fragments merges the fragment of the round, moved or left as it was, into its
            own state (0.16.0): the fragment is synchronized at every round that names it, whatever its decision.
        */
        if (settings_.fragments_of(layout_).count() > 1 && own_.size() == state_.size())
        {
            dlib::mix_parameters(layout_, settings_.fragment_blocks(layout_, round_), settings_.fragment_mixing,
                state_, own_);
            ++own_rev_;
        }
        ++round_;
    }

}
}
