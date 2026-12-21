// Bounded, owner-partitioned prefix snapshots. Storage policy keeps CUDA images
// device-local in production and permits a byte-vector CPU engine in tests.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// Reserve unmapped elastic-KV growth plus driver/graph headroom (1 GiB,
// matching KvElastic's kDriverKeepBytes) before sizing the device snapshot
// pool so parked prefix snapshots never force elastic KV to reclaim experts.
inline constexpr size_t kLsQ4DeviceKvHeadroom = size_t{1} << 30;
inline constexpr size_t kLsQ4HostRamFloorCap = size_t{10} << 30;

inline size_t ls_q4_device_snap_limit(size_t free_vram, size_t kv_unmapped,
                                      size_t driver_keep = kLsQ4DeviceKvHeadroom) {
    const size_t reserve = kv_unmapped > SIZE_MAX - driver_keep
                               ? SIZE_MAX
                               : kv_unmapped + driver_keep;
    if (free_vram <= reserve) return 0;
    return (free_vram - reserve) / 2;
}

// Bound pinned host snapshots to half of effective Linux MemAvailable while
// preserving a host-RAM safety floor (min(10 GiB, MemTotal / 4)) so pinned
// snapshots never starve the OS or trip host memory guards. `held_bytes` adds
// back pinned snapshots already held by this worker when recomputing live.
// Linux MemAvailable includes reclaimable page cache. A reported zero is a real limit.
inline size_t ls_q4_host_snap_limit(std::istream& meminfo, size_t fallback_limit,
                                    size_t held_bytes = 0) {
    std::string line;
    bool have_avail = false, have_total = false;
    size_t avail_bytes = 0, total_bytes = 0;
    auto parse_kb = [](const std::string& row_str, size_t& out) -> bool {
        std::istringstream row(row_str);
        std::string key, unit, extra;
        int64_t kb;
        if (row >> key >> kb >> unit && unit == "kB" && !(row >> extra) &&
            kb >= 0 && static_cast<uint64_t>(kb) <= SIZE_MAX / 1024) {
            out = static_cast<size_t>(kb) * 1024;
            return true;
        }
        return false;
    };
    while (std::getline(meminfo, line)) {
        if (line.compare(0, 9, "MemTotal:") == 0) {
            have_total = parse_kb(line, total_bytes);
        } else if (line.compare(0, 13, "MemAvailable:") == 0) {
            have_avail = parse_kb(line, avail_bytes);
            if (!have_avail) return fallback_limit;
        }
    }
    if (!have_avail) return fallback_limit;
    const size_t effective = held_bytes > SIZE_MAX - avail_bytes
                                 ? SIZE_MAX
                                 : avail_bytes + held_bytes;
    size_t cap = effective / 2;
    if (have_total && total_bytes > 0) {
        const size_t floor_bytes = std::min(kLsQ4HostRamFloorCap, total_bytes / 4);
        const size_t above_floor = effective > floor_bytes ? effective - floor_bytes : 0;
        cap = std::min(cap, above_floor);
    }
    return cap;
}

struct LsQ4HostImage {
    std::vector<uint8_t> bytes;
    size_t size() const { return bytes.size(); }
};

template<class Storage = LsQ4HostImage>
class LsQ4Images {
public:
    static constexpr size_t slot_count = 16;
    static constexpr size_t default_byte_limit = 256u * 1024u * 1024u;

    void set_owner(const std::array<uint8_t, 32>& owner, uint64_t epoch) {
        tagged_ = true;
        owner_ = owner;
        epoch_ = epoch;
    }
    void clear_owner() {
        tagged_ = false;
        owner_.fill(0);
        epoch_ = 0;
    }
    void set_byte_limit(size_t limit) { byte_limit_ = limit; }
    size_t byte_limit() const { return byte_limit_; }
    bool has_exact(const int32_t* ids, int n) const { return find_exact(ids, n) >= 0; }

    // Longest restore-eligible prefix length (exact match or the longest
    // chunk-aligned boundary), without mutating LRU state. Mirrors the
    // candidate rule in restore() so a caller with multiple stores can
    // pick the winner before paying a restore.
    int match_len(const int32_t* ids, int n, int chunk) const {
        if (!ids || n <= 0 || chunk <= 0) return 0;
        const int boundary = n < chunk ? n : n - n % chunk;
        int best = 0;
        for (const Entry& e : entries_) {
            const int len = static_cast<int>(e.ids.size());
            if (!matches_owner(e) || len <= 0 ||
                (len != n && (!e.boundary || len > boundary || len % chunk != 0)) ||
                len <= best || !std::equal(e.ids.begin(), e.ids.end(), ids)) continue;
            best = len;
        }
        return best;
    }

    // Evict LRU entries until a `bytes`-sized image fits under the cap.
    // save() runs its capture callback — which allocates the image —
    // before it evicts, so admission without reserve() peaks at
    // old_bytes + new_bytes. Any entry may go, including an exact
    // same-key image: save() then reinserts it, which is what keeps the
    // transient peak inside the configured budget.
    // Evict oldest LRU entries until byte_count() <= byte_limit_.
    size_t trim_to_limit() {
        size_t evicted = 0;
        size_t total = byte_count();
        while (total > byte_limit_) {
            const int victim = lru_except(-1);
            if (victim < 0) break;
            total -= entries_[victim].image.size();
            entries_[victim] = Entry{};
            ++evicted;
        }
        return evicted;
    }

    bool reserve(size_t bytes) {
        if (bytes > byte_limit_) return false;
        size_t total = byte_count();
        while (total > byte_limit_ || bytes > byte_limit_ - total) {
            const int victim = lru_except(-1);
            if (victim < 0) return false;
            total -= entries_[victim].image.size();
            entries_[victim] = Entry{};
        }
        return true;
    }

    template<class Capture>
    bool save(const int32_t* ids, int n, int first, bool boundary, Capture&& capture) {
        if (!ids || n <= 0 || byte_limit_ == 0) return false;
        Storage fresh{};
        if (!capture(fresh, byte_limit_) || fresh.size() == 0 || fresh.size() > byte_limit_) return false;
        const int same = find_exact(ids, n);
        size_t total = byte_count() - (same >= 0 ? entries_[same].image.size() : 0);
        while (total > byte_limit_ || fresh.size() > byte_limit_ - total ||
               (same < 0 && live_count() >= slot_count)) {
            const int victim = lru_except(same);
            if (victim < 0) return false;
            total -= entries_[victim].image.size();
            entries_[victim] = Entry{};
        }
        const int slot = same >= 0 ? same : empty_slot();
        if (slot < 0) return false;
        Entry& e = entries_[slot];
        e.ids.assign(ids, ids + n);
        using std::swap;
        swap(e.image, fresh);
        e.first = first;
        e.boundary = boundary;
        e.tagged = tagged_;
        e.owner = owner_;
        e.epoch = epoch_;
        touch(e);
        return true;
    }

    template<class Apply>
    bool restore(const int32_t* ids, int n, int chunk, int& reused, int& first, Apply&& apply,
                 bool* attempted = nullptr) {
        if (attempted) *attempted = false;
        if (!ids || n <= 0 || chunk <= 0) return false;
        const int boundary = n < chunk ? n : n - n % chunk;
        for (;;) {
            int best = -1;
            for (size_t i = 0; i < entries_.size(); ++i) {
                const Entry& e = entries_[i];
                const int len = static_cast<int>(e.ids.size());
                if (!matches_owner(e) || len <= 0 ||
                    (len != n && (!e.boundary || len > boundary || len % chunk != 0)) ||
                    (best >= 0 && len <= static_cast<int>(entries_[best].ids.size())) ||
                    !std::equal(e.ids.begin(), e.ids.end(), ids)) continue;
                best = static_cast<int>(i);
            }
            if (best < 0) return false;
            Entry& e = entries_[best];
            const int len = static_cast<int>(e.ids.size());
            if (attempted) *attempted = true;
            if (!apply(e.image, len)) {
                e = Entry{};
                continue;
            }
            reused = len;
            first = e.first;
            touch(e);
            return true;
        }
    }

    template<class Apply>
    bool restore_exact(const int32_t* ids, int n, int& first, Apply&& apply) {
        const int i = find_exact(ids, n);
        if (i < 0) return false;
        Entry& e = entries_[i];
        if (!apply(e.image, n)) {
            e = Entry{};
            return false;
        }
        first = e.first;
        touch(e);
        return true;
    }

    size_t byte_count() const {
        size_t n = 0;
        for (const Entry& e : entries_) n += e.image.size();
        return n;
    }
    size_t size() const { return live_count(); }

private:
    struct Entry {
        std::vector<int32_t> ids;
        Storage image{};
        std::array<uint8_t, 32> owner{};
        uint64_t epoch = 0;
        uint64_t used = 0;
        int first = 0;
        bool tagged = false;
        bool boundary = false;
    };
    bool tagged_ = false;
    // No lease state here: LsQ4Prefix owns the single active protocol lease.
    std::array<uint8_t, 32> owner_{};
    uint64_t epoch_ = 0;
    uint64_t clock_ = 0;
    size_t byte_limit_ = default_byte_limit;
    std::array<Entry, slot_count> entries_{};

    bool matches_owner(const Entry& e) const {
        return e.tagged == tagged_ && (!tagged_ || (e.epoch == epoch_ && e.owner == owner_));
    }
    int find_exact(const int32_t* ids, int n) const {
        if (!ids || n <= 0) return -1;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const Entry& e = entries_[i];
            if (matches_owner(e) && e.ids.size() == static_cast<size_t>(n) &&
                std::equal(e.ids.begin(), e.ids.end(), ids)) return static_cast<int>(i);
        }
        return -1;
    }
    int empty_slot() const {
        for (size_t i = 0; i < entries_.size(); ++i) if (entries_[i].image.size() == 0) return static_cast<int>(i);
        return -1;
    }
    int lru_except(int except) const {
        int victim = -1;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (static_cast<int>(i) == except || entries_[i].image.size() == 0) continue;
            if (victim < 0 || entries_[i].used < entries_[victim].used) victim = static_cast<int>(i);
        }
        return victim;
    }
    size_t live_count() const {
        size_t n = 0;
        for (const Entry& e : entries_) n += e.image.size() != 0;
        return n;
    }
    void touch(Entry& e) { e.used = ++clock_; }
};
