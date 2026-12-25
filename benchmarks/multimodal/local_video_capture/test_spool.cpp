#include "spool.hpp"
#include <cassert>
#include <filesystem>

constexpr size_t extent = 1U << 16;
const std::vector<char> original = [] {
    std::vector<char> data(extent * 4 + 1);
    for (size_t index = 0; index < data.size(); ++index)
        data[index] = static_cast<char>((index % 251) ^ (index / extent));
    return data;
}();

void reset(int descriptor) {
    assert(ftruncate(descriptor, original.size()) == 0);
    assert(pwrite(descriptor, original.data(), original.size(), 0) == ssize_t(original.size()));
}

void verify(Progressive& spool, size_t offset, size_t size) {
    std::vector<char> buffer(size);
    size_t expected = std::min(size, original.size() - offset);
    assert(spool.read_at(offset, buffer.data(), buffer.size()) == ssize_t(expected));
    assert(std::equal(buffer.begin(), buffer.begin() + expected, original.begin() + offset));
}

template<class Callback> void rejects(Callback callback) {
    bool rejected = false;
    try { callback(); } catch (const std::runtime_error&) { rejected = true; }
    assert(rejected);
}

size_t descriptors() {
    return std::distance(std::filesystem::directory_iterator("/proc/self/fd"), {});
}

int main() {
    Descriptor source(memfd_create("input", MFD_CLOEXEC));
    size_t baseline = descriptors();
    for (size_t iteration = 0; iteration < 40; ++iteration) {
        reset(source.value);
        {
            Copy copy(source.value, original.size());
            Progressive spool(copy, extent);
            spool.start();
            verify(spool, original.size() - 2, 8);
            verify(spool, extent - 1, extent * 2 + 2);
            verify(spool, original.size(), 1);
            spool.finish();
            verify(spool, 0, original.size());
            assert(fcntl(copy.snapshot.value, F_GET_SEALS) == (F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL));
        }
        {
            Copy copy(source.value, original.size());
            Progressive spool(copy, extent);
            verify(spool, extent - 4, 8);
            assert(pwrite(source.value, "changed!", 8, extent - 4) == 8);
            verify(spool, extent - 4, 8);
            assert(ftruncate(source.value, 2 * extent) == 0);
            spool.start();
            rejects([&] { spool.finish(); });
            assert(fcntl(copy.snapshot.value, F_GET_SEALS) == 0);
        }
        reset(source.value);
        {
            Copy copy(source.value, original.size());
            Progressive spool(copy, extent);
            spool.start();
        }
        assert(descriptors() == baseline);
    }
    puts("40 rounds: cross-extent reads, EOF, immutable bytes, truncation, cancellation, no leaked descriptors");
}
