#pragma once
#include <algorithm>
#include <cerrno>
#include <atomic>
#include <future>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/sendfile.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

inline void insist(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

struct Descriptor {
    int value;
    explicit Descriptor(int value) : value(value) { insist(value >= 0, "descriptor creation"); }
    ~Descriptor() { close(value); }
    Descriptor(const Descriptor&) = delete;
    Descriptor& operator=(const Descriptor&) = delete;
};

inline auto attributes(int fd) {
    struct stat info{};
    insist(fstat(fd, &info) == 0 && S_ISREG(info.st_mode) && info.st_size > 0 && info.st_size <= 4294967296LL, "unsupported source");
    return info;
}

inline void transfer(int dest, int source, off_t begin, off_t end) {
    insist(lseek(dest,begin,SEEK_SET)==begin,"dest offset");
    while (begin < end) {
        auto result = sendfile(dest,source,&begin,end-begin);
        if (result < 0 && errno == EINTR) continue;
        insist(result > 0,"incomplete transfer");
    }
}

struct Copy {
    Descriptor source, snapshot;
    struct stat before;
    std::string path;
    explicit Copy(int source_fd, size_t limit) : source(fcntl(source_fd,F_DUPFD_CLOEXEC,0)),
        snapshot(memfd_create("request",MFD_ALLOW_SEALING|MFD_CLOEXEC)), before(attributes(source.value)),
        path("/proc/self/fd/"+std::to_string(snapshot.value)) { insist(size_t(before.st_size)<=limit,"source exceeds request limit"); }

    void finish() {
        const auto after=attributes(source.value);
        auto same=[](timespec left,timespec right) { return left.tv_sec==right.tv_sec && left.tv_nsec==right.tv_nsec; };
        insist(before.st_size==after.st_size && same(before.st_mtim,after.st_mtim) && same(before.st_ctim,after.st_ctim),"input changed");
        insist(attributes(snapshot.value).st_size==after.st_size,"incomplete copy");
        constexpr int seals=F_SEAL_WRITE|F_SEAL_SHRINK|F_SEAL_GROW|F_SEAL_SEAL;
        insist(fcntl(snapshot.value,F_ADD_SEALS,seals)==0 && fcntl(snapshot.value,F_GET_SEALS)==seals,"unsealed snapshot");
    }
};

struct Progressive {
    Copy& copy;
    const size_t chunk;
    Descriptor reader_output;
    std::vector<std::once_flag> filled;
    std::atomic<bool> cancelled{false}, failed{false};
    std::future<void> copier;

    Progressive(Copy& source, size_t extent) : copy(source), chunk(extent),
        reader_output(open(copy.path.c_str(), O_WRONLY | O_CLOEXEC)),
        filled((copy.before.st_size + chunk - 1) / chunk) {}

    void ensure(size_t index, bool reader) {
        std::call_once(filled.at(index), [&] {
            const off_t begin = index * chunk;
            try {
                transfer(reader ? reader_output.value : copy.snapshot.value, copy.source.value,
                         begin, std::min<off_t>(begin + chunk, copy.before.st_size));
            } catch (...) { failed = true; }
        });
        insist(!failed, "incomplete capture");
    }

    void start() {
        copier = std::async(std::launch::async, [this] {
            for (size_t index = 0; index < filled.size() && !cancelled; ++index) ensure(index, false);
        });
    }
    ~Progressive() { cancelled = true; if (copier.valid()) copier.wait(); }
    void finish() { copier.get(); insist(!failed, "incomplete capture"); copy.finish(); }

    ssize_t read_at(off_t offset, void* buf,size_t size) {
        insist(offset>=0,"negative read");
        if (offset>=copy.before.st_size || !size) return 0;
        size=std::min<size_t>(size,copy.before.st_size-offset);
        for(size_t idx=offset/chunk;idx<=(offset+size-1)/chunk;++idx) ensure(idx,true);
        ssize_t count;
        do { count=pread(copy.snapshot.value,buf,size,offset); } while (count<0 && errno==EINTR);
        insist(count>0,"private snapshot read");
        return count;
    }
};

struct Cursor {
    Progressive& spool;
    off_t position=0;
    ssize_t read(void* buf,size_t size) { auto count=spool.read_at(position,buf,size); position+=count; return count; }
    off_t seek(off_t offset,int origin) {
        auto base=origin==SEEK_SET?0:origin==SEEK_CUR?position:origin==SEEK_END?spool.copy.before.st_size:-1;
        off_t proposed;
        if (base<0 || __builtin_add_overflow(base,offset,&proposed) || proposed<0) return -1;
        return position=proposed;
    }
};

inline thread_local Cursor* active=nullptr;

inline FILE* open_table_file(const char* path) {
    if (!active) return fopen(path,"rb");
    insist(path==active->spool.copy.path,"wrong table source");
    auto cursor=std::make_unique<Cursor>(Cursor{active->spool});
    cookie_io_functions_t funcs{};
    funcs.read=[](void* raw,char* dest,size_t size)->ssize_t {try {return static_cast<Cursor*>(raw)->read(dest,size);} catch (...) {errno=EIO;return -1;}};
    funcs.seek=[](void* raw,off64_t* offset,int origin)->int {auto pos=static_cast<Cursor*>(raw)->seek(*offset,origin);if(pos<0)return -1;*offset=pos;return 0;};
    funcs.close=[](void* raw)->int {delete static_cast<Cursor*>(raw);return 0;};
    auto* stream=fopencookie(cursor.get(),"rb",funcs);
    if (stream) cursor.release();
    return stream;
}
