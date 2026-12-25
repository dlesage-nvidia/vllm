#include "spool.hpp"
#include "FFmpegDemuxer.h"
#include <optional>
#include <pybind11/stl.h>

simplelogger::Logger* logger = simplelogger::LoggerFactory::CreateConsoleLogger();

struct BoundInput {
    explicit BoundInput(Cursor& cursor) { insist(active == nullptr,"nested input"); active=&cursor; }
    ~BoundInput() { active=nullptr; }
};

struct Metadata {
    int width, height;
    unsigned frames;
    double fps, duration;
    bool skip, index;
    std::vector<uint32_t> keys;
};

class CapturedInput {
    Descriptor pinned;
    std::optional<Metadata> metadata;
public:
    CapturedInput(const Copy& copy,std::optional<Metadata> metadata)
        : pinned(fcntl(copy.snapshot.value,F_DUPFD_CLOEXEC,0)), metadata(std::move(metadata)) {}
    int open() const {
        return ::open(("/proc/self/fd/"+std::to_string(pinned.value)).c_str(),O_CLOEXEC|O_RDONLY);
    }
    py::object for_input(int fd) const {
        auto reference=attributes(pinned.value), other=attributes(fd);
        insist(reference.st_dev==other.st_dev && reference.st_ino==other.st_ino &&
               reference.st_size==other.st_size,"not this request's snapshot");
        if (!metadata) return py::none();
        const auto& data=*metadata;
        return py::make_tuple(data.width,data.height,data.frames,data.fps,data.duration,data.keys,data.skip,data.index);
    }
};

std::unique_ptr<CapturedInput> capture(int fd,size_t limit,const py::function& check_caps) {
    Copy copy(fd,limit);
    py::gil_scoped_release unlocked;
    Progressive spool(copy,2<<20);
    spool.start();
    std::optional<Metadata> result;
    char header[8];
    const bool movie = spool.read_at(0,header,sizeof(header))==sizeof(header) && std::memcmp(header+4,"ftyp",4)==0;
    try { if (movie) {
        Cursor cursor{spool};
        BoundInput bind(cursor);
        FFmpegDemuxer demux(copy.path.c_str(),1000,true);
        if (demux.GetVideoCodec()==AV_CODEC_ID_HEVC && demux.HasGuardCandidate()) {
            {
                py::gil_scoped_acquire locked;
                check_caps(demux.GetWidth(),demux.GetHeight(),int(FFmpeg2NvCodecId(demux.GetVideoCodec())),
                           int(FFmpeg2NvChromaFormat(demux.GetChromaFormat())),demux.GetBitDepth());
            }
            auto stream=demux.GetStreamMetadata();
            std::promise<ScannedStreamMetadata> pending;
            auto completion=pending.get_future();
            demux.GetScannedStreamMetadata(pending);
            auto scanned=completion.get();
            bool proven=false;
            if (scanned.hevcTrailNEligible) {
                demux.SetPTSOffset();
                proven=demux.HasGuardedHeaderIndex();
            }
            result.emplace(Metadata{int(stream.width),int(stream.height),stream.numFrames ? stream.numFrames : scanned.numFrames,
                stream.averageFPS,stream.duration,scanned.hevcTrailNEligible,proven,std::move(scanned.keyFrameIndices)});
        }
    }} catch (const py::error_already_set&) {
        throw;
    } catch (const std::runtime_error&) {
        result.reset();
    }
    spool.finish();
    return std::make_unique<CapturedInput>(copy,std::move(result));
}

PYBIND11_MODULE(_capture_plan,module) {
    struct Unavailable : std::runtime_error {using std::runtime_error::runtime_error;};
    py::register_exception<Unavailable>(module,"CaptureUnavailable",PyExc_RuntimeError);
    py::class_<CapturedInput>(module,"CapturedInput")
        .def("open",[](const CapturedInput& data){int fd=data.open();insist(fd>=0,"snapshot open");return fd;})
        .def("metadata_for",&CapturedInput::for_input);
    module.def("capture",[](int fd,size_t limit,const py::function& check_caps) {
        try { return capture(fd,limit,check_caps); }
        catch (const py::error_already_set&) { throw; }
        catch (const std::runtime_error& error) { throw Unavailable(error.what()); }
    });
}
