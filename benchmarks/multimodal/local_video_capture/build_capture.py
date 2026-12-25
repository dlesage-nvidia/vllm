import argparse
import hashlib
import platform
import shlex
import shutil
import subprocess
import sysconfig
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(codec, tree, output):
    root = Path(__file__).resolve().parent
    header = codec/'src/VideoCodecSDKUtils/helper_classes/Utils/FFmpegDemuxer.h'
    if digest(header) != '0bdb7bbe019ae9dd205a9cbc75fc5c247d04982fd00c744f7fb81297a76aff50':
        raise ValueError('Build the matched PyNvVideoCodec 3.0 decoder and wrapper with both patches first')
    tree = tree.resolve()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    shadow = output/header.name
    subprocess.run(['patch', '--batch', '--fuzz=0', '-o', shadow, header.resolve(), '-i', root/'private-demux-header.patch'], check=True)
    assert digest(shadow) == 'a023840ba566b9b58832a1519dc9bae153b5f550cf0c8309924f10c55c866419'
    shutil.copyfile(root/'capture.cpp', output/'capture.cpp')
    shutil.copyfile(root/'spool.hpp', output/'spool.hpp')
    commands = subprocess.check_output(['ninja','-t','commands'], cwd=tree, text=True)
    args = shlex.split(next(line for line in commands.splitlines() if line.endswith('/src/SimpleDecoder.cpp')))
    lib = codec.resolve()/'external/ffmpeg/lib'/platform.machine()
    assert lib.is_dir()
    subprocess.run([args[0],f'-I{output}',*args[1:args.index('-MD')],'-Wno-error','-fPIC','-shared',output/'capture.cpp',
                    f'-L{lib}',f'-Wl,-rpath,{lib}','-lavformat','-lavutil',f'-lpython{sysconfig.get_config_var("VERSION")}',
                    '-pthread','-o',output/'_capture_plan.so'], cwd=tree, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for location in ('codec','tree','output'): parser.add_argument(location, type=Path)
    settings = parser.parse_args()
    build(settings.codec,settings.tree,settings.output)
