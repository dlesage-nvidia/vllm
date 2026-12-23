#include "PyNvVideoCodec_3.0.0/src/VideoCodecSDKUtils/helper_classes/Utils/HevcFixedParameterSets.h"

#include <cassert>
#include <vector>

int main() {
  const std::vector<uint8_t> hvcc{
      1,  1,   96,  0,   0,   0,   144, 0,   0,   0,   0,   0,  60,  240,
      0,  252, 253, 248, 248, 0,   0,   15,  3,   32,  0,   1,  0,   24,
      64, 1,   12,  1,   255, 255, 1,   96,  0,   0,   3,   0,  144, 0,
      0,  3,   0,   0,   3,   0,   60,  149, 152, 9,   33,  0,  1,   0,
      42, 66,  1,   1,   1,   96,  0,   0,   3,   0,   144, 0,  0,   3,
      0,  0,   3,   0,   60,  160, 10,  8,   12,  22,  89,  89, 146, 147,
      11, 192, 90,  2,   0,   0,   3,   0,   2,   0,   0,   3,  0,   48,
      16, 34,  0,   1,   0,   6,   68,  1,   192, 115, 193, 137};
  hevc_trail_n::FixedParameterSets config;
  assert(config.Initialize(hvcc.data(), hvcc.size()));
  for (size_t length = 0; length < hvcc.size(); ++length) {
    hevc_trail_n::FixedParameterSets truncated;
    assert(!truncated.Initialize(hvcc.data(), length));
  }

  const std::vector<uint8_t> picture{0, 0, 0, 3, 0, 1, 0xc0};
  assert(config.CheckPacket(picture.data(), picture.size()));
  auto multislice = picture;
  multislice.insert(multislice.end(), {0, 0, 0, 3, 0, 1, 0x40});
  assert(config.CheckPacket(multislice.data(), multislice.size()));
  multislice.back() = 0xc0;
  assert(!config.CheckPacket(multislice.data(), multislice.size()));

  std::vector<uint8_t> repeated{0, 0, 0, 6};
  repeated.insert(repeated.end(), hvcc.end() - 6, hvcc.end());
  repeated.insert(repeated.end(), picture.begin(), picture.end());
  assert(config.CheckPacket(repeated.data(), repeated.size()));
  repeated[9] ^= 1;
  assert(!config.CheckPacket(repeated.data(), repeated.size()));

  auto changed = picture;
  changed.back() = 0xa0;
  assert(!config.CheckPacket(changed.data(), changed.size()));
  changed = picture;
  changed[5] = 2;
  assert(!config.CheckPacket(changed.data(), changed.size()));
  changed = picture;
  changed[3] = 4;
  assert(!config.CheckPacket(changed.data(), changed.size()));

  const uint8_t trailN[]{0, 0, 1, 0, 1, 0xc0};
  const unsigned offsets[]{0};
  assert(hevc_trail_n::CanSkipPicture(true, false, false, false, 99, 100,
                                      trailN, sizeof(trailN), offsets, 1));
  assert(!hevc_trail_n::CanSkipPicture(true, false, false, false, 100, 100,
                                       trailN, sizeof(trailN), offsets, 1));
  hevc_trail_n::SeekTimestampEpoch epoch;
  epoch.Reset(true);
  assert(epoch.Submit(true, true));
  assert(!epoch.Submit(true, false));
  assert(!epoch.Submit(true, true));
  epoch.Reset(false);
  assert(!epoch.Submit(true, true));
}
