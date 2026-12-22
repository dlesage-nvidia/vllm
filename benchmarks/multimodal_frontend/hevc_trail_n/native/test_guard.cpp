#include "PyNvVideoCodec_3.0.0/src/VideoCodecSDKUtils/helper_classes/Utils/HevcTrailNSkip.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <vector>

int main() {
  using hevc_trail_n::SingleTemporalLayerConfiguration;
  const std::vector<uint8_t> hvcc{
      1,  1,   96,  0,   0,   0,   144, 0,   0,   0,   0,   0,  60,  240,
      0,  252, 253, 248, 248, 0,   0,   15,  3,   160, 0,   1,  0,   24,
      64, 1,   12,  1,   255, 255, 1,   96,  0,   0,   3,   0,  144, 0,
      0,  3,   0,   0,   3,   0,   60,  149, 152, 9,   161, 0,  1,   0,
      42, 66,  1,   1,   1,   96,  0,   0,   3,   0,   144, 0,  0,   3,
      0,  0,   3,   0,   60,  160, 10,  8,   12,  22,  89,  89, 146, 147,
      11, 192, 90,  2,   0,   0,   3,   0,   2,   0,   0,   3,  0,   48,
      16, 162, 0,   1,   0,   6,   68,  1,   192, 115, 193, 137};
  assert(SingleTemporalLayerConfiguration(hvcc.data(), hvcc.size()));
  for (size_t length = 0; length < hvcc.size(); ++length)
    assert(!SingleTemporalLayerConfiguration(hvcc.data(), length));
  for (const auto& change :
       std::array<std::array<unsigned, 2>, 11>{{{0, 0},
                                                {21, 0},
                                                {21, 16},
                                                {22, 2},
                                                {23, 32},
                                                {25, 0},
                                                {27, 255},
                                                {30, 13},
                                                {31, 3},
                                                {58, 3},
                                                {57, 9}}}) {
    auto malformed = hvcc;
    malformed[change[0]] = change[1];
    assert(
        !SingleTemporalLayerConfiguration(malformed.data(), malformed.size()));
  }
  auto anotherSps = hvcc;
  anotherSps[54] = 2;
  anotherSps.insert(anotherSps.begin() + 99, {0, 4, 66, 1, 3, 1});
  assert(
      !SingleTemporalLayerConfiguration(anotherSps.data(), anotherSps.size()));
  auto shortVps = hvcc;
  shortVps[27] = 6;
  shortVps.erase(shortVps.begin() + 34, shortVps.begin() + 52);
  assert(!SingleTemporalLayerConfiguration(shortVps.data(), shortVps.size()));

  std::vector<uint8_t> stsd(94);
  stsd[7] = 1;
  stsd[11] = 86;
  stsd[12] = 'h';
  stsd[13] = 'v';
  stsd[14] = 'c';
  stsd[15] = '1';
  auto matches = [&](const std::vector<uint8_t>& expected) {
    return hevc_trail_n::SingleHvc1SampleEntry(
        stsd.data(), stsd.size(), expected.data(), expected.size());
  };
  assert(!matches(hvcc));
  auto appendConfig = [&] {
    stsd.insert(stsd.end(), {0, 0, 0, static_cast<uint8_t>(hvcc.size() + 8),
                             'h', 'v', 'c', 'C'});
    stsd.insert(stsd.end(), hvcc.begin(), hvcc.end());
    stsd[10] = static_cast<uint8_t>((stsd.size() - 8) >> 8);
    stsd[11] = static_cast<uint8_t>(stsd.size() - 8);
  };
  appendConfig();
  assert(matches(hvcc));
  auto differs = hvcc;
  differs[12] ^= 1;
  assert(!matches(differs));
  stsd[7] = 2;
  assert(!matches(hvcc));
  stsd[7] = 1;
  stsd[14] = 'e';
  assert(!matches(hvcc));
  stsd[14] = 'c';
  appendConfig();
  assert(!matches(hvcc));

  std::array<uint8_t, 32> stsc{0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 1,
                               0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 1};
  assert(hevc_trail_n::ReferencesFirstSampleEntry(stsc.data(), stsc.size()));
  auto incomplete = hvcc;
  for (size_t array : {23, 52, 99}) incomplete[array] &= 127;
  stsd.resize(94);
  std::memcpy(stsd.data() + 12, "hev1", 4);
  appendConfig();
  std::copy(incomplete.begin(), incomplete.end(),
            stsd.end() - incomplete.size());
  auto candidate = [&] {
    return hevc_trail_n::Hev1MetadataCandidate(
        stsd.data(), stsd.size(), stsc.data(), stsc.size(), incomplete.data(),
        incomplete.size());
  };
  assert(
      !SingleTemporalLayerConfiguration(incomplete.data(), incomplete.size()));
  assert(candidate());
  stsd.back() ^= 1;
  assert(!candidate());
  stsd.back() ^= 1;
  std::memcpy(stsd.data() + 12, "hvc1", 4);
  assert(!candidate());
  std::memcpy(stsd.data() + 12, "hev1", 4);
  stsc[31] = 2;
  assert(!candidate());
  assert(!hevc_trail_n::ReferencesFirstSampleEntry(stsc.data(), stsc.size()));
  assert(
      !hevc_trail_n::ReferencesFirstSampleEntry(stsc.data(), stsc.size() - 1));

  hevc_trail_n::SeekTimestampEpoch epoch;
  assert(!epoch.Submit(true, true));
  epoch.Reset(true);
  assert(epoch.Submit(true, true));
  assert(!epoch.Submit(true, false));
  assert(!epoch.Submit(true, true));
  epoch.Reset(false);
  assert(!epoch.Submit(true, true));
  epoch.Reset(true);
  assert(!epoch.Submit(false, true));
  assert(!epoch.Submit(true, true));
  epoch.Reset(true);
  assert(epoch.Submit(true, true));

  using hevc_trail_n::AllSlicesAreBaseLayerTrailN;
  std::array<uint8_t, 13> picture{0, 0, 1, 0, 1, 128, 0, 0, 0, 1, 0, 1, 128};
  unsigned offsets[]{0, 6};
  assert(
      AllSlicesAreBaseLayerTrailN(picture.data(), picture.size(), offsets, 2));
  auto canSkip = [&](bool eligible, bool zeroLatency, bool field, bool intra,
                     int64_t pts) {
    return hevc_trail_n::CanSkipPicture(eligible, zeroLatency, field, intra,
                                        pts, 200, picture.data(),
                                        picture.size(), offsets, 2);
  };
  assert(canSkip(true, false, false, false, 100));
  assert(!canSkip(false, false, false, false, 100));
  assert(!canSkip(true, true, false, false, 100));
  assert(!canSkip(true, false, true, false, 100));
  assert(!canSkip(true, false, false, true, 100));
  assert(!canSkip(true, false, false, false, 0));
  assert(!canSkip(true, false, false, false, INT64_MIN));
  assert(!canSkip(true, false, false, false, 200));
  assert(!canSkip(true, false, false, false, 201));
  assert(!AllSlicesAreBaseLayerTrailN(picture.data(), picture.size() - 1,
                                      offsets, 2));
  picture[11] = 2;
  assert(
      !AllSlicesAreBaseLayerTrailN(picture.data(), picture.size(), offsets, 2));
  picture[11] = 1;
  picture[10] = 2;
  assert(
      !AllSlicesAreBaseLayerTrailN(picture.data(), picture.size(), offsets, 2));
  picture[10] = 0;
  offsets[1] = 5;
  assert(
      !AllSlicesAreBaseLayerTrailN(picture.data(), picture.size(), offsets, 2));
  offsets[1] = 1000;
  assert(
      !AllSlicesAreBaseLayerTrailN(picture.data(), picture.size(), offsets, 2));
}
