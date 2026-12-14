// Exercise mixed verification widths and rollback on real weights with fixed
// histories. Compare on the entire target vocabulary. The standard reference
// uses groups of at most eight positions. Wide tests compare two groupings of
// the same rows under the same FP16 arithmetic, including draft features.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/models/qwen/hip/executor.hpp"
using Token = gufo::tokenization::TokenId;
using Executor = gufo::hip::QwenGpuExecutor;
using Item = gufo::hip::QwenGpuVerificationItem;
using Chunk = std::vector<Token>;
struct Compare {
  std::fstream file;
  std::ofstream record;
  bool read;
  std::vector<float> ref;
  explicit Compare(const char* path, bool compare)
      : file(path,
             std::ios::binary |
                 (compare ? std::ios::in : (std::ios::out | std::ios::trunc))),
        read(compare) {
    if (!file)
      throw std::runtime_error("bad reference path");
    if (const char* save = std::getenv("SAVE_LOGITS")) {
      record.open(save, std::ios::binary);
      if (!record)
        throw std::runtime_error("bad logits copy path");
    }
    if (read)
      std::cout << "case,row,kind,context,width,target,ref_top,top,byte_equal,"
                   "rmse,mae,max,kl,ref_nll,nll,margin\n";
  }
  void operator()(int case_id, int row, const std::string& kind, int context,
                  int width, Token next, std::span<const float> logits) {
    const size_t n = logits.size();
    if (n < 100000 || next >= n ||
        !std::ranges::all_of(logits, [](float x) { return std::isfinite(x); }))
      throw std::runtime_error("bad verification logits");
    int metadata[] = {case_id,
                      row,
                      context,
                      width,
                      static_cast<int>(next),
                      static_cast<int>(n)};
    if (record.is_open() && !record.write((char*)metadata, sizeof(metadata))
                                 .write((char*)logits.data(), n * 4))
      throw std::runtime_error("logits dump failed");
    if (!read) {
      if (!file.write((char*)metadata, sizeof(metadata))
               .write((char*)logits.data(), n * 4))
        throw std::runtime_error("write failed");
      return;
    }
    int saved[6];
    ref.resize(n);
    if (!file.read((char*)saved, sizeof(saved))
             .read((char*)ref.data(), n * 4) ||
        std::memcmp(metadata, saved, sizeof(saved)))
      throw std::runtime_error("different fixture");
    auto top = std::max_element(logits.begin(), logits.end()) - logits.begin();
    auto rt = std::max_element(ref.begin(), ref.end()) - ref.begin();
    double sa = 0, sb = 0, l = 0, sq = 0, ma = 0, maxd = 0, second = -1e30;
    for (size_t i = 0; i < n; i++) {
      const double a = double(ref[i]) - ref[rt],
                   b = double(logits[i]) - logits[top];
      const double ea = std::exp(a), d = double(ref[i]) - logits[i];
      sa += ea;
      sb += std::exp(b);
      l += ea * (a - b);
      sq += d * d;
      ma += std::abs(d);
      maxd = std::max(maxd, std::abs(d));
      if (i != static_cast<size_t>(rt))
        second = std::max(second, a);
    }
    const double kl = l / sa + std::log(sb / sa);
    const double na = std::log(sa) + ref[rt] - ref[next],
                 nb = std::log(sb) + logits[top] - logits[next];
    std::cout << case_id << ',' << row << ',' << kind << ',' << context << ','
              << width << ',' << next << ',' << rt << ',' << top << ','
              << (std::memcmp(ref.data(), logits.data(), n * 4) == 0) << ','
              << std::sqrt(sq / n) << ',' << ma / n << ',' << maxd << ',' << kl
              << ',' << na << ',' << nb << ',' << -second << '\n';
  }
};
int main(int argc, char** argv) try {
  if (argc < 5) {
    std::cerr << "usage: dflash2_logits MODEL REFERENCE "
                 "ref|compare|wide-split|wide-batch HISTORIES [--single | CAP "
                 "FEATURES]\n";
    return 1;
  }
  const std::string mode(argv[3]);
  const bool serial = mode == "ref";
  const bool split = mode == "wide-split";
  const bool wide = split || mode == "wide-batch";
  const bool single = !wide && argc == 6 && std::string(argv[5]) == "--single";
  if (!wide && !single && argc != 5)
    throw std::runtime_error("expected --single or no extra arguments");
  if (!wide && !serial && mode != "compare")
    throw std::runtime_error("invalid check mode");
  if (wide && argc != 7)
    throw std::runtime_error(
        "wide check needs a row budget and feature output");
  Compare check(argv[2], !serial && !split);
  std::ofstream features;
  if (wide) {
    features.open(argv[6], std::ios::binary);
    if (!features)
      throw std::runtime_error("bad feature path");
  }
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(argv[1], &error);
  if (!reader)
    throw std::runtime_error(error);
  auto model = gufo::hip::QwenGpuModel::CreateFromGguf(
      std::shared_ptr<const gufo::core::GgufReader>(std::move(reader)), &error);
  if (!model)
    throw std::runtime_error(error);
  constexpr std::array<std::uint32_t, 5> layers{6, 20, 34, 48, 62};
  const int n = single ? 1 : 8;
  std::vector<std::unique_ptr<Executor>> ex(n);
  std::vector<std::unique_ptr<gufo::hip::QwenGpuSnapshot>> snap(n);
  std::vector<Chunk> ids(n);
  std::vector<unsigned> pre(n);
  std::ifstream prompts(argv[4]);
  for (int i = 0; i < n; ++i) {
    auto& e = ex[i];
    e = std::make_unique<Executor>(model, 2048);
    e->SetPromptHiddenCapture(true, layers);
    std::string s;
    if (!std::getline(prompts, s) || s.empty())
      throw std::runtime_error("missing input history");
    ids[i] = e->GetTokenizer().Encode(s);
    pre[i] = (!single && i < 4 ? 40U + 33 * i : 1019U);
    if (ids[i].size() < pre[i] + 68)
      throw std::runtime_error("fixture too short " +
                               std::to_string(ids[i].size()));
    (void)e->ForwardPromptBatch(std::span(ids[i]).first(pre[i]));
    snap[i] = e->SaveSnapshot(pre[i]);
    check(-1, i, "prompt", pre[i], pre[i], ids[i][pre[i]], e->CopyLastLogits());
  }
  std::vector<std::vector<unsigned>> configs{{4, 4, 4, 4},
                                             {4, 4, 4, 4, 4, 4, 4, 4},
                                             {2, 3, 5, 8},
                                             {1, 2, 3, 4, 5, 6, 7, 8},
                                             {16, 4, 4, 8},
                                             {16, 4, 4, 4, 4, 4, 8, 4},
                                             {32, 7, 5, 4},
                                             {8, 8, 8, 8, 8, 8, 8, 8},
                                             {4, 4, 4, 4, 4, 4, 24, 16},
                                             {4, 4, 48, 4},
                                             {1, 2, 4, 4, 5, 7, 9, 32},
                                             {17, 9, 19, 19}};
  if (single) {
    // The same history changed its top token in both widths in the full run.
    configs = {{48}, {32}};
  } else if (wide) {
    const auto cap = std::stoi(argv[5]);
    if (cap != 80 && cap != 96)
      throw std::runtime_error("unsupported wide cap");
    configs = {{15, 1, 12, 4, 12, 8, 9, 4},
               {16, 4, 16, 3, 18, 6, 8, 8},
               {24, 4, 8, 4, 20, 8, 8, 4}};
    if (cap == 96) {
      configs.push_back({20, 1, 16, 4, 16, 8, 8, 8});
      configs.push_back({8, 16, 8, 15, 16, 8, 16, 8});
      configs.push_back({24, 4, 16, 4, 4, 16, 4, 24});
    }
  } else if (std::getenv("EXTRA_WIDTHS")) {
    configs = {{18, 16, 16, 15},
               {18, 16, 20, 6, 6, 6, 4, 4},
               {24, 20, 26, 11},
               {24, 25, 24, 4, 5, 4, 4, 6},
               {28, 28, 24, 4, 8, 4, 8, 8},
               {24, 16, 16, 16, 16, 16, 16, 7},
               {32, 32, 32, 32},
               {9, 11, 3, 17, 18, 15, 31, 24}};
  }
  int index = 0;
  for (auto& widths : configs) {
    const int c = widths.size();
    std::vector<Item> items;
    for (int j = 0; j < c; j++) {
      const int i = (j + index * 3) % n;
      ex[i]->RestoreSnapshot(*snap[i]);
      items.push_back({ex[i].get(),
                       std::span(ids[i]).subspan(pre[i], widths[j]), pre[i],
                       true});
    }
    std::vector<std::vector<float>> next_logits(c);
    std::vector<std::vector<float>> collected(c);
    if (!serial) {
      for (auto& it : items)
        it.executor->SaveState(it.position);
      std::vector<std::vector<Token>> pred;
      if (split) {
        for (int start : {0, 4}) {
          auto four = Executor::ForwardVerificationBatch(
              std::span(items).subspan(start, 4));
          pred.insert(pred.end(), four.begin(), four.end());
        }
      } else {
        pred = Executor::ForwardVerificationBatch(items);
      }
      if (pred.size() != items.size())
        throw std::runtime_error("participant dropped");
      for (int j = 0; j < c; ++j) {
        auto& it = items[j];
        const auto results = it.executor->GetVerificationLogits();
        collected[j].assign(results.begin(), results.end());
        if (wide) {
          const auto hidden = it.executor->GetVerificationHiddenStates();
          if (hidden.size() != widths[j] * layers.size() * 5120 ||
              !std::ranges::all_of(hidden,
                                   [](float x) { return std::isfinite(x); }) ||
              !features.write(reinterpret_cast<const char*>(hidden.data()),
                              hidden.size() * sizeof(float)))
            throw std::runtime_error("bad draft feature output");
        }
        if (pred[j].size() != widths[j])
          throw std::runtime_error("dropped row");
        size_t vocab = it.executor->GetConfig().vocab_size;
        for (unsigned r = 0; r < widths[j]; ++r) {
          auto row = std::span(collected[j]).subspan(r * vocab, vocab);
          if (Token(std::ranges::max_element(row) - row.begin()) != pred[j][r])
            throw std::runtime_error("argmax mismatch");
        }
      }
    }
    for (int j = 0; j < c; ++j) {
      const int i = (j + index * 3) % n;
      auto& item = items[j];
      auto& e = *item.executor;
      const unsigned keep = std::min(
          widths[j], (index % 3 == 0   ? 1U
                      : index % 3 == 1 ? widths[j] / 2 + 1
                                       : widths[j] - 1 + (widths[j] == 1)));
      if (serial) {
        for (unsigned b = 0; b < widths[j]; b += 8) {
          const unsigned count = std::min(8U, widths[j] - b);
          e.SaveState(pre[i] + b);
          (void)e.ForwardVerificationChunk(item.tokens.subspan(b, count),
                                           pre[i] + b, true);
          auto v = e.GetVerificationLogits();
          collected[j].insert(collected[j].end(), v.begin(), v.end());
          e.FinishVerification();
        }
        e.RestoreSnapshot(*snap[i]);
        for (unsigned b = 0; b < keep; b += 8) {
          const unsigned count = std::min(8U, keep - b);
          e.SaveState(pre[i] + b);
          (void)e.ForwardVerificationChunk(item.tokens.subspan(b, count),
                                           pre[i] + b, true);
          e.FinishVerification();
        }
      } else {
        e.RestoreState();
        e.CommitVerificationChunk(item.tokens.first(keep), pre[i]);
        e.FinishVerification();
      }
      auto vocab = e.GetConfig().vocab_size;
      if (collected[j].size() != size_t(vocab) * widths[j])
        throw std::runtime_error("missing logits");
      for (unsigned r = 0; r < widths[j]; ++r)
        check(index, i, "verify", pre[i] + r, widths[j], ids[i][pre[i] + r + 1],
              std::span(collected[j]).subspan(vocab * r, vocab));
      (void)e.ForwardToken(ids[i][pre[i] + keep], pre[i] + keep);
      check(index, i, "rollback", pre[i] + keep, keep,
            ids[i][pre[i] + keep + 1], e.CopyLastLogits());
    }
    std::cerr << "case " << index << " C" << c << " rows "
              << std::accumulate(widths.begin(), widths.end(), 0U) << " OK\n";
    std::cout.flush();
    ++index;
  }
  if (!serial && !split && check.file.peek() != EOF)
    throw std::runtime_error("incomplete fixture");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
