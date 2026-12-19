#include "safetensors_loader.h"

#include <stdexcept>

namespace cascade {

ModelWeights::~ModelWeights() {
    release();
}

void ModelWeights::load_safetensors(const std::string& /*model_dir*/, const ModelConfig& /*cfg*/, const LoadOptions& /*opts*/) {
    throw std::runtime_error("ModelWeights::load_safetensors not implemented yet (Step 3 scaffold)");
}

void ModelWeights::release() {
    gpu_allocs_.clear();
    shards_.clear();
    index_.clear();
    layers.clear();
    d_embeddings = nullptr;
    d_norm_f = nullptr;
    d_lm_head = nullptr;
    vram_bytes_ = 0;
}

} // namespace cascade
