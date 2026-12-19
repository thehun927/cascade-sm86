#include "model_config.h"

#include <stdexcept>

namespace cascade {

ModelConfig load_model_config(const std::string& /*model_dir*/) {
    throw std::runtime_error("load_model_config not implemented yet (Step 3 scaffold)");
}

} // namespace cascade
