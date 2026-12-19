#include "json_min.h"

#include <stdexcept>

namespace cascade {

bool JsonValue::has(const std::string& key) const {
    return is_object() && obj_val.find(key) != obj_val.end();
}

const JsonValue& JsonValue::at(const std::string& key) const {
    if (!is_object()) {
        throw std::runtime_error("JsonValue::at called on non-object");
    }
    auto it = obj_val.find(key);
    if (it == obj_val.end()) {
        throw std::runtime_error("Missing JSON key: " + key);
    }
    return it->second;
}

JsonValue parse_json(const std::string& /*text*/) {
    throw std::runtime_error("parse_json not implemented yet (Step 3 scaffold)");
}

JsonValue parse_json_file(const std::string& /*path*/) {
    throw std::runtime_error("parse_json_file not implemented yet (Step 3 scaffold)");
}

} // namespace cascade
