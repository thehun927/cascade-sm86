#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace cascade {

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool bool_val = false;
    bool is_float = false;
    double num_val = 0.0;
    int64_t int_val = 0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::map<std::string, JsonValue> obj_val;

    bool is_object() const { return type == Type::Object; }
    bool is_array() const { return type == Type::Array; }
    bool is_string() const { return type == Type::String; }
    bool is_number() const { return type == Type::Number; }
    bool is_bool() const { return type == Type::Bool; }

    bool has(const std::string& key) const;
    const JsonValue& at(const std::string& key) const;
};

JsonValue parse_json(const std::string& text);
JsonValue parse_json_file(const std::string& path);

} // namespace cascade
