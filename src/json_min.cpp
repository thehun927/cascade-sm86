#include "json_min.h"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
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

namespace {

class Parser {
public:
    explicit Parser(const std::string& s) : s_(s), pos_(0) {}

    JsonValue parse() {
        skip_ws();
        JsonValue v = parse_value();
        skip_ws();
        if (pos_ != s_.size()) {
            throw std::runtime_error("Trailing characters in JSON at byte " + std::to_string(pos_));
        }
        return v;
    }

private:
    const std::string& s_;
    size_t pos_;

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    char peek() const {
        if (pos_ >= s_.size()) {
            throw std::runtime_error("Unexpected end of JSON");
        }
        return s_[pos_];
    }

    char get() {
        char c = peek();
        ++pos_;
        return c;
    }

    JsonValue parse_value() {
        skip_ws();
        char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') {
            JsonValue v;
            v.type = JsonValue::Type::String;
            v.str_val = parse_string();
            return v;
        }
        if (c == 't') {
            expect("true");
            JsonValue v;
            v.type = JsonValue::Type::Bool;
            v.bool_val = true;
            return v;
        }
        if (c == 'f') {
            expect("false");
            JsonValue v;
            v.type = JsonValue::Type::Bool;
            v.bool_val = false;
            return v;
        }
        if (c == 'n') {
            expect("null");
            return JsonValue{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number();
        }
        throw std::runtime_error(std::string("Unexpected JSON char '") + c + "' at byte " + std::to_string(pos_));
    }

    void expect(const char* lit) {
        while (*lit) {
            if (get() != *lit++) {
                throw std::runtime_error("Invalid JSON literal at byte " + std::to_string(pos_));
            }
        }
    }

    std::string parse_string() {
        if (get() != '"') {
            throw std::runtime_error("Expected '\"' at byte " + std::to_string(pos_));
        }
        std::string out;
        while (pos_ < s_.size()) {
            char c = get();
            if (c == '"') {
                return out;
            }
            if (c == '\\') {
                char e = get();
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) {
                            throw std::runtime_error("Truncated \\u escape in JSON");
                        }
                        unsigned int cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = get();
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (h - 'A' + 10);
                            else throw std::runtime_error("Invalid hex in \\u escape");
                        }
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default:
                        throw std::runtime_error("Invalid escape in JSON string");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    JsonValue parse_number() {
        size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        bool is_float = false;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        std::string sub = s_.substr(start, pos_ - start);
        JsonValue v;
        v.type = JsonValue::Type::Number;
        v.num_val = std::strtod(sub.c_str(), nullptr);
        if (!std::isfinite(v.num_val)) {
            throw std::runtime_error("Non-finite JSON number: " + sub);
        }
        v.int_val = is_float ? static_cast<int64_t>(v.num_val) : std::strtoll(sub.c_str(), nullptr, 10);
        return v;
    }

    JsonValue parse_array() {
        get(); // '['
        JsonValue v;
        v.type = JsonValue::Type::Array;
        skip_ws();
        if (peek() == ']') {
            get();
            return v;
        }
        while (true) {
            v.arr_val.push_back(parse_value());
            skip_ws();
            char c = get();
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
        }
        return v;
    }

    JsonValue parse_object() {
        get(); // '{'
        JsonValue v;
        v.type = JsonValue::Type::Object;
        skip_ws();
        if (peek() == '}') {
            get();
            return v;
        }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (get() != ':') throw std::runtime_error("Expected ':' in JSON object");
            v.obj_val.emplace(std::move(key), parse_value());
            skip_ws();
            char c = get();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
        }
        return v;
    }
};

} // namespace

JsonValue parse_json(const std::string& text) {
    Parser p(text);
    return p.parse();
}

JsonValue parse_json_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Failed to open JSON file: " + path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_json(oss.str());
}

} // namespace cascade
