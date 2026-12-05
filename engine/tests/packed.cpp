#include "../model_formats/packed_v1.hpp"
#include <iostream>
#include <sstream>

int main() {
    namespace p = sm120::packed_v1;
    std::stringstream stream;
    p::write_header(stream, 64, 128, 0.125f);
    if (stream.str().size() != 28 || p::read_header(stream, 64, 128) != 0.125f ||
        p::scale_bytes(64, 128) != 1024) return 1;

    constexpr std::string_view calibrated_magic = "SM120P42";
    std::string calibrated = stream.str();
    calibrated.replace(0, calibrated_magic.size(), calibrated_magic);
    const float activation_scale = 0.0009765625f;
    calibrated.append(reinterpret_cast<const char*>(&activation_scale), sizeof(activation_scale));
    std::stringstream calibrated_stream(calibrated);
    const auto modelopt = p::read_modelopt_header(calibrated_stream, 64, 128);
    if (modelopt.weight != 0.125f || modelopt.activation != activation_scale || calibrated_stream.tellg() != 32)
        return 1;
    bool rejected_crossload = false;
    std::stringstream wrong_format(calibrated);
    try { (void)p::read_header(wrong_format, 64, 128); }
    catch (const std::runtime_error&) { rejected_crossload = true; }
    if (!rejected_crossload) return 1;
    bool rejected_activation = false;
    std::stringstream zero_activation(calibrated.substr(0, 28) + std::string(4, '\0'));
    try { (void)p::read_modelopt_header(zero_activation, 64, 128); }
    catch (const std::runtime_error&) { rejected_activation = true; }
    if (!rejected_activation) return 1;

    bool rejected_shape = false;
    bool rejected_name = false;
    bool rejected_header = false;
    try { p::validate_shape(1, 128); }
    catch (const std::invalid_argument&) { rejected_shape = true; }
    try { (void)p::file("weights", "../weights"); }
    catch (const std::invalid_argument&) { rejected_name = true; }
    std::stringstream corrupt("SM120P41");
    try { (void)p::read_header(corrupt, 64, 128); }
    catch (const std::runtime_error&) { rejected_header = true; }
    if (!rejected_shape || !rejected_name || !rejected_header) return 1;
    std::cout << "packed v1 header, tile padding and rejection PASS\n";
}
