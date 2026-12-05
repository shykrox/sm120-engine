#include "../model_formats/packed_v1.hpp"
#include <iostream>
#include <sstream>

int main() {
    namespace p = sm120::packed_v1;
    std::stringstream stream;
    p::write_header(stream, 64, 128, 0.125f);
    if (stream.str().size() != 28 || p::read_header(stream, 64, 128) != 0.125f ||
        p::scale_bytes(64, 128) != 1024) return 1;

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
