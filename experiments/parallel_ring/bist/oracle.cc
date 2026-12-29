// Compare the synthesized order at every command against plain nested loops.
// Assertions are part of the test. Compile without NDEBUG.
#ifdef NDEBUG
#error This test requires assertions
#endif
#include "order.cc"
#include <cassert>
#include <cstdint>
#include <cstdio>

int main() {
    cxxrtl_design::p_ring__order unit;
    auto tick = [&](bool advance) {
        unit.p_advance.set(advance);
        for (bool clk : {false, true, false}) {
            unit.p_clk.set(clk);
            unit.step();
        }
    };
    unit.p_reset.set(true);
    tick(false);
    unit.p_reset.set(false);
    tick(false);
    unsigned arrays = 0, interfaces = 0;
    constexpr unsigned pages = 36 * 1290;
    constexpr unsigned array_slots = 44 * 4 * pages;
    constexpr unsigned wire_slots = 32 * 4 * 2 * 1024 * 2 + 16;
    auto check = [&](unsigned page, unsigned rot, unsigned kind, bool inv,
                     bool write, unsigned mask = UINT32_MAX, unsigned wire = 0) {
        assert(!unit.p_retired.get<bool>());
        assert(unit.p_page.get<unsigned>() == page);
        assert(unit.p_rotation.get<unsigned>() == rot);
        assert(unit.p_pattern.get<unsigned>() == kind);
        assert(unit.p_invert.get<bool>() == inv);
        assert(unit.p_write.get<bool>() == write);
        assert(unit.p_mask.get<unsigned>() == mask);
        if (kind == 3) assert(unit.p_walk.get<unsigned>() == wire);
        if (kind < 3) ++arrays;
        else ++interfaces;
        assert(unit.p_end__arrays.get<bool>() == (arrays == array_slots && !interfaces));
        assert(unit.p_end__wires.get<bool>() == (interfaces == wire_slots));
        tick(true);
    };
    for (unsigned pass = 0; pass < 4; ++pass) {
        for (unsigned e = 0; e < 6; ++e) {
            for (unsigned k = 0; k < 4 * pages; ++k) {
                unsigned pos = e < 3 ? k : 4 * pages - k - 1;
                unsigned a = pos % pages, r = pos / pages, bg = pass % 2;
                switch (e) {
                case 0: check(a, r, bg, false, true); break;
                case 1: case 3:
                    check(a, r, bg, false, false);
                    check(a, r, bg, true, true);
                    break;
                case 2: case 4:
                    check(a, r, bg, true, false);
                    check(a, r, bg, false, true);
                    break;
                case 5: check(a, r, bg, false, false); break;
                }
            }
        }
    }
    for (bool inv : {false, true})
        for (bool wr : {true, false})
            for (unsigned rot = 0; rot < 4; ++rot)
                for (unsigned a = 0; a < pages; ++a)
                    check(a, rot, 2, inv, wr);
    assert(arrays == array_slots);
    for (unsigned p = 0; p < 32; ++p)
        for (unsigned rot = 0; rot < 4; ++rot)
            for (bool inv : {false, true})
                for (unsigned line = 0; line < 1024; ++line)
                    for (bool wr : {true, false})
                        check(0, rot, 3, inv, wr, UINT32_C(1) << p, line);
    for (unsigned rot = 0; rot < 4; ++rot)
        for (bool inv : {false, true})
            for (bool wr : {true, false})
                check(0, rot, 4, inv, wr);
    assert(interfaces == wire_slots);
    for (int i = 0; i < 4; ++i) {
        assert(unit.p_retired.get<bool>() && unit.p_mask.get<unsigned>() == 0);
        tick(true);
    }
    std::printf("%u array slots, %u interface slots, %u total\n",
                arrays, interfaces, arrays + interfaces);
}
