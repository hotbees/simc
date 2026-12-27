# Arms SIMD experiment

Run from the repository root in an x64 Visual Studio developer prompt on an AVX2 CPU.
Create the build directory first if needed.

```
cl /nologo /O2 /std:c++17 /arch:AVX2 /EHsc /W4 tests\arms_simd\main.cpp /Fobuild\arms_simd.obj /Febuild\arms_simd.exe
build\arms_simd.exe
```

For repeatable comparisons on hybrid CPUs, run from cmd.exe with a single
logical processor selected. For example, `start /wait /b /affinity 4 build\arms_simd.exe`
selects processor 2 and mask `4000` selects processor 14 on a 16-thread machine.

This standalone synthetic model tests cross-fight vectorization. The scalar
reference in scalar.hpp specifies the simplified rules. Damage, timing, proc
rates and priorities are illustrative. There is no SimC engine, spell database,
full MID2 APL, neural policy or GPU dependency. Do not use the output for DPS.

Each AVX2 register holds one integer field for eight fights. Clocks advance
independently. Swings win ties with decisions. Each attack consumes one
xorshift32 draw. Failed decisions consume none. Both schedulers use the same
300-second horizon and 250 ms grid. Skipping idle polls is valid here because
an idle fight lacks 20 rage and Overpower is unavailable. Only a swing or
Overpower recharge can make another attack possible. Revisit this invariant
when adding new effects.

Each scheduler compares all ten fields after every step in 1,024 standard
and 1,024 staggered fights. The deadline scheduler also checks final combat
state against polling. The timing loop uses standard starts, one warmup pair,
then seven alternating pairs of 32,768 fights with matching damage checksums.
Active lanes count unfinished fights, including idle decisions. They do not
measure instruction utilization. Adding more actions, different event sources
or larger state may substantially change throughput.
