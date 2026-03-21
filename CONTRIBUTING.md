# Contributing to RixDB

Thank you for your interest in contributing. RixDB is a focused, performance-critical library — contributions are welcome but the bar for correctness and performance is high. This document explains everything you need to know before opening a pull request.

---

## Table of Contents

1. [Before You Start](#1-before-you-start)
2. [Development Environment Setup](#2-development-environment-setup)
3. [Project Structure Overview](#3-project-structure-overview)
4. [Types of Contributions](#4-types-of-contributions)
5. [Development Workflow](#5-development-workflow)
6. [C++ Coding Standards](#6-c-coding-standards)
7. [Python Coding Standards](#7-python-coding-standards)
8. [Testing Requirements](#8-testing-requirements)
9. [Performance Requirements](#9-performance-requirements)
10. [Commit and PR Guidelines](#10-commit-and-pr-guidelines)
11. [What Gets Rejected](#11-what-gets-rejected)
12. [Getting Help](#12-getting-help)

---

## 1. Before You Start

### For small changes (bug fixes, docs, typos)

Open a pull request directly. No issue needed.

### For significant changes

Open an issue first and describe what you want to change and why. This saves everyone time — if a design direction conflicts with the project's architecture, better to catch it in discussion than after you've written the code.

Significant changes include:

- New public API methods or changes to existing ones
- New SIMD kernels or changes to the distance computation layer
- Changes to the on-disk file format
- New index algorithms or significant changes to HNSW behavior
- New language bindings
- Changes to the build system

### Read the architecture document first

[`docs/architecture.md`](../docs/architecture.md) is the source of truth for every design decision in RixDB. Before proposing a change, understand why the current design is the way it is. Many design choices that look like bugs or oversights are intentional trade-offs documented there.

---

## 2. Development Environment Setup

### System Requirements

| Requirement | Minimum Version | Notes |
|---|---|---|
| C++ compiler | GCC 10, Clang 12, MSVC 2019 | Must support C++17 fully |
| CMake | 3.21 | Build system |
| Python | 3.11 | For bindings and tests |
| Git | Any recent | Obviously |

### Optional but Recommended

| Tool | Purpose |
|---|---|
| `clang-format` | C++ code formatting (enforced in CI) |
| `clang-tidy` | C++ static analysis |
| `valgrind` | Memory error detection (Linux only) |
| `perf` | Linux performance profiling |
| `Instruments` | macOS performance profiling |
| `ruff` | Python linting (enforced in CI) |

### Clone and Build

```
git clone https://github.com/Pranav1173/RixDB
cd RixDB
```

Install Python dependencies for development:

```
pip install -e ".[dev]"
```

Build the C++ extension and tests:

```
cmake -B build          \
  -DRIX_BUILD_TESTS=ON  \
  -DRIX_BUILD_BENCH=ON  \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo

cmake --build build --parallel
```

Verify the build works:

```
./build/rix_test        # C++ unit tests
pytest tests/python/    # Python tests
```

### Build Types

| CMake type | Use for |
|---|---|
| `Debug` | Step-through debugging, no optimization |
| `RelWithDebInfo` | Normal development — optimized but with debug symbols |
| `Release` | Benchmarking and performance measurement only |

Never benchmark in `Debug` or `RelWithDebInfo`. Always use `Release` for any performance numbers you report.

---

## 3. Project Structure Overview

```
rixdb/
├── src/               C++ implementation files
├── include/rixdb/     Public C++ headers
├── python/rix/        Python package source
├── stubs/             Python type stubs (.pyi)
├── tests/
│   ├── cpp/           Catch2 C++ unit tests
│   └── python/        pytest Python tests
├── benchmarks/        Benchmark executables and scripts
├── docs/              Architecture and reference documentation
└── CMakeLists.txt     Root build definition
```

The most important files to understand before contributing:

- `include/rixdb/index.hpp` — the public C++ API
- `src/hnsw.cpp` — the core algorithm
- `src/simd.cpp` — all distance computation and SIMD dispatch
- `src/bindings.cpp` — the pybind11 Python bindings
- `src/persistence.cpp` — mmap and file format

---

## 4. Types of Contributions

### Always Welcome

- Bug fixes with a failing test that demonstrates the bug
- Documentation improvements and corrections
- Performance improvements with benchmark evidence
- Additional test coverage for edge cases
- Typo fixes

### Welcome With Prior Discussion

- New SIMD kernels (AVX-512, improved NEON, SVE)
- Scalar quantization support (int8 vectors)
- Additional distance metrics
- Windows ARM64 support
- New language bindings

### Out of Scope

- Network / server / REST API layer — RixDB is deliberately embedded-only
- Multi-process concurrent write support — out of scope for the current concurrency model
- Distributed operation of any kind
- GPU acceleration — out of scope for local embedded use case
- Dependencies on external libraries beyond what is already in the project
- General-purpose key-value storage unrelated to vector search

If you are unsure whether your idea is in scope, open an issue and ask before writing any code.

---

## 5. Development Workflow

### Branch naming

```
fix/description-of-bug
feat/description-of-feature
perf/what-is-being-optimized
docs/what-is-being-documented
refactor/what-is-being-changed
```

### Typical contribution flow

```
1. Fork the repository on GitHub

2. Create a branch from main
   git checkout -b fix/metadata-store-overflow

3. Make your changes
   - Write the code
   - Write or update tests
   - Verify all tests pass locally
   - Run clang-format on any C++ you touched

4. Verify CI would pass locally
   cmake --build build --parallel
   ./build/rix_test
   pytest tests/python/
   clang-format --dry-run --Werror src/*.cpp include/rixdb/*.hpp

5. Open a pull request against main
   - Fill out the PR template
   - Link the issue if one exists
   - Include benchmark results if the change is performance-related
```

---

## 6. C++ Coding Standards

### Language version

C++17. No C++20 features. This keeps the compiler requirement accessible.

### Formatting

All C++ code is formatted with `clang-format` using the project's `.clang-format` file. Run it before committing:

```
clang-format -i src/*.cpp include/rixdb/*.hpp
```

CI will reject any PR where the C++ does not pass `clang-format --dry-run --Werror`.

### Naming conventions

```
Classes and structs:    PascalCase      HnswNode, VectorStore
Functions and methods:  snake_case      compute_distance(), insert_node()
Member variables:       snake_case_     dim_, capacity_, entry_point_
Constants:              UPPER_SNAKE     MAX_LAYERS, DEFAULT_M
Template parameters:    PascalCase      Scalar, Dim
Files:                  snake_case      hnsw.cpp, vector_store.hpp
```

### Memory management

- No raw `new` / `delete` in new code. Use `std::unique_ptr`, `std::vector`, or stack allocation.
- mmap memory is the exception — it is managed explicitly in `persistence.cpp` and must remain isolated there.
- All allocations that can fail must be checked. Do not silently ignore allocation failures.

### Error handling

- Use exceptions for error conditions that the caller needs to handle.
- Use the exception types defined in `include/rixdb/types.hpp`. Do not introduce new exception hierarchies.
- Do not use `std::abort()` or `assert()` in library code for conditions that can be triggered by user input. Reserve assertions for internal invariants that indicate a programming error.
- Every exception thrown from C++ must be mapped to a Python exception in `bindings.cpp`.

### SIMD code rules

SIMD kernels live exclusively in `src/simd.cpp` and `include/rixdb/simd.hpp`. No SIMD intrinsics anywhere else in the codebase.

Every SIMD kernel must have a corresponding scalar reference implementation. The scalar path is used in correctness tests to verify that SIMD and scalar produce bit-compatible results.

When adding a new SIMD kernel:

- Implement the scalar version first and test it
- Implement the SIMD version
- Add a correctness test that runs both on identical input and compares results
- Add a benchmark showing the speedup over scalar
- Add the new path to the runtime dispatch table in `simd.cpp`

### Thread safety

Every function that accesses shared mutable state must document its thread safety guarantee in a comment above the declaration. Use one of:

```
// Thread safety: NOT thread safe. Caller must hold write lock.
// Thread safety: Thread safe for concurrent reads. Not safe for concurrent writes.
// Thread safety: Fully thread safe. Internal locking.
```

---

## 7. Python Coding Standards

### Formatting and linting

Python code is formatted with `black` and linted with `ruff`. Run before committing:

```
black python/ tests/python/
ruff check python/ tests/python/
```

### Type annotations

All Python functions in `python/rix/` must have complete type annotations. The `.pyi` stub files in `stubs/` must be kept in sync with any API changes.

### No logic in Python layer

The `python/rix/` package should contain minimal logic. It re-exports from the compiled extension, provides the context manager, and handles any Python-level convenience wrappers. Business logic and algorithms belong in C++.

---

## 8. Testing Requirements

### Every bug fix must include a test

The test must fail before your fix and pass after. This is not optional.

### Every new feature must include tests

At minimum:

- A test for the happy path
- A test for relevant error conditions
- A test for edge cases (empty input, single element, maximum values)

### C++ tests use Catch2

Test files live in `tests/cpp/`. Each source file in `src/` has a corresponding test file — `src/hnsw.cpp` is tested by `tests/cpp/test_hnsw.cpp`. New source files get a new test file.

### Python tests use pytest

Test files live in `tests/python/`. Cover the Python API surface, type conversion correctness, context manager behavior, and exception propagation.

### SIMD correctness tests are mandatory

If you add or modify a SIMD kernel, you must add a test that:

- Runs the new SIMD kernel on a batch of random vectors
- Runs the scalar reference kernel on the same vectors
- Asserts that results are identical within float32 rounding tolerance (`abs_diff < 1e-6`)
- Tests at multiple dimensionalities (256, 768, 1024)

### Running the full test suite

```
# C++ tests
cmake --build build --parallel
./build/rix_test --reporter compact

# Python tests
pytest tests/python/ -v

# Both with coverage
pytest tests/python/ --cov=rix --cov-report=term-missing
```

All tests must pass on your machine before opening a PR. CI runs the same suite and a failing CI blocks merge.

---

## 9. Performance Requirements

### The golden rule

Do not make anything slower without a documented, justified reason.

### Benchmark before and after

Any change that touches the hot path — `src/hnsw.cpp`, `src/simd.cpp`, `src/vector_store.cpp` — must include benchmark results in the PR description showing before and after numbers.

Run benchmarks in `Release` mode:

```
cmake -B build-release -DCMAKE_BUILD_TYPE=Release -DRIX_BUILD_BENCH=ON
cmake --build build-release --parallel
./build-release/rix_bench
```

Report the following numbers in your PR:

```
Query latency P50 / P95 / P99 at 100K vectors, 768 dim
Build time for 100K vectors, 768 dim
Recall@10 at default parameters
```

### CI performance gates

CI runs benchmarks on every PR. A PR is blocked from merging if:

- Query latency P95 regresses more than 10% from the baseline
- Recall@10 drops below 0.95 at default parameters
- Cold load time exceeds 100ms for any dataset size

These gates exist to protect users from silent performance regressions. They are not negotiable.

---

## 10. Commit and PR Guidelines

### Commit messages

Follow conventional commits format:

```
<type>(<scope>): <short description>

<optional longer description>

<optional footer>
```

Types:

```
feat      New feature
fix       Bug fix
perf      Performance improvement
test      Adding or fixing tests
docs      Documentation only
refactor  Code change with no behavior change
build     Build system changes
ci        CI configuration changes
```

Examples:

```
feat(simd): add AVX-512 dot product kernel

perf(hnsw): reduce memory allocations during layer-0 search

fix(metadata): correct string pool offset calculation for empty symbol field

test(simd): add correctness comparison for AVX2 vs scalar at dim=1024
```

### PR description template

```
## What does this PR do?
[Clear description of the change]

## Why?
[Motivation — link to issue if applicable]

## How was it tested?
[Describe what tests cover this change]

## Benchmark results (if performance-related)
Before:
After:

## Checklist
- [ ] Tests added or updated
- [ ] clang-format run on all modified C++ files
- [ ] black and ruff run on all modified Python files
- [ ] Architecture doc updated if design changed
- [ ] CHANGELOG.md updated
```

### PR size

Keep PRs focused. A PR that adds a feature should not also refactor unrelated code. If you find something that needs cleaning up while working on a feature, open a separate PR for it.

Large PRs are harder to review and more likely to introduce subtle bugs that slip past review. If your feature naturally splits into multiple stages, split it into multiple PRs.

---

## 11. What Gets Rejected

Understanding what will not be merged saves everyone time.

**No tests.** Every change to logic must have test coverage. No exceptions.

**Performance regressions without justification.** If your change makes queries slower, it needs a very strong reason and explicit discussion before merging.

**Breaking the file format without a migration path.** The on-disk format is versioned. Changes that break existing indices must provide a migration tool or clear upgrade instructions.

**New external dependencies.** RixDB's zero-dependency property is a core design goal. Proposals to add dependencies — even well-known ones like Boost or BLAS — will be rejected unless there is an extraordinary justification.

**API changes without prior discussion.** The public API in `include/rixdb/index.hpp` and the Python bindings are stable within a major version. Changes require an issue discussion first.

**SIMD code without scalar fallback.** Every SIMD path must have a working scalar path. If the SIMD detection fails or the platform doesn't support the instruction set, the library must still work correctly.

**Code that does not pass CI.** Fix your CI failures before asking for review. Reviewers will not investigate CI failures for you.

---

## 12. Getting Help

### Something is unclear in the architecture

Open a GitHub Discussion. Architecture questions are welcome and help improve the documentation for everyone.

### You found a bug

Open a GitHub Issue with:
- RixDB version (`rix.__version__`)
- Python version
- OS and CPU architecture
- Minimal reproducible example
- What you expected vs what happened

### You have a performance question

Open a GitHub Discussion with your benchmark setup, hardware specs, and numbers. Performance questions are taken seriously.

### Security vulnerabilities

Do not open a public issue for security vulnerabilities. Email the maintainer directly. Details in [`SECURITY.md`](SECURITY.md).

---

## Code of Conduct

Be direct, be technical, be respectful. Critique code and ideas, not people. This is a technical project and discussions should stay technical.