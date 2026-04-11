## What does this PR do?

A clear description of the change. Link the issue it resolves if one exists.

Closes #

## Type of change

- [ ] Bug fix
- [ ] New feature
- [ ] Performance improvement
- [ ] Refactor (no behavior change)
- [ ] Documentation only
- [ ] Build / CI change

## How was it tested?

Describe what tests cover this change and how to verify it works.

## Benchmark results (required for performance changes)

If this PR touches `src/hnsw.cpp`, `src/simd.cpp`, or `src/vector_store.cpp`, include before/after numbers:

```
Corpus: 100K vectors, 768 dim, cosine
Before: Query P95 = Xms, Recall@10 = X.XX
After:  Query P95 = Xms, Recall@10 = X.XX
```

## Checklist

- [ ] Tests added or updated
- [ ] All tests pass locally (`./build/rix_test` and `pytest tests/python/`)
- [ ] `clang-format` run on all modified C++ files
- [ ] `black` and `ruff` run on all modified Python files
- [ ] CHANGELOG.md updated
- [ ] Architecture doc updated if design changed