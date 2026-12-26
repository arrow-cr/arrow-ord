# arrow-ord

Vectorized Apache Arrow comparison and SQL NULL-safe distinctness (`IS [NOT] DISTINCT FROM`) compute kernels for Crystal.

## Features

- **Comparison Operators (`Arrow::Kernels::ComparisonOp`):** `Eq`, `Neq`, `Lt`, `Lte`, `Gt`, and `Gte` packing 64 comparison results directly per `UInt64` bitmap word.
- **Array-vs-Array Comparisons (`Kernels.compare`):** Supports `PrimitiveArray(T)`, word-wise `BooleanArray`, German-style inline/prefix-accelerated `Utf8ViewArray` and `BinaryViewArray`, and decimals of every width, which compare by value whatever their scales.
- **Columns of any type (`Kernels.compare_columns`):** Chooses the kernel at run time. Adds decimals against integers (exact) and floats (as `Float64`), `FixedSizeBinary`, and columns that refer to their values: `Dictionary`, `RunEndEncoded`, `Union` (by type id, then value), and `ConstantArray`. Lists of all layouts, structs, and maps compare element by element, with nulls after all values and NaN after all numbers, and intervals by months, days, then the rest: the default order of `RowEncoder.encode_sortable`.
- **Dates and Times:** Timestamps, durations, dates (`Date32`, `Date64`), and times of day (`Time32`, `Time64`) of different units compare by the exact instant or length, never by raw tick count. Timestamps compare as instants whatever their time zone (without one, as UTC). Durations, times of day, and dates or timestamps do not compare with each other (`Arrow::TypeError`).
- **Array-vs-Scalar Comparisons (`Kernels.compare_scalar`, `Kernels.compare_utf8_scalar`, `Kernels.compare_binary_scalar`):** Zero-allocation scalar comparisons across primitive, boolean, string, binary, and decimal arrays. The scalar is a stored value: unscaled for decimals, ticks for dates and times.
- **SQL NULL-Safe Distinctness (`Kernels.is_distinct_from`, `Kernels.is_not_distinct_from`):** Always returns a non-null `BooleanArray` where `NULL` equals `NULL`, `NaN == NaN`, and `-0.0 == +0.0`. Takes every type.
- **Convenience Wrappers:** `Kernels.eq`, `neq`, `lt`, `lte`, `gt`, and `gte`.

## Installation

Add this to your application's `shard.yml`:

```yaml
dependencies:
  arrow-ord:
    github: arrow-cr/arrow-ord
    version: ~> 1.0.0
```

## Quick Example

```crystal
require "arrow-ord"

pool = Arrow::MemoryPool.new
prices = Arrow::Float64Array.from_nullable([9.99, 25.0, nil, 15.5], pool: pool)

mask = Arrow::Kernels.compare_scalar(prices, 15.0, Arrow::Kernels::ComparisonOp::Gt, pool: pool)
puts mask.to_a # => [false, true, nil, true]

other = Arrow::Float64Array.from_nullable([9.99, 20.0, nil, 15.5], pool: pool)
same = Arrow::Kernels.is_not_distinct_from(prices, other, pool: pool)
puts same.to_a # => [true, false, true, true]

same.release
other.release
mask.release
prices.release
pool.trim_cache
```

## Testing

```bash
crystal tool format --check src spec
crystal spec
crystal spec -Dexecution_context
crystal spec --release -Darrow_gc_stress # finds buffers used after they were garbage-collected
```

## License

MIT
