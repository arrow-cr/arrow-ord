require "arrow-array"

module Arrow
  # Vectorized array-vs-array, array-vs-scalar, and SQL `IS [NOT] DISTINCT FROM`
  # comparison kernels producing bit-packed `Arrow::BooleanArray` results.
  #
  # ```
  # pool = Arrow::MemoryPool.new
  # vals = Arrow::Int64Array.from_values([1_i64, 5_i64, 10_i64], pool: pool)
  # mask = Arrow::Kernels.compare_scalar(vals, 5_i64, Arrow::Kernels::ComparisonOp::Gte, pool: pool)
  # mask.to_a # => [false, true, true]
  # mask.release
  # vals.release
  # ```
  module Kernels
    extend self

    # Binary relational comparison operator for `Kernels.compare` and `Kernels.compare_scalar`.
    enum ComparisonOp : UInt8
      # Equal (`==`).
      Eq
      # Not equal (`!=`).
      Neq
      # Less than (`<`).
      Lt
      # Less than or equal (`<=`).
      Lte
      # Greater than (`>`).
      Gt
      # Greater than or equal (`>=`).
      Gte
    end

    # Vectorized primitive array vs primitive array comparison.
    # Packs 64 comparison outcomes directly into each `UInt64` bitmap word.
    #
    # Timestamps, and durations, of different units are compared exactly. A time zone
    # does not change the instant a timestamp stands for, so zones are not compared
    # and a timestamp without zone counts as UTC. Comparing a duration with a
    # timestamp raises `Arrow::TypeError`.
    def compare(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      op : ComparisonOp,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray forall T
      raise ArgumentError.new("Array length mismatch: #{left.length} vs #{right.length}") unless left.length == right.length
      return compare_decimals(left, right, op, pool) if mixed_decimals?(left.data_type, right.data_type)
      return compare_ticks(left, right, op, pool) if mixed_time_units?(left.data_type, right.data_type)

      len = left.length
      words = ValidityBitmap.words_for_bits(len)
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: pool, zero: true)
      val_bm : ValidityBitmap? = nil
      out_valid : ValidityBitmap? = nil
      begin
        out_words = val_buf.as_ptr(UInt64)
        l_ptr = left.to_slice.to_unsafe
        r_ptr = right.to_slice.to_unsafe

        case op
        when .eq?  then pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a == b }
        when .neq? then pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a != b }
        when .lt?  then pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a < b }
        when .lte? then pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a <= b }
        when .gt?  then pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a > b }
        when .gte? then pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a >= b }
        end

        out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
        val_bm = ValidityBitmap.new(val_buf, 0, len)
        BooleanArray.new(val_bm, out_valid, len)
      rescue ex
        out_valid.try(&.release)
        if bm = val_bm
          bm.release
        else
          val_buf.release
        end
        raise ex
      end
    ensure
      Arrow.keep_alive(left, right)
    end

    # Compares a date column with a timestamp column; a date stands for its midnight (UTC).
    # Raises `Arrow::TypeError` for any other pair of physical types.
    def compare(
      left : PrimitiveArray(L),
      right : PrimitiveArray(R),
      op : ComparisonOp,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray forall L, R
      raise ArgumentError.new("Array length mismatch: #{left.length} vs #{right.length}") unless left.length == right.length
      return compare_decimals(left, right, op, pool) if mixed_decimals?(left.data_type, right.data_type)
      unless mixed_time_units?(left.data_type, right.data_type)
        raise TypeError.new("Cannot compare #{left.data_type} with #{right.data_type}: cast one side first")
      end
      compare_ticks(left, right, op, pool)
    end

    # Vectorized word-wise 64-bit Boolean vs Boolean comparison (`false < true`, propagates nulls).
    def compare(
      left : BooleanArray,
      right : BooleanArray,
      op : ComparisonOp,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray
      raise ArgumentError.new("Array length mismatch: #{left.length} vs #{right.length}") unless left.length == right.length

      len = left.length
      words = ValidityBitmap.words_for_bits(len)
      byte_len = words.to_i64 * 8_i64
      val_buf = AlignedBuffer.allocate(byte_len, pool: pool, zero: true)
      val_bm : ValidityBitmap? = nil
      out_valid : ValidityBitmap? = nil
      begin
        if words > 0
          out_words = val_buf.as_ptr(UInt64)
          lv = left.values
          rv = right.values
          lv_buf = lv.buffer
          rv_buf = rv.buffer
          full_words = len >> 6
          rem = len & 63

          aligned_fast = lv.bit_offset == 0 && rv.bit_offset == 0 &&
                         lv_buf.byte_length >= byte_len && rv_buf.byte_length >= byte_len &&
                         (lv_buf.data_ptr.address & 7_u64) == 0_u64 &&
                         (rv_buf.data_ptr.address & 7_u64) == 0_u64

          if aligned_fast
            lw = lv_buf.as_ptr(UInt64)
            rw = rv_buf.as_ptr(UInt64)
            case op
            when .eq?  then words.times { |w| out_words[w] = ~(lw[w] ^ rw[w]) }
            when .neq? then words.times { |w| out_words[w] = lw[w] ^ rw[w] }
            when .lt?  then words.times { |w| out_words[w] = ~lw[w] & rw[w] }
            when .lte? then words.times { |w| out_words[w] = ~lw[w] | rw[w] }
            when .gt?  then words.times { |w| out_words[w] = lw[w] & ~rw[w] }
            when .gte? then words.times { |w| out_words[w] = lw[w] | ~rw[w] }
            end
          else
            lv_ptr = lv_buf.data_ptr
            lv_len = lv_buf.byte_length
            lv_off = lv.bit_offset.to_i64
            rv_ptr = rv_buf.data_ptr
            rv_len = rv_buf.byte_length
            rv_off = rv.bit_offset.to_i64
            case op
            when .eq?
              words.times do |w|
                bo = w.to_i64 << 6
                out_words[w] = ~(ValidityBitmap.read_word_at(lv_ptr, lv_len, lv_off + bo) ^
                                 ValidityBitmap.read_word_at(rv_ptr, rv_len, rv_off + bo))
              end
            when .neq?
              words.times do |w|
                bo = w.to_i64 << 6
                out_words[w] = ValidityBitmap.read_word_at(lv_ptr, lv_len, lv_off + bo) ^
                               ValidityBitmap.read_word_at(rv_ptr, rv_len, rv_off + bo)
              end
            when .lt?
              words.times do |w|
                bo = w.to_i64 << 6
                out_words[w] = ~ValidityBitmap.read_word_at(lv_ptr, lv_len, lv_off + bo) &
                               ValidityBitmap.read_word_at(rv_ptr, rv_len, rv_off + bo)
              end
            when .lte?
              words.times do |w|
                bo = w.to_i64 << 6
                out_words[w] = ~ValidityBitmap.read_word_at(lv_ptr, lv_len, lv_off + bo) |
                               ValidityBitmap.read_word_at(rv_ptr, rv_len, rv_off + bo)
              end
            when .gt?
              words.times do |w|
                bo = w.to_i64 << 6
                out_words[w] = ValidityBitmap.read_word_at(lv_ptr, lv_len, lv_off + bo) &
                               ~ValidityBitmap.read_word_at(rv_ptr, rv_len, rv_off + bo)
              end
            when .gte?
              words.times do |w|
                bo = w.to_i64 << 6
                out_words[w] = ValidityBitmap.read_word_at(lv_ptr, lv_len, lv_off + bo) |
                               ~ValidityBitmap.read_word_at(rv_ptr, rv_len, rv_off + bo)
              end
            end
          end

          if rem > 0
            out_words[full_words] &= (1_u64 << rem) - 1_u64
          end
        end

        out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
        val_bm = ValidityBitmap.new(val_buf, 0, len)
        BooleanArray.new(val_bm, out_valid, len)
      rescue ex
        out_valid.try(&.release)
        if bm = val_bm
          bm.release
        else
          val_buf.release
        end
        raise ex
      end
    ensure
      Arrow.keep_alive(left, right)
    end

    # Word-wise 64-bit Boolean array vs scalar comparison.
    def compare_scalar(
      left : BooleanArray,
      scalar : Bool,
      op : ComparisonOp,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray
      len = left.length
      words = ValidityBitmap.words_for_bits(len)
      byte_len = words.to_i64 * 8_i64
      val_buf = AlignedBuffer.allocate(byte_len, pool: pool, zero: true)
      val_bm : ValidityBitmap? = nil
      out_valid : ValidityBitmap? = nil
      begin
        if words > 0
          out_words = val_buf.as_ptr(UInt64)
          full_words = len >> 6
          rem = len & 63
          lv = left.values
          lv_buf = lv.buffer
          aligned_fast = lv.bit_offset == 0 && lv_buf.byte_length >= byte_len && (lv_buf.data_ptr.address & 7_u64) == 0_u64

          # Reduce (op, scalar) into one of 4 word operations:
          # 0 = all-false, 1 = all-true, 2 = identity (a), 3 = invert (~a)
          mode = if scalar
                   case op
                   when .eq?, .gte? then 2
                   when .neq?, .lt? then 3
                   when .lte?       then 1
                   else                  0 # .gt?
                   end
                 else
                   case op
                   when .eq?, .lte? then 3
                   when .neq?, .gt? then 2
                   when .gte?       then 1
                   else                  0 # .lt?
                   end
                 end

          case mode
          when 0
            # Already zero-initialized
          when 1
            AlignedLibC.memset(val_buf.data_ptr.as(Void*), 0xFF, byte_len.to_u64)
            out_words[full_words] &= (1_u64 << rem) - 1_u64 if rem > 0
          when 2
            if aligned_fast
              lw = lv_buf.as_ptr(UInt64)
              words.times { |w| out_words[w] = lw[w] }
            else
              lv_ptr = lv_buf.data_ptr
              lv_len = lv_buf.byte_length
              lv_off = lv.bit_offset.to_i64
              words.times { |w| out_words[w] = ValidityBitmap.read_word_at(lv_ptr, lv_len, lv_off + (w.to_i64 << 6)) }
            end
            out_words[full_words] &= (1_u64 << rem) - 1_u64 if rem > 0
          when 3
            if aligned_fast
              lw = lv_buf.as_ptr(UInt64)
              words.times { |w| out_words[w] = ~lw[w] }
            else
              lv_ptr = lv_buf.data_ptr
              lv_len = lv_buf.byte_length
              lv_off = lv.bit_offset.to_i64
              words.times { |w| out_words[w] = ~ValidityBitmap.read_word_at(lv_ptr, lv_len, lv_off + (w.to_i64 << 6)) }
            end
            out_words[full_words] &= (1_u64 << rem) - 1_u64 if rem > 0
          end
        end

        out_valid = left.validity.try(&.retain)
        val_bm = ValidityBitmap.new(val_buf, 0, len)
        BooleanArray.new(val_bm, out_valid, len)
      rescue ex
        out_valid.try(&.release)
        if bm = val_bm
          bm.release
        else
          val_buf.release
        end
        raise ex
      end
    ensure
      Arrow.keep_alive(left)
    end

    # Utf8View vs Utf8View comparison using inline/prefix fast paths.
    def compare(
      left : Utf8ViewArray,
      right : Utf8ViewArray,
      op : ComparisonOp,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray
      compare_view_arrays(left, right, op, pool)
    end

    # BinaryView vs BinaryView comparison using inline/prefix fast paths.
    def compare(
      left : BinaryViewArray,
      right : BinaryViewArray,
      op : ComparisonOp,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray
      compare_view_arrays(left, right, op, pool)
    end

    # Decimal128 vs Decimal128 comparison (handles both matching and differing scales).
    def compare(
      left : Decimal128Array,
      right : Decimal128Array,
      op : ComparisonOp,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray
      raise ArgumentError.new("Array length mismatch: #{left.length} vs #{right.length}") unless left.length == right.length

      len = left.length
      words = ValidityBitmap.words_for_bits(len)
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: pool, zero: true)
      val_bm : ValidityBitmap? = nil
      out_valid : ValidityBitmap? = nil
      begin
        out_words = val_buf.as_ptr(UInt64)
        l_ptr = left.to_slice.to_unsafe
        r_ptr = right.to_slice.to_unsafe
        ls = left.scale.to_i32
        rs = right.scale.to_i32

        if ls == rs
          case op
          when .eq?  then pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a == b }
          when .neq? then pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a != b }
          when .lt?  then pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a < b }
          when .lte? then pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a <= b }
          when .gt?  then pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a > b }
          when .gte? then pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a >= b }
          end
        else
          val_ptr = val_buf.data_ptr
          lv = left.validity
          rv = right.validity
          case op
          when .eq?
            len.times do |i|
              next if (lv && lv.null?(i)) || (rv && rv.null?(i))
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if compare_scaled_i128(l_ptr[i], ls, r_ptr[i], rs) == 0
            end
          when .neq?
            len.times do |i|
              next if (lv && lv.null?(i)) || (rv && rv.null?(i))
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if compare_scaled_i128(l_ptr[i], ls, r_ptr[i], rs) != 0
            end
          when .lt?
            len.times do |i|
              next if (lv && lv.null?(i)) || (rv && rv.null?(i))
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if compare_scaled_i128(l_ptr[i], ls, r_ptr[i], rs) < 0
            end
          when .lte?
            len.times do |i|
              next if (lv && lv.null?(i)) || (rv && rv.null?(i))
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if compare_scaled_i128(l_ptr[i], ls, r_ptr[i], rs) <= 0
            end
          when .gt?
            len.times do |i|
              next if (lv && lv.null?(i)) || (rv && rv.null?(i))
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if compare_scaled_i128(l_ptr[i], ls, r_ptr[i], rs) > 0
            end
          when .gte?
            len.times do |i|
              next if (lv && lv.null?(i)) || (rv && rv.null?(i))
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if compare_scaled_i128(l_ptr[i], ls, r_ptr[i], rs) >= 0
            end
          end
        end

        out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
        val_bm = ValidityBitmap.new(val_buf, 0, len)
        BooleanArray.new(val_bm, out_valid, len)
      rescue ex
        out_valid.try(&.release)
        if bm = val_bm
          bm.release
        else
          val_buf.release
        end
        raise ex
      end
    ensure
      Arrow.keep_alive(left, right)
    end

    # Decimal128 array vs Int128 scalar (same scale as `left`) comparison.
    def compare_scalar(
      left : Decimal128Array,
      scalar : Int128,
      op : ComparisonOp,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray
      len = left.length
      words = ValidityBitmap.words_for_bits(len)
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: pool, zero: true)
      val_bm : ValidityBitmap? = nil
      out_valid : ValidityBitmap? = nil
      begin
        out_words = val_buf.as_ptr(UInt64)
        l_ptr = left.to_slice.to_unsafe

        case op
        when .eq?  then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a == b }
        when .neq? then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a != b }
        when .lt?  then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a < b }
        when .lte? then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a <= b }
        when .gt?  then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a > b }
        when .gte? then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a >= b }
        end

        out_valid = left.validity.try(&.retain)
        val_bm = ValidityBitmap.new(val_buf, 0, len)
        BooleanArray.new(val_bm, out_valid, len)
      rescue ex
        out_valid.try(&.release)
        if bm = val_bm
          bm.release
        else
          val_buf.release
        end
        raise ex
      end
    ensure
      Arrow.keep_alive(left)
    end

    # Vectorized primitive array vs scalar comparison (no scalar broadcast allocation).
    def compare_scalar(
      left : PrimitiveArray(T),
      scalar : T,
      op : ComparisonOp,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray forall T
      len = left.length
      words = ValidityBitmap.words_for_bits(len)
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: pool, zero: true)
      val_bm : ValidityBitmap? = nil
      out_valid : ValidityBitmap? = nil
      begin
        out_words = val_buf.as_ptr(UInt64)
        l_ptr = left.to_slice.to_unsafe

        case op
        when .eq?  then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a == b }
        when .neq? then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a != b }
        when .lt?  then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a < b }
        when .lte? then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a <= b }
        when .gt?  then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a > b }
        when .gte? then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a >= b }
        end

        out_valid = left.validity.try(&.retain)
        val_bm = ValidityBitmap.new(val_buf, 0, len)
        BooleanArray.new(val_bm, out_valid, len)
      rescue ex
        out_valid.try(&.release)
        if bm = val_bm
          bm.release
        else
          val_buf.release
        end
        raise ex
      end
    ensure
      Arrow.keep_alive(left)
    end

    # Fast `Utf8ViewArray` comparison against a string literal using
    # inline/prefix comparison (zero String allocations).
    def compare_utf8_scalar(
      left : Utf8ViewArray,
      scalar : String,
      op : ComparisonOp,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray
      compare_view_scalar(left, scalar.to_slice, op, pool)
    end

    # Fast `BinaryViewArray` comparison against a `Bytes` literal.
    def compare_binary_scalar(
      left : BinaryViewArray,
      scalar : Bytes,
      op : ComparisonOp,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray
      compare_view_scalar(left, scalar, op, pool)
    end

    # Fast `BinaryViewArray` comparison against a `Bytes` scalar.
    def compare_scalar(
      left : BinaryViewArray,
      scalar : Bytes,
      op : ComparisonOp,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray
      compare_view_scalar(left, scalar, op, pool)
    end

    # SQL NULL-safe inequality (`left IS DISTINCT FROM right`).
    # Always returns a non-null `BooleanArray`:
    #   NULL vs NULL => false
    #   NULL vs non-null => true
    #   a vs b => a != b (with NaN == NaN and -0.0 == +0.0)
    def is_distinct_from(
      left : ColumnArray,
      right : ColumnArray,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray
      eval_distinct(left, right, distinct: true, pool: pool)
    end

    # SQL NULL-safe equality (`left IS NOT DISTINCT FROM right`).
    # Always returns a non-null `BooleanArray`:
    #   NULL vs NULL => true
    #   NULL vs non-null => false
    #   a vs b => a == b (with NaN == NaN and -0.0 == +0.0)
    def is_not_distinct_from(
      left : ColumnArray,
      right : ColumnArray,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray
      eval_distinct(left, right, distinct: false, pool: pool)
    end

    # Convenience equality comparison (`a == b`) for `PrimitiveArray(T)`.
    def eq(a : PrimitiveArray(T), b : PrimitiveArray(T), pool : MemoryPool = MemoryPool.default) forall T
      compare(a, b, ComparisonOp::Eq, pool)
    end

    # Convenience inequality comparison (`a != b`) for `PrimitiveArray(T)`.
    def neq(a : PrimitiveArray(T), b : PrimitiveArray(T), pool : MemoryPool = MemoryPool.default) forall T
      compare(a, b, ComparisonOp::Neq, pool)
    end

    # Convenience less-than comparison (`a < b`) for `PrimitiveArray(T)`.
    def lt(a : PrimitiveArray(T), b : PrimitiveArray(T), pool : MemoryPool = MemoryPool.default) forall T
      compare(a, b, ComparisonOp::Lt, pool)
    end

    # Convenience less-than-or-equal comparison (`a <= b`) for `PrimitiveArray(T)`.
    def lte(a : PrimitiveArray(T), b : PrimitiveArray(T), pool : MemoryPool = MemoryPool.default) forall T
      compare(a, b, ComparisonOp::Lte, pool)
    end

    # Convenience greater-than comparison (`a > b`) for `PrimitiveArray(T)`.
    def gt(a : PrimitiveArray(T), b : PrimitiveArray(T), pool : MemoryPool = MemoryPool.default) forall T
      compare(a, b, ComparisonOp::Gt, pool)
    end

    # Convenience greater-than-or-equal comparison (`a >= b`) for `PrimitiveArray(T)`.
    def gte(a : PrimitiveArray(T), b : PrimitiveArray(T), pool : MemoryPool = MemoryPool.default) forall T
      compare(a, b, ComparisonOp::Gte, pool)
    end

    # Convenience equality comparison (`a == b`) for `BooleanArray`.
    def eq(a : BooleanArray, b : BooleanArray, pool : MemoryPool = MemoryPool.default)
      compare(a, b, ComparisonOp::Eq, pool)
    end

    # Convenience inequality comparison (`a != b`) for `BooleanArray`.
    def neq(a : BooleanArray, b : BooleanArray, pool : MemoryPool = MemoryPool.default)
      compare(a, b, ComparisonOp::Neq, pool)
    end

    # Convenience equality comparison (`a == b`) for `Utf8ViewArray`.
    def eq(a : Utf8ViewArray, b : Utf8ViewArray, pool : MemoryPool = MemoryPool.default)
      compare(a, b, ComparisonOp::Eq, pool)
    end

    # Convenience inequality comparison (`a != b`) for `Utf8ViewArray`.
    def neq(a : Utf8ViewArray, b : Utf8ViewArray, pool : MemoryPool = MemoryPool.default)
      compare(a, b, ComparisonOp::Neq, pool)
    end

    # Convenience equality comparison (`a == b`) for `BinaryViewArray`.
    def eq(a : BinaryViewArray, b : BinaryViewArray, pool : MemoryPool = MemoryPool.default)
      compare(a, b, ComparisonOp::Eq, pool)
    end

    # Convenience inequality comparison (`a != b`) for `BinaryViewArray`.
    def neq(a : BinaryViewArray, b : BinaryViewArray, pool : MemoryPool = MemoryPool.default)
      compare(a, b, ComparisonOp::Neq, pool)
    end

    # Convenience equality comparison (`a == b`) for `Decimal128Array`.
    def eq(a : Decimal128Array, b : Decimal128Array, pool : MemoryPool = MemoryPool.default)
      compare(a, b, ComparisonOp::Eq, pool)
    end

    # Convenience inequality comparison (`a != b`) for `Decimal128Array`.
    def neq(a : Decimal128Array, b : Decimal128Array, pool : MemoryPool = MemoryPool.default)
      compare(a, b, ComparisonOp::Neq, pool)
    end

    @[AlwaysInline]
    private def prefix_to_be(prefix : UInt32) : UInt32
      {% if flag?(:big_endian) %}
        prefix
      {% else %}
        Intrinsics.bswap32(prefix)
      {% end %}
    end

    @[AlwaysInline]
    private def view_bytes_equal?(
      left : Utf8ViewArray | BinaryViewArray,
      lv : StringView,
      li : Int32,
      right : Utf8ViewArray | BinaryViewArray,
      rv : StringView,
      ri : Int32,
    ) : Bool
      return false unless lv.length == rv.length && lv.prefix == rv.prefix
      if lv.length <= StringView::INLINE_MAX_LEN
        lv.word_a == rv.word_a && lv.word_b == rv.word_b
      else
        lb = left.raw_bytes(li)
        rb = right.raw_bytes(ri)
        AlignedLibC.memcmp((lb.to_unsafe + 4).as(Void*), (rb.to_unsafe + 4).as(Void*), (lv.length - 4).to_u64) == 0
      end
    end

    @[AlwaysInline]
    private def view_bytes_cmp(
      left : Utf8ViewArray | BinaryViewArray,
      lv : StringView,
      li : Int32,
      right : Utf8ViewArray | BinaryViewArray,
      rv : StringView,
      ri : Int32,
    ) : Int32
      l_be = prefix_to_be(lv.prefix)
      r_be = prefix_to_be(rv.prefix)
      return l_be < r_be ? -1 : 1 if l_be != r_be
      return lv.length <=> rv.length if lv.length <= 4 && rv.length <= 4
      lb = left.raw_bytes(li)
      rb = right.raw_bytes(ri)
      min_len = Math.min(lb.size, rb.size)
      if min_len > 4
        cmp = AlignedLibC.memcmp((lb.to_unsafe + 4).as(Void*), (rb.to_unsafe + 4).as(Void*), (min_len - 4).to_u64)
        return cmp if cmp != 0
      end
      lb.size <=> rb.size
    end

    @[AlwaysInline]
    private def view_scalar_cmp(
      left : Utf8ViewArray | BinaryViewArray,
      lv : StringView,
      li : Int32,
      target : Bytes,
      target_prefix_be : UInt32,
    ) : Int32
      l_be = prefix_to_be(lv.prefix)
      return l_be < target_prefix_be ? -1 : 1 if l_be != target_prefix_be
      return lv.length <=> target.size if lv.length <= 4 && target.size <= 4
      lb = left.raw_bytes(li)
      min_len = Math.min(lb.size, target.size)
      if min_len > 4
        cmp = AlignedLibC.memcmp((lb.to_unsafe + 4).as(Void*), (target.to_unsafe + 4).as(Void*), (min_len - 4).to_u64)
        return cmp if cmp != 0
      end
      lb.size <=> target.size
    end

    # Whether two non-inline tails of `len` bytes are equal; short ones are compared
    # word by word, which beats a call to `memcmp`.
    @[AlwaysInline]
    private def view_tails_equal?(a : Pointer(UInt8), b : Pointer(UInt8), len : Int32) : Bool
      if 8 <= len <= 32
        # Four overlapping words cover every length without a branch on it.
        last = len &- 8
        second = Math.min(8, last)
        third = Math.max(last &- 8, 0)
        diff = load_word(a) ^ load_word(b)
        diff |= load_word(a + second) ^ load_word(b + second)
        diff |= load_word(a + third) ^ load_word(b + third)
        diff |= load_word(a + last) ^ load_word(b + last)
        return diff == 0
      end
      AlignedLibC.memcmp(a.as(Void*), b.as(Void*), len.to_u64) == 0
    end

    @[AlwaysInline]
    private def load_word(ptr : Pointer(UInt8)) : UInt64
      word = uninitialized UInt64
      Intrinsics.memcpy(pointerof(word).as(Void*), ptr.as(Void*), 8_u64, false)
      word
    end

    @[AlwaysInline]
    private def word_to_be(word : UInt64) : UInt64
      {% if flag?(:big_endian) %}
        word
      {% else %}
        Intrinsics.bswap64(word)
      {% end %}
    end

    # Orders inline views like their bytes: 12 bytes of text, then the length.
    @[AlwaysInline]
    private def inline_view_key(view : StringView) : UInt128
      tail = pointerof(view).as(Pointer(UInt64))[1]
      (prefix_to_be(view.prefix).to_u128! << 96) | (word_to_be(tail).to_u128! << 32) | view.length.to_u32!
    end

    # Pointer to byte 4 of the text of a view.
    @[AlwaysInline]
    private def view_tail(view : Pointer(StringView), buffers : Pointer(Pointer(UInt8))) : Pointer(UInt8)
      if view.value.length <= StringView::INLINE_MAX_LEN
        view.as(Pointer(UInt8)) + 8
      else
        buffers[view.value.buffer_index] + view.value.buffer_offset + 4
      end
    end

    # `memcmp` of the texts after their common first 4 bytes, then by length.
    @[AlwaysInline]
    private def view_tails_cmp(a : Pointer(UInt8), a_len : Int32, b : Pointer(UInt8), b_len : Int32) : Int32
      rest = Math.min(a_len, b_len) &- 4
      if rest >= 8
        a_word = word_to_be(load_word(a))
        b_word = word_to_be(load_word(b))
        return a_word < b_word ? -1 : 1 if a_word != b_word
        a += 8
        b += 8
        rest &-= 8
      end
      if rest > 0
        order = AlignedLibC.memcmp(a.as(Void*), b.as(Void*), rest.to_u64)
        return order if order != 0
      end
      a_len <=> b_len
    end

    @[AlwaysInline]
    private def view_bytes_equal_fast?(
      lv : StringView,
      rv : StringView,
      l_bptrs : Pointer(Pointer(UInt8)),
      r_bptrs : Pointer(Pointer(UInt8)),
    ) : Bool
      return false unless lv.length == rv.length && lv.prefix == rv.prefix
      if lv.length <= StringView::INLINE_MAX_LEN
        lv.word_a == rv.word_a && lv.word_b == rv.word_b
      else
        lp = l_bptrs[lv.buffer_index] + lv.buffer_offset + 4
        rp = r_bptrs[rv.buffer_index] + rv.buffer_offset + 4
        view_tails_equal?(lp, rp, lv.length &- 4)
      end
    end

    @[AlwaysInline]
    private def view_bytes_cmp_fast(
      lv_ptr : Pointer(StringView),
      rv_ptr : Pointer(StringView),
      l_bptrs : Pointer(Pointer(UInt8)),
      r_bptrs : Pointer(Pointer(UInt8)),
    ) : Int32
      lv = lv_ptr.value
      rv = rv_ptr.value
      if lv.length <= StringView::INLINE_MAX_LEN && rv.length <= StringView::INLINE_MAX_LEN
        return inline_view_key(lv) <=> inline_view_key(rv)
      end
      l_be = prefix_to_be(lv.prefix)
      r_be = prefix_to_be(rv.prefix)
      return l_be < r_be ? -1 : 1 if l_be != r_be
      view_tails_cmp(view_tail(lv_ptr, l_bptrs), lv.length, view_tail(rv_ptr, r_bptrs), rv.length)
    end

    @[AlwaysInline]
    private def view_scalar_cmp_fast(
      lv_ptr : Pointer(StringView),
      l_bptrs : Pointer(Pointer(UInt8)),
      target_ptr : Pointer(UInt8),
      target_len : Int32,
      target_prefix_be : UInt32,
      target_key : UInt128,
    ) : Int32
      lv = lv_ptr.value
      if lv.length <= StringView::INLINE_MAX_LEN && target_len <= StringView::INLINE_MAX_LEN
        return inline_view_key(lv) <=> target_key
      end
      l_be = prefix_to_be(lv.prefix)
      return l_be < target_prefix_be ? -1 : 1 if l_be != target_prefix_be
      view_tails_cmp(view_tail(lv_ptr, l_bptrs), lv.length, target_ptr + 4, target_len)
    end

    private def pack_view_compare(
      len : Int32,
      out_words : Pointer(UInt64),
      lv_valid : ValidityBitmap?,
      rv_valid : ValidityBitmap?,
      &
    ) : Nil
      full_words = len >> 6
      rem = len & 63
      if lv_valid.nil? && rv_valid.nil?
        full_words.times do |w|
          base = w << 6
          word = 0_u64
          64.times do |bit|
            word |= (yield(base + bit) ? 1_u64 : 0_u64) << bit
          end
          out_words[w] = word
        end
        if rem > 0
          base = full_words << 6
          word = 0_u64
          rem.times do |bit|
            word |= (yield(base + bit) ? 1_u64 : 0_u64) << bit
          end
          out_words[full_words] = word
        end
      else
        ln_ptr = lv_valid.try(&.buffer.data_ptr)
        ln_len = lv_valid ? lv_valid.buffer.byte_length : 0_i64
        ln_off = lv_valid ? lv_valid.bit_offset.to_i64 : 0_i64
        rn_ptr = rv_valid.try(&.buffer.data_ptr)
        rn_len = rv_valid ? rv_valid.buffer.byte_length : 0_i64
        rn_off = rv_valid ? rv_valid.bit_offset.to_i64 : 0_i64

        full_words.times do |w|
          base = w << 6
          bo = base.to_i64
          vw = (ln_ptr ? ValidityBitmap.read_word_at(ln_ptr, ln_len, ln_off + bo) : UInt64::MAX) &
               (rn_ptr ? ValidityBitmap.read_word_at(rn_ptr, rn_len, rn_off + bo) : UInt64::MAX)
          next if vw == 0_u64
          word = 0_u64
          if vw == UInt64::MAX
            64.times do |bit|
              word |= (yield(base + bit) ? 1_u64 : 0_u64) << bit
            end
          else
            m = vw
            while m != 0_u64
              tz = m.trailing_zeros_count
              word |= (yield(base + tz) ? 1_u64 : 0_u64) << tz
              m &= m - 1_u64
            end
          end
          out_words[w] = word
        end
        if rem > 0
          base = full_words << 6
          bo = base.to_i64
          vw = (ln_ptr ? ValidityBitmap.read_word_at(ln_ptr, ln_len, ln_off + bo) : UInt64::MAX) &
               (rn_ptr ? ValidityBitmap.read_word_at(rn_ptr, rn_len, rn_off + bo) : UInt64::MAX) &
               ((1_u64 << rem) - 1_u64)
          word = 0_u64
          m = vw
          while m != 0_u64
            tz = m.trailing_zeros_count
            word |= (yield(base + tz) ? 1_u64 : 0_u64) << tz
            m &= m - 1_u64
          end
          out_words[full_words] = word
        end
      end
    ensure
      Arrow.keep_alive(lv_valid, rv_valid)
    end

    private def compare_view_arrays(
      left : Utf8ViewArray | BinaryViewArray,
      right : Utf8ViewArray | BinaryViewArray,
      op : ComparisonOp,
      pool : MemoryPool,
    ) : BooleanArray
      raise ArgumentError.new("Array length mismatch: #{left.length} vs #{right.length}") unless left.length == right.length

      len = left.length
      words = ValidityBitmap.words_for_bits(len)
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: pool, zero: true)
      val_bm : ValidityBitmap? = nil
      out_valid : ValidityBitmap? = nil
      begin
        out_words = val_buf.as_ptr(UInt64)
        lv_ptr = left.views_ptr
        rv_ptr = right.views_ptr
        lv_valid = left.validity
        rv_valid = right.validity
        l_bufs = left.data_buffers.empty? ? nil : left.data_buffers.map(&.data_ptr)
        r_bufs = right.data_buffers.empty? ? nil : right.data_buffers.map(&.data_ptr)
        l_bptrs = l_bufs ? l_bufs.to_unsafe : Pointer(Pointer(UInt8)).null
        r_bptrs = r_bufs ? r_bufs.to_unsafe : Pointer(Pointer(UInt8)).null

        case op
        when .eq?
          pack_view_compare(len, out_words, lv_valid, rv_valid) { |i| view_bytes_equal_fast?(lv_ptr[i], rv_ptr[i], l_bptrs, r_bptrs) }
        when .neq?
          pack_view_compare(len, out_words, lv_valid, rv_valid) { |i| !view_bytes_equal_fast?(lv_ptr[i], rv_ptr[i], l_bptrs, r_bptrs) }
        when .lt?
          pack_view_compare(len, out_words, lv_valid, rv_valid) { |i| view_bytes_cmp_fast(lv_ptr + i, rv_ptr + i, l_bptrs, r_bptrs) < 0 }
        when .lte?
          pack_view_compare(len, out_words, lv_valid, rv_valid) { |i| view_bytes_cmp_fast(lv_ptr + i, rv_ptr + i, l_bptrs, r_bptrs) <= 0 }
        when .gt?
          pack_view_compare(len, out_words, lv_valid, rv_valid) { |i| view_bytes_cmp_fast(lv_ptr + i, rv_ptr + i, l_bptrs, r_bptrs) > 0 }
        when .gte?
          pack_view_compare(len, out_words, lv_valid, rv_valid) { |i| view_bytes_cmp_fast(lv_ptr + i, rv_ptr + i, l_bptrs, r_bptrs) >= 0 }
        end

        out_valid = ValidityBitmap.combine(lv_valid, rv_valid, pool)
        val_bm = ValidityBitmap.new(val_buf, 0, len)
        BooleanArray.new(val_bm, out_valid, len)
      rescue ex
        out_valid.try(&.release)
        if bm = val_bm
          bm.release
        else
          val_buf.release
        end
        raise ex
      end
    ensure
      Arrow.keep_alive(left, right)
    end

    private def compare_view_scalar(
      left : Utf8ViewArray | BinaryViewArray,
      target : Bytes,
      op : ComparisonOp,
      pool : MemoryPool,
    ) : BooleanArray
      len = left.length
      words = ValidityBitmap.words_for_bits(len)
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: pool, zero: true)
      val_bm : ValidityBitmap? = nil
      out_valid : ValidityBitmap? = nil
      begin
        out_words = val_buf.as_ptr(UInt64)
        lv_ptr = left.views_ptr
        lv_valid = left.validity
        target_len = target.size
        target_ptr = target.to_unsafe
        l_bufs = left.data_buffers.empty? ? nil : left.data_buffers.map(&.data_ptr)
        l_bptrs = l_bufs ? l_bufs.to_unsafe : Pointer(Pointer(UInt8)).null

        target_prefix = 0_u32
        if target_len > 0
          Intrinsics.memcpy(pointerof(target_prefix).as(Void*), target_ptr.as(Void*), Math.min(target_len, 4).to_u64, false)
        end
        target_prefix_be = prefix_to_be(target_prefix)
        target_key = target_len <= StringView::INLINE_MAX_LEN ? inline_view_key(StringView.make_inline(target_ptr, target_len)) : 0_u128

        case op
        when .eq?
          if target_len <= StringView::INLINE_MAX_LEN
            tv = StringView.make_inline(target_ptr, target_len)
            tv_lo = pointerof(tv).as(Pointer(UInt64))[0]
            tv_hi = pointerof(tv).as(Pointer(UInt64))[1]
            lv64 = left.views.as_ptr(UInt64)
            pack_view_compare(len, out_words, lv_valid, nil) { |i| ((lv64[2_i64 &* i] ^ tv_lo) | (lv64[2_i64 &* i &+ 1] ^ tv_hi)) == 0 }
          else
            tail_len = target_len - 4
            target_tail = target_ptr + 4
            pack_view_compare(len, out_words, lv_valid, nil) do |i|
              v = lv_ptr[i]
              v.length == target_len && v.prefix == target_prefix &&
                view_tails_equal?(l_bptrs[v.buffer_index] + v.buffer_offset + 4, target_tail, tail_len)
            end
          end
        when .neq?
          if target_len <= StringView::INLINE_MAX_LEN
            tv = StringView.make_inline(target_ptr, target_len)
            tv_lo = pointerof(tv).as(Pointer(UInt64))[0]
            tv_hi = pointerof(tv).as(Pointer(UInt64))[1]
            lv64 = left.views.as_ptr(UInt64)
            pack_view_compare(len, out_words, lv_valid, nil) { |i| ((lv64[2_i64 &* i] ^ tv_lo) | (lv64[2_i64 &* i &+ 1] ^ tv_hi)) != 0 }
          else
            tail_len = target_len - 4
            target_tail = target_ptr + 4
            pack_view_compare(len, out_words, lv_valid, nil) do |i|
              v = lv_ptr[i]
              !(v.length == target_len && v.prefix == target_prefix &&
                view_tails_equal?(l_bptrs[v.buffer_index] + v.buffer_offset + 4, target_tail, tail_len))
            end
          end
        when .lt?
          pack_view_compare(len, out_words, lv_valid, nil) do |i|
            view_scalar_cmp_fast(lv_ptr + i, l_bptrs, target_ptr, target_len, target_prefix_be, target_key) < 0
          end
        when .lte?
          pack_view_compare(len, out_words, lv_valid, nil) do |i|
            view_scalar_cmp_fast(lv_ptr + i, l_bptrs, target_ptr, target_len, target_prefix_be, target_key) <= 0
          end
        when .gt?
          pack_view_compare(len, out_words, lv_valid, nil) do |i|
            view_scalar_cmp_fast(lv_ptr + i, l_bptrs, target_ptr, target_len, target_prefix_be, target_key) > 0
          end
        when .gte?
          pack_view_compare(len, out_words, lv_valid, nil) do |i|
            view_scalar_cmp_fast(lv_ptr + i, l_bptrs, target_ptr, target_len, target_prefix_be, target_key) >= 0
          end
        end

        out_valid = lv_valid.try(&.retain)
        val_bm = ValidityBitmap.new(val_buf, 0, len)
        BooleanArray.new(val_bm, out_valid, len)
      rescue ex
        out_valid.try(&.release)
        if bm = val_bm
          bm.release
        else
          val_buf.release
        end
        raise ex
      end
    ensure
      Arrow.keep_alive(left)
    end

    # Whether the columns count time in different units, so their ticks must be scaled to
    # compare. Raises if they measure different things.
    private def mixed_time_units?(a : DataType, b : DataType) : Bool
      a_ticks = nanoseconds_per_tick(a)
      b_ticks = nanoseconds_per_tick(b)
      return false unless a_ticks && b_ticks
      if a.kind.duration? != b.kind.duration? || a.time? != b.time?
        raise TypeError.new("Cannot compare #{a} with #{b}")
      end
      a_ticks != b_ticks
    end

    private def nanoseconds_per_tick(type : DataType) : Int64?
      return 86_400_000_000_000_i64 if type.kind.date32?
      return 1_000_000_i64 if type.kind.date64?
      case type.time_unit
      in Nil           then nil
      in .second?      then 1_000_000_000_i64
      in .millisecond? then 1_000_000_i64
      in .microsecond? then 1_000_i64
      in .nanosecond?  then 1_i64
      end
    end

    # Factors that bring raw values of both types to the finer of their units.
    private def common_tick_factors(a : DataType, b : DataType) : {Int64, Int64}
      a_ticks = nanoseconds_per_tick(a) || 1_i64
      b_ticks = nanoseconds_per_tick(b) || 1_i64
      finer = Math.min(a_ticks, b_ticks)
      {a_ticks // finer, b_ticks // finer}
    end

    # Compares in 128 bits, where scaling to the finer unit cannot overflow.
    private def compare_ticks(
      left : PrimitiveArray(L),
      right : PrimitiveArray(R),
      op : ComparisonOp,
      pool : MemoryPool,
    ) : BooleanArray forall L, R
      {% if [Int32, Int64].includes?(L.resolve) && [Int32, Int64].includes?(R.resolve) %}
        l_factor, r_factor = common_tick_factors(left.data_type, right.data_type)
        l_ptr = left.to_slice.to_unsafe
        r_ptr = right.to_slice.to_unsafe
        out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
        values = begin
          ValidityBitmap.new_filled(left.length, false, pool)
        rescue ex
          out_valid.try(&.release)
          raise ex
        end
        words = values.buffer.as_ptr(UInt64)
        case op
        {% for name, operator in {eq: "==", neq: "!=", lt: "<", lte: "<=", gt: ">", gte: ">="} %}
          when .{{name}}?
            pack_view_compare(left.length, words, nil, nil) do |i|
              l_ptr[i].to_i128! &* l_factor {{operator.id}} r_ptr[i].to_i128! &* r_factor
            end
        {% end %}
        end
        # The bitmap was counted when all of its bits were unset.
        BooleanArray.new(ValidityBitmap.new(values.buffer, 0, left.length), out_valid, left.length)
      {% else %}
        raise TypeError.new("Cannot compare #{left.data_type} with #{right.data_type}")
      {% end %}
    ensure
      Arrow.keep_alive(left, right)
    end

    private def eval_distinct(
      left : ColumnArray,
      right : ColumnArray,
      distinct : Bool,
      pool : MemoryPool,
    ) : BooleanArray
      raise ArgumentError.new("Array length mismatch: #{left.length} vs #{right.length}") unless left.length == right.length
      by_cell = mixed_decimals?(left.data_type, right.data_type) || mixed_time_units?(left.data_type, right.data_type)

      len = left.length
      words = ValidityBitmap.words_for_bits(len)
      byte_len = words.to_i64 * 8_i64
      val_buf = AlignedBuffer.allocate(byte_len, pool: pool, zero: true)
      val_bm : ValidityBitmap? = nil

      begin
        if len > 0
          # Hoist type dispatch out of the row loop for all dense same-type arrays
          if by_cell
            eval_distinct_cells(left, right, distinct, val_buf)
          else
            eval_distinct_typed(left, right, distinct, val_buf)
          end
        end

        val_bm = ValidityBitmap.new(val_buf, 0, len)
        BooleanArray.new(val_bm, nil, len)
      rescue ex
        if bm = val_bm
          bm.release
        else
          val_buf.release
        end
        raise ex
      end
    end

    # Evaluates distinctness for columns whose values compare without conversion.
    private def eval_distinct_typed(left : ColumnArray, right : ColumnArray, distinct : Bool, val_buf : AlignedBuffer) : Nil
      {% begin %}
      case {left, right}
      {% for name in %w(Int8 Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64 Float16 Float32 Float64 Int256) %}
      when { {{name.id}}Array, {{name.id}}Array } then eval_distinct_primitive(left, right, distinct, val_buf)
      {% end %}
      when {BooleanArray, BooleanArray} then eval_distinct_boolean(left, right, distinct, val_buf)
      when {Utf8ViewArray, Utf8ViewArray}
        eval_distinct_views(left, right, distinct, val_buf)
      when {BinaryViewArray, BinaryViewArray}
        eval_distinct_views(left, right, distinct, val_buf)
      when {Decimal128Array, Decimal128Array}
        eval_distinct_decimal128(left, right, distinct, val_buf)
      when {NullColumnArray, NullColumnArray}
        unless distinct
          AlignedLibC.memset(val_buf.data_ptr.as(Void*), 0xFF, val_buf.byte_length.to_u64)
          rem = left.length & 63
          val_buf.as_ptr(UInt64)[left.length >> 6] &= (1_u64 << rem) - 1_u64 if rem > 0
        end
      else
        eval_distinct_cells(left, right, distinct, val_buf)
      end
      {% end %}
    ensure
      Arrow.keep_alive(val_buf)
    end

    # Evaluates distinctness one row at a time, looking through dictionaries, constants,
    # runs, and unions.
    private def eval_distinct_cells(left : ColumnArray, right : ColumnArray, distinct : Bool, val_buf : AlignedBuffer) : Nil
      val_ptr = val_buf.data_ptr
      if left.is_a?(ConstantArray) && right.is_a?(ConstantArray) && left.length > 1
        eval_distinct_cells(left.value, right.value, distinct, val_buf)
        if val_ptr[0] == 1
          words = val_buf.as_ptr(UInt64).to_slice(ValidityBitmap.words_for_bits(left.length))
          words.fill(UInt64::MAX)
          words[-1] >>= 64 - (left.length & 63) if left.length & 63 != 0
        end
        return
      end
      left.length.times do |i|
        same = cells_equal?(left, i, right, i)
        val_ptr[i >> 3] |= (1_u8 << (i & 7)) if same != distinct
      end
    ensure
      Arrow.keep_alive(val_buf)
    end

    private def eval_distinct_primitive(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      distinct : Bool,
      val_buf : AlignedBuffer,
    ) : Nil forall T
      len = left.length
      out_words = val_buf.as_ptr(UInt64)
      l_ptr = left.to_slice.to_unsafe
      r_ptr = right.to_slice.to_unsafe
      lv = left.validity
      rv = right.validity

      if lv.nil? && rv.nil?
        {% if T == Float16 || T == Float32 || T == Float64 %}
          if distinct
            pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| !((a.nan? && b.nan?) || a == b) }
          else
            pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| (a.nan? && b.nan?) || a == b }
          end
        {% else %}
          if distinct
            pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a != b }
          else
            pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a == b }
          end
        {% end %}
        return
      end

      # Word-wise 64-bit nullable distinct/not-distinct:
      # same_w = (~ln_w & ~rn_w) | (ln_w & rn_w & eq_w)
      full_words = len >> 6
      rem = len & 63
      ln_buf = lv.try(&.buffer)
      rn_buf = rv.try(&.buffer)
      aligned_n = (lv.nil? || (lv.bit_offset == 0 && ln_buf.not_nil!.byte_length >= full_words.to_i64 * 8_i64 && (ln_buf.not_nil!.data_ptr.address & 7_u64) == 0_u64)) &&
                  (rv.nil? || (rv.bit_offset == 0 && rn_buf.not_nil!.byte_length >= full_words.to_i64 * 8_i64 && (rn_buf.not_nil!.data_ptr.address & 7_u64) == 0_u64))
      ln_w_ptr = (aligned_n && ln_buf) ? ln_buf.as_ptr(UInt64) : Pointer(UInt64).null
      rn_w_ptr = (aligned_n && rn_buf) ? rn_buf.as_ptr(UInt64) : Pointer(UInt64).null
      ln_ptr = ln_buf.try(&.data_ptr)
      ln_len = ln_buf ? ln_buf.byte_length : 0_i64
      ln_off = lv ? lv.bit_offset.to_i64 : 0_i64
      rn_ptr = rn_buf.try(&.data_ptr)
      rn_len = rn_buf ? rn_buf.byte_length : 0_i64
      rn_off = rv ? rv.bit_offset.to_i64 : 0_i64

      full_words.times do |w|
        base = w << 6
        bo = base.to_i64
        ln_w = if aligned_n
                 ln_w_ptr.null? ? UInt64::MAX : ln_w_ptr[w]
               else
                 ln_ptr ? ValidityBitmap.read_word_at(ln_ptr, ln_len, ln_off + bo) : UInt64::MAX
               end
        rn_w = if aligned_n
                 rn_w_ptr.null? ? UInt64::MAX : rn_w_ptr[w]
               else
                 rn_ptr ? ValidityBitmap.read_word_at(rn_ptr, rn_len, rn_off + bo) : UInt64::MAX
               end

        eq_w = 0_u64
        64.times do |bit|
          c = {% if T == Float16 || T == Float32 || T == Float64 %}
                begin
                  a = l_ptr[base + bit]
                  b = r_ptr[base + bit]
                  (a.nan? && b.nan?) || a == b
                end
              {% else %}
                l_ptr[base + bit] == r_ptr[base + bit]
              {% end %}
          eq_w |= (c ? 1_u64 : 0_u64) << bit
        end
        same_w = (~ln_w & ~rn_w) | (ln_w & rn_w & eq_w)
        out_words[w] = distinct ? ~same_w : same_w
      end

      if rem > 0
        base = full_words << 6
        bo = base.to_i64
        ln_w = ln_ptr ? ValidityBitmap.read_word_at(ln_ptr, ln_len, ln_off + bo) : UInt64::MAX
        rn_w = rn_ptr ? ValidityBitmap.read_word_at(rn_ptr, rn_len, rn_off + bo) : UInt64::MAX
        eq_w = 0_u64
        rem.times do |bit|
          c = {% if T == Float16 || T == Float32 || T == Float64 %}
                begin
                  a = l_ptr[base + bit]
                  b = r_ptr[base + bit]
                  (a.nan? && b.nan?) || a == b
                end
              {% else %}
                l_ptr[base + bit] == r_ptr[base + bit]
              {% end %}
          eq_w |= (c ? 1_u64 : 0_u64) << bit
        end
        same_w = (~ln_w & ~rn_w) | (ln_w & rn_w & eq_w)
        mask = (1_u64 << rem) - 1_u64
        out_words[full_words] = (distinct ? ~same_w : same_w) & mask
      end
    ensure
      Arrow.keep_alive(val_buf, left, right)
    end

    private def eval_distinct_boolean(
      left : BooleanArray,
      right : BooleanArray,
      distinct : Bool,
      val_buf : AlignedBuffer,
    ) : Nil
      len = left.length
      words = ValidityBitmap.words_for_bits(len)
      out_words = val_buf.as_ptr(UInt64)
      full_words = len >> 6
      rem = len & 63

      lv_ptr = left.values.buffer.data_ptr
      lv_len = left.values.buffer.byte_length
      lv_off = left.values.bit_offset.to_i64
      rv_ptr = right.values.buffer.data_ptr
      rv_len = right.values.buffer.byte_length
      rv_off = right.values.bit_offset.to_i64

      ln_bm = left.validity
      ln_ptr = ln_bm.try(&.buffer.data_ptr)
      ln_len = ln_bm ? ln_bm.buffer.byte_length : 0_i64
      ln_off = ln_bm ? ln_bm.bit_offset.to_i64 : 0_i64

      rn_bm = right.validity
      rn_ptr = rn_bm.try(&.buffer.data_ptr)
      rn_len = rn_bm ? rn_bm.buffer.byte_length : 0_i64
      rn_off = rn_bm ? rn_bm.bit_offset.to_i64 : 0_i64

      words.times do |w|
        bo = w.to_i64 << 6
        lv_w = ValidityBitmap.read_word_at(lv_ptr, lv_len, lv_off + bo)
        rv_w = ValidityBitmap.read_word_at(rv_ptr, rv_len, rv_off + bo)
        ln_w = ln_ptr ? ValidityBitmap.read_word_at(ln_ptr, ln_len, ln_off + bo) : UInt64::MAX
        rn_w = rn_ptr ? ValidityBitmap.read_word_at(rn_ptr, rn_len, rn_off + bo) : UInt64::MAX
        same = (~ln_w & ~rn_w) | (ln_w & rn_w & ~(lv_w ^ rv_w))
        out_words[w] = distinct ? ~same : same
      end

      if rem > 0
        out_words[full_words] &= (1_u64 << rem) - 1_u64
      end
    ensure
      Arrow.keep_alive(left, right, val_buf)
    end

    private def eval_distinct_views(
      left : Utf8ViewArray | BinaryViewArray,
      right : Utf8ViewArray | BinaryViewArray,
      distinct : Bool,
      val_buf : AlignedBuffer,
    ) : Nil
      len = left.length
      val_ptr = val_buf.data_ptr
      lv_ptr = left.views_ptr
      rv_ptr = right.views_ptr
      lv_valid = left.validity
      rv_valid = right.validity

      if lv_valid.nil? && rv_valid.nil?
        if distinct
          len.times do |i|
            val_ptr[i >> 3] |= (1_u8 << (i & 7)) unless view_bytes_equal?(left, lv_ptr[i], i, right, rv_ptr[i], i)
          end
        else
          len.times do |i|
            val_ptr[i >> 3] |= (1_u8 << (i & 7)) if view_bytes_equal?(left, lv_ptr[i], i, right, rv_ptr[i], i)
          end
        end
      else
        len.times do |i|
          ln = !lv_valid.nil? && lv_valid.null?(i)
          rn = !rv_valid.nil? && rv_valid.null?(i)
          same = if ln && rn
                   true
                 elsif ln || rn
                   false
                 else
                   view_bytes_equal?(left, lv_ptr[i], i, right, rv_ptr[i], i)
                 end
          val_ptr[i >> 3] |= (1_u8 << (i & 7)) if (distinct ? !same : same)
        end
      end
    ensure
      Arrow.keep_alive(left, right, val_buf)
    end

    private def eval_distinct_decimal128(
      left : Decimal128Array,
      right : Decimal128Array,
      distinct : Bool,
      val_buf : AlignedBuffer,
    ) : Nil
      len = left.length
      l_ptr = left.to_slice.to_unsafe
      r_ptr = right.to_slice.to_unsafe
      ls = left.scale.to_i32
      rs = right.scale.to_i32
      lv = left.validity
      rv = right.validity

      if ls == rs && lv.nil? && rv.nil?
        out_words = val_buf.as_ptr(UInt64)
        if distinct
          pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a != b }
        else
          pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a == b }
        end
        return
      end

      val_ptr = val_buf.data_ptr
      len.times do |i|
        ln = !lv.nil? && lv.null?(i)
        rn = !rv.nil? && rv.null?(i)
        same = if ln && rn
                 true
               elsif ln || rn
                 false
               elsif ls == rs
                 l_ptr[i] == r_ptr[i]
               else
                 compare_scaled_i128(l_ptr[i], ls, r_ptr[i], rs) == 0
               end
        val_ptr[i >> 3] |= (1_u8 << (i & 7)) if (distinct ? !same : same)
      end
    ensure
      Arrow.keep_alive(val_buf, left, right)
    end

    private def compare_scaled_i128(a : Int128, a_scale : Int32, b : Int128, b_scale : Int32) : Int32
      return a <=> b if a_scale == b_scale
      if a_scale < b_scale
        diff = b_scale - a_scale
        if diff > 38
          return a == 0_i128 ? (0_i128 <=> b) : (a > 0_i128 ? 1 : -1)
        end
        factor = Decimal128Array::POW10_U128[diff]
        compare_i128_mul_vs_i128(a, factor, b)
      else
        diff = a_scale - b_scale
        if diff > 38
          return b == 0_i128 ? (a <=> 0_i128) : (b > 0_i128 ? -1 : 1)
        end
        factor = Decimal128Array::POW10_U128[diff]
        -compare_i128_mul_vs_i128(b, factor, a)
      end
    end

    # Compares `a * factor` against `b` without overflowing `Int128`.
    private def compare_i128_mul_vs_i128(a : Int128, factor : UInt128, b : Int128) : Int32
      return 0_i128 <=> b if a == 0_i128
      return 1 if a > 0_i128 && b <= 0_i128
      return -1 if a < 0_i128 && b >= 0_i128

      ua = a < 0 ? (0_u128 &- a.to_u128!) : a.to_u128!
      ub = b < 0 ? (0_u128 &- b.to_u128!) : b.to_u128!

      mag_cmp = if ua > UInt128::MAX // factor
                  1
                else
                  (ua * factor) <=> ub
                end
      a > 0 ? mag_cmp : -mag_cmp
    end

    private def pack_compare_arrays(
      len : Int32,
      out_words : Pointer(UInt64),
      l_ptr : Pointer(T),
      r_ptr : Pointer(T),
      &
    ) : Nil forall T
      full_words = len >> 6
      rem = len & 63

      {% if T == Float16 || T == Float32 || T == Float64 %}
        full_words.times do |w|
          base = w << 6
          word = 0_u64
          64.times do |bit|
            word |= (yield(l_ptr[base + bit], r_ptr[base + bit]) ? 1_u64 : 0_u64) << bit
          end
          out_words[w] = word
        end
      {% else %}
        full_words.times do |w|
          base = w << 6
          word = 0_u64
          b = 0
          while b < 64
            c0 = yield(l_ptr[base + b], r_ptr[base + b]) ? 1_u64 : 0_u64
            c1 = yield(l_ptr[base + b + 1], r_ptr[base + b + 1]) ? 2_u64 : 0_u64
            c2 = yield(l_ptr[base + b + 2], r_ptr[base + b + 2]) ? 4_u64 : 0_u64
            c3 = yield(l_ptr[base + b + 3], r_ptr[base + b + 3]) ? 8_u64 : 0_u64
            c4 = yield(l_ptr[base + b + 4], r_ptr[base + b + 4]) ? 16_u64 : 0_u64
            c5 = yield(l_ptr[base + b + 5], r_ptr[base + b + 5]) ? 32_u64 : 0_u64
            c6 = yield(l_ptr[base + b + 6], r_ptr[base + b + 6]) ? 64_u64 : 0_u64
            c7 = yield(l_ptr[base + b + 7], r_ptr[base + b + 7]) ? 128_u64 : 0_u64
            byte = c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7
            word |= byte << b
            b += 8
          end
          out_words[w] = word
        end
      {% end %}

      if rem > 0
        base = full_words << 6
        word = 0_u64
        rem.times do |bit|
          word |= (yield(l_ptr[base + bit], r_ptr[base + bit]) ? 1_u64 : 0_u64) << bit
        end
        out_words[full_words] = word
      end
    end

    private def pack_compare_scalar(
      len : Int32,
      out_words : Pointer(UInt64),
      l_ptr : Pointer(T),
      scalar : T,
      &
    ) : Nil forall T
      full_words = len >> 6
      rem = len & 63

      full_words.times do |w|
        base = w << 6
        word = 0_u64
        b = 0
        while b < 64
          c0 = yield(l_ptr[base + b], scalar) ? 1_u64 : 0_u64
          c1 = yield(l_ptr[base + b + 1], scalar) ? 2_u64 : 0_u64
          c2 = yield(l_ptr[base + b + 2], scalar) ? 4_u64 : 0_u64
          c3 = yield(l_ptr[base + b + 3], scalar) ? 8_u64 : 0_u64
          c4 = yield(l_ptr[base + b + 4], scalar) ? 16_u64 : 0_u64
          c5 = yield(l_ptr[base + b + 5], scalar) ? 32_u64 : 0_u64
          c6 = yield(l_ptr[base + b + 6], scalar) ? 64_u64 : 0_u64
          c7 = yield(l_ptr[base + b + 7], scalar) ? 128_u64 : 0_u64
          byte = c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7
          word |= byte << b
          b += 8
        end
        out_words[w] = word
      end

      if rem > 0
        base = full_words << 6
        word = 0_u64
        rem.times do |bit|
          word |= (yield(l_ptr[base + bit], scalar) ? 1_u64 : 0_u64) << bit
        end
        out_words[full_words] = word
      end
    end

    @[AlwaysInline]
    private def compare_bytes(a : Bytes, b : Bytes) : Int32
      min_len = Math.min(a.size, b.size)
      if min_len > 0
        cmp = AlignedLibC.memcmp(a.to_unsafe.as(Void*), b.to_unsafe.as(Void*), min_len.to_u64)
        return cmp if cmp != 0
      end
      a.size <=> b.size
    end
  end
end
