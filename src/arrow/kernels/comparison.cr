require "arrow-array"

module Arrow
  module Kernels
    extend self

    enum ComparisonOp : UInt8
      Eq
      Neq
      Lt
      Lte
      Gt
      Gte
    end

    # Vectorized primitive array vs primitive array comparison.
    # Packs 64 comparison outcomes directly into each `UInt64` bitmap word.
    def compare(
      left : PrimitiveArray(T),
      right : PrimitiveArray(T),
      op : ComparisonOp,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray forall T
      raise ArgumentError.new("Array length mismatch: #{left.length} vs #{right.length}") unless left.length == right.length

      len = left.length
      words = ValidityBitmap.words_for_bits(len)
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8, pool: pool, zero: true)
      out_words = val_buf.as_ptr(UInt64)
      l_ptr = left.values_ptr
      r_ptr = right.values_ptr

      case op
      when .eq?  then pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a == b }
      when .neq? then pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a != b }
      when .lt?  then pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a < b }
      when .lte? then pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a <= b }
      when .gt?  then pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a > b }
      when .gte? then pack_compare_arrays(len, out_words, l_ptr, r_ptr) { |a, b| a >= b }
      end

      out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
      BooleanArray.new(ValidityBitmap.new(val_buf, 0, len), out_valid, len)
    end

    # Vectorized Boolean vs Boolean comparison (`false < true`, propagates nulls).
    def compare(
      left : BooleanArray,
      right : BooleanArray,
      op : ComparisonOp,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray
      raise ArgumentError.new("Array length mismatch: #{left.length} vs #{right.length}") unless left.length == right.length

      len = left.length
      words = ValidityBitmap.words_for_bits(len)
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8, pool: pool, zero: true)
      val_ptr = val_buf.data_ptr
      lv = left.values
      rv = right.values

      len.times do |i|
        a = lv.valid?(i)
        b = rv.valid?(i)
        matched = case op
                  when .eq?  then a == b
                  when .neq? then a != b
                  when .lt?  then !a && b
                  when .lte? then !a || b
                  when .gt?  then a && !b
                  else            a || !b
                  end
        val_ptr[i >> 3] |= (1_u8 << (i & 7)) if matched
      end

      out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
      BooleanArray.new(ValidityBitmap.new(val_buf, 0, len), out_valid, len)
    end

    # Boolean array vs scalar comparison.
    def compare_scalar(
      left : BooleanArray,
      scalar : Bool,
      op : ComparisonOp,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray
      len = left.length
      words = ValidityBitmap.words_for_bits(len)
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8, pool: pool, zero: true)
      val_ptr = val_buf.data_ptr
      lv = left.values

      len.times do |i|
        a = lv.valid?(i)
        matched = case op
                  when .eq?  then a == scalar
                  when .neq? then a != scalar
                  when .lt?  then !a && scalar
                  when .lte? then !a || scalar
                  when .gt?  then a && !scalar
                  else            a || !scalar
                  end
        val_ptr[i >> 3] |= (1_u8 << (i & 7)) if matched
      end

      BooleanArray.new(ValidityBitmap.new(val_buf, 0, len), left.validity.try(&.retain), len)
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
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8, pool: pool, zero: true)
      out_words = val_buf.as_ptr(UInt64)
      l_ptr = left.values_ptr
      r_ptr = right.values_ptr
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
        len.times do |i|
          next unless left.valid?(i) && right.valid?(i)
          cmp = compare_scaled_i128(l_ptr[i], ls, r_ptr[i], rs)
          matched = case op
                    when .eq?  then cmp == 0
                    when .neq? then cmp != 0
                    when .lt?  then cmp < 0
                    when .lte? then cmp <= 0
                    when .gt?  then cmp > 0
                    else            cmp >= 0
                    end
          val_ptr[i >> 3] |= (1_u8 << (i & 7)) if matched
        end
      end

      out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
      BooleanArray.new(ValidityBitmap.new(val_buf, 0, len), out_valid, len)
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
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8, pool: pool, zero: true)
      out_words = val_buf.as_ptr(UInt64)
      l_ptr = left.values_ptr

      case op
      when .eq?  then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a == b }
      when .neq? then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a != b }
      when .lt?  then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a < b }
      when .lte? then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a <= b }
      when .gt?  then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a > b }
      when .gte? then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a >= b }
      end

      BooleanArray.new(ValidityBitmap.new(val_buf, 0, len), left.validity.try(&.retain), len)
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
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8, pool: pool, zero: true)
      out_words = val_buf.as_ptr(UInt64)
      l_ptr = left.values_ptr

      case op
      when .eq?  then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a == b }
      when .neq? then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a != b }
      when .lt?  then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a < b }
      when .lte? then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a <= b }
      when .gt?  then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a > b }
      when .gte? then pack_compare_scalar(len, out_words, l_ptr, scalar) { |a, b| a >= b }
      end

      BooleanArray.new(ValidityBitmap.new(val_buf, 0, len), left.validity.try(&.retain), len)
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

    # Convenience wrappers
    def eq(a : PrimitiveArray(T), b : PrimitiveArray(T), pool : MemoryPool = MemoryPool.default) forall T
      compare(a, b, ComparisonOp::Eq, pool)
    end

    def neq(a : PrimitiveArray(T), b : PrimitiveArray(T), pool : MemoryPool = MemoryPool.default) forall T
      compare(a, b, ComparisonOp::Neq, pool)
    end

    def lt(a : PrimitiveArray(T), b : PrimitiveArray(T), pool : MemoryPool = MemoryPool.default) forall T
      compare(a, b, ComparisonOp::Lt, pool)
    end

    def lte(a : PrimitiveArray(T), b : PrimitiveArray(T), pool : MemoryPool = MemoryPool.default) forall T
      compare(a, b, ComparisonOp::Lte, pool)
    end

    def gt(a : PrimitiveArray(T), b : PrimitiveArray(T), pool : MemoryPool = MemoryPool.default) forall T
      compare(a, b, ComparisonOp::Gt, pool)
    end

    def gte(a : PrimitiveArray(T), b : PrimitiveArray(T), pool : MemoryPool = MemoryPool.default) forall T
      compare(a, b, ComparisonOp::Gte, pool)
    end

    def eq(a : BooleanArray, b : BooleanArray, pool : MemoryPool = MemoryPool.default)
      compare(a, b, ComparisonOp::Eq, pool)
    end

    def neq(a : BooleanArray, b : BooleanArray, pool : MemoryPool = MemoryPool.default)
      compare(a, b, ComparisonOp::Neq, pool)
    end

    def eq(a : Utf8ViewArray, b : Utf8ViewArray, pool : MemoryPool = MemoryPool.default)
      compare(a, b, ComparisonOp::Eq, pool)
    end

    def neq(a : Utf8ViewArray, b : Utf8ViewArray, pool : MemoryPool = MemoryPool.default)
      compare(a, b, ComparisonOp::Neq, pool)
    end

    def eq(a : BinaryViewArray, b : BinaryViewArray, pool : MemoryPool = MemoryPool.default)
      compare(a, b, ComparisonOp::Eq, pool)
    end

    def neq(a : BinaryViewArray, b : BinaryViewArray, pool : MemoryPool = MemoryPool.default)
      compare(a, b, ComparisonOp::Neq, pool)
    end

    def eq(a : Decimal128Array, b : Decimal128Array, pool : MemoryPool = MemoryPool.default)
      compare(a, b, ComparisonOp::Eq, pool)
    end

    def neq(a : Decimal128Array, b : Decimal128Array, pool : MemoryPool = MemoryPool.default)
      compare(a, b, ComparisonOp::Neq, pool)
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
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8, pool: pool, zero: true)
      val_ptr = val_buf.data_ptr
      lv_ptr = left.views_ptr
      rv_ptr = right.views_ptr

      case op
      when .eq?
        len.times do |i|
          next unless left.valid?(i) && right.valid?(i)
          lv = lv_ptr[i]
          rv = rv_ptr[i]
          next unless lv.length == rv.length && lv.prefix == rv.prefix
          if lv.length <= StringView::INLINE_MAX_LEN
            if lv.word_a == rv.word_a && lv.word_b == rv.word_b
              val_ptr[i >> 3] |= (1_u8 << (i & 7))
            end
          else
            if compare_bytes(left.raw_bytes(i), right.raw_bytes(i)) == 0
              val_ptr[i >> 3] |= (1_u8 << (i & 7))
            end
          end
        end
      when .neq?
        len.times do |i|
          next unless left.valid?(i) && right.valid?(i)
          lv = lv_ptr[i]
          rv = rv_ptr[i]
          same = if lv.length != rv.length || lv.prefix != rv.prefix
                   false
                 elsif lv.length <= StringView::INLINE_MAX_LEN
                   lv.word_a == rv.word_a && lv.word_b == rv.word_b
                 else
                   compare_bytes(left.raw_bytes(i), right.raw_bytes(i)) == 0
                 end
          val_ptr[i >> 3] |= (1_u8 << (i & 7)) unless same
        end
      when .lt?, .lte?, .gt?, .gte?
        len.times do |i|
          next unless left.valid?(i) && right.valid?(i)
          cmp = compare_bytes(left.raw_bytes(i), right.raw_bytes(i))
          matched = case op
                    when .lt?  then cmp < 0
                    when .lte? then cmp <= 0
                    when .gt?  then cmp > 0
                    else            cmp >= 0
                    end
          val_ptr[i >> 3] |= (1_u8 << (i & 7)) if matched
        end
      end

      out_valid = ValidityBitmap.combine(left.validity, right.validity, pool)
      BooleanArray.new(ValidityBitmap.new(val_buf, 0, len), out_valid, len)
    end

    private def compare_view_scalar(
      left : Utf8ViewArray | BinaryViewArray,
      target : Bytes,
      op : ComparisonOp,
      pool : MemoryPool,
    ) : BooleanArray
      len = left.length
      words = ValidityBitmap.words_for_bits(len)
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8, pool: pool, zero: true)
      val_ptr = val_buf.data_ptr

      case op
      when .eq?
        len.times do |i|
          if left.valid?(i) && left.equals_bytes?(i, target)
            val_ptr[i >> 3] |= (1_u8 << (i & 7))
          end
        end
      when .neq?
        len.times do |i|
          if left.valid?(i) && !left.equals_bytes?(i, target)
            val_ptr[i >> 3] |= (1_u8 << (i & 7))
          end
        end
      when .lt?, .lte?, .gt?, .gte?
        len.times do |i|
          next unless left.valid?(i)
          cmp = compare_bytes(left.raw_bytes(i), target)
          matched = case op
                    when .lt?  then cmp < 0
                    when .lte? then cmp <= 0
                    when .gt?  then cmp > 0
                    else            cmp >= 0
                    end
          val_ptr[i >> 3] |= (1_u8 << (i & 7)) if matched
        end
      end

      BooleanArray.new(ValidityBitmap.new(val_buf, 0, len), left.validity.try(&.retain), len)
    end

    private def eval_distinct(
      left : ColumnArray,
      right : ColumnArray,
      distinct : Bool,
      pool : MemoryPool,
    ) : BooleanArray
      raise ArgumentError.new("Array length mismatch: #{left.length} vs #{right.length}") unless left.length == right.length

      len = left.length
      words = ValidityBitmap.words_for_bits(len)
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8, pool: pool, zero: true)
      val_ptr = val_buf.data_ptr

      begin
        len.times do |i|
          ln = left.null?(i)
          rn = right.null?(i)
          same = if ln && rn
                   true
                 elsif ln || rn
                   false
                 else
                   cells_equal?(left, i, right, i)
                 end
          if distinct ? !same : same
            val_ptr[i >> 3] |= (1_u8 << (i & 7))
          end
        end
      rescue ex
        val_buf.release
        raise ex
      end

      BooleanArray.new(ValidityBitmap.new(val_buf, 0, len), nil, len)
    end

    private def cells_equal?(left_in : ColumnArray, li : Int32, right_in : ColumnArray, ri : Int32) : Bool
      left : ColumnArray = left_in
      right : ColumnArray = right_in
      if left.is_a?(ConstantArray)
        return cells_equal?(left.value, 0, right, ri)
      end
      if right.is_a?(ConstantArray)
        return cells_equal?(left, li, right.value, 0)
      end
      if left.is_a?(DictionaryArray)
        return cells_equal?(left.values, left.key_at(li), right, ri)
      end
      if right.is_a?(DictionaryArray)
        return cells_equal?(left, li, right.values, right.key_at(ri))
      end

      case {left, right}
      when {Int8Array, Int8Array}     then left.raw_value(li) == right.raw_value(ri)
      when {Int16Array, Int16Array}   then left.raw_value(li) == right.raw_value(ri)
      when {Int32Array, Int32Array}   then left.raw_value(li) == right.raw_value(ri)
      when {Int64Array, Int64Array}   then left.raw_value(li) == right.raw_value(ri)
      when {UInt8Array, UInt8Array}   then left.raw_value(li) == right.raw_value(ri)
      when {UInt16Array, UInt16Array} then left.raw_value(li) == right.raw_value(ri)
      when {UInt32Array, UInt32Array} then left.raw_value(li) == right.raw_value(ri)
      when {UInt64Array, UInt64Array} then left.raw_value(li) == right.raw_value(ri)
      when {Float32Array, Float32Array}
        a = left.raw_value(li)
        b = right.raw_value(ri)
        (a.nan? && b.nan?) || a == b
      when {Float64Array, Float64Array}
        a = left.raw_value(li)
        b = right.raw_value(ri)
        (a.nan? && b.nan?) || a == b
      when {BooleanArray, BooleanArray}
        left.raw_value(li) == right.raw_value(ri)
      when {Utf8ViewArray, Utf8ViewArray}
        compare_bytes(left.raw_bytes(li), right.raw_bytes(ri)) == 0
      when {BinaryViewArray, BinaryViewArray}
        compare_bytes(left.raw_bytes(li), right.raw_bytes(ri)) == 0
      when {Decimal128Array, Decimal128Array}
        compare_scaled_i128(left.raw_value(li), left.scale.to_i32, right.raw_value(ri), right.scale.to_i32) == 0
      when {IntervalArray, IntervalArray}
        left[li] == right[ri]
      when {NullColumnArray, NullColumnArray}
        true
      else
        raise UnsupportedError.new("is_distinct_from not supported for #{left.class} vs #{right.class}")
      end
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

      full_words.times do |w|
        base = w << 6
        word = 0_u64
        64.times do |bit|
          if yield(l_ptr[base + bit], r_ptr[base + bit])
            word |= (1_u64 << bit)
          end
        end
        out_words[w] = word
      end

      if rem > 0
        base = full_words << 6
        word = 0_u64
        rem.times do |bit|
          if yield(l_ptr[base + bit], r_ptr[base + bit])
            word |= (1_u64 << bit)
          end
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
        64.times do |bit|
          if yield(l_ptr[base + bit], scalar)
            word |= (1_u64 << bit)
          end
        end
        out_words[w] = word
      end

      if rem > 0
        base = full_words << 6
        word = 0_u64
        rem.times do |bit|
          if yield(l_ptr[base + bit], scalar)
            word |= (1_u64 << bit)
          end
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
