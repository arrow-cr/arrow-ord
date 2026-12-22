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
        val_ptr = val_buf.data_ptr
        lv_ptr = left.views_ptr
        rv_ptr = right.views_ptr
        lv_valid = left.validity
        rv_valid = right.validity
        has_nulls = !lv_valid.nil? || !rv_valid.nil?

        if has_nulls
          case op
          when .eq?
            len.times do |i|
              next if (lv_valid && lv_valid.null?(i)) || (rv_valid && rv_valid.null?(i))
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if view_bytes_equal?(left, lv_ptr[i], i, right, rv_ptr[i], i)
            end
          when .neq?
            len.times do |i|
              next if (lv_valid && lv_valid.null?(i)) || (rv_valid && rv_valid.null?(i))
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) unless view_bytes_equal?(left, lv_ptr[i], i, right, rv_ptr[i], i)
            end
          when .lt?
            len.times do |i|
              next if (lv_valid && lv_valid.null?(i)) || (rv_valid && rv_valid.null?(i))
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if view_bytes_cmp(left, lv_ptr[i], i, right, rv_ptr[i], i) < 0
            end
          when .lte?
            len.times do |i|
              next if (lv_valid && lv_valid.null?(i)) || (rv_valid && rv_valid.null?(i))
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if view_bytes_cmp(left, lv_ptr[i], i, right, rv_ptr[i], i) <= 0
            end
          when .gt?
            len.times do |i|
              next if (lv_valid && lv_valid.null?(i)) || (rv_valid && rv_valid.null?(i))
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if view_bytes_cmp(left, lv_ptr[i], i, right, rv_ptr[i], i) > 0
            end
          when .gte?
            len.times do |i|
              next if (lv_valid && lv_valid.null?(i)) || (rv_valid && rv_valid.null?(i))
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if view_bytes_cmp(left, lv_ptr[i], i, right, rv_ptr[i], i) >= 0
            end
          end
        else
          case op
          when .eq?
            len.times do |i|
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if view_bytes_equal?(left, lv_ptr[i], i, right, rv_ptr[i], i)
            end
          when .neq?
            len.times do |i|
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) unless view_bytes_equal?(left, lv_ptr[i], i, right, rv_ptr[i], i)
            end
          when .lt?
            len.times do |i|
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if view_bytes_cmp(left, lv_ptr[i], i, right, rv_ptr[i], i) < 0
            end
          when .lte?
            len.times do |i|
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if view_bytes_cmp(left, lv_ptr[i], i, right, rv_ptr[i], i) <= 0
            end
          when .gt?
            len.times do |i|
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if view_bytes_cmp(left, lv_ptr[i], i, right, rv_ptr[i], i) > 0
            end
          when .gte?
            len.times do |i|
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if view_bytes_cmp(left, lv_ptr[i], i, right, rv_ptr[i], i) >= 0
            end
          end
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
        val_ptr = val_buf.data_ptr
        lv_ptr = left.views_ptr
        lv_valid = left.validity
        target_len = target.size

        target_prefix = 0_u32
        if target_len > 0
          copy_len = target_len < 4 ? target_len : 4
          Intrinsics.memcpy(pointerof(target_prefix).as(Void*), target.to_unsafe.as(Void*), copy_len.to_u64, false)
        end
        target_prefix_be = prefix_to_be(target_prefix)

        case op
        when .eq?
          if target_len <= StringView::INLINE_MAX_LEN
            tv = StringView.make_inline(target.to_unsafe, target_len)
            if lv_valid
              len.times do |i|
                next if lv_valid.null?(i)
                v = lv_ptr[i]
                if v.length == tv.length && v.prefix == tv.prefix && v.word_a == tv.word_a && v.word_b == tv.word_b
                  val_ptr[i >> 3] |= (1_u8 << (i & 7))
                end
              end
            else
              len.times do |i|
                v = lv_ptr[i]
                if v.length == tv.length && v.prefix == tv.prefix && v.word_a == tv.word_a && v.word_b == tv.word_b
                  val_ptr[i >> 3] |= (1_u8 << (i & 7))
                end
              end
            end
          else
            if lv_valid
              len.times do |i|
                next if lv_valid.null?(i)
                v = lv_ptr[i]
                if v.length == target_len && v.prefix == target_prefix && left.raw_equals_bytes?(i, target)
                  val_ptr[i >> 3] |= (1_u8 << (i & 7))
                end
              end
            else
              len.times do |i|
                v = lv_ptr[i]
                if v.length == target_len && v.prefix == target_prefix && left.raw_equals_bytes?(i, target)
                  val_ptr[i >> 3] |= (1_u8 << (i & 7))
                end
              end
            end
          end
        when .neq?
          if target_len <= StringView::INLINE_MAX_LEN
            tv = StringView.make_inline(target.to_unsafe, target_len)
            if lv_valid
              len.times do |i|
                next if lv_valid.null?(i)
                v = lv_ptr[i]
                unless v.length == tv.length && v.prefix == tv.prefix && v.word_a == tv.word_a && v.word_b == tv.word_b
                  val_ptr[i >> 3] |= (1_u8 << (i & 7))
                end
              end
            else
              len.times do |i|
                v = lv_ptr[i]
                unless v.length == tv.length && v.prefix == tv.prefix && v.word_a == tv.word_a && v.word_b == tv.word_b
                  val_ptr[i >> 3] |= (1_u8 << (i & 7))
                end
              end
            end
          else
            if lv_valid
              len.times do |i|
                next if lv_valid.null?(i)
                v = lv_ptr[i]
                unless v.length == target_len && v.prefix == target_prefix && left.raw_equals_bytes?(i, target)
                  val_ptr[i >> 3] |= (1_u8 << (i & 7))
                end
              end
            else
              len.times do |i|
                v = lv_ptr[i]
                unless v.length == target_len && v.prefix == target_prefix && left.raw_equals_bytes?(i, target)
                  val_ptr[i >> 3] |= (1_u8 << (i & 7))
                end
              end
            end
          end
        when .lt?
          if lv_valid
            len.times do |i|
              next if lv_valid.null?(i)
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if view_scalar_cmp(left, lv_ptr[i], i, target, target_prefix_be) < 0
            end
          else
            len.times do |i|
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if view_scalar_cmp(left, lv_ptr[i], i, target, target_prefix_be) < 0
            end
          end
        when .lte?
          if lv_valid
            len.times do |i|
              next if lv_valid.null?(i)
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if view_scalar_cmp(left, lv_ptr[i], i, target, target_prefix_be) <= 0
            end
          else
            len.times do |i|
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if view_scalar_cmp(left, lv_ptr[i], i, target, target_prefix_be) <= 0
            end
          end
        when .gt?
          if lv_valid
            len.times do |i|
              next if lv_valid.null?(i)
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if view_scalar_cmp(left, lv_ptr[i], i, target, target_prefix_be) > 0
            end
          else
            len.times do |i|
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if view_scalar_cmp(left, lv_ptr[i], i, target, target_prefix_be) > 0
            end
          end
        when .gte?
          if lv_valid
            len.times do |i|
              next if lv_valid.null?(i)
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if view_scalar_cmp(left, lv_ptr[i], i, target, target_prefix_be) >= 0
            end
          else
            len.times do |i|
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if view_scalar_cmp(left, lv_ptr[i], i, target, target_prefix_be) >= 0
            end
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
      byte_len = words.to_i64 * 8_i64
      val_buf = AlignedBuffer.allocate(byte_len, pool: pool, zero: true)
      val_bm : ValidityBitmap? = nil

      begin
        if len > 0
          # Hoist type dispatch out of the row loop for all dense same-type arrays
          case {left, right}
          when {Int8Array, Int8Array}       then eval_distinct_primitive(left, right, distinct, val_buf)
          when {Int16Array, Int16Array}     then eval_distinct_primitive(left, right, distinct, val_buf)
          when {Int32Array, Int32Array}     then eval_distinct_primitive(left, right, distinct, val_buf)
          when {Int64Array, Int64Array}     then eval_distinct_primitive(left, right, distinct, val_buf)
          when {UInt8Array, UInt8Array}     then eval_distinct_primitive(left, right, distinct, val_buf)
          when {UInt16Array, UInt16Array}   then eval_distinct_primitive(left, right, distinct, val_buf)
          when {UInt32Array, UInt32Array}   then eval_distinct_primitive(left, right, distinct, val_buf)
          when {UInt64Array, UInt64Array}   then eval_distinct_primitive(left, right, distinct, val_buf)
          when {Float32Array, Float32Array} then eval_distinct_primitive(left, right, distinct, val_buf)
          when {Float64Array, Float64Array} then eval_distinct_primitive(left, right, distinct, val_buf)
          when {BooleanArray, BooleanArray} then eval_distinct_boolean(left, right, distinct, val_buf)
          when {Utf8ViewArray, Utf8ViewArray}
            eval_distinct_views(left, right, distinct, val_buf)
          when {BinaryViewArray, BinaryViewArray}
            eval_distinct_views(left, right, distinct, val_buf)
          when {Decimal128Array, Decimal128Array}
            eval_distinct_decimal128(left, right, distinct, val_buf)
          when {NullColumnArray, NullColumnArray}
            unless distinct
              AlignedLibC.memset(val_buf.data_ptr.as(Void*), 0xFF, byte_len.to_u64)
              rem = len & 63
              val_buf.as_ptr(UInt64)[len >> 6] &= (1_u64 << rem) - 1_u64 if rem > 0
            end
          else
            val_ptr = val_buf.data_ptr
            len.times do |i|
              ln = cell_null?(left, i)
              rn = cell_null?(right, i)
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
        {% if T == Float32 || T == Float64 %}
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

      val_ptr = val_buf.data_ptr
      len.times do |i|
        ln = !lv.nil? && lv.null?(i)
        rn = !rv.nil? && rv.null?(i)
        same = if ln && rn
                 true
               elsif ln || rn
                 false
               else
                 {% if T == Float32 || T == Float64 %}
                   a = l_ptr[i]
                   b = r_ptr[i]
                   (a.nan? && b.nan?) || a == b
                 {% else %}
                   l_ptr[i] == r_ptr[i]
                 {% end %}
               end
        val_ptr[i >> 3] |= (1_u8 << (i & 7)) if (distinct ? !same : same)
      end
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
    end

    private def cell_null?(arr : ColumnArray, idx : Int32) : Bool
      return true if arr.null?(idx)
      case arr
      when ConstantArray
        cell_null?(arr.value, 0)
      when DictionaryArray
        k = arr.key_at(idx)
        if k < 0 || k >= arr.values.length
          raise IndexOutOfBoundsError.new(
            "Dictionary key #{k} out of bounds for dictionary size #{arr.values.length}"
          )
        end
        cell_null?(arr.values, k)
      else
        false
      end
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
        k = left.key_at(li)
        if k < 0 || k >= left.values.length
          raise IndexOutOfBoundsError.new("Dictionary key #{k} out of bounds for dictionary size #{left.values.length}")
        end
        return cells_equal?(left.values, k, right, ri)
      end
      if right.is_a?(DictionaryArray)
        k = right.key_at(ri)
        if k < 0 || k >= right.values.length
          raise IndexOutOfBoundsError.new("Dictionary key #{k} out of bounds for dictionary size #{right.values.length}")
        end
        return cells_equal?(left, li, right.values, k)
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
        view_bytes_equal?(left, left.views_ptr[li], li, right, right.views_ptr[ri], ri)
      when {BinaryViewArray, BinaryViewArray}
        view_bytes_equal?(left, left.views_ptr[li], li, right, right.views_ptr[ri], ri)
      when {Decimal128Array, Decimal128Array}
        compare_scaled_i128(left.raw_value(li), left.scale.to_i32, right.raw_value(ri), right.scale.to_i32) == 0
      when {IntervalArray, IntervalArray}
        left[li] == right[ri]
      when {NullColumnArray, NullColumnArray}
        true
      when {ListArray, ListArray}
        ls, le = left.value_range(li)
        rs, re = right.value_range(ri)
        llen = le - ls
        return false unless llen == re - rs
        lvals = left.values
        rvals = right.values
        llen.times do |k|
          ln = cell_null?(lvals, ls + k)
          rn = cell_null?(rvals, rs + k)
          next if ln && rn
          return false if ln || rn
          return false unless cells_equal?(lvals, ls + k, rvals, rs + k)
        end
        true
      when {StructArray, StructArray}
        unless left.field_count == right.field_count
          raise UnsupportedError.new(
            "is_distinct_from struct field count mismatch: #{left.field_count} vs #{right.field_count}"
          )
        end
        left.field_count.times do |ci|
          lc = left.children[ci]
          rc = right.children[ci]
          ln = cell_null?(lc, li)
          rn = cell_null?(rc, ri)
          next if ln && rn
          return false if ln || rn
          return false unless cells_equal?(lc, li, rc, ri)
        end
        true
      when {MapArray, MapArray}
        ls, le = left.entry_range(li)
        rs, re = right.entry_range(ri)
        llen = le - ls
        return false unless llen == re - rs
        lents = left.entries
        rents = right.entries
        llen.times do |k|
          ln = cell_null?(lents, ls + k)
          rn = cell_null?(rents, rs + k)
          next if ln && rn
          return false if ln || rn
          return false unless cells_equal?(lents, ls + k, rents, rs + k)
        end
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
