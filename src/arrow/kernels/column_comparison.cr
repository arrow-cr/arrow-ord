require "./comparison"

module Arrow
  module Kernels
    # Compares two columns row by row, choosing the kernel from their runtime types. A row
    # is null where either side is.
    #
    # Numbers must be of one type, except that decimals compare by value with decimals of
    # any width and scale and with integers, and as `Float64` with floating point numbers.
    # Dates, timestamps, times, and durations compare across units. `DictionaryArray`,
    # `ConstantArray`, `RunEndEncodedArray`, and `UnionArray` compare by the values they
    # refer to, unions by type id first.
    #
    # Lists order by their first elements that differ, or else the shorter one first, structs
    # by their first fields that differ, maps as lists of entries, and intervals by months,
    # days, then the rest, without converting one into another. Inside of them nulls equal
    # each other and are greater than any value, and so are NaNs among the numbers. This is
    # the order of `RowEncoder.encode_sortable` unless told otherwise.
    def compare_columns(
      left : ColumnArray,
      right : ColumnArray,
      op : ComparisonOp,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray
      raise ArgumentError.new("Array length mismatch: #{left.length} vs #{right.length}") unless left.length == right.length
      return compare_decimals(left, right, op, pool) if mixed_decimals?(left.data_type, right.data_type)
      mixed_time_units?(left.data_type, right.data_type) # raises for unrelated types, whatever the rows hold
      if right.is_a?(ConstantArray) && !left.is_a?(ConstantArray)
        result = compare_with_constant(left, right.value, op, pool)
        return result if result
      elsif left.is_a?(ConstantArray) && !right.is_a?(ConstantArray)
        result = compare_with_constant(right, left.value, mirrored(op), pool)
        return result if result
      end
      {% begin %}
      case {left, right}
      {% for name in %w(Int8 Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64 Float16 Float32 Float64 Int256 Boolean Utf8View BinaryView Decimal128) %}
      when { {{name.id}}Array, {{name.id}}Array } then compare(left, right, op, pool)
      {% end %}
      when {Int32Array, Int64Array} then compare(left, right, op, pool)
      when {Int64Array, Int32Array} then compare(left, right, op, pool)
      else
        compare_cells(left, right, op, pool)
      end
      {% end %}
    end

    # `left` against one value of the same type, or nil if there is no typed kernel for it.
    # Decimals of one kind and scale may differ in precision, which the stored numbers do not
    # depend on.
    private def compare_with_constant(left : ColumnArray, value : ColumnArray, op : ComparisonOp, pool : MemoryPool) : BooleanArray?
      from, to = left.data_type, value.data_type
      return nil unless value.valid?(0) && (from == to || (from.decimal? && from.kind == to.kind && from.scale == to.scale))
      {% begin %}
      case {left, value}
      {% for name in %w(Int8 Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64 Float16 Float32 Float64 Int256 Boolean Decimal128) %}
      when { {{name.id}}Array, {{name.id}}Array } then compare_scalar(left, value.raw_value(0), op, pool)
      {% end %}
      when {Utf8ViewArray, Utf8ViewArray}     then compare_view_scalar(left, value.raw_bytes(0), op, pool)
      when {BinaryViewArray, BinaryViewArray} then compare_view_scalar(left, value.raw_bytes(0), op, pool)
      end
      {% end %}
    ensure
      Arrow.keep_alive(value)
    end

    private def mirrored(op : ComparisonOp) : ComparisonOp
      case op
      in .eq?, .neq? then op
      in .lt?        then ComparisonOp::Gt
      in .lte?       then ComparisonOp::Gte
      in .gt?        then ComparisonOp::Lt
      in .gte?       then ComparisonOp::Lte
      end
    end

    # Whether a decimal is compared with a number of another scale or kind, whose stored
    # values therefore cannot be compared as they are.
    private def mixed_decimals?(a : DataType, b : DataType) : Bool
      return false unless a.decimal? || b.decimal?
      a.kind != b.kind || a.scale != b.scale
    end

    private def compare_decimals(left_column : ColumnArray, right_column : ColumnArray, op : ComparisonOp, pool : MemoryPool) : BooleanArray
      left = left_column.as(ColumnArray)
      right = right_column.as(ColumnArray)
      if right.is_a?(ConstantArray) && !left.is_a?(ConstantArray)
        result = compare_with_number(left, right.value, op, pool)
        return result if result
      elsif left.is_a?(ConstantArray) && !right.is_a?(ConstantArray)
        result = compare_with_number(right, left.value, mirrored(op), pool)
        return result if result
      end
      # Columns that refer to their values are not stored as decimals.
      return compare_cells(left, right, op, pool) if left.is_a?(ConstantArray) || right.is_a?(ConstantArray)
      from, to = left.data_type, right.data_type
      raise TypeError.new("Cannot compare #{from} with #{to}") if from.temporal? || to.temporal?
      converted = Handles.new
      begin
        if from.float? || to.float?
          l = converted.add(Decimal.to_float64(left, pool))
          compare(l, converted.add(Decimal.to_float64(right, pool)), op, pool)
        elsif !Decimal.type_of(from) || !Decimal.type_of(to)
          compare_cells(left, right, op, pool)
        elsif from.decimal256? || to.decimal256?
          l = converted.add(Decimal.to_decimal256(left, pool))
          compare_decimal256(l, converted.add(Decimal.to_decimal256(right, pool)), op, pool)
        else
          l = converted.add(Decimal.to_decimal128(left, pool))
          compare(l, converted.add(Decimal.to_decimal128(right, pool)), op, pool)
        end
      ensure
        converted.release
      end
    end

    # `left` against one integer or decimal that its scale can hold exactly, or nil.
    private def compare_with_number(left : ColumnArray, value : ColumnArray, op : ComparisonOp, pool : MemoryPool) : BooleanArray?
      to = value.data_type
      return nil unless left.is_a?(Decimal128Array) && value.valid?(0) && Decimal.type_of(to) && !to.decimal256?
      number = Decimal.to_decimal128(value, pool)
      begin
        shift = left.scale.to_i32 - number.scale.to_i32
        return nil unless 0 <= shift <= 38
        factor = Decimal128Array::POW10_U128[shift].to_i128
        unscaled = number.raw_value(0)
        return nil if unscaled.abs > Int128::MAX // factor
        compare_scalar(left, unscaled * factor, op, pool)
      ensure
        number.release
      end
    end

    private def compare_decimal256(left : Int256Array, right : Int256Array, op : ComparisonOp, pool : MemoryPool) : BooleanArray
      l_scale = left.data_type.decimal_scale
      r_scale = right.data_type.decimal_scale
      l = left.to_slice.to_unsafe
      r = right.to_slice.to_unsafe
      comparison(left.length, ValidityBitmap.combine(left.validity, right.validity, pool), op, pool) do |i|
        order_decimals(l[i], l_scale, r[i], r_scale)
      end
    ensure
      Arrow.keep_alive(left, right)
    end

    private def order_decimals(a : Int256, a_scale : Int32, b : Int256, b_scale : Int32) : Int32
      if a_scale < b_scale
        # Whatever does not fit 256 bits is beyond every number that does.
        scaled = a.rescale(b_scale - a_scale) || return a.negative? ? -1 : 1
        scaled <=> b
      elsif a_scale > b_scale
        -order_decimals(b, b_scale, a, a_scale)
      else
        a <=> b
      end
    end

    # Compares rows by looking up each one, for columns without typed kernels.
    private def compare_cells(left : ColumnArray, right : ColumnArray, op : ComparisonOp, pool : MemoryPool) : BooleanArray
      length = left.length
      validity = ValidityBitmapBuilder.new(length, pool: pool)
      found = nil
      begin
        found = ValidityBitmap.new_filled(length, false, pool)
        words = found.buffer.as_ptr(UInt64)
        length.times do |i|
          a = resolve_cell(left, i)
          b = resolve_cell(right, i)
          validity.append(!a.nil? && !b.nil?)
          next unless a && b
          member_order = order_members(left, i, right, i)
          holds = if member_order != 0
                    holds?(op, member_order)
                  elsif op.eq?
                    values_equal?(a[0], a[1], b[0], b[1], nan_equal: false)
                  elsif op.neq?
                    !values_equal?(a[0], a[1], b[0], b[1], nan_equal: false)
                  else
                    holds?(op, order_values(a[0], a[1], b[0], b[1]))
                  end
          words[i >> 6] |= 1_u64 << (i & 63) if holds
        end
        valid = validity.finish
      rescue ex
        validity.release
        found.try(&.release)
        raise ex
      end
      begin
        # The bitmap was counted when all of its bits were unset.
        BooleanArray.new(ValidityBitmap.new(found.buffer, 0, length), valid, length)
      rescue ex
        valid.try(&.release)
        found.release
        raise ex
      end
    ensure
      Arrow.keep_alive(found)
    end

    # A column of the rows for which `op` holds for the order the block returns. Takes
    # ownership of `validity`; rows under nulls are not evaluated.
    private def comparison(length : Int32, validity : ValidityBitmap?, op : ComparisonOp, pool : MemoryPool, & : Int32 -> Int32?) : BooleanArray
      found = nil
      begin
        found = ValidityBitmap.new_filled(length, false, pool)
        words = found.buffer.as_ptr(UInt64)
        pack_view_compare(length, words, validity, nil) { |i| holds?(op, yield i) }
        BooleanArray.new(ValidityBitmap.new(found.buffer, 0, length), validity, length)
      rescue ex
        validity.try(&.release)
        found.try(&.release)
        raise ex
      end
    ensure
      Arrow.keep_alive(found)
    end

    # nil is the order of a NaN and anything else.
    @[AlwaysInline]
    private def holds?(op : ComparisonOp, order : Int32?) : Bool
      return op.neq? unless order
      case op
      in .eq?  then order == 0
      in .neq? then order != 0
      in .lt?  then order < 0
      in .lte? then order <= 0
      in .gt?  then order > 0
      in .gte? then order >= 0
      end
    end

    # The array and row that hold the value of row `i`, seen through dictionaries,
    # constants, runs, and unions, or nil if it is null.
    private def resolve_cell(array : ColumnArray, i : Int32) : {ColumnArray, Int32}?
      while true
        case array
        when ConstantArray
          array, i = array.value, 0
        when DictionaryArray
          return nil if array.null?(i)
          key = array.key_at(i)
          values = array.values
          unless 0 <= key < values.length
            raise IndexOutOfBoundsError.new("Dictionary key #{key} out of bounds for dictionary size #{values.length}")
          end
          array, i = values, key
        when RunEndEncodedArray
          array, i = array.values, array.physical_index(i)
        when UnionArray
          array, i = array.locate(i)
        else
          return array.null?(i) ? nil : {array, i}
        end
      end
    end

    # The union row behind the valid row `i`, or nil if none is involved.
    private def union_cell(array : ColumnArray, i : Int32) : {UnionArray, Int32}?
      while true
        case array
        when UnionArray         then return {array, i}
        when ConstantArray      then array, i = array.value, 0
        when DictionaryArray    then array, i = array.values, array.key_at(i)
        when RunEndEncodedArray then array, i = array.values, array.physical_index(i)
        else                         return nil
        end
      end
    end

    # The order of the union members two valid rows belong to, outermost first: 0 if they
    # are the same or if either side is no union.
    private def order_members(left : ColumnArray, li : Int32, right : ColumnArray, ri : Int32) : Int32
      while (a = union_cell(left, li)) && (b = union_cell(right, ri))
        order = a[0].type_id(a[1]) <=> b[0].type_id(b[1])
        return order if order != 0
        left, li = a[0].locate(a[1])
        right, ri = b[0].locate(b[1])
      end
      0
    end

    # Whether two cells are both null or hold equal values.
    private def cells_equal?(left : ColumnArray, li : Int32, right : ColumnArray, ri : Int32) : Bool
      a = resolve_cell(left, li)
      b = resolve_cell(right, ri)
      return a.nil? && b.nil? unless a && b
      # The same value in two members of a union is not the same union value.
      return false if order_members(left, li, right, ri) != 0
      values_equal?(a[0], a[1], b[0], b[1])
    end

    private def values_equal?(left : ColumnArray, li : Int32, right : ColumnArray, ri : Int32, *, nan_equal : Bool = true) : Bool
      case left
      when ListArray, ListViewArray, FixedSizeListArray
        if right.is_a?(ListArray) || right.is_a?(ListViewArray) || right.is_a?(FixedSizeListArray)
          return ranges_equal?(left.values, left.value_range(li), right.values, right.value_range(ri))
        end
      when MapArray
        return ranges_equal?(left.entries, left.entry_range(li), right.entries, right.entry_range(ri)) if right.is_a?(MapArray)
      when StructArray
        if right.is_a?(StructArray)
          check_field_count(left, right)
          left.children.each_with_index do |child, i|
            return false unless cells_equal?(child, li, right.children[i], ri)
          end
          return true
        end
      when Utf8ViewArray
        return view_bytes_equal?(left, left.views_ptr[li], li, right, right.views_ptr[ri], ri) if right.is_a?(Utf8ViewArray)
      when BinaryViewArray
        return view_bytes_equal?(left, left.views_ptr[li], li, right, right.views_ptr[ri], ri) if right.is_a?(BinaryViewArray)
      when Float16Array
        return true if nan_equal && right.is_a?(Float16Array) && left.raw_value(li).nan? && right.raw_value(ri).nan?
      when Float32Array
        return true if nan_equal && right.is_a?(Float32Array) && left.raw_value(li).nan? && right.raw_value(ri).nan?
      when Float64Array
        return true if nan_equal && right.is_a?(Float64Array) && left.raw_value(li).nan? && right.raw_value(ri).nan?
      end
      order_values(left, li, right, ri) == 0
    ensure
      Arrow.keep_alive(left, right)
    end

    private def ranges_equal?(left : ColumnArray, from : {Int32, Int32}, right : ColumnArray, to : {Int32, Int32}) : Bool
      count = from[1] - from[0]
      return false unless count == to[1] - to[0]
      count.times { |i| return false unless cells_equal?(left, from[0] + i, right, to[0] + i) }
      true
    end

    # The order of two cells inside nested values, with NaNs after all numbers and nulls last.
    private def order_cells(left : ColumnArray, li : Int32, right : ColumnArray, ri : Int32) : Int32
      a = resolve_cell(left, li)
      b = resolve_cell(right, ri)
      return (a ? 0 : 1) <=> (b ? 0 : 1) unless a && b
      order = order_members(left, li, right, ri)
      return order if order != 0
      order_values(a[0], a[1], b[0], b[1]) || (nan_at?(*a) ? 1 : 0) <=> (nan_at?(*b) ? 1 : 0)
    end

    private def nan_at?(array : ColumnArray, i : Int32) : Bool
      case array
      when Float16Array, Float32Array, Float64Array then array.raw_value(i).nan?
      else                                               false
      end
    end

    private def order_ranges(left : ColumnArray, from : {Int32, Int32}, right : ColumnArray, to : {Int32, Int32}) : Int32
      size = from[1] - from[0]
      other_size = to[1] - to[0]
      Math.min(size, other_size).times do |i|
        order = order_cells(left, from[0] + i, right, to[0] + i)
        return order if order != 0
      end
      size <=> other_size
    end

    private def order_structs(left : StructArray, li : Int32, right : StructArray, ri : Int32) : Int32
      check_field_count(left, right)
      left.children.each_with_index do |child, i|
        order = order_cells(child, li, right.children[i], ri)
        return order if order != 0
      end
      0
    end

    private def check_field_count(left : StructArray, right : StructArray) : Nil
      return if left.field_count == right.field_count
      raise UnsupportedError.new("Cannot compare structs of #{left.field_count} and #{right.field_count} fields")
    end

    private def interval_at(array : IntervalArray, i : Int32) : IntervalMonthDayNano
      case array.unit
      in .year_month?     then IntervalMonthDayNano.new(array.raw_year_month(i), 0, 0_i64)
      in .day_time?       then array.raw_day_time(i).to_month_day_nano
      in .month_day_nano? then array.raw_month_day_nano(i)
      end
    end

    # The order of two valid values, or nil if one is a NaN.
    private def order_values(left : ColumnArray, li : Int32, right : ColumnArray, ri : Int32) : Int32?
      if mixed_decimals?(left.data_type, right.data_type)
        return order_mixed_decimals(left, li, right, ri)
      elsif mixed_time_units?(left.data_type, right.data_type)
        l_factor, r_factor = common_tick_factors(left.data_type, right.data_type)
        return ticks_at(left, li) &* l_factor <=> ticks_at(right, ri) &* r_factor
      end
      {% begin %}
      case left
      {% for name in %w(Int8 Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64 Float16 Float32 Float64 Int256 Decimal128) %}
      when {{name.id}}Array
        return left.raw_value(li) <=> right.raw_value(ri) if right.is_a?({{name.id}}Array)
      {% end %}
      when BooleanArray
        return (left.raw_value(li) ? 1 : 0) <=> (right.raw_value(ri) ? 1 : 0) if right.is_a?(BooleanArray)
      when Utf8ViewArray
        return left.raw_bytes(li) <=> right.raw_bytes(ri) if right.is_a?(Utf8ViewArray)
      when BinaryViewArray, FixedSizeBinaryArray
        return left.raw_bytes(li) <=> right.raw_bytes(ri) if right.is_a?(BinaryViewArray) || right.is_a?(FixedSizeBinaryArray)
      when IntervalArray
        return interval_at(left, li) <=> interval_at(right, ri) if right.is_a?(IntervalArray)
      when ListArray, ListViewArray, FixedSizeListArray
        if right.is_a?(ListArray) || right.is_a?(ListViewArray) || right.is_a?(FixedSizeListArray)
          return order_ranges(left.values, left.value_range(li), right.values, right.value_range(ri))
        end
      when MapArray
        return order_ranges(left.entries, left.entry_range(li), right.entries, right.entry_range(ri)) if right.is_a?(MapArray)
      when StructArray
        return order_structs(left, li, right, ri) if right.is_a?(StructArray)
      end
      {% end %}
      raise UnsupportedError.new("Comparison not supported for #{left.data_type} and #{right.data_type}")
    ensure
      Arrow.keep_alive(right, left)
    end

    private def order_mixed_decimals(left : ColumnArray, li : Int32, right : ColumnArray, ri : Int32) : Int32?
      l_scale = left.data_type.scale.try(&.to_i32) || 0
      r_scale = right.data_type.scale.try(&.to_i32) || 0
      a = number_at(left, li)
      b = number_at(right, ri)
      unless a && b
        raise UnsupportedError.new("Comparison not supported for #{left.data_type} and #{right.data_type}")
      end
      if a.is_a?(Float64) || b.is_a?(Float64)
        a = Decimal.to_float(a, l_scale, Float64) unless a.is_a?(Float64)
        b = Decimal.to_float(b, r_scale, Float64) unless b.is_a?(Float64)
        return a <=> b
      end
      return compare_scaled_i128(a, l_scale, b, r_scale) if a.is_a?(Int128) && b.is_a?(Int128)
      a = Int256.new(a) if a.is_a?(Int128)
      b = Int256.new(b) if b.is_a?(Int128)
      order_decimals(a, l_scale, b, r_scale)
    end

    # The stored number of a numeric cell, or nil for other types.
    private def number_at(array : ColumnArray, i : Int32) : Int128 | Int256 | Float64 | Nil
      return nil if array.data_type.temporal?
      {% begin %}
      case array
      {% for name in %w(Int8 Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64) %}
      when {{name.id}}Array then array.raw_value(i).to_i128
      {% end %}
      {% for name in %w(Float16 Float32 Float64) %}
      when {{name.id}}Array then array.raw_value(i).to_f64
      {% end %}
      when Decimal128Array then array.raw_value(i)
      when Int256Array     then array.raw_value(i)
      end
      {% end %}
    end

    private def ticks_at(array : ColumnArray, i : Int32) : Int128
      case array
      when Int32Array then array.raw_value(i).to_i128
      when Int64Array then array.raw_value(i).to_i128
      else                 raise TypeError.new("#{array.data_type} does not count time")
      end
    end
  end
end
