require "./spec_helper"

private alias K = Arrow::Kernels
private alias DT = Arrow::DataType
private alias Op = Arrow::Kernels::ComparisonOp
private alias Unit = Arrow::TimeUnit

private def ints(values : Array(Int32?), type)
  Arrow::Int32Array.from_nullable(values, data_type: type)
end

private def longs(values : Array(Int64?), type)
  Arrow::Int64Array.from_nullable(values, data_type: type)
end

private def big(values : Array(String?), precision, scale)
  parsed = values.map { |text| text.try { |t| Arrow::Decimal.parse(Arrow::Int256, t, precision, scale) } }
  Arrow::Int256Array.from_nullable(parsed, data_type: DT.decimal256(precision, scale))
end

private def buffer(values : Slice)
  Arrow::AlignedBuffer.from_bytes(values.to_unsafe_bytes)
end

private def strings(values : Array(String?))
  Arrow::Utf8ViewArray.from_nullable(values)
end

private def both(left, right, op = Op::Eq)
  K.compare_columns(left, right, op).to_a
end

describe "comparison by logical type" do
  it "compares decimals of one storage type by value, not by stored integer" do
    a = ints([150, 100, nil, -1], DT.decimal32(5, 2)) # 1.50, 1.00, null, -0.01
    b = ints([15, 100, 1, -1], DT.decimal32(5, 1))    # 1.5, 10.0, 0.1, -0.1
    K.eq(a, b).to_a.should eq([true, false, nil, false])
    K.lt(a, b).to_a.should eq([false, true, nil, false])
    K.is_distinct_from(a, b).to_a.should eq([false, true, true, true])
    K.is_not_distinct_from(a, a).to_a.should eq([true] * 4)
  end

  it "compares decimals across widths, with integers exactly and with floats as Float64" do
    small = ints([150, 200, nil], DT.decimal32(5, 2))
    wide = big(["1.5", "3", "0"], 60, 40)
    both(small, wide).should eq([true, false, nil])
    both(wide, small, Op::Gte).should eq([true, true, nil])
    both(small, Arrow::UInt64Array.from_values([1_u64, 2_u64, 3_u64])).should eq([false, true, nil])
    both(Arrow::Float32Array.from_values([1.5_f32, Float32::NAN, 1_f32]), small).should eq([true, false, nil])
    both(ints([1], DT.decimal32(2, 1)), Arrow::Float64Array.from_values([0.1])).should eq([true])
  end

  it "compares decimals whose scales are too far apart to align" do
    huge = big(["9" + "0" * 75], 76, -60)
    tiny = big(["0." + "0" * 100 + "1"], 60, 127)
    both(huge, tiny, Op::Gt).should eq([true])
    both(tiny, huge, Op::Gt).should eq([false])
    zero = ints([0], DT.decimal32(3, -128))
    both(zero, tiny, Op::Lt).should eq([true])
    both(zero, ints([0], DT.decimal32(3, 127))).should eq([true])
  end

  it "compares times, Date64 and Date32 across units and rejects unrelated types" do
    seconds = ints([1, 2, nil], DT.time32(Unit::Second))
    nanos = longs([1_000_000_000_i64, 2_000_000_001_i64, 0_i64], DT.time64(Unit::Nanosecond))
    both(seconds, nanos).should eq([true, false, nil])
    K.compare(seconds, nanos, Op::Lt).to_a.should eq([false, true, nil])
    K.eq(ints([1000], DT.time32(Unit::Millisecond)), ints([1], DT.time32(Unit::Second))).to_a.should eq([true])

    days = ints([1, -1], DT.date32)
    millis = longs([86_400_000_i64, 0_i64], DT.date64)
    both(days, millis).should eq([true, false])
    K.eq(millis, longs([86_400_i64, 1_i64], DT.timestamp(Unit::Second))).to_a.should eq([true, false])
    K.is_not_distinct_from(days, millis).to_a.should eq([true, false])

    expect_raises(Arrow::TypeError) { both(seconds, ints([1, 2, 3], DT.date32)) }
    expect_raises(Arrow::TypeError) { both(days, longs([1_i64, 2_i64], DT.duration(Unit::Second))) }
    expect_raises(Arrow::TypeError) { both(days, ints([1, 2], DT.decimal32(3, 1))) }
  end

  it "compares Float16 with IEEE NaN and zero" do
    values = [1.0, Float64::NAN, -0.0, nil].map { |v| v.try { |x| Arrow::Float16.new(x) } }
    others = [2.0, Float64::NAN, 0.0, 1.0].map { |v| Arrow::Float16.new(v) }
    a = Arrow::Float16Array.from_nullable(values)
    b = Arrow::Float16Array.from_values(others)
    K.eq(a, b).to_a.should eq([false, false, true, nil])
    K.lt(a, b).to_a.should eq([true, false, false, nil])
    K.is_distinct_from(a, b).to_a.should eq([true, false, false, true])
  end

  it "compares fixed-size binary bytewise" do
    a = Arrow::FixedSizeBinaryArray.new(buffer(Bytes[1, 2, 255, 0, 3, 3]), 3, nil, DT.fixed_size_binary(2))
    b = Arrow::FixedSizeBinaryArray.new(buffer(Bytes[1, 3, 0, 255, 3, 3]), 3, nil, DT.fixed_size_binary(2))
    both(a, b, Op::Lt).should eq([true, false, false])
    both(a, b).should eq([false, false, true])
    K.is_distinct_from(a, b).to_a.should eq([true, true, false])
  end

  it "looks through dictionaries, runs, unions, and constants" do
    dictionary = Arrow::DictionaryArray.new(ints([1, 0, nil], DT.int32), strings(["a", "b"]))
    plain = strings(["b", "b", "b"])
    both(dictionary, plain).should eq([true, false, nil])
    both(dictionary, plain, Op::Lt).should eq([false, true, nil])

    runs = Arrow::RunEndEncodedArray.new(ints([2, 3], DT.int32), strings(["b", nil]), 3)
    both(runs, plain).should eq([true, true, nil])
    K.is_distinct_from(runs, dictionary).to_a.should eq([false, true, false])

    constant = Arrow::ConstantArray.new(strings(["b"]), 3)
    both(dictionary, constant).should eq([true, false, nil])
    both(constant, strings(["a", "b", nil]), Op::Gt).should eq([true, false, nil])

    fields = [Arrow::Field.new("i", DT.int32), Arrow::Field.new("j", DT.int32)]
    type = DT.union(fields, Arrow::UnionMode::Sparse, [0_i8, 1_i8])
    left = Arrow::UnionArray.new(buffer(Bytes[0, 0, 1]), [ints([5, 5, 5], DT.int32), ints([5, 5, nil], DT.int32)] of Arrow::ColumnArray, 3, type)
    right = Arrow::UnionArray.new(buffer(Bytes[0, 1, 1]), [ints([5, 5, 5], DT.int32), ints([5, 5, nil], DT.int32)] of Arrow::ColumnArray, 3, type)
    both(left, right).should eq([true, false, nil])
    both(left, right, Op::Lt).should eq([false, true, nil])
    K.is_distinct_from(left, right).to_a.should eq([false, true, false])
  end

  it "tests lists of every layout for equality" do
    values = ints([1, 2, nil, 4], DT.int32)
    fixed = Arrow::FixedSizeListArray.new(values.retain, 2, 2)
    offsets = buffer(Slice[2, 0])
    sizes = buffer(Slice[2, 2])
    view = Arrow::ListViewArray.new(offsets, sizes, values.retain, 2)
    both(fixed, fixed).should eq([true, true])
    both(fixed, view).should eq([false, false])
    both(fixed.slice(1, 1), view.slice(0, 1)).should eq([true])
    K.is_distinct_from(view, view).to_a.should eq([false, false])
    both(fixed, view, Op::Lt).should eq([true, false])
    expect_raises(Arrow::UnsupportedError) { both(fixed, strings(["a", "b"]), Op::Lt) }
  end

  it "orders lists, structs, maps, and intervals like sorted rows, nulls and NaN last" do
    lists = ->(rows : Array(Array(Float64?))) do
      ends = rows.accumulate(0) { |sum, row| sum + row.size }
      Arrow::ListArray.new(buffer(ends.to_unsafe.to_slice(ends.size)), Arrow::Float64Array.from_nullable(rows.flatten), rows.size)
    end
    none = [] of Float64?
    nan = Float64::NAN
    # Every row is less than the next one, but for the last two, which are equal.
    sorted = {none, [-1.0], [-1.0, 5.0], [2.0, 1.0], [2.0, nan], [2.0, nil], [2.0, nil, 0.0], [nan], [nil, nil], [nil, nil]}.map { |row| row.map(&.as(Float64?)).to_a }.to_a
    left = lists.call(sorted[...-1])
    right = lists.call(sorted[1..])
    less = Array(Bool?).new(8, true) + [false]
    both(left, right, Op::Lt).should eq(less)
    both(right, left, Op::Gt).should eq(less)
    both(left, right, Op::Lte).should eq([true] * 9)
    both(right, left, Op::Lte).should eq(less.map { |value| !value })
    both(left, right).should eq(less.map { |value| !value })
    both(lists.call([[-0.0.as(Float64?)]]), lists.call([[0.0.as(Float64?)]]), Op::Lt).should eq([false])

    pair = ->(a : Array(Int32?), b : Array(Arrow::IntervalMonthDayNano?)) do
      children = [ints(a, DT.int32), Arrow::IntervalArray.from_month_day_nano(b)] of Arrow::ColumnArray
      Arrow::StructArray.new(["a", "b"], children, a.size)
    end
    span = ->(months : Int32, days : Int32, nanos : Int64) { Arrow::IntervalMonthDayNano.new(months, days, nanos).as(Arrow::IntervalMonthDayNano?) }
    small = pair.call([1, 1, 1, 1, nil], [span.call(0, 40, 0_i64), span.call(1, -1, 0_i64), span.call(1, 0, 7_i64), nil, nil])
    large = pair.call([1, 1, 1, nil, nil], [span.call(1, 0, 0_i64), span.call(1, 0, 0_i64), nil, span.call(0, 0, 0_i64), nil])
    both(small, large, Op::Lt).should eq([true, true, true, true, false])
    both(small, large, Op::Gte).should eq([false, false, false, false, true])
  end

  it "counts the rows that are true" do
    seconds = longs([10_i64, 20_i64, 30_i64] of Int64?, DT.timestamp(Unit::Second))
    millis = longs([15_000_i64, 15_000_i64, 15_000_i64] of Int64?, DT.timestamp(Unit::Millisecond))
    wide = big(["1.5", "2", "3"] of String?, 40, 1)
    limit = big(["2.00", "2.00", "2.00"] of String?, 40, 2)
    pair = Arrow::StructArray.new(["n"], [ints([1, 2, 3] of Int32?, DT.int32)] of Arrow::ColumnArray)
    decimals = Arrow::Kernels.compare_columns(wide, limit, Op::Gte)
    [K.compare_columns(seconds, millis, Op::Gt), decimals, K.compare_columns(pair, pair, Op::Eq)].zip([2, 2, 3]) do |result, count|
      result.true_count.should eq(count)
      result.to_a.count(true).should eq(count)
      result.values.validate!
    end
  end

  it "compares decimals with one number of another precision, scale or kind" do
    values = ["-1.00", "0.99", "1.00", nil, "1.01", "999.00"]
    parsed = values.map { |text| text.try { |t| Arrow::Decimal.parse(Int128, t, 9, 2) } }
    column = Arrow::Decimal128Array.from_nullable(parsed, precision: 9, scale: 2)
    numbers = [
      Arrow::Decimal128Array.from_values([100_i128], precision: 3, scale: 2),
      Arrow::Decimal128Array.from_values([10_i128], precision: 38, scale: 1),
      Arrow::Decimal128Array.from_values([100_000_i128], precision: 9, scale: 5),
      ints([1] of Int32?, DT.int32), longs([1_i64] of Int64?, DT.int64), ints([100] of Int32?, DT.decimal32(5, 2)),
    ] of Arrow::ColumnArray
    numbers.each do |number|
      one = Arrow::ConstantArray.new(number, values.size)
      Op.each do |op|
        expected = parsed.map { |v| v.try { |x| op.eq? ? x == 100 : op.neq? ? x != 100 : op.lt? ? x < 100 : op.lte? ? x <= 100 : op.gt? ? x > 100 : x >= 100 } }
        both(column, one, op).should eq(expected)
        flipped = {Op::Lt => Op::Gt, Op::Lte => Op::Gte, Op::Gt => Op::Lt, Op::Gte => Op::Lte}[op]? || op
        both(one, column, flipped).should eq(expected)
      end
    end
    huge = Arrow::ConstantArray.new(Arrow::Decimal128Array.from_values([Int128::MAX], precision: 38, scale: 0), values.size)
    both(column, huge, Op::Lt).should eq([true, true, true, nil, true, true])
    none = Arrow::ConstantArray.new(ints([nil] of Int32?, DT.int32), values.size)
    both(column, none, Op::Lt).should eq([nil] * values.size)
  end
end
