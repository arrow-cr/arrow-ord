require "./spec_helper"

private alias K = Arrow::Kernels

describe "Arrow Comparison & Distinct Kernels" do
  it "compares Primitive, Boolean, Utf8View, BinaryView, Decimal128, and evaluates IS [NOT] DISTINCT FROM" do
    with_checked_pool do |pool|
      p1 = Arrow::Int64Array.from_nullable([1_i64, 5_i64, nil, 10_i64], pool: pool)
      p2 = Arrow::Int64Array.from_nullable([1_i64, 3_i64, 7_i64, 12_i64], pool: pool)
      peq = K.eq(p1, p2, pool)
      peq.to_a.should eq([true, false, nil, false])
      peq.release
      pgt = K.compare_scalar(p1, 4_i64, K::ComparisonOp::Gt, pool)
      pgt.to_a.should eq([false, true, nil, true])
      pgt.release
      p2.release
      p1.release

      b1 = Arrow::BooleanArray.from_nullable([false, true, true, nil], pool: pool)
      b2 = Arrow::BooleanArray.from_nullable([true, true, false, true], pool: pool)
      beq = K.compare(b1, b2, K::ComparisonOp::Eq, pool)
      beq.to_a.should eq([false, true, false, nil])
      beq.release
      blt = K.compare(b1, b2, K::ComparisonOp::Lt, pool)
      blt.to_a.should eq([true, false, false, nil])
      blt.release
      b2.release
      b1.release

      s1 = Arrow::Utf8ViewArray.from_nullable(["apple", "very-long-string-alpha", nil, "zebra"], pool: pool)
      s2 = Arrow::Utf8ViewArray.from_nullable(["apple", "very-long-string-beta", "x", "ant"], pool: pool)
      seq = K.compare(s1, s2, K::ComparisonOp::Eq, pool)
      seq.to_a.should eq([true, false, nil, false])
      seq.release
      slt = K.compare(s1, s2, K::ComparisonOp::Lt, pool)
      slt.to_a.should eq([false, true, nil, false])
      slt.release
      s2.release
      s1.release

      bv1 = Arrow::BinaryViewArray.from_nullable([Bytes[1, 2], Bytes[1, 3], nil], pool: pool)
      bv2 = Arrow::BinaryViewArray.from_nullable([Bytes[1, 2], Bytes[1, 2], Bytes[0]], pool: pool)
      bv_eq = K.compare(bv1, bv2, K::ComparisonOp::Eq, pool)
      bv_eq.to_a.should eq([true, false, nil])
      bv_eq.release
      bv_gt = K.compare(bv1, bv2, K::ComparisonOp::Gt, pool)
      bv_gt.to_a.should eq([false, true, nil])
      bv_gt.release
      bv_sc = K.compare_binary_scalar(bv1, Bytes[1, 2], K::ComparisonOp::Eq, pool)
      bv_sc.to_a.should eq([true, false, nil])
      bv_sc.release
      bv2.release
      bv1.release

      dc1 = Arrow::Decimal128Array.from_nullable([150_i128, -200_i128, nil], 10, 2, pool: pool)
      dc2 = Arrow::Decimal128Array.from_nullable([1500_i128, -1000_i128, 0_i128], 10, 3, pool: pool)
      dc_eq = K.compare(dc1, dc2, K::ComparisonOp::Eq, pool)
      dc_eq.to_a.should eq([true, false, nil])
      dc_eq.release
      dc_lt = K.compare(dc1, dc2, K::ComparisonOp::Lt, pool)
      dc_lt.to_a.should eq([false, true, nil])
      dc_lt.release
      dc2.release
      dc1.release

      f1 = Arrow::Float64Array.from_nullable([1.0, nil, nil, Float64::NAN, -0.0], pool: pool)
      f2 = Arrow::Float64Array.from_nullable([1.0, nil, 2.0, Float64::NAN, 0.0], pool: pool)
      ndf = K.is_not_distinct_from(f1, f2, pool)
      ndf.null_count.should eq(0)
      ndf.to_a.should eq([true, true, false, true, true])
      ndf.release

      df = K.is_distinct_from(f1, f2, pool)
      df.null_count.should eq(0)
      df.to_a.should eq([false, false, true, false, false])
      df.release

      f2.release
      f1.release
    end
  end

  it "compares Utf8ViewArray against string scalars without allocating String objects" do
    with_checked_pool do |pool|
      arr = Arrow::Utf8ViewArray.from_nullable(
        ["east", "west", nil, "very-long-region-identifier-east", "east"],
        pool: pool
      )
      eq_east = K.compare_utf8_scalar(arr, "east", K::ComparisonOp::Eq, pool)
      eq_east.to_a.should eq([true, false, nil, false, true])

      eq_long = K.compare_utf8_scalar(arr, "very-long-region-identifier-east", K::ComparisonOp::Eq, pool)
      eq_long.to_a.should eq([false, false, nil, true, false])

      eq_long.release
      eq_east.release
      arr.release
    end
  end

  it "performs word-wise Boolean comparisons (array & scalar, aligned & sliced) across all operators" do
    with_checked_pool do |pool|
      n = 140
      a_full = Arrow::BooleanArray.from_nullable(Array(Bool?).new(n) { |i| i % 7 == 0 ? nil : i.even? }, pool: pool)
      b_full = Arrow::BooleanArray.from_nullable(Array(Bool?).new(n) { |i| i % 11 == 0 ? nil : (i % 3 == 0) }, pool: pool)
      a = a_full.slice(3, 130)
      b = b_full.slice(5, 130)

      [K::ComparisonOp::Eq, K::ComparisonOp::Neq, K::ComparisonOp::Lt, K::ComparisonOp::Lte, K::ComparisonOp::Gt, K::ComparisonOp::Gte].each do |op|
        res = K.compare(a, b, op, pool)
        130.times do |i|
          av = a[i]
          bv = b[i]
          if av.nil? || bv.nil?
            res[i].should be_nil
          else
            exp = case op
                  when .eq?  then av == bv
                  when .neq? then av != bv
                  when .lt?  then !av && bv
                  when .lte? then !av || bv
                  when .gt?  then av && !bv
                  else            av || !bv
                  end
            res[i].should eq(exp)
          end
        end
        res.release

        [true, false].each do |sc|
          sres = K.compare_scalar(a, sc, op, pool)
          130.times do |i|
            av = a[i]
            if av.nil?
              sres[i].should be_nil
            else
              exp = case op
                    when .eq?  then av == sc
                    when .neq? then av != sc
                    when .lt?  then !av && sc
                    when .lte? then !av || sc
                    when .gt?  then av && !sc
                    else            av || !sc
                    end
              sres[i].should eq(exp)
            end
          end
          sres.release
        end
      end

      b.release
      a.release
      b_full.release
      a_full.release
    end
  end

  it "uses prefix-accelerated ordering for Utf8View and BinaryView including short and embedded-NUL payloads" do
    with_checked_pool do |pool|
      b1 = Arrow::BinaryViewArray.from_nullable([
        Bytes.empty,
        Bytes[0x00],
        Bytes[0x00, 0x01],
        Bytes[0x61, 0x62, 0x63],
        Bytes[0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x6B, 0x6C, 0x6D, 0x01],
        nil,
      ], pool: pool)
      b2 = Arrow::BinaryViewArray.from_nullable([
        Bytes[0x00],
        Bytes[0x00, 0x00],
        Bytes[0x00, 0x00, 0x00, 0x00, 0x01],
        Bytes[0x61, 0x62, 0x63, 0x00, 0x64],
        Bytes[0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x6B, 0x6C, 0x6D, 0x02],
        Bytes[0x00],
      ], pool: pool)

      lt = K.compare(b1, b2, K::ComparisonOp::Lt, pool)
      lt.to_a.should eq([true, true, false, true, true, nil])
      lt.release

      gte = K.compare(b1, b2, K::ComparisonOp::Gte, pool)
      gte.to_a.should eq([false, false, true, false, false, nil])
      gte.release

      sc_lt = K.compare_binary_scalar(b1, Bytes[0x00, 0x01], K::ComparisonOp::Lt, pool)
      sc_lt.to_a.should eq([true, true, false, false, false, nil])
      sc_lt.release

      sc_eq = K.compare_binary_scalar(
        b1,
        Bytes[0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x6B, 0x6C, 0x6D, 0x01],
        K::ComparisonOp::Eq,
        pool
      )
      sc_eq.to_a.should eq([false, false, false, false, true, nil])
      sc_eq.release

      b2.release
      b1.release
    end
  end

  it "handles dictionary value-level nulls and nested List/Struct/Map arrays in is_distinct_from" do
    with_checked_pool do |pool|
      # Dictionary with value-level null at dict index 1
      dvals1 = Arrow::Utf8ViewArray.from_nullable(["a", nil, "b"], pool: pool)
      dkeys1 = Arrow::Int32Array.from_nullable([0_i32, 1_i32, nil, 2_i32], pool: pool)
      dict1 = Arrow::DictionaryArray.new(dkeys1, dvals1)

      dvals2 = Arrow::Utf8ViewArray.from_nullable(["a", nil, "b"], pool: pool)
      dkeys2 = Arrow::Int32Array.from_nullable([0_i32, nil, 1_i32, 1_i32], pool: pool)
      dict2 = Arrow::DictionaryArray.new(dkeys2, dvals2)

      # Row 0: "a" vs "a" -> false; Row 1: val-null vs key-null -> false; Row 2: key-null vs val-null -> false; Row 3: "b" vs val-null -> true
      d_res = K.is_distinct_from(dict1, dict2, pool)
      d_res.to_a.should eq([false, false, false, true])
      d_res.release
      dict2.release
      dict1.release

      # ListArray
      l1 = Arrow::ListArray.from_int64_lists([[1_i64, 2_i64], nil, [3_i64], [] of Int64], pool: pool)
      l2 = Arrow::ListArray.from_int64_lists([[1_i64, 2_i64], nil, [3_i64, 4_i64], [] of Int64], pool: pool)
      ld = K.is_distinct_from(l1, l2, pool)
      ld.to_a.should eq([false, false, true, false])
      ld.release
      l2.release
      l1.release

      # StructArray
      st1 = Arrow::StructArray.new(
        ["x", "y"],
        [
          Arrow::Int64Array.from_nullable([1_i64, nil, 3_i64], pool: pool),
          Arrow::Utf8ViewArray.from_nullable(["a", "b", nil], pool: pool),
        ] of Arrow::ColumnArray
      )
      st2 = Arrow::StructArray.new(
        ["x", "y"],
        [
          Arrow::Int64Array.from_nullable([1_i64, nil, 3_i64], pool: pool),
          Arrow::Utf8ViewArray.from_nullable(["a", "c", nil], pool: pool),
        ] of Arrow::ColumnArray
      )
      sd = K.is_not_distinct_from(st1, st2, pool)
      sd.to_a.should eq([true, false, true])
      sd.release
      st2.release
      st1.release

      # MapArray
      mb1 = Arrow::MapArrayBuilder.new(2, pool: pool)
      mb1.append_map(1)
      mb1.append_null
      m1 = mb1.finish(Arrow::Utf8ViewArray.from_values(["k"], pool: pool), Arrow::Int64Array.from_values([10_i64], pool: pool))
      mb2 = Arrow::MapArrayBuilder.new(2, pool: pool)
      mb2.append_map(1)
      mb2.append_null
      m2 = mb2.finish(Arrow::Utf8ViewArray.from_values(["k"], pool: pool), Arrow::Int64Array.from_values([20_i64], pool: pool))
      md = K.is_distinct_from(m1, m2, pool)
      md.to_a.should eq([true, false])
      md.release
      m2.release
      m1.release
    end
  end

  it "evaluates multi-word nullable is_distinct_from and Utf8View comparisons across > 64 rows" do
    with_checked_pool do |pool|
      n = 200
      a_vals = Array(Int64?).new(n) { |i| i % 7 == 0 ? nil : (i % 13).to_i64 }
      b_vals = Array(Int64?).new(n) { |i| i % 11 == 0 ? nil : (i % 13).to_i64 }
      a = Arrow::Int64Array.from_nullable(a_vals, pool: pool)
      b = Arrow::Int64Array.from_nullable(b_vals, pool: pool)

      d = K.is_distinct_from(a, b, pool)
      nd = K.is_not_distinct_from(a, b, pool)
      n.times do |i|
        same = a_vals[i] == b_vals[i]
        d[i].should eq(!same)
        nd[i].should eq(same)
      end
      nd.release
      d.release
      b.release
      a.release

      # Multi-word Utf8View array and scalar comparisons (inline + outline + nulls)
      s1_vals = Array(String?).new(n) { |i| i % 10 == 0 ? nil : (i.even? ? "k#{i.to_s.rjust(4, '0')}" : "long-string-prefix-#{i.to_s.rjust(4, '0')}") }
      s2_vals = Array(String?).new(n) { |i| i % 15 == 0 ? nil : (i % 3 == 0 ? "k#{i.to_s.rjust(4, '0')}" : "long-string-prefix-#{(i + 1).to_s.rjust(4, '0')}") }
      s1 = Arrow::Utf8ViewArray.from_nullable(s1_vals, pool: pool)
      s2 = Arrow::Utf8ViewArray.from_nullable(s2_vals, pool: pool)

      slt = K.compare(s1, s2, K::ComparisonOp::Lt, pool)
      seq = K.compare(s1, s2, K::ComparisonOp::Eq, pool)
      sclt = K.compare_utf8_scalar(s1, "k0100", K::ComparisonOp::Lt, pool)
      n.times do |i|
        av = s1_vals[i]
        bv = s2_vals[i]
        if av.nil? || bv.nil?
          slt[i].should be_nil
          seq[i].should be_nil
        else
          slt[i].should eq(av < bv)
          seq[i].should eq(av == bv)
        end
        if av.nil?
          sclt[i].should be_nil
        else
          sclt[i].should eq(av < "k0100")
        end
      end
      sclt.release
      seq.release
      slt.release
      s2.release
      s1.release
    end
  end

  it "compares instants of different time units exactly" do
    with_checked_pool do |pool|
      typed = ->(values : Array(Int64?), type : Arrow::DataType) do
        raw = Arrow::Int64Array.from_nullable(values, pool: pool)
        Arrow::Int64Array.new(raw.values, raw.length, raw.validity, type)
      end
      # Int64::MAX seconds do not fit nanoseconds, so scaling in 64 bits would wrap.
      sec = typed.call([1_i64, 1_i64, -1_i64, Int64::MAX, Int64::MIN, nil] of Int64?, Arrow::DataType.timestamp(Arrow::TimeUnit::Second))
      ns = typed.call([1_000_000_000_i64, 1_000_000_001_i64, -1_000_000_001_i64, Int64::MAX, Int64::MIN, 0_i64] of Int64?, Arrow::DataType.timestamp(Arrow::TimeUnit::Nanosecond))
      expected = {
        K::ComparisonOp::Eq  => [true, false, false, false, false, nil],
        K::ComparisonOp::Neq => [false, true, true, true, true, nil],
        K::ComparisonOp::Lt  => [false, true, false, false, true, nil],
        K::ComparisonOp::Lte => [true, true, false, false, true, nil],
        K::ComparisonOp::Gt  => [false, false, true, true, false, nil],
        K::ComparisonOp::Gte => [true, false, true, true, false, nil],
      }
      expected.each do |op, want|
        res = K.compare(sec, ns, op, pool)
        res.to_a.should eq(want)
        res.release
      end
      distinct = K.is_distinct_from(sec, ns, pool)
      distinct.to_a.should eq([false, true, true, true, true, true])
      distinct.release

      # Nested children follow the same rule.
      wrap = ->(child : Arrow::Int64Array) { Arrow::StructArray.new(["t"], [child.retain] of Arrow::ColumnArray, child.length) }
      sec_row, ns_row = wrap.call(sec), wrap.call(ns)
      same = K.is_not_distinct_from(sec_row, ns_row, pool)
      same.to_a.should eq([true, false, false, false, false, false])
      same.release

      # Same unit with a different zone, or a plain integer operand, compares ticks.
      utc = typed.call([1_i64, 1_i64, -1_i64, Int64::MAX, Int64::MIN, nil] of Int64?, Arrow::DataType.timestamp(Arrow::TimeUnit::Second, "UTC"))
      raw = typed.call([1_i64, 1_i64, -1_i64, Int64::MAX, Int64::MIN, nil] of Int64?, Arrow::DataType.int64)
      [utc, raw].each do |other|
        res = K.compare(sec, other, K::ComparisonOp::Eq, pool)
        res.to_a.should eq([true, true, true, true, true, nil])
        res.release
      end

      [sec_row, ns_row, sec, ns, utc, raw].each(&.release)
    end
  end

  it "compares dates with timestamps as midnight and rejects unrelated temporal types" do
    with_checked_pool do |pool|
      days = Arrow::Int32Array.from_nullable([0, 1, -1, Int32::MAX, nil], pool: pool)
      date = Arrow::Int32Array.new(days.values, 5, days.validity, Arrow::DataType.date32)
      ticks = Arrow::Int64Array.from_values([0_i64, 86_400_001_i64, -86_400_001_i64, Int64::MAX, 0_i64], pool: pool)
      ms = Arrow::Int64Array.new(ticks.values, 5, nil, Arrow::DataType.timestamp(Arrow::TimeUnit::Millisecond))

      res = K.compare(date, ms, K::ComparisonOp::Lt, pool)
      res.to_a.should eq([false, true, false, true, nil])
      res.release
      res = K.compare(ms, date, K::ComparisonOp::Lt, pool)
      res.to_a.should eq([false, false, true, false, nil])
      res.release
      res = K.is_not_distinct_from(date, ms, pool)
      res.to_a.should eq([true, false, false, false, false])
      res.release

      dur = Arrow::Int64Array.new(ticks.values.retain, 5, nil, Arrow::DataType.duration(Arrow::TimeUnit::Millisecond))
      expect_raises(Arrow::TypeError, /duration/i) { K.compare(ms, dur, K::ComparisonOp::Eq, pool) }
      expect_raises(Arrow::TypeError, /duration/i) { K.is_distinct_from(dur, ms, pool) }
      expect_raises(Arrow::TypeError, /duration/i) { K.compare(date, dur, K::ComparisonOp::Eq, pool) }
      expect_raises(Arrow::TypeError) { K.compare(date, Arrow::Int64Array.new(ticks.values, 5, nil), K::ComparisonOp::Eq, pool) }
      [dur, ms, date].each(&.release)
    end
  end

  it "orders strings of every length and shared prefix like their bytes" do
    with_checked_pool do |pool|
      words = [""] of String
      ["a", "abcd", "abcdefgh", "abcdefghijkl", "abcdefghijklmnopqrst"].each do |stem|
        ["", "\0", "\0\0", "a", "z", "\u{ff}"].each { |tail| words << stem + tail << stem + tail + "0123456789abcdef" }
      end
      pairs = words.cartesian_product(words)
      left = Arrow::Utf8ViewArray.from_values(pairs.map(&.[0]), pool: pool)
      right = Arrow::Utf8ViewArray.from_values(pairs.map(&.[1]), pool: pool)
      K::ComparisonOp.each do |op|
        check = ->(a : String, b : String) do
          order = a <=> b
          case op
          in .eq?  then order == 0
          in .neq? then order != 0
          in .lt?  then order < 0
          in .lte? then order <= 0
          in .gt?  then order > 0
          in .gte? then order >= 0
          end
        end
        res = K.compare(left, right, op, pool)
        res.to_a.should eq(pairs.map { |a, b| check.call(a, b) })
        res.release
        words.each do |word|
          res = K.compare_utf8_scalar(left, word, op, pool)
          res.to_a.should eq(pairs.map { |a, _| check.call(a, word) })
          res.release
        end
      end
      right.release
      left.release
    end
  end

  it "tests constant columns for distinctness once for all rows" do
    pool = Arrow::MemoryPool.new
    five, six = {5_i64, 6_i64}.map { |v| Arrow::Int64Array.from_values([v], pool: pool) }
    [1, 2, 63, 64, 65, 200].each do |length|
      a = Arrow::ConstantArray.new(five.retain, length)
      b = Arrow::ConstantArray.new(six.retain, length)
      { {a, a, false}, {a, b, true} }.each do |left, right, expected|
        distinct = K.is_distinct_from(left, right, pool)
        same = K.is_not_distinct_from(left, right, pool)
        distinct.to_a.should eq([expected] * length)
        same.to_a.should eq([!expected] * length)
        same.true_count.should eq(expected ? 0 : length)
        distinct.release
        same.release
      end
      a.release
      b.release
    end
    five.release
    six.release
    pool.used_bytes.should eq(0)
  end
end
