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
end
