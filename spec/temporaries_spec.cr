require "./spec_helper"
require "arrow-buffer/arrow/eager_gc"

# Arguments that nothing else refers to may be collected while a kernel runs, together with
# their memory. Only optimised builds do so (`crystal spec --release`).

private module Temporary
  # Not inlined, or the caller may still have the address of the result on its stack.
  @[NoInline]
  def self.times(unit : Arrow::TimeUnit, step : Int32, scale : Int64) : Arrow::ColumnArray
    values = Array(Int64?).new(300) { |i| i % 5 == 0 ? nil : (i % step).to_i64 * scale }
    Arrow::Int64Array.from_nullable(values, data_type: Arrow::DataType.timestamp(unit))
  end

  @[NoInline]
  def self.texts(step : Int32) : Arrow::ColumnArray
    Arrow::Utf8ViewArray.from_nullable(Array(String?).new(300) { |i| i % 5 == 0 ? nil : "a value of some length #{i % step}" })
  end

  @[NoInline]
  def self.compare_times(op : Arrow::Kernels::ComparisonOp) : Arrow::ColumnArray
    Arrow::Kernels.compare_columns(times(:second, 40, 1), times(:nanosecond, 37, 1_000_000_000), op)
  end

  @[NoInline]
  def self.compare_texts(op : Arrow::Kernels::ComparisonOp) : Arrow::ColumnArray
    Arrow::Kernels.compare_columns(texts(7), texts(3), op)
  end
end

describe "Arrow::Kernels with temporary arguments" do
  Arrow::Kernels::ComparisonOp.each do |op|
    it "compares with #{op}" do
      seconds, nanos = Temporary.times(:second, 40, 1), Temporary.times(:nanosecond, 37, 1_000_000_000)
      left, right = Temporary.texts(7), Temporary.texts(3)
      times = Arrow::Kernels.compare_columns(seconds, nanos, op).as(Arrow::BooleanArray).to_a
      texts = Arrow::Kernels.compare_columns(left, right, op).as(Arrow::BooleanArray).to_a
      Arrow::EagerGC.run do
        Temporary.compare_times(op).as(Arrow::BooleanArray).to_a.should eq(times)
        Temporary.compare_texts(op).as(Arrow::BooleanArray).to_a.should eq(texts)
      end
      Arrow.keep_alive(seconds, nanos, left, right)
    end
  end
end
