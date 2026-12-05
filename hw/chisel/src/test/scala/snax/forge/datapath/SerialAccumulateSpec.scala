package snax.forge.datapath

import chisel3._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec

import snax.forge.{ForgeTester, IntType, LaneBits, Seeds}
import snax.forge.elementwise.ElementwiseModel

/** `SerialAccumulate` against a Scala model written from CONTRACTS, "Accelerator RTL spec": on read, acc ← (first ∧
  * lane = 0) ? cast_out(x_lane) : acc + cast_out(x_lane), `out` acc. Random beats, lanes and reads at three sizes (2,
  * 4, 8 lanes; 1 too, whose lane pin is 0 bits), int64 and int32 into themselves or int64, signed and unsigned; the
  * partials (-13, 6) of snax-gvsoc's vectors: -13, then -7; and jobs of a run-time T (1 to 4 beats) of random int64 at
  * 1, 2, 4 and 8 lanes, read lane by lane as its control unit reads them (`first` high on a job's first beat, so high
  * and low at lane 0, idle cycles between reads), each job's sum against the sum of its elements. Seeded, at 1, 2 and 4
  * lanes: jobs read lane by lane with random gaps, a random seed each, added on the job's first beat's last lane (the
  * read that fires it), each job's sum against its seed plus its elements. At op max: its name's `_max`, then per seed
  * int8 into int8, int32 into int32 and random types at 1, 2, 4 and 8 lanes, jobs of random T read lane by lane with
  * random gaps, seeded and not, each job's result against the largest of its elements (and its seed), compared by the
  * output type's signedness; and random reads, lanes and firsts against acc ← (first ∧ lane 0) ? x : max(acc, x).
  */
class SerialAccumulateSpec extends AnyFlatSpec with ForgeTester {

  behavior of "SerialAccumulate"

  it should "sum the beat (-13, 6) a lane a cycle: -13, then -7" in {
    test(new SerialAccumulate("int64", "int64", 2)) { dut =>
      LaneBits.poke(dut.io.in(0), -13); LaneBits.poke(dut.io.in(1), 6)
      dut.io.read.poke(true.B); dut.io.first.poke(true.B)
      for ((want, lane) <- Seq(-13, -7).zipWithIndex) {
        dut.io.lane.poke(lane.U)
        dut.clock.step()
        assert(LaneBits.signed(LaneBits.peek(dut.io.out), 64) == want)
      }
    }
  }

  for (seed <- Seeds())
    it should s"sum jobs of a run-time T over several beats (seed $seed)" in Seeds.run(seed) { r =>
      for (lanes <- Seq(1, 2, 4, 8)) {
        test(new SerialAccumulate("int64", "int64", lanes)) { dut =>
          for (job <- 0 until 6) {
            val t     = r.between(1, 4)
            val beats = Seq.fill(t)(Seq.fill(lanes)(r.word(64)))
            for {
              (beat, b) <- beats.zipWithIndex
              lane      <- 0 until lanes
            } {
              while (r.chance(0.2)) { dut.io.read.poke(false.B); dut.clock.step() }
              beat.zipWithIndex.foreach { case (v, l) => LaneBits.poke(dut.io.in(l), v) }
              dut.io.read.poke(true.B); dut.io.lane.poke(lane.U); dut.io.first.poke((b == 0).B)
              dut.clock.step()
            }
            dut.io.read.poke(false.B)
            val want = beats.flatten.map(LaneBits.signed(_, 64)).sum
            assert(
              LaneBits.signed(LaneBits.peek(dut.io.out), 64) == LaneBits.signed(want & LaneBits.mask(64), 64),
              s"int64, $lanes lanes, job $job of $t beats"
            )
          }
        }
      }
    }

  for (seed <- Seeds())
    it should s"add each job's seed on its first beat's last lane at 1, 2 and 4 lanes (seed $seed)" in Seeds.run(
      seed
    ) { r =>
      for (lanes <- Seq(1, 2, 4)) {
        test(new SerialAccumulate("int64", "int64", lanes, seed = true)) { dut =>
          for (job <- 0 until 6) {
            val t     = r.between(1, 4)
            val q     = r.word(64)
            val beats = Seq.fill(t)(Seq.fill(lanes)(r.word(64)))
            for {
              (beat, b) <- beats.zipWithIndex
              lane      <- 0 until lanes
            } {
              while (r.chance(0.2)) {
                dut.io.read.poke(false.B); LaneBits.poke(dut.io.seed.get, r.word(64)); dut.clock.step()
              }
              beat.zipWithIndex.foreach { case (v, l) => LaneBits.poke(dut.io.in(l), v) }
              LaneBits.poke(dut.io.seed.get, if (b == 0) q else r.word(64)) // held while the first beat is read
              dut.io.read.poke(true.B); dut.io.lane.poke(lane.U); dut.io.first.poke((b == 0).B)
              dut.clock.step()
            }
            dut.io.read.poke(false.B)
            val want = (LaneBits.signed(q, 64) + beats.flatten.map(LaneBits.signed(_, 64)).sum) & LaneBits.mask(64)
            assert(
              LaneBits.peek(dut.io.out) == want,
              s"int64 seeded, $lanes lanes, job $job of $t beats"
            )
          }
        }
      }
    }

  for (seed <- Seeds())
    it should s"give the model's sums under random reads (seed $seed)" in Seeds.run(seed) { r =>
      for (lanes <- Seq(1, 2, 4, 8)) {
        val ti   = IntType(r.pick(Seq("int64", "uint64", "int32", "uint32")))
        val to   = IntType(if (ti.width == 64) ti.name else r.pick(Seq(ti.name, "int64")))
        val clue = s"${ti.name} -> ${to.name}, $lanes lanes"
        test(new SerialAccumulate(ti.name, to.name, lanes)) { dut =>
          var acc = BigInt(0)
          for (c <- 0 until 32) {
            val beat  = Seq.fill(lanes)(r.word(ti.width))
            val read  = r.chance(0.8)
            val lane  = r.between(0, lanes - 1)
            val first = r.chance(0.3)
            beat.zipWithIndex.foreach { case (v, l) => LaneBits.poke(dut.io.in(l), v) }
            dut.io.read.poke(read.B); dut.io.lane.poke(lane.U); dut.io.first.poke(first.B)
            assert(LaneBits.peek(dut.io.out) == acc, s"$clue, cycle $c")
            val x     = ElementwiseModel.cast(beat(lane), ti, to)
            if (read) acc = if (first && lane == 0) x else (acc + x) & LaneBits.mask(to.width)
            dut.clock.step()
          }
        }
      }
    }

  behavior of "SerialAccumulate at max"

  it should "end its name in _max, and keep add's name" in {
    def name(op: String) =
      raw"module (SerialAccumulate\w*)".r
        .findFirstMatchIn(circt.stage.ChiselStage.emitCHIRRTL(new SerialAccumulate("int8", "int8", 4, op = op)))
        .get
        .group(1)
    assert(name("max") == "SerialAccumulate_i8_i8_n4_max")
    assert(name("add") == "SerialAccumulate_i8_i8_n4")
  }

  /** `v` (bits of `t`) as an integer of `t`. */
  private def value(v: BigInt, t: IntType): BigInt = if (t.signed) LaneBits.signed(v, t.width) else v

  private def pairs(r: snax.forge.Rand): Seq[(IntType, IntType)] =
    (Seq(("int8", "int8"), ("int32", "int32")) ++ Seq.fill(2) {
      val ti = r.pick(IntType.names)
      (ti, r.pick(IntType.names.filter(n => IntType(n).width >= IntType(ti).width)))
    }).map { case (a, b) => (IntType(a), IntType(b)) }

  for (seed <- Seeds())
    it should s"keep each job's max of its lanes and seed (seed $seed)" in Seeds.run(seed) { r =>
      for {
        ((ti, to), i) <- pairs(r).zipWithIndex
        seeded        <- Seq(false, true)
      } {
        val lanes = Seq(1, 2, 4, 8)((i + (if (seeded) 1 else 0)) % 4)
        val clue  = s"max ${ti.name} -> ${to.name}, $lanes lanes${if (seeded) ", seeded" else ""}"
        test(new SerialAccumulate(ti.name, to.name, lanes, seed = seeded, op = "max")) { dut =>
          for (job <- 0 until 6) {
            val t     = r.between(1, 4)
            val q     = r.word(to.width)
            val beats = Seq.fill(t)(Seq.fill(lanes)(r.word(ti.width)))
            for {
              (beat, b) <- beats.zipWithIndex
              lane      <- 0 until lanes
            } {
              while (r.chance(0.2)) {
                dut.io.read.poke(false.B); dut.io.seed.foreach(LaneBits.poke(_, r.word(to.width))); dut.clock.step()
              }
              beat.zipWithIndex.foreach { case (v, l) => LaneBits.poke(dut.io.in(l), v) }
              dut.io.seed.foreach(LaneBits.poke(_, if (b == 0) q else r.word(to.width)))
              dut.io.read.poke(true.B); dut.io.lane.poke(lane.U); dut.io.first.poke((b == 0).B)
              dut.clock.step()
            }
            dut.io.read.poke(false.B)
            val xs = beats.flatten.map(ElementwiseModel.cast(_, ti, to)) ++ (if (seeded) Seq(q) else Nil)
            val want = xs.maxBy(value(_, to))
            assert(LaneBits.peek(dut.io.out) == want, s"$clue, job $job of $t beats")
          }
        }
      }
    }

  for (seed <- Seeds())
    it should s"give the model's max under random reads (seed $seed)" in Seeds.run(seed) { r =>
      for (((ti, to), i) <- pairs(r).zipWithIndex) {
        val lanes = Seq(1, 2, 4, 8)(i % 4)
        test(new SerialAccumulate(ti.name, to.name, lanes, op = "max")) { dut =>
          var acc = BigInt(0)
          for (c <- 0 until 32) {
            val beat  = Seq.fill(lanes)(r.word(ti.width))
            val read  = r.chance(0.8)
            val lane  = r.between(0, lanes - 1)
            val first = r.chance(0.3)
            beat.zipWithIndex.foreach { case (v, l) => LaneBits.poke(dut.io.in(l), v) }
            dut.io.read.poke(read.B); dut.io.lane.poke(lane.U); dut.io.first.poke(first.B)
            assert(LaneBits.peek(dut.io.out) == acc, s"max ${ti.name} -> ${to.name}, $lanes lanes, cycle $c")
            val x     = ElementwiseModel.cast(beat(lane), ti, to)
            if (read) acc = if ((first && lane == 0) || value(acc, to) < value(x, to)) x else acc
            dut.clock.step()
          }
        }
      }
    }
}
