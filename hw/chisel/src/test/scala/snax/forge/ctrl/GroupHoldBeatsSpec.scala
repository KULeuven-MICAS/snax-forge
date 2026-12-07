package snax.forge.ctrl

import chisel3._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec

import snax.forge.{ForgeTester, Seeds}

/** `GroupCtrl`'s hold without a bank (a unit's `holdBeats`, its count `<unit>_hold_count` wrapping at its HOLD_BEATS
  * from the csr) against `GroupModel`, which takes a held input where the unit's firings mod H = 0, on random groups: a
  * lane-wise unit of L 0-4 with its second outer input held (the softmax's exp and its row max), alone or into a fold
  * of T fixed or from the start over a link of depth 0-2; H from {2, 3, 4, 8} on its wire, the fold's T from {1, 2, 4,
  * 8}; back-to-back runs of random JOBS (every run's head firings at most 96) at job_width 4 or 32; random gaps of the
  * held input and of the other, and output stalls. Every cycle: busy, the done pin, each unit's fire and give, each
  * input's ready (the held one's the model's take, the other's the firing) and the class.
  */
class GroupHoldBeatsSpec extends AnyFlatSpec with ForgeTester {

  private val Groups = 16
  private val Cycles = 400
  private val Most   = 96 // head firings per run
  private val Hs     = Seq(2, 3, 4, 8)
  private val Ts     = Seq(1, 2, 4, 8)
  private var ended  = 0  // runs that reached their last cycle, every seed
  private var takes  = 0  // held beats taken, every seed

  behavior of "GroupCtrl's hold without a bank against SnaxGroupRule's model"

  for (seed <- Seeds())
    it should s"take the held input every H-th firing, ending every run in the model's cycle (seed $seed)" in
      Seeds.run(seed) { r =>
        for (g <- 0 until Groups) {
          val folded = g % 4 != 0
          val tFixed = if (folded && r.chance(0.5)) Some(r.pick(Ts)) else None
          val exp    = UnitDesc("exp", r.pick(Seq(0, 1, 4)), 1, 1, 2, Some(1), hold = Seq(1), holdBeats = true)
          val units  =
            if (folded) Seq(exp, UnitDesc("sum", r.between(0, 2), 1, 1, 0, tFixed, Seq(0)))
            else Seq(exp)
          val links  = if (folded) Seq(Link(0, 1, 0, r.between(0, 2))) else Nil
          val desc   = GroupDesc("hold", units, links)
          val sink   = units.size - 1
          val clue0  = s"seed $seed, group $g: ${units.mkString(", ")}, links ${links.mkString(",")}"
          val model  = new GroupModel(units, links)
          val pa     = r.probability(); val pb = r.probability(); val pr = r.probability()
          val jw     = r.pick(Seq(4, 32)) // JOBS <= 7, T and H <= 8 fit 4 bits
          test(new GroupCtrl(desc, "t", jw)) { dut =>
            var lastEnd = false
            var jobs    = 0
            var h       = 2
            var opent   = desc.open.map(_ => 1)
            var ts      = Seq.empty[Long]
            for (c <- 0 until Cycles) {
              val clue = s"$clue0, job_width $jw, cycle $c"
              if (model.idle) jobs = 0
              while (jobs == 0 || ts.product * jobs > Most) {
                jobs  = r.pick(Seq(1, 2, 3, 4, 7))
                h     = r.pick(Hs)
                opent = desc.open.map(_ => r.pick(Ts))
                ts    = units.map(_.fixedT.map(_.toLong).getOrElse(opent.head.toLong))
              }
              val offer = model.idle && r.chance(0.3)
              dut.io.start.valid.poke(offer.B)
              dut.io.settings.jobs.poke(jobs.U)
              dut.io.settings.beats.zip(opent).foreach { case (p, t) => p.poke(t.U) }
              dut.io.settings.hold.get.head.poke(h.U)
              if (offer)
                assert(
                  model
                    .start(Seq(jobs.toLong), ts, units.map(_ => 1L), Seq(h.toLong) ++ ts.tail.map(_ => 1L)) == "taken",
                  s"$clue: the model's start"
                )
              val a = !r.chance(pa); val b = !r.chance(pb)
              dut.io.in(0).valid.poke(a.B)
              dut.io.in(1).valid.poke(b.B)
              val ready = !r.chance(pr)
              dut.io.out.ready.poke(ready.B)
              assert(high(dut.io.busy) == model.busy, s"$clue: busy")
              assert(high(dut.io.done) == lastEnd, s"$clue: the done pin (E + 1)")
              lastEnd = false
              val inputs = Seq(a) ++ units.tail.map(_ => true)
              model.step(inputs, Seq(ready), Nil, Nil, Seq(b) ++ units.tail.map(_ => true)).foreach { s =>
                for (k <- units.indices) {
                  val e = dut.io.units(k); val m = s.units(k); val uc = s"$clue, ${units(k).name}"
                  assert(high(e.fire) == m.fire, s"$uc: fire")
                  assert(high(e.give) == m.push, s"$uc: give")
                }
                assert(high(dut.io.in(0).ready) == s.units(0).fire, s"$clue: a's ready")
                assert(high(dut.io.in(1).ready) == s.units(0).take, s"$clue: the held b's ready")
                if (s.units(0).take) takes += 1
                assert(high(dut.io.out.valid) == (s.units(sink).push || s.units(sink).frozen), s"$clue: out.valid")
                assert(dut.io.cls.peek().litValue.toInt == s.cls, s"$clue: class")
                if (s.end) { ended += 1; lastEnd = true }
              }
              dut.clock.step()
            }
          }
        }
      }

  it should "have ended enough random runs and taken held beats" in {
    info(s"$ended runs ended, $takes held beats taken")
    assert(ended >= 60 * Seeds().size, s"$ended runs ended")
    assert(takes >= 200 * Seeds().size, s"$takes held beats taken")
  }
}
