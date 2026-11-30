package snax.forge.ctrl

import chisel3._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec

import snax.forge.{ForgeTester, Seeds}

/** `GroupCtrl` against `GroupModel` on gesummv's join: two rows, each a mul (2 outer inputs, L 0-1) on a wire into a
  * sum (L 1-2, its T fixed or a JOB_BEATS, one T for both, as LOWER's fork check makes them fire alike), both sums into
  * one unit (L 0-1, T 1) over a link each of depth 0 or 1 at random; the muls' second inputs forked (x), now and then
  * read twice instead. A sum at L 0 on a wire into the join would deadlock behind the fork (its giving firing waits for
  * the join, which holds its mul and so the fork), so the sums keep a pipeline slot, as the TreeAccumulate's. Random
  * JOBS and T (now and then 0, the empty run), job_width 6 or 32, starts at random times, random reader valids and
  * output readies. Every cycle: the start's answer, busy and the done pulse, every input's ready, the output's valid,
  * per unit fire, give, read and adv, per buffer load, slots and occupancy, the class; at each run's end every unit has
  * fired its count, and each of the joined unit's firings took the same result of both rows, in order.
  */
class GroupJoinSpec extends AnyFlatSpec with ForgeTester {

  private val Groups = 16
  private val Cycles = 300
  private var ended  = 0

  behavior of "GroupCtrl against SnaxGroupRule's model on a join"

  for (seed <- Seeds())
    it should s"give the model's cycles on random joins of two rows (seed $seed)" in Seeds.run(seed) { r =>
      for (g <- 0 until Groups) {
        val open = r.chance(0.5)
        val t0   = r.pick(Seq(1, 2, 4))
        def sum(n: String) = UnitDesc(n, r.between(1, 2), 1, 1, 0, Option.when(!open)(t0), Seq(0))
        def mul(n: String) = UnitDesc(n, r.between(0, 1), 1, 1, 2, Some(1))
        val units   = Seq(
          mul("mul_a"),
          sum("sum_a"),
          mul("mul_b"),
          sum("sum_b"),
          UnitDesc("j", r.between(0, 1), 1, 1, 0, Some(1), Seq(0, 1))
        )
        val links   =
          Seq(Link(0, 1, 0, 0), Link(2, 3, 0, 0), Link(1, 4, 0, r.between(0, 1)), Link(3, 4, 1, r.between(0, 1)))
        val forks   = if (r.chance(0.8)) Seq(Seq(0, 2)) else Nil
        val desc    = GroupDesc("join", units, links, forks)
        val model   = new GroupModel(units, links, forks)
        // The readers: mul_a's a and x, mul_b's a (and its own x when not forked)
        val reader  = if (forks.nonEmpty) Seq(Seq(0, 1), Seq(2, 1)) else Seq(Seq(0, 1), Seq(2, 3))
        val readers = reader.flatten.distinct.size
        val clue0   = s"seed $seed, group $g: ${units.mkString(", ")}, links ${links.mkString(",")}, forks $forks"
        val pv      = r.probability(); val pr = r.probability()
        val jw      = r.pick(Seq(6, 32))
        test(new GroupCtrl(desc, "t", jw)) { dut =>
          var jobs   = 1
          var t      = 1
          var fired  = Array.fill(units.size)(0L)
          var want   = Seq.fill(units.size)(0L)
          // Per row the results its sum gave into its link and the joined unit has not taken, by index; the joined
          // unit's firings
          val queued = Array.fill(2)(scala.collection.mutable.Queue.empty[Long])
          val gave   = Array.fill(2)(0L)
          var took   = 0L
          for (c <- 0 until Cycles) {
            val clue   = s"$clue0, job_width $jw, cycle $c"
            val offer  = r.chance(0.1)
            if (model.idle) {
              jobs = if (r.chance(0.05)) 0 else r.between(1, 4)
              t    = if (open && r.chance(0.05)) 0 else r.pick(Seq(1, 2, 4))
            }
            val ts     = units.map(_.fixedT.getOrElse(t).toLong)
            dut.io.start.valid.poke(offer.B)
            dut.io.settings.jobs.poke(jobs.U)
            dut.io.settings.beats.foreach(_.poke(t.U))
            assert(high(dut.io.start.ready) == model.idle, s"$clue: start.ready")
            val answer = if (offer) model.start(Seq(jobs.toLong), ts) else "none"
            if (answer == "taken") {
              fired = Array.fill(units.size)(0L); want = model.firings(Seq(jobs.toLong), ts)
              queued.foreach(_.clear()); gave.indices.foreach(gave(_) = 0); took = 0
            }
            val valid  = Seq.fill(readers)(!r.chance(pv))
            val valids = Seq(reader(0).map(valid), Nil, reader(1).map(valid), Nil, Nil)
            Seq(0, 1, 2, 3).zip(valids(0) ++ valids(2)).foreach { case (i, v) => dut.io.in(i).valid.poke(v.B) }
            val room   = !r.chance(pr)
            dut.io.out.ready.poke(room.B)
            assert(high(dut.io.busy) == model.busy, s"$clue: busy")
            val step   = model.step(valids.map(_.forall(identity)), Seq(room), Nil)
            assert(high(dut.io.pulse) == (answer == "ignored" || step.exists(_.end)), s"$clue: the done pulse")
            step match {
              case None    =>
                for (i <- 0 until 4) assert(!high(dut.io.in(i).ready), s"$clue: input $i ready, idle")
              case Some(s) =>
                for (k        <- units.indices) {
                  val e = dut.io.units(k); val m = s.units(k); val uc = s"$clue, ${units(k).name}"
                  assert(high(e.fire) == m.fire, s"$uc: fire")
                  assert(high(e.give) == m.push, s"$uc: give")
                  assert(high(e.read) == m.read, s"$uc: read")
                  assert(high(e.adv) == !m.frozen, s"$uc: adv")
                  if (m.fire) fired(k) += 1
                }
                for ((k, i)   <- Seq(0, 0, 2, 2).zipWithIndex)
                  assert(high(dut.io.in(i).ready) == s.units(k).fire, s"$clue: input $i's ready")
                for (f        <- forks) assert(f.map(s.units(_).fire).distinct.size == 1, s"$clue: fork $f fires apart")
                assert(high(dut.io.out.valid) == (s.units(4).push || s.units(4).frozen), s"$clue: the output's valid")
                for ((k, i)   <- desc.buffers.zipWithIndex) {
                  val d = links(k).depth; val e = dut.io.links(i); val m = s.links(k)
                  assert(high(e.load) == m.load, s"$clue, link $k: load")
                  if (m.load && d > 1) assert(int(e.wslot) == m.wslot, s"$clue, link $k: wslot")
                  if (m.take && d > 1) assert(int(e.rslot) == m.rslot, s"$clue, link $k: rslot")
                  assert(int(e.occupancy) == m.occupancy, s"$clue, link $k: occupancy")
                }
                assert(int(dut.io.cls) == s.cls, s"$clue: class")
                // Each row's sum pushes its next result into its link; each firing of the joined unit takes the oldest
                // of each row's, the same index on both: the results meet in order
                for ((k, row) <- Seq(1, 3).zipWithIndex if high(dut.io.units(k).give)) {
                  queued(row).enqueue(gave(row)); gave(row) += 1
                }
                if (high(dut.io.units(4).fire)) {
                  assert(queued.forall(_.nonEmpty), s"$clue: the joined unit fires without a result of each row")
                  assert(queued.map(_.dequeue()).forall(_ == took), s"$clue: the joined unit's firing $took")
                  took += 1
                }
                if (s.end) {
                  ended += 1
                  assert(fired.toSeq == want, s"$clue: firings ${fired.toSeq}, wanted $want")
                  assert(queued.forall(_.isEmpty) && took == jobs, s"$clue: results left in a link, or $took of $jobs")
                }
            }
            dut.clock.step()
          }
        }
      }
    }

  it should "have ended enough random runs" in {
    info(s"$ended runs ended")
    assert(ended >= 30 * Seeds().size, s"$ended runs ended")
  }
}
