package snax.forge.ctrl

import chisel3._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec

import snax.forge.{ForgeTester, Seeds}

/** `GroupCtrl` against `GroupModel` on random groups with a halo: the halo's unit (L 0-1, II 1-2, T 1-2 fixed or from
  * JOB_BEATS) takes its first tap from its reader, its outer input 0 or 1 of one or two, or from a producer (L 0-2, one
  * outer input) over a wire or a buffer of 1-2 beside 0 or 1 outer input of its own; now and then a sink (L 0-1, T 1-2)
  * after it over a wire or a buffer. H 1-3, JOBS 1-6, now and then a JOBS or a T 0, drawn again only while idle, at
  * job_width 4 or 32; starts at random times, while busy too; random reader valids and output readies (the output's
  * backpressure). Every cycle: the start's answer, busy and the done pulse; every input's ready (the halo's source its
  * pop); per unit fire, first, read, adv, give; per buffer load and occupancy; the halo's load and zero; the class; at
  * each run's end the head's firings.
  */
class GroupHaloSpec extends AnyFlatSpec with ForgeTester {

  private val Groups = 24
  private val Cycles = 250
  private var ended  = 0

  behavior of "GroupCtrl against SnaxGroupRule's model on a halo"

  for (seed <- Seeds())
    it should s"give the model's cycles on random groups with a halo (seed $seed)" in Seeds.run(seed) { r =>
      for (g <- 0 until Groups) {
        val linked = r.chance(0.5)
        val held   = r.between(1, 3)
        val own    = if (linked) r.between(0, 1) else r.between(1, 2) // the halo unit's outer inputs
        val t      = r.between(1, 2)
        def fixed(t: Int): Option[Int] = if (r.chance(0.5)) Some(t) else None
        val prod  = UnitDesc("p", r.between(0, 2), 1, 1, 1, Some(1))
        val unit  = UnitDesc("h", r.between(0, 1), r.between(1, 2), 1, own, fixed(t), if (linked) Seq(own) else Nil)
        val sinkT = r.between(1, 2)
        val sunk  = r.chance(0.4)
        val sink  = UnitDesc("s", r.between(0, 1), 1, 1, 0, fixed(sinkT), Seq(0))
        val units = (if (linked) Seq(prod) else Nil) ++ Seq(unit) ++ (if (sunk) Seq(sink) else Nil)
        val hk    = if (linked) 1 else 0
        val links = (if (linked) Seq(Link(0, 1, own, r.between(0, 2))) else Nil) ++
          (if (sunk) Seq(Link(hk, hk + 1, 0, r.between(0, 2))) else Nil)
        val halo  = HaloDesc(hk, if (linked) None else Some(r.between(0, own - 1)), held)
        val desc  = GroupDesc("halo", units, links, halos = Seq(halo))
        val model = new GroupModel(units, links, halos = Seq(halo))
        val jw    = r.pick(Seq(4, 32))
        val pv    = r.probability(); val pr = r.probability()
        val clue0 = s"seed $seed, group $g: ${units.mkString(", ")}, links ${links.mkString(",")}, $halo"
        // The Ts the units run: the halo unit's t, the sink's, a producer's 1; a fixed one kept
        val ts    = units.map(u => if (u.name == "h") t else if (u.name == "s") sinkT else 1)
        test(new GroupCtrl(desc, "t", jw)) { dut =>
          val open  = desc.open
          var jobs  = 1
          var opent = open.map(u => ts(units.indexOf(u)))
          for (c <- 0 until Cycles) {
            val clue   = s"$clue0, job_width $jw, cycle $c"
            val offer  = r.chance(0.1)
            if (model.idle) {
              jobs                     = r.between(1, 6)
              opent                    = open.map(u => ts(units.indexOf(u)))
              if (r.chance(0.05)) jobs = 0
              if (open.nonEmpty && r.chance(0.05)) opent = opent.updated(r.between(0, open.size - 1), 0)
            }
            dut.io.start.valid.poke(offer.B)
            dut.io.settings.jobs.poke(jobs.U)
            dut.io.settings.beats.zip(opent).foreach { case (p, v) => p.poke(v.U) }
            assert(high(dut.io.start.ready) == model.idle, s"$clue: start.ready")
            val answer = if (offer) {
              var next = 0
              val tt   = units.map(_.fixedT.map(_.toLong).getOrElse { next += 1; opent(next - 1).toLong })
              model.start(jobs.toLong, tt)
            } else "none"
            val valids = units.map(u => Seq.fill(u.inputs)(!r.chance(pv)))
            var at     = 0
            for (v <- valids.flatten) { dut.io.in(at).valid.poke(v.B); at += 1 }
            val room   = !r.chance(pr)
            dut.io.out.ready.poke(room.B)
            assert(high(dut.io.busy) == model.busy, s"$clue: busy")
            val heads0 = model.headFirings
            // the halo's source valid apart from its unit's other inputs
            val inputs = valids.zipWithIndex.map { case (v, k) =>
              v.zipWithIndex.filterNot { case (_, j) => k == hk && halo.input.contains(j) }.forall(_._1)
            }
            val haloIn = Seq(halo.input.forall(valids(hk)(_)))
            val step   = model.step(inputs, Seq(room), Nil, haloIn)
            val pulse  = answer == "ignored" || step.exists(_.end)
            assert(high(dut.io.pulse) == pulse, s"$clue: the done pulse, the model $pulse")
            step match {
              case None    =>
                for (k <- 0 until at) assert(!high(dut.io.in(k).ready), s"$clue: input $k ready, idle")
              case Some(s) =>
                var in = 0
                for (k      <- units.indices) {
                  val e = dut.io.units(k); val m = s.units(k); val uc = s"$clue, ${units(k).name}"
                  for (j <- 0 until units(k).inputs) {
                    val want = if (k == hk && halo.input.contains(j)) s.halos(0).pop else m.fire
                    assert(high(dut.io.in(in).ready) == want, s"$uc: input $j's ready"); in += 1
                  }
                  assert(high(e.fire) == m.fire, s"$uc: fire")
                  assert(high(e.give) == m.push, s"$uc: give")
                  assert(high(e.read) == m.read, s"$uc: read")
                  assert(high(e.adv) == !m.frozen, s"$uc: adv")
                  if (m.fire || m.read) assert(high(e.first) == m.first, s"$uc: first")
                }
                val sinkK = units.size - 1
                assert(
                  high(dut.io.out.valid) == (s.units(sinkK).push || s.units(sinkK).frozen),
                  s"$clue: the output's valid"
                )
                for ((k, i) <- desc.buffers.zipWithIndex) {
                  val e = dut.io.links(i); val m = s.links(k)
                  assert(high(e.load) == m.load, s"$clue, link $k: load")
                  assert(int(e.occupancy) == m.occupancy, s"$clue, link $k: occupancy")
                }
                val h = dut.io.halos.get(0)
                assert(high(h.load) == s.halos(0).load, s"$clue: the halo's load")
                assert(high(h.zero) == s.halos(0).zero, s"$clue: the halo's zero")
                assert(int(dut.io.cls) == s.cls, s"$clue: class")
                if (s.end) {
                  ended += 1
                  assert(heads0 + (if (s.units(0).fire) 1 else 0) == model.headFirings, s"$clue: firings")
                }
            }
            dut.clock.step()
          }
        }
      }
    }

  it should "have ended enough random runs" in {
    info(s"$ended runs ended")
    assert(ended >= 40 * Seeds().size, s"$ended runs ended")
  }
}
