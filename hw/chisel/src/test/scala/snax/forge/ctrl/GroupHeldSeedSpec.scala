package snax.forge.ctrl

import chisel3._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec

import snax.forge.{ForgeTester, Seeds}
import snax.forge.shell.ShellWrapper

/** A group control unit beside the wrapper's held-seed register (`ShellWrapper.seedRegister`, loaded ahead
  * `ShellWrapper.seedAhead`), as the wrapper wires them: the seeded unit's `pop` and `part` load the seed reader's
  * data, `seedIn`, into the register (ahead, the next load's, made the seed by `swap`), whose whole beat, `seed`, is
  * the datapath's seed. `io` is `GroupCtrl`'s.
  */
class HeldSeedGroup(desc: GroupDesc, held: Int, bits: Int, jobWidth: Int) extends Module {
  private val ctrl = Module(new GroupCtrl(desc, "t", jobWidth))
  private val p    = desc.units(held).seedParts

  val io     = IO(new GroupCtrlIO(desc, jobWidth))
  val seedIn = IO(Input(UInt(bits.W)))
  val seed   = IO(Output(UInt((p * bits).W)))

  io <> ctrl.io
  private val e = ctrl.io.units(held)
  seed := e.swap.fold(ShellWrapper.seedRegister("seed_reg", p, bits, seedIn, e.pop.get, e.part.get))(
    ShellWrapper.seedAhead("seed", p, bits, seedIn, e.pop.get, e.part.get, _)
  )
}

/** `GroupCtrl`'s held seed against `GroupModel`, written from SnaxGroupRule's rule: on random groups, a seeded unit (L
  * 1-2, II 1-2, T 1-4 fixed or from JOB_BEATS) with its seed held in P ∈ {1, 2, 4, 8} parts of 64 or 128 bits, alone or
  * into a sink (L 0-1) over a wire or a buffer of 1-2; SEED_JOBS F from 1 to 6 on its wire; back-to-back runs of random
  * JOBS at job_width 4 or 32; random gaps of the seed's reader and of the other inputs, and output stalls. The reader
  * gives the loads' parts in order, load m a random beat. Every cycle: busy, the done pin, each unit's fire and give,
  * the seed's pop (its ready) and part, none while idle, the other inputs' readies (the firing) and the class (stall_in
  * among them); on every first firing of a job, the register's beat (the datapath's seed) equal to the model's register
  * and to load job / F's beat. Half the seeds are loaded ahead (each load's first job's first firing its `swap`), and
  * half the groups drain the sink's output in at most 1-4 parts, the run's P random up to it: its `send` and `dpart`,
  * its outer valid (parts left), the class (a held part stall_out) and the done pin after the last part.
  */
class GroupHeldSeedSpec extends AnyFlatSpec with ForgeTester {

  private val Groups = 16
  private val Cycles = 400
  private val Most   = 96 // head firings per run
  private var ended  = 0  // runs that reached their last cycle, every seed
  private var loads  = 0  // loads completed, every seed
  private var seeded = 0  // first firings whose seed was checked, every seed
  private var swaps  = 0  // ahead loads swapped in, every seed
  private var sent   = 0  // drained parts sent, every seed

  behavior of "GroupCtrl's held seed against SnaxGroupRule's model"

  for (seed <- Seeds())
    it should s"pop each load's parts before its job and seed every job from the register (seed $seed)" in
      Seeds.run(seed) { r =>
        for (g <- 0 until Groups) {
          val p      = r.pick(Seq(1, 2, 4, 8))
          val bits   = r.pick(Seq(64, 128))
          val tFixed = if (r.chance(0.5)) Some(r.between(1, 4)) else None
          val ahead  = r.chance(0.5)
          val linked = g % 3 != 0
          val dp     = if (r.chance(0.5)) r.between(1, 4) else 0 // the sink's drained parts, at most
          val mac    = UnitDesc(
            "mac",
            r.between(1, 2),
            r.between(1, 2),
            1,
            3,
            tFixed,
            seeded     = true,
            seedParts  = p,
            seedAhead  = ahead,
            drainParts = if (linked) 0 else dp
          )
          val units  =
            if (linked) Seq(mac, UnitDesc("rq", r.between(0, 1), 1, 1, 0, Some(1), Seq(0), drainParts = dp))
            else Seq(mac)
          val links  = if (linked) Seq(Link(0, 1, 0, r.between(0, 2))) else Nil
          val desc   = GroupDesc("held", units, links)
          val sink   = units.size - 1
          val clue0  = s"seed $seed, group $g: P $p of $bits bits, ahead $ahead, drained $dp, ${units
              .mkString(", ")}, links ${links.mkString(",")}"
          val model  = new GroupModel(units, links)
          val pa     = r.probability(); val ps = r.probability(); val pr = r.probability()
          val jw     = r.pick(Seq(4, 32)) // JOBS <= 12, T <= 4 and F <= 6 fit 4 bits
          test(new HeldSeedGroup(desc, 0, bits, jw)) { dut =>
            var lastEnd = false
            var jobs    = 0
            var f       = 1
            var t       = 1L
            var dr      = 1 // the run's drained parts
            var popped  = 0 // the reader's parts given, every run: the next is load popped / P's
            var beats   = Map.empty[Int, BigInt]
            def beat(m: Int): BigInt = beats.getOrElse(m, { val b = BigInt(p * bits, r.rng); beats += m -> b; b })
            def part(n: Int): BigInt = (beat(n / p) >> ((n % p) * bits)) & ((BigInt(1) << bits) - 1)
            var base  = 0  // the run's first load's index among the reader's
            var fired = 0L // the held unit's firings this run
            for (c <- 0 until Cycles) {
              val clue = s"$clue0, job_width $jw, cycle $c"
              if (model.idle) jobs = 0
              while (jobs == 0 || t * jobs > Most) {
                jobs = r.between(1, 12)
                f    = r.between(1, 6)
                t    = tFixed.getOrElse(r.between(1, 4)).toLong
                dr   = r.between(1, dp max 1)
              }
              val offer = model.idle && r.chance(0.3)
              dut.io.start.valid.poke(offer.B)
              dut.io.settings.jobs.poke(jobs.U)
              dut.io.settings.beats.foreach(_.poke(t.U))
              dut.io.settings.seedJobs.get.head.poke(f.U)
              dut.io.settings.drain.foreach(_.head.poke(dr.U))
              if (offer) {
                val ts = Seq(t) ++ units.tail.map(_ => 1L)
                assert(
                  model.start(
                    Seq(jobs.toLong),
                    ts,
                    units.map(_ => 1L),
                    Nil,
                    Seq(f.toLong) ++ ts.tail,
                    units.map(x => if (x.drainParts > 0) dr.toLong else 0L)
                  ) == "taken",
                  s"$clue: the model's start"
                )
                base = (popped + p - 1) / p; popped = base * p; fired = 0
              }
              val a = !r.chance(pa); val b = !r.chance(pa); val s = !r.chance(ps)
              dut.io.in(0).valid.poke(a.B)
              dut.io.in(1).valid.poke(b.B)
              dut.io.in(2).valid.poke(s.B)
              val data  = part(popped)
              dut.seedIn.poke(data.U)
              val ready = !r.chance(pr)
              dut.io.out.ready.poke(ready.B)
              assert(high(dut.io.busy) == model.busy, s"$clue: busy")
              assert(high(dut.io.done) == lastEnd, s"$clue: the done pin (E + 1)")
              lastEnd = false
              val left   = if (dp > 0) model.left(sink) else 0 // the drain's parts before the cycle
              val inputs = Seq(a && b) ++ units.tail.map(_ => true)
              val step   = model.step(inputs, Seq(ready), Seq(s) ++ units.tail.map(_ => true), Nil, Nil, Seq(data))
              if (step.isEmpty) // idle: no pop, whatever the reader and the settings hold
                assert(!high(dut.io.units(0).pop.get) && !high(dut.io.in(2).ready), s"$clue: a pop while idle")
              step.foreach { st =>
                for (k <- units.indices) {
                  val e = dut.io.units(k); val m = st.units(k); val uc = s"$clue, ${units(k).name}"
                  assert(high(e.fire) == m.fire, s"$uc: fire")
                  assert(high(e.give) == m.push, s"$uc: give")
                  e.swap.foreach(x => assert(high(x) == m.swap, s"$uc: swap"))
                  e.send.foreach(x => assert(high(x) == m.send, s"$uc: send"))
                  if (m.send) assert(int(e.dpart.get) == m.dpart, s"$uc: dpart")
                  if (m.swap) swaps += 1
                  if (m.send) sent += 1
                }
                val m = st.units(0)
                assert(high(dut.io.units(0).pop.get) == m.pop, s"$clue: pop")
                assert(high(dut.io.in(2).ready) == m.pop, s"$clue: the held seed's ready (its pop)")
                if (m.pop) {
                  assert(int(dut.io.units(0).part.get) == m.part, s"$clue: part")
                  popped += 1
                  if (m.part == p - 1) loads += 1
                }
                assert(
                  high(dut.io.in(0).ready) == m.fire && high(dut.io.in(1).ready) == m.fire,
                  s"$clue: a's, b's ready"
                )
                if (m.fire && m.first) { // NB (D226): the job's seed, its load's whole beat from the register
                  val want = beat(base + (fired / t / f).toInt)
                  val reg  = model.register(0).zipWithIndex.map { case (x, i) => x << (i * bits) }.sum
                  val got  = dut.seed.peek().litValue
                  assert(got == reg, s"$clue: the register ${got.toString(16)}, the model's ${reg.toString(16)}")
                  assert(
                    got == want,
                    s"$clue: job ${fired / t}'s seed ${got.toString(16)}, load's ${want.toString(16)}"
                  )
                  seeded += 1
                }
                if (m.fire) fired += 1
                val valid = if (dp > 0) left > 0 else st.units(sink).push || st.units(sink).frozen
                assert(high(dut.io.out.valid) == valid, s"$clue: out.valid")
                assert(dut.io.cls.peek().litValue.toInt == st.cls, s"$clue: class")
                if (st.end) { ended += 1; lastEnd = true }
              }
              dut.clock.step()
            }
          }
        }
      }

  it should "have ended enough random runs, loaded seeds and checked them" in {
    info(s"$ended runs ended, $loads loads, $seeded seeded firings checked, $swaps swaps, $sent parts drained")
    assert(ended  >= 40 * Seeds().size, s"$ended runs ended")
    assert(loads  >= 100 * Seeds().size, s"$loads loads")
    assert(seeded >= 200 * Seeds().size, s"$seeded seeded firings")
    assert(swaps  >= 40 * Seeds().size, s"$swaps swaps")
    assert(sent   >= 100 * Seeds().size, s"$sent parts drained")
  }
}
