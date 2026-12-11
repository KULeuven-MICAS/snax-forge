package snax.forge.ctrl

import chisel3._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec

import snax.forge.{ForgeTester, IntType, LaneBits, RunLines, SnaxGroupCases}
import snax.forge.shell.AcceleratorSpec
import snax.forge.stream.{FifoPacker, FifoSlicer}

/** A group control unit with its outer output packed `dOut` results to a 64-bit word and its sliced outer inputs
  * (`dIn`, each its index and pops per word), wired as `shell.ShellWrapper` wires a packed outer output and a sliced
  * outer input: the group's outer handshake into a `FifoPacker(1, int<64 / dOut>, 1)`, cleared when the start is
  * accepted, `last` the group's; a sliced input's reader into a `FifoSlicer(1, int<64 / d>, 1)`, its pops the group's
  * input handshake, `enable` the group's busy, `clear` the start accepted. `io` is `GroupCtrl`'s with `out.ready` the
  * writer's and a sliced input's valid and ready its reader's; `pk.value` the owner's result pushed, `pk.sent` a word
  * to the writer and `pk.word` that word.
  */
class PackedGroupCtrl(desc: GroupDesc, dOut: Int, dIn: Seq[(Int, Int)] = Seq.empty) extends Module {
  private val ctrl   = Module(new GroupCtrl(desc, "case"))
  private val packer = Module(new FifoPacker(1, s"int${64 / dOut}", 1))
  require(packer.r == dOut)

  val io = IO(new GroupCtrlIO(desc))
  val pk = IO(new Bundle {
    val value = Input(UInt((64 / dOut).W))
    val sent  = Output(Bool())
    val word  = Output(UInt(64.W))
  })

  io <> ctrl.io
  for ((i, d) <- dIn) {
    val slicer = Module(new FifoSlicer(1, s"int${64 / d}", 1))
    require(slicer.r == d)
    slicer.io.in.valid  := io.in(i).valid
    io.in(i).ready      := slicer.io.in.ready
    slicer.io.in.bits   := VecInit(0.U(64.W))
    ctrl.io.in(i).valid := slicer.io.out.valid
    slicer.io.out.ready := ctrl.io.in(i).ready
    slicer.io.enable    := ctrl.io.busy
    slicer.io.clear     := ctrl.io.start.fire
  }
  packer.io.in.valid := ctrl.io.out.valid
  ctrl.io.out.ready   := packer.io.in.ready
  packer.io.in.bits   := pk.value.asTypeOf(packer.io.in.bits)
  packer.io.out.ready := io.out.ready
  packer.io.clear     := ctrl.io.start.fire
  packer.io.last      := ctrl.io.last
  pk.sent             := packer.io.out.fire
  pk.word             := packer.io.out.bits.asUInt
}

/** `GroupCtrl` alone (no datapath, as UnitCasesSpec drives shapes it has none for) through snax-gvsoc's 106 group cases
  * (`SnaxGroupCases`: dot 2-6 at T 2 and 4, J 1 and 2, dot 5 and 6 at W 1, backpressure, an input gap, JOBS 0, the
  * fold's seed: two folds unseeded, the first or both seeded, a late seed on one fold, on a SerialAccumulate and on a
  * Mac; the output packer, `pack_*`; the input slicer, `slice_*`, among them a seeded Mac's broadcast input sliced 8
  * from a word (wires after the slicer, which the rule does not see); and bicg's one pass, `fork_*`, two chains on a
  * forked input, a JOBS and a ready per chain's output; the bank, `bank_*`, a Mac's rows with its r held, ROWS on its
  * wire the case's rows, alone and in bicg's two strips; a unit holding without a bank, `hold_beats_*`, its b held for
  * H firings (HOLD_BEATS on its wire, the case's H), at L 0 and 4; atax's one group, `atax_*`, its t over a held link
  * into the bank and A forked through a fork buffer (also into a chain of its own, which the buffer joins), the
  * buffer's occupancy after the links'; gesummv's one group, `join_*`, both dot rows into the axpby over wires or
  * buffers (a join), with x, B or the writer late and with x read twice; the halo, `halo_*`, the row blur's taps from
  * its reader (H 1 and 2, a gap, a slicer, backpressure) or from gray's link (a wire, a buffer), each halo's load and
  * zero compared, a halo's source ready its pop; a held seed, `held_seed_p2_f3`, a seeded Mac's seed in 2 parts loaded
  * every SEED_JOBS 3 jobs (on its wire), each cycle's pop compared with the seed's ready, its `pop`, and its `part` the
  * pops so far mod P; loaded ahead, `held_seed_ahead_p2_f3`, the next load's pops during the jobs before it; a drained
  * output, `drain_p4_f3`, each cycle's part sent its `send`, its `dpart` the parts sent since the push, the run's parts
  * on its wire; both, `held_seed_ahead_drain_p3_d2`; their data is checked by `tb.cpp`, and dot5_w1_j2's through the
  * wrapper by ShellEndToEndSpec), cycle for cycle: per cycle the outer valids (a forked input's on each of its units'
  * handshakes, as the wrapper wires it) and each output's ready poked; each input's ready (its unit's firing, the
  * per-unit join of CONTRACTS, "Accelerator RTL spec"; a seed's that firing on its job's first beat, the unit's firings
  * counted mod its T), each unit's fire and give, each buffer's occupancy after the cycle and busy compared; at the
  * run's end its line from `cls` per busy cycle and the head's firings. Each case runs twice (the rule does not tell
  * the two apart, the control unit's counters do): with every unit's T fixed (`params.T`), JOBS on its wire; and with
  * every unit of T != 1 open, its T a JOB_BEATS read live from its wire, so dot 2's and dot 3's mul counts against or
  * borrows from a sum whose T is the csr's. A `pack_*` case (`dout`) runs through `PackedGroupCtrl`: the case's ready
  * is the writer's, the owner's n-th push in a run is -(n + 1) at the lane's width, and per busy cycle `sent` is the
  * packer's word going out; at the end the words sent are the case's `words`. A `slice_*` case (`din`) runs through it
  * too, its sliced inputs through slicers: their valids are the readers', and their ready, the word taken, is compared
  * with the case's `took`. A copy case (`copy_*`: the inner array's dot at 2 × 2 copies, three levels of an add, the
  * outer array's bank with its broadcast held and sliced per channel, a buffer per copy) runs through `CopiedGroup`,
  * the control unit beside the real `<tag>_datapath` (`copiedSpec`, each unit a `Copies` module): each outer input its
  * case's beats (a sliced one's reader words, a slicer a channel), each sink's push compared with its copies' results,
  * beat by beat. A typed copy case (`copy_types_*`: the inner array's mul into sum with a at int16 or int8 and out at
  * int32 or int8, a uint16 add with a at uint8, an int32 mul with a at int32 or int8 whose products show a's sign
  * extension) runs the same way, each port of several dtypes through the wrapper's retyper at its case's `task` type,
  * its feed and result beats at that type. Without `SNAX_GVSOC_GROUP_CASES` the spec cancels.
  */
class GroupCasesSpec extends AnyFlatSpec with ForgeTester {
  import GroupCasesSpec._

  /** The packer's side of a pack case: its value poked, what it sent read. */
  case class Pk(value: UInt, sent: Bool, word: UInt)

  /** A copy case's data, beat by beat: each outer input its next `feed` beat (a sliced one its reader's next words, a
    * channel's word its slices of d_in pops), moved on its handshake; each sink's push its next `result`. A port of
    * several dtypes moves its beats at its `task` type, its map's elements at that type's width: an output's whole beat
    * compared, the words past the type's 0.
    */
  private class CopyData(c: SnaxGroupCases.Case, spec: AcceleratorSpec, dut: CopiedGroup) {
    private val cp     = c.copied.get
    private val moved  = Array.fill(spec.inputs.size)(0)
    private val pushed = Array.fill(spec.outputs.size)(0)
    private def beat(values: Seq[BigInt], t: Int, n: Int, w: Int): BigInt =
      LaneBits.pack((0 until n).map(e => values.lift(t * n + e).getOrElse(BigInt(0))), w)
    private def port(k: Int) = { val (u, b) = spec.inputs(k); (spec.unit(u), spec.unit(u).port(b)) }
    private def feed(k: Int): Seq[BigInt] = {
      val (u, _) = spec.inputs(k)
      val o      = spec.inputs.take(k).count(_._1 == u)
      cp.feeds((u, o))
    }

    /** A port's beat at its run's type: its elements and their width. */
    private def shape(u: AcceleratorSpec.UnitSpec, p: AcceleratorSpec.PortSpec, key: (String, Option[Int])) =
      if (!p.typed) (p.elements(u.copies), IntType(p.dtype).width)
      else {
        val t = cp.task(key)
        (p.positionsOf(t, u.copies).max + 1, IntType(p.dtypes(t)).width)
      }

    def poke(): Unit =
      for (k <- spec.inputs.indices) {
        val (u, p) = port(k)
        val (n, w) = shape(u, p, (u.name, Some(spec.inputs.take(k).count(_._1 == u.name))))
        val value  =
          if (p.dIn == 1) beat(feed(k), moved(k), n, w)
          else { // word `moved` of each channel: its slices of pops moved · d_in ...
            val bits = 64 / p.dIn
            val ch   = n * w / bits
            val pops = (0 until p.dIn).map(i => beat(feed(k), moved(k) * p.dIn + i, n, w))
            LaneBits.pack(
              (0 until ch).map(x => LaneBits.pack(pops.map(b => (b >> (x * bits)) & LaneBits.mask(bits)), bits)),
              64
            )
          }
        dut.data.in(k).poke(value.U)
      }

    def check(io: GroupCtrlIO, d: GroupDesc, clue: String): Unit = {
      for (k           <- spec.inputs.indices if high(io.in(k).valid) && high(io.in(k).ready)) moved(k) += 1
      for (((u, b), o) <- spec.outputs.zipWithIndex if high(io.units(spec.units.indexWhere(_.name == u)).give)) {
        val p      = spec.unit(u).port(b)
        val (n, w) = shape(spec.unit(u), p, (u, None))
        val want   = beat(cp.results(u), pushed(o), n, w)
        val got    = dut.data.out(o).peek().litValue & LaneBits.mask(if (p.typed) dut.data.out(o).getWidth else n * w)
        assert(got == want, s"$clue: $u's push ${pushed(o)} is ${got.toString(16)}, its copies' ${want.toString(16)}")
        pushed(o) += 1
      }
    }

    def done(): Unit =
      for (((u, b), o) <- spec.outputs.zipWithIndex) {
        val n = shape(spec.unit(u), spec.unit(u).port(b), (u, None))._1
        assert(pushed(o) * n == cp.results(u).size, s"${c.name}: $u pushed ${pushed(o)} beats")
      }
  }

  private def run(c: SnaxGroupCases.Case, open: Boolean): Unit = {
    val d = desc(c, open)
    if (c.copied.nonEmpty) {
      val spec = copiedSpec(c)
      test(new CopiedGroup(spec, d)) { dut =>
        for {
          types       <- dut.types
          ((u, b), i) <- dut.typed.zipWithIndex
        } { // NB (D231): the port's type, its <PORT>_TYPE, constant through the run
          val o = if (spec.unit(u).port(b).dir == "out") None else Some(spec.inputs.filter(_._1 == u).indexOf(u -> b))
          types(i).poke(c.copied.get.task((u, o)).U)
        }
        val data = new CopyData(c, spec, dut)
        cycles(c, open, d, dut.io, dut.clock, None, Some(data))
        data.done()
      }
    } else if (c.dOut > 1 || c.dIn.nonEmpty) test(new PackedGroupCtrl(d, c.dOut, c.dIn)) { dut =>
      cycles(c, open, d, dut.io, dut.clock, Option.when(c.dOut > 1)(Pk(dut.pk.value, dut.pk.sent, dut.pk.word)))
    }
    else test(new GroupCtrl(d, "case"))(dut => cycles(c, open, d, dut.io, dut.clock, None))
  }

  private def cycles(
    c:     SnaxGroupCases.Case,
    open:  Boolean,
    d:     GroupDesc,
    io:    GroupCtrlIO,
    clock: Clock,
    pk:    Option[Pk],
    data:  Option[CopyData] = None
  ): Unit = {
    val beats  = d.units.zip(c.units).collect { case (u, cu) if u.fixedT.isEmpty => cu.t }
    val place  = c.place.flatten              // per unit input, its column among the case's valids
    val runs   = new RunLines
    val fired  = Array.fill(c.units.size)(0L) // each unit's firings so far: its job's first beat at 0 mod T
    val popped = Array.fill(c.units.size)(0L) // each held seed's pops so far: its part, mod P
    val parted = Array.fill(c.units.size)(0)  // each drained output's parts sent since its push
    val mask   = (BigInt(1) << (64 / c.dOut)) - 1
    var pushes = 0                            // the owner's pushes in the run, for the packer's values
    // per halo its unit's firings in the run (N, its source's beats) and its loads so far: a load pops the source
    // while fewer than N loads came before it
    val haloN  = c.halos.map(h => c.cycles.count(_.fire(c.units.indexWhere(_.name == h.unit))))
    val loads  = Array.fill(c.halos.size)(0)
    val words  = scala.collection.mutable.ArrayBuffer.empty[BigInt]
    for ((cyc, i) <- c.cycles.zipWithIndex) {
      val clue  = s"${c.name}${if (open) " (T from JOB_BEATS)" else ""}: cycle $i"
      val offer = i == c.start._1
      io.start.valid.poke(offer.B)
      io.settings.jobs.poke(c.jobs.U) // the csr's wires, the same through the case
      for {
        more    <- io.settings.more
        (p, j)  <- more.zip(c.jobsAll.tail)
      } p.poke(j.U)
      io.settings.beats.zip(beats).foreach { case (p, t) => p.poke(t.U) }
      for (rows <- io.settings.rows) d.banks.zip(rows).foreach { case (k, p) => p.poke(d.units(k).rows.U) }
      for (hold <- io.settings.hold) d.holders.zip(hold).foreach { case (k, p) => p.poke(c.units(k).period.U) }
      for (s    <- io.settings.seedJobs) d.heldSeeds.zip(s).foreach { case (k, p) => p.poke(c.units(k).seedJobs.U) }
      for (s    <- io.settings.drain) d.drained.zip(s).foreach { case (k, p) => p.poke(c.units(k).drain.U) }
      if (offer) {
        val got = if (!high(io.start.ready)) "refused" else if (c.jobsAll.contains(0)) "ignored" else "taken"
        assert(got == c.start._2, s"$clue: start $got")
        if (got == "taken") pushes = 0
      }
      place.zipWithIndex.foreach { case (col, k) => io.in(k).valid.poke(cyc.valids(col).B) }
      cyc.readies.zipWithIndex.foreach { case (r, o) => io.output(o).ready.poke(r.B) }
      pk.foreach(_.value.poke((BigInt(-(pushes + 1)) & mask).U))
      data.foreach(_.poke())
      val busy = high(io.busy)
      assert(busy == cyc.busy, s"$clue: busy $busy")
      runs.cycle(busy, int(io.cls), cyc.fire.head)
      if (busy) {
        for (k      <- c.units.indices) {
          val e = io.units(k)
          assert(high(e.fire) == cyc.fire(k), s"$clue: ${c.units(k).name} fire")
          assert(high(e.give) == cyc.give(k), s"$clue: ${c.units(k).name} give")
        }
        var at = 0
        for {
          (u, k)    <- c.units.zipWithIndex
          j         <- 0 until u.inputs
        } {
          val seed = u.seed && j == u.inputs - 1
          c.dIn.indexWhere(_._1 == place(at)) match {
            case -1 =>
              // a seed's on its job's first beat (a bank's on each of its first ROWS); a held input's on a
              // row's first
              val halo = c.halos.indexWhere(h => h.unit == u.name && h.input.contains(j))
              val want =
                if (halo >= 0) cyc.loads(halo) && loads(halo) < haloN(halo)
                else if (seed && u.parts > 0)
                  cyc.pops(d.heldSeeds.indexOf(k)) // NB (D226): a held seed's ready, its pop
                else
                  cyc.fire(k) && (!seed || fired(k) % u.t < u.rows) && (!u.hold.contains(j) || fired(k) % u.period == 0)
              assert(high(io.in(at).ready) == want, s"$clue: input $at's ready, ${u.name}'s firing")
            case s  => // a sliced input: its reader's word taken
              val took = high(io.in(at).ready) && cyc.valids(place(at))
              assert(took == cyc.took(s), s"$clue: input $at's slicer took $took")
          }
          at += 1
        }
        for (k      <- c.units.indices if cyc.fire(k)) fired(k) += 1
        for ((k, h) <- d.heldSeeds.zipWithIndex) {
          val e = io.units(k)
          assert(high(e.pop.get) == cyc.pops(h), s"$clue: ${c.units(k).name}'s seed pop")
          if (cyc.pops(h)) {
            assert(int(e.part.get) == popped(k) % c.units(k).parts, s"$clue: ${c.units(k).name}'s seed part")
            popped(k) += 1
          }
        }
        for ((k, h) <- d.drained.zipWithIndex) { // NB (D237): a part sent, the parts since the push
          val e = io.units(k)
          assert(high(e.send.get) == cyc.drains(h), s"$clue: ${c.units(k).name}'s drain")
          if (cyc.drains(h)) {
            assert(int(e.dpart.get) == parted(k), s"$clue: ${c.units(k).name}'s drain part")
            parted(k) += 1
          }
          if (cyc.give(k)) parted(k) = 0
        }
        for ((h, x) <- c.halos.zipWithIndex) {
          val e = io.halos.get(x)
          assert(high(e.load) == cyc.loads(x), s"$clue: ${h.unit}'s halo load")
          assert(high(e.zero) == (cyc.loads(x) && loads(x) >= haloN(x)), s"$clue: ${h.unit}'s halo zero")
          if (cyc.loads(x)) loads(x) += 1
        }
        val occ = c.depths.filter(_ > 0).indices.map(i => io.links(i).occupancy.peek().litValue.toInt) ++
          c.forkBufs.indices.map(i => io.forkLinks.get(i).occupancy.peek().litValue.toInt)
        assert(occ == cyc.occupancy, s"$clue: occupancy $occ")
        for (p      <- pk) {
          val sent = high(p.sent)
          assert(sent == cyc.sent, s"$clue: sent $sent")
          if (sent) words += p.word.peek().litValue
        }
        if (high(io.units(d.output).give)) pushes += 1
        data.foreach(_.check(io, d, clue))
      }
      clock.step()
    }
    val lines = runs.done
    assert(lines == c.runs, s"${c.name}: runs $lines, the case ${c.runs}")
    if (pk.nonEmpty) assert(words == c.words, s"${c.name}: words ${words.map(_.toString(16))}")
  }

  behavior of "GroupCtrl on snax-gvsoc's group cases"

  SnaxGroupCases.all match {
    case None      =>
      it should "give every group case's cycles and runs" in
        cancel(s"${SnaxGroupCases.Env} is not set (snax-gvsoc's tests/snax/group/cases)")
    case Some(all) =>
      it should "find the 106 group cases" in assert(all.size == 106, s"${all.size} cases")
      for (c <- all) {
        it should s"give ${c.name}'s cycles and runs" in run(c, open = false)
        it should s"give ${c.name}'s cycles and runs with its T from JOB_BEATS" in run(c, open = true)
      }
  }
}

/** The group cases' shapes, for the specs that build one: its control unit's `GroupDesc` and, for a copy case, its
  * `AcceleratorSpec`.
  */
object GroupCasesSpec {

  /** The case's group: a unit's inputs fed inside the group after its outer ones, its fork buffers' then its links' in
    * line order (a join's, as `tb.cpp`); its forks by unit and its fork buffers; with `open`, every unit of T != 1
    * reads its T from its JOB_BEATS wire. The case's outputs are its sinks in unit order, `GroupDesc.outputs`.
    */
  def desc(c: SnaxGroupCases.Case, open: Boolean = false): GroupDesc = {
    def at(name:   String) = c.units.indexWhere(_.name == name)
    def bufs(name: String) = c.forkBufs.count(_.to == name)
    val d = GroupDesc(
      "dot",
      c.units.map { u =>
        val fed = bufs(u.name) + c.links.count(_.to == u.name)
        val t   = if (open && u.t != 1) None else Some(u.t)
        UnitDesc(
          u.name,
          u.latency,
          u.ii,
          u.span,
          u.inputs,
          t,
          u.inputs until u.inputs + fed,
          u.seed,
          u.rows,
          u.hold,
          holdBeats  = u.holdBeats.nonEmpty,
          seedParts  = u.parts,
          seedAhead  = u.ahead,
          drainParts = u.drain
        )
      },
      c.links.zipWithIndex.map { case (l, i) =>
        val to = c.units(at(l.to)).inputs + bufs(l.to) + c.links.take(i).count(_.to == l.to)
        Link(at(l.from), at(l.to), to, l.depth, l.hold)
      },
      c.forks.map(_.map(m => at(m._1))),
      c.forkBufs.zipWithIndex.map { case (f, i) =>
        ForkLink(f.fork, at(f.to), c.units(at(f.to)).inputs + c.forkBufs.take(i).count(_.to == f.to), f.depth)
      },
      c.halos.map(h => HaloDesc(at(h.unit), h.input, h.held))
    )
    require(
      c.outputs.isEmpty || c.outputs.map(at) == d.outputs,
      s"${c.name}: outputs ${c.outputs}, sinks in unit order"
    )
    d
  }

  /** A copy case's datapath input j (its catalogue order): its outer input, or None for a link's. */
  def outerOf(u: SnaxGroupCases.UnitLine, j: Int, n: Int): Option[Int] =
    if (j < u.inputs - (if (u.seed) 1 else 0)) Some(j) else if (u.seed && j == n - 1) Some(u.inputs - 1) else None

  /** A copy-major beat map over `levels` (a linked port's), `lanes` lanes a copy, all at its first with `one`. */
  def copyMajor(levels: Seq[Int], lanes: Int, one: Boolean): (Seq[Int], Int) = {
    val stored = if (one) 1 else lanes
    (levels.indices.map(i => stored * levels.drop(i + 1).product), if (one) 0 else 1)
  }

  /** A copy case's group as `accelerator.json` would give it: its units, each port its beat map (copy-major on a link),
    * a port of several dtypes its `dtypes`, `beats` and `<PORT>_TYPE`, its links, its outer inputs and outputs in unit
    * and port order.
    */
  def copiedSpec(c: SnaxGroupCases.Case): AcceleratorSpec = {
    val cp      = c.copied.get
    val linked  = c.links.zipWithIndex.map { case (l, i) => l -> i }
    val units   = c.units.zipWithIndex.map { case (u, k) =>
      val t         = cp.types(u.name)
      val (ins, ot) = CopiedGroup.portNames(u.datapath)
      val n         = t.in.size
      val names     = if (u.seed) ins.filterNot(_ == "seed").take(n - 1) :+ "seed" else ins.take(n)
      var fed       = linked.filter(_._1.to == u.name).map(_._1)
      val ports     = names.zipWithIndex.map { case (b, j) =>
        val seed  = u.seed && j == n - 1
        val lanes = if (seed && u.datapath == "TreeAccumulate") 1 else t.lanes
        outerOf(u, j, n) match {
          case Some(o) =>
            val beat = cp.beats((u.name, Some(o)))
            val dIn  = c.dIn.find(_._1 == c.place(k)(o)).map(_._2).getOrElse(1)
            val ts   = cp.dtypes.getOrElse((u.name, Some(o)), Nil)
            b -> AcceleratorSpec.PortSpec(
              b,
              "in",
              t.in(j),
              lanes,
              dIn       = dIn,
              broadcast = beat._2 == 0 && lanes > 1,
              hold      = u.hold.contains(o),
              beat      = Some(beat),
              dtypes    = ts,
              beats     = if (ts.isEmpty) Nil else cp.maps((u.name, Some(o)))
            )
          case None    =>
            val hold = fed.head.hold
            fed = fed.tail
            b -> AcceleratorSpec.PortSpec(
              b,
              "in",
              t.in(j),
              lanes,
              broadcast = hold,
              hold      = hold,
              beat      = Some(copyMajor(cp.levels, lanes, hold))
            )
        }
      }
      val sink      = !c.links.exists(_.from == u.name)
      val outLanes  = if (u.datapath == "TreeAccumulate") 1 else t.lanes
      val outTypes  = if (sink) cp.dtypes.getOrElse((u.name, None), Nil) else Nil
      val out       = ot -> AcceleratorSpec.PortSpec(
        ot,
        "out",
        t.out,
        outLanes,
        beat   = Some(if (sink) cp.beats((u.name, None)) else copyMajor(cp.levels, outLanes, one = false)),
        dtypes = outTypes,
        beats  = if (outTypes.isEmpty) Nil else cp.maps((u.name, None))
      )
      // each port of several dtypes its <PORT>_TYPE, in port order
      val typeCsrs  = (ports :+ out).collect { case (b, p) if p.typed => b -> p.dtypes.size }.zipWithIndex.map {
        case ((b, n), i) =>
          AcceleratorSpec.CsrSpec(s"${b.toUpperCase}_TYPE", "rw", i, 32 - Integer.numberOfLeadingZeros(n - 1))
      }
      val params    = u.datapath match {
        case "SimdLanes"      => // pipelined: its latency, as stages
          Map("op" -> ujson.Str(t.op.get)) ++ (if (u.latency > 0) Map("stages" -> ujson.Num(u.latency)) else Map.empty)
        case "TreeAccumulate" => Map("op" -> ujson.Str("add"))
        case _                =>
          Map[String, ujson.Value]("accumulate" -> true, "regOut" -> false) ++
            (if (u.rows > 1) Map("rows" -> ujson.Num(u.rows)) else Map.empty)
      }
      AcceleratorSpec.UnitSpec(
        u.name,
        u.datapath,
        u.datapath,
        ports :+ out,
        Option.when(u.datapath != "TreeAccumulate")(t.at),
        params,
        u.latency,
        u.ii,
        u.span,
        typeCsrs,
        copies = cp.levels
      )
    }
    val links   = c.links.zipWithIndex.map { case (l, i) =>
      val to  = units.find(_.name == l.to).get
      val at  = to.inPorts.zipWithIndex.collect { // its linked inputs, in link line order
        case (b, x) if outerOf(c.units.find(_.name == l.to).get, x, to.inPorts.size).isEmpty => b
      }
      val idx = c.links.take(i).count(_.to == l.to)
      AcceleratorSpec.LinkSpec(s"link$i", l.from -> "out", l.to -> at(idx), l.depth)
    }
    val inputs  = units.zip(c.units).flatMap { case (u, cu) =>
      (0 until cu.inputs).map(o =>
        u.name -> u.inPorts.zipWithIndex
          .find(x =>
            outerOf(cu, x._2, u.inPorts.size)
              .contains(o)
          )
          .get
          ._1
      )
    }
    val outputs = units.filterNot(u => c.links.exists(_.from == u.name)).map(u => u.name -> "out")
    AcceleratorSpec("", "case", inputs, outputs, Seq(AcceleratorSpec.GroupSpec("case", Seq.empty, units, links)))
  }
}
