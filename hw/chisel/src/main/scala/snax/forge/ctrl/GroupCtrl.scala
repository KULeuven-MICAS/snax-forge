package snax.forge.ctrl

import chisel3._
import chisel3.util._

/** A group's settings as `<tag>_csr` keeps them, wires to its control unit: JOBS (with `chains` chains, the first
  * chain's, `more` the others' in the order of their sinks), then each of its `open` units' JOB_BEATS in unit order,
  * each `bits` wide (the CSRs' job_width); each bank's ROWS (`banks` their rows R, ROWS as wide as R's bits), each
  * carried seed's CARRY (`carried` of them, `bits` wide), each held seed's SEED_JOBS (`seeds` of them, `bits` wide) and
  * each HOLD_BEATS of a unit holding without a bank (`holds` of them, `bits` wide), in unit order; each drained
  * output's parts this run (`drains` their most, each as wide as its most's bits), from its `<PORT>_TYPE` in the csr;
  * constant through a run, since the csr holds their writes while the group is busy.
  */
class GroupSettings(
  val open:   Int,
  bits:       Int      = 32,
  val chains: Int      = 1,
  banks:      Seq[Int] = Nil,
  carried:    Int      = 0,
  holds:      Int      = 0,
  seeds:      Int      = 0,
  drains:     Seq[Int] = Nil
) extends Bundle {
  val jobs     = UInt(bits.W)
  val more     = Option.when(chains > 1)(Vec(chains - 1, UInt(bits.W)))
  val beats    = Vec(open, UInt(bits.W))
  val rows     = Option.when(banks.nonEmpty)(MixedVec(banks.map(r => UInt(log2Ceil(r + 1).W))))
  val carry    = Option.when(carried > 0)(Vec(carried, UInt(bits.W)))
  val seedJobs = Option.when(seeds > 0)(Vec(seeds, UInt(bits.W)))
  val hold     = Option.when(holds > 0)(Vec(holds, UInt(bits.W)))
  val drain    = Option.when(drains.nonEmpty)(MixedVec(drains.map(p => UInt(log2Ceil(p + 1).W))))

  /** Every JOBS, the first chain's first. */
  def allJobs: Seq[UInt] = jobs +: more.toSeq.flatten
}

/** A group control unit's ports (`GroupCtrl`): its start, a bare strobe, and its settings, the csr's wires; busy, its
  * done pulse and pin; its outer handshakes (with several chains, `out` and `last` the first sink's, `rest` and `lasts`
  * the others'); each unit's and buffer's enables, and each fork link's and halo's; the cycle's class.
  */
class GroupCtrlIO(desc: GroupDesc, jobWidth: Int = 32) extends Bundle {
  private val outs = desc.outputs.size
  val start        = Flipped(Decoupled(UInt(0.W)))
  val settings     = Input(desc.settings(jobWidth))
  val in           = Vec(desc.units.map(_.inputs).sum, new Handshake)
  val out          = Flipped(new Handshake)
  val rest         = Option.when(outs > 1)(Flipped(Vec(outs - 1, new Handshake)))
  val units        = MixedVec(desc.units.indices.map(desc.enables))
  val links        = MixedVec(desc.buffers.map(i => new LinkEnables(desc.links(i).depth)))
  val forkLinks    = Option.when(desc.forkLinks.nonEmpty)(MixedVec(desc.forkLinks.map(f => new LinkEnables(f.depth))))
  val halos        = Option.when(desc.halos.nonEmpty)(Vec(desc.halos.size, new HaloEnables))
  val busy         = Output(Bool())
  val pulse        = Output(Bool())
  val done         = Output(Bool())
  val last         = Output(Bool())
  val lasts        = Option.when(outs > 1)(Output(Vec(outs - 1, Bool())))
  val cls          = Output(UInt(2.W))

  /** Output o's handshake and `last`, o the place of its sink in `desc.outputs`. */
  def output(o: Int): Handshake = if (o == 0) out else rest.get(o - 1)
  def lastOf(o: Int): Bool      = if (o == 0) last else lasts.get(o - 1)
}

/** One group's control unit (the Control of CONTRACTS, "Accelerator RTL spec"), `<tag>_<group>_ctrl`, generated from
  * the group's description (`GroupDesc`): its start and its busy and done around its control model, `GroupRule`
  * (snax-gvsoc's SnaxGroupRule). STATUS and BUSY_COUNTER are the interface's, `<tag>_csr`'s, from `busy` and `pulse`.
  *
  *   - `start` is START written with bit 0 set, a bare strobe from `<tag>_csr`. It is ready when the group is idle (the
  *     csr holds a START while busy, the CSR request not ready, until E + 1); it is accepted in the cycle it fires, a.
  *   - `settings`: JOBS and each JOB_BEATS in unit order (each bank's ROWS, each carried seed's CARRY and each held
  *     seed's SEED_JOBS too), the csr's CSRs as wires, read live through the run with no copy: the csr holds their
  *     writes while the group is busy, so they stay constant from a to E. A unit with `params.T` has that fixed T.
  *   - Any JOBS 0 or any JOB_BEATS 0 is the empty run, tested on the wires in a: it ends in a (E = a) without starting
  *     the model, so busy never rises.
  *   - `busy`: from a + 1 to E (STATUS bit 0).
  *   - `pulse`, the done pulse: high in E (the sink's last push, or a for the empty run), for `<tag>_csr`'s sticky done
  *     bit and BUSY_COUNTER.
  *   - Pins: `busy` and `done`, the done pulse registered: high in E + 1 (a + 1 for an empty run).
  *   - `last`: the outer output's next push is the run's last result, from the counters only (`GroupRule`), for the
  *     packer of a packed outer output.
  *
  * Its ports: `in`, every unit's outer inputs' handshakes, unit by unit in port order (a forked input's once per unit,
  * their readies equal); `out`, the outer output, its owner's (`GroupDesc.output`), and with several chains `rest`, the
  * other sinks' in unit order; `units`, each unit's enables to its datapath; `links`, each buffer's, in link order (a
  * wire has none), and `forkLinks` each fork link's; `cls`, the cycle's class, as the run line counts it (busy 0,
  * stall_in 1, stall_out 2, flush 3). Test ports, which the shell leaves unread: each unit's `give` and `adv`, each
  * buffer's `occupancy`, and `cls`; the specs compare them with snax-gvsoc's cases and `GroupModel` every cycle.
  *
  * @param desc
  *   the group: its units and links (`shell.AcceleratorSpec`'s group, `AccCtrl.desc`)
  * @param tag
  *   the platform's accelerator slot, in the module's name
  * @param jobWidth
  *   the bits of JOBS and each JOB_BEATS (accelerator.json's)
  */
class GroupCtrl(val desc: GroupDesc, tag: String, jobWidth: Int = 32) extends Module {

  override def desiredName: String = s"${tag}_${desc.name}_ctrl"

  val io = IO(new GroupCtrlIO(desc, jobWidth))

  private val rule = new GroupRule(desc, jobWidth)

  // The outer inputs, flat in unit order, onto each unit's
  private val flat: Seq[Handshake] = desc.units.indices.flatMap(k => rule.io.in(k).toSeq)
  for ((r, p) <- flat.zip(io.in)) {
    r.valid := p.valid
    p.ready := r.ready
  }
  rule.io.out.ready := io.out.ready
  io.out.valid := rule.io.out.valid
  for {
    r <- rule.io.rest
    p <- io.rest
  } {
    r.zip(p).foreach { case (a, b) => a.ready := b.ready; b.valid := a.valid }
  }
  for {
    r <- rule.io.lasts
    p <- io.lasts
  } p      := r
  io.units := rule.io.units
  io.links := rule.io.links
  for {
    r <- rule.io.forkLinks
    p <- io.forkLinks
  } p := r
  for {
    r <- rule.io.halos
    p <- io.halos
  } p     := r
  io.cls  := rule.io.cls
  io.last := rule.io.last

  private val busy     = rule.io.busy
  private val accepted = io.start.fire
  private val empty    =
    io.settings.allJobs.map(_ === 0.U).reduce(_ || _) || io.settings.beats.map(_ === 0.U).foldLeft(false.B)(_ || _)

  io.start.ready   := !busy
  rule.io.config   := accepted && !empty
  rule.io.settings := io.settings

  private val pulse = rule.io.done || (accepted && empty)

  io.busy  := busy
  io.pulse := pulse
  io.done  := RegNext(pulse, false.B)
}
