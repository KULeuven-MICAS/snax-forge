package snax.forge.shell

import chisel3._
import chisel3.experimental.noPrefix
import chisel3.util._

/** A CSR request after `snax_csr_mux_demux`: the offset from the accelerator's first CSR, the data, write or read. */
class CsrReq extends Bundle {
  val addr  = UInt(32.W)
  val data  = UInt(32.W)
  val write = Bool()
}

class CsrRsp extends Bundle {
  val data = UInt(32.W)
}

/** `<tag>_csr`: the generated accelerator's own CSR manager over `accelerator.json`'s CSRs (CONTRACTS, "Accelerator RTL
  * spec"), the accelerator's interface, snax_cluster's `ReqRspManager` protocol as it is
  * (`hw/chisel/src/main/scala/snax/reqRspManager/ReqRspManager.scala` at 05615e4), for 32-bit accesses without strobes.
  * Each CSR has its width (`AcceleratorSpec.CsrSpec`); a read gives its bits, the upper ones 0.
  *
  *   - START is a strobe: no register, it reads 0. A write to a group's START with bit 0 set fires that group's
  *     `starts(g)`, a bare strobe to its control unit, ready when the group is idle; one with bit 0 clear is taken and
  *     does nothing.
  *   - Every other read-write CSR is a register of its width (JOBS and JOB_BEATS: job_width, a unit's scalar its
  *     dtype's bits, ROWS its bank's rows' bits), which takes a write's low bits when the request fires. Per group, its
  *     JOBS (a `JOBS_<SINK>` per chain with several), each JOB_BEATS, each ROWS, each CARRY, each SEED_JOBS and each
  *     HOLD_BEATS in unit order leave as wires (`settings(g)`) to its control unit, which reads them through the run
  *     with no copy, as a scalar's CSRs (those with a `pin`, after its unit's JOB_BEATS) drive `scalars`, one element
  *     per CSR in CSR order, to the datapath: the wrapper joins a 64-bit one's two (low word first) onto its pin.
  *   - While a group is busy, a write to any of its read-write CSRs (START with bit 0 set or clear, JOBS, each
  *     JOB_BEATS, each scalar) is held, `req.ready` low, until E + 1, E the cycle its run ends, so its settings stay
  *     constant through the run; a write to another group's CSRs and every read go through.
  *   - Per group, from its control unit's `busy` and `done` (the done pulse, high in the run's last cycle E):
  *     - STATUS {done, busy}: done is sticky, set by the done pulse, so it reads 1 from E + 1, and cleared by an
  *       accepted start, so it reads 0 from a + 1; a set wins over a clear in the same cycle (the empty run: STATUS
  *       reads 2 from a + 1).
  *     - BUSY_COUNTER, kept by the submodule `<tag>_peripherals` (`AccPeripherals`) from the accepted start and busy,
  *       read here: at c the busy cycles after a and before c, saturating at 2^w - 1 for its width w.
  *   - A read is answered in the cycle it fires, from the registers or the read-only CSRs in that cycle; when `rsp` is
  *     not ready the answer is kept (the widest CSR's bits) and `req.ready` stays low until it leaves.
  *   - A set whose groups share its movers has PORT_MUX_SEL after its last group's CSRs: a register of its width, reset
  *     0, read back as written, which a write sets at once (it belongs to no group, so no write to it is held: the
  *     program writes it only after the set's previous task), leaving as a wire (`portMuxSel`, one element per shared
  *     set in set order) to the set's `<tag>_<set>_port_mux`.
  *   - A port of several dtypes has its unit's `<PORT>_TYPE` (after the unit's other CSRs): a register of its width,
  *     held while its group is busy as every unit CSR, leaving as a wire (`types`, one element per such CSR in CSR
  *     order) to the port's retyper in the wrapper.
  *   - A drained output's parts this run (`drain_parts` at its `<PORT>_TYPE`, the first without one) leave with its
  *     group's settings, in unit order, to its control unit.
  *   - Writes get no response. A read past the last CSR answers 0 and a write to a read-only CSR or past the last is
  *     dropped (ReqRspManager asserts on both).
  */
class AccCsr(spec: AcceleratorSpec) extends Module {
  override def desiredName: String = s"${spec.tag}_csr"

  private val csrs   = spec.csrs
  private val groups = spec.groups

  val io = IO(new Bundle {
    val req        = Flipped(Decoupled(new CsrReq))
    val rsp        = Decoupled(new CsrRsp)
    val starts     = Vec(groups.size, Decoupled(UInt(0.W)))
    val settings   =
      Output(MixedVec(groups.map(g => AccCtrl.desc(spec, g).settings(spec.jobWidth))))
    val busy       = Input(Vec(groups.size, Bool()))
    val done       = Input(Vec(groups.size, Bool()))
    val scalars    = Output(MixedVec(AccCsr.scalars(spec).map(c => UInt(c.width.W))))
    val portMuxSel =
      if (spec.portMuxCsrs.isEmpty) None else Some(Output(MixedVec(spec.portMuxCsrs.map(c => UInt(c.width.W)))))
    val types = Option.when(AccCsr.types(spec).nonEmpty)(Output(MixedVec(AccCsr.types(spec).map(c => UInt(c.width.W)))))
  })

  private val reading = io.req.fire && !io.req.bits.write
  private val writing = io.req.fire && io.req.bits.write

  // The read-write CSRs but START, each a register of its width, named `<group>_[<unit>_]<csr>`
  private val regs: Map[Int, UInt] = (for {
    g      <- groups
    (u, c) <- g.units.flatMap(u => u.csrs.map(Some(u) -> _)) ++ g.jobs.map(None -> _)
  } yield {
    val name = (Seq(g.name) ++ u.map(_.name) :+ c.name.toLowerCase).mkString("_")
    val reg  = RegInit(0.U(c.width.W)).suggestName(name)
    when(writing && io.req.bits.addr === c.offset.U) {
      reg := io.req.bits.data(c.width - 1, 0)
    }
    c.offset -> reg
  }).toMap ++ spec.sets.flatMap(s => s.portMux.map(s.name -> _.csr)).map { case (set, c) =>
    // PORT_MUX_SEL, named `<set>_port_mux_sel`: no group's, so never held
    val reg = RegInit(0.U(c.width.W)).suggestName(s"${set}_port_mux_sel")
    when(writing && io.req.bits.addr === c.offset.U) {
      reg := io.req.bits.data(c.width - 1, 0)
    }
    c.offset -> reg
  }

  // NB (D168): a write to a busy group's CSRs is held until the group is idle; SNAX-GVSoC models the hold.
  // Per group: its settings out, a request that is its start and the start's handshake, a write held while it is
  // busy (its read-write CSRs are contiguous, START first)
  private val held     = groups.zipWithIndex.map { case (g, i) =>
    val rw    = g.window.filter(_.access == "rw").map(_.offset)
    require(rw == (rw.min to rw.max), s"group ${g.name}: read-write CSRs $rw not contiguous")
    val write = io.req.valid && io.req.bits.write
    val at    = g.csr("START").get.offset
    val hit   = write        && io.req.bits.addr === at.U && io.req.bits.data(0)
    val mine  = write        && io.req.bits.addr          >= rw.min.U && io.req.bits.addr <= rw.max.U
    io.settings(i).jobs := regs(g.jobs.head.offset)
    for {
      more   <- io.settings(i).more
      (c, k) <- g.jobs.tail.zipWithIndex
    } more(k) := regs(c.offset)
    for ((c, k) <- g.jobBeats.zipWithIndex) io.settings(i).beats(k) := regs(c.offset)
    for {
      rows      <- io.settings(i).rows
      (c, k)    <- g.rows.zipWithIndex
    } {
      require(c.width == rows(k).getWidth, s"group ${g.name}: ROWS ${c.width} bits, its bank's ${rows(k).getWidth}")
      rows(k) := regs(c.offset)
    }
    for {
      carry     <- io.settings(i).carry
      (c, k)    <- g.carry.zipWithIndex
    } carry(k) := regs(c.offset)
    for {
      seeds  <- io.settings(i).seedJobs
      (c, k) <- g.seedJobs.zipWithIndex
    } seeds(k) := regs(c.offset)
    for {
      hold   <- io.settings(i).hold
      (c, k) <- g.holds.zipWithIndex
    } hold(k) := regs(c.offset)
    // NB (D237): a drained output's parts at its task's type
    for {
      drain  <- io.settings(i).drain
      (u, k) <- g.units.filter(_.drainParts.nonEmpty).zipWithIndex
    } {
      val (brm, p) = u.ports.find(_._2.drainParts.nonEmpty).get
      val parts    = p.drainParts.map(_.U(drain(k).getWidth.W))
      drain(k) := u
        .typeCsr(brm)
        .fold(parts.head)(c => MuxLookup(regs(c.offset), parts.head)(parts.indices.map(t => t.U -> parts(t))))
    }
    io.starts(i).valid := writing && hit
    io.starts(i).bits := DontCare
    (mine             && io.busy(i)) || (hit && !io.starts(i).ready)
  }.reduce(_ || _)
  private val accepted = io.starts.map(_.fire)

  private val status      = noPrefix(groups.zipWithIndex.map { case (g, i) =>
    val done = RegInit(false.B).suggestName(s"${g.name}_done")
    when(io.done(i)) {
      done := true.B
    }.elsewhen(accepted(i)) {
      done := false.B
    }
    Cat(done, io.busy(i))
  })
  // BUSY_COUNTER, in the submodule `<tag>_peripherals`
  private val peripherals = Module(AccPeripherals(spec))
  peripherals.io.start := VecInit(accepted)
  peripherals.io.busy  := io.busy
  private val counter = peripherals.io.busyCounter

  // A read's answer, the widest CSR's bits, kept while rsp is not ready
  private val w          = spec.readWidth
  private val answerKept = RegNext(io.rsp.valid && !io.rsp.ready, false.B)
  private val answer     = RegNext(io.rsp.bits.data(w - 1, 0), 0.U(w.W))

  private val value = csrs.map { c =>
    val g = groups.indexWhere(_.window.contains(c))
    c.offset.U -> (c.name match {
      case "START" if c.access == "rw"        => 0.U(w.W)
      case "STATUS" if c.access == "ro"       => status(g).pad(w)
      case "BUSY_COUNTER" if c.access == "ro" => counter(g).pad(w)
      case _                                  => regs(c.offset).pad(w)
    })
  }
  private val read  = MuxLookup(io.req.bits.addr, 0.U(w.W))(value)

  when(reading) {
    io.rsp.valid     := true.B
    io.rsp.bits.data := read
  }.elsewhen(answerKept) {
    io.rsp.valid     := true.B
    io.rsp.bits.data := answer
  }.otherwise {
    io.rsp.valid     := false.B
    io.rsp.bits.data := 0.U
  }

  io.req.ready := !answerKept && !held

  for ((c, i) <- AccCsr.scalars(spec).zipWithIndex) io.scalars(i) := regs(c.offset)
  for {
    sel       <- io.portMuxSel
    (c, i)    <- spec.portMuxCsrs.zipWithIndex
  } sel(i) := regs(c.offset)
  for {
    types  <- io.types
    (c, i) <- AccCsr.types(spec).zipWithIndex
  } types(i) := regs(c.offset)
}

object AccCsr {

  /** The scalars' CSRs (those with a `pin`), in CSR order: `io.scalars`' elements. */
  def scalars(spec: AcceleratorSpec): Seq[AcceleratorSpec.CsrSpec] = spec.csrs.filter(_.pin.nonEmpty)

  /** The typed ports' `<PORT>_TYPE` CSRs, in CSR order: `io.types`' elements. */
  def types(spec: AcceleratorSpec): Seq[AcceleratorSpec.CsrSpec] =
    spec.units.flatMap(u => u.ports.flatMap(p => u.typeCsr(p._1))).sortBy(_.offset)
}
