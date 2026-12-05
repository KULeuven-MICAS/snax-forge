package snax.forge.ctrl

import chisel3._
import chisel3.util.{MixedVec, RegEnable}

import snax.forge.IntType
import snax.forge.shell.{AccDatapath, AcceleratorSpec}
import snax.forge.stream.FifoSlicer

/** A copied group as `shell.ShellWrapper` wires one, without its CSRs and streamers: `GroupCtrl` on `desc` and
  * `<tag>_datapath` (`AccDatapath`, each copied unit a `Copies` module) on `spec`, one group. Outer input k's data is
  * `data.in(k)`, the beat its reader gives (a sliced one's words, one a channel, through one `FifoSlicer` per channel,
  * all popping and taking together, as the wrapper's `_slicer_<ch>`); a held input keeps the whole beat its control
  * unit takes. `io` is `GroupCtrl`'s, a sliced input's valid and ready its reader's; `data.out(o)` is output o's beat
  * (its sink's port).
  */
class CopiedGroup(spec: AcceleratorSpec, desc: GroupDesc) extends Module {
  private val ctrl = Module(new GroupCtrl(desc, "case"))
  private val dp   = Module(new AccDatapath(spec))
  private val g    = spec.groups.head

  /** A port's data width, as the wrapper's: its beat's elements, or a sliced one's channels of 64 bits. */
  private def width(u: AcceleratorSpec.UnitSpec, p: AcceleratorSpec.PortSpec): Int = {
    val w = IntType(p.dtype).width
    if (p.dIn > 1) p.elements(u.copies) * w * p.dIn else math.max(64, p.elements(u.copies) * w)
  }

  val io   = IO(new GroupCtrlIO(desc))
  val data = IO(new Bundle {
    val in  = Input(MixedVec(spec.inputs.map { case (u, b) => UInt(width(spec.unit(u), spec.unit(u).port(b)).W) }))
    val out = Output(MixedVec(spec.outputs.map { case (u, b) => UInt(width(spec.unit(u), spec.unit(u).port(b)).W) }))
  })

  io <> ctrl.io
  var at = 0
  for ((u, k)  <- g.units.zipWithIndex) {
    val d = dp.io.units(spec.units.indexOf(u))
    val e = ctrl.io.units(k)
    def feed(brm: String, x: UInt, take: Bool): Unit = {
      val p    = u.port(brm)
      val beat = if (p.hold) Mux(take, x, RegEnable(x, 0.U(x.getWidth.W), take)) else x // a held beat, whole
      d(brm) := beat.asTypeOf(d(brm))
    }
    for ((j, brm) <- spec.ins(u.name)) {
      val p = u.port(brm)
      if (p.dIn == 1) feed(brm, data.in(j), ctrl.io.in(at).ready)
      else { // a slicer a channel, a slice of 64 / (width · d_in) elements each
        val w       = IntType(p.dtype).width
        val per     = 64 / (w * p.dIn)
        val n       = p.elements(u.copies) / per
        val slicers = Seq.fill(n)(Module(new FifoSlicer(1, p.dtype, per)))
        val words   = data.in(j).asTypeOf(Vec(n, UInt(64.W)))
        for ((s, ch) <- slicers.zipWithIndex) {
          s.io.in.bits   := VecInit(Seq(words(ch)))
          s.io.in.valid  := io.in(at).valid
          s.io.out.ready := ctrl.io.in(at).ready
          s.io.enable    := ctrl.io.busy
          s.io.clear     := ctrl.io.start.fire
        }
        io.in(at).ready := slicers.head.io.in.ready
        ctrl.io.in(at).valid := slicers.head.io.out.valid
        feed(brm, VecInit(slicers.map(_.io.out.bits.asUInt)).asUInt, ctrl.io.in(at).ready)
      }
      at += 1
    }
    for (l <- g.links if l.to._1 == u.name && u.port(l.to._2).hold)
      feed(l.to._2, dp.io.held.get(dp.heldOf(l.name)).asUInt, e.take.get)
    for ((j, brm)    <- spec.outs(u.name)) data.out(j) := d(brm).asUInt
    for ((name, pin) <- d.elements if !u.ports.exists(_._1 == name))
      pin := (name match {
        case "fire" | "en" => e.fire
        case "adv"         => e.adv
        case "first"       => e.first
        case "read"        => e.read
        case "lane"        => e.lane
        case "row"         => e.row.get
        case "drain"       => e.drain.get
        case other         => throw new IllegalArgumentException(s"${u.datapath}: unknown pin $other")
      })
  }
  for ((l, en) <- g.links.filter(_.depth > 0).zip(ctrl.io.links)) {
    val b = dp.io.buffers(dp.buffered(l.name))
    for ((name, pin) <- b.elements)
      pin := (name match {
        case "load"  => en.load
        case "wslot" => en.wslot
        case "rslot" => en.rslot
      })
  }
}

object CopiedGroup {

  /** A unit of a copy case: its datapath's BRM ports are its catalogue ports' names, in its catalogue's order. */
  def portNames(datapath: String): (Seq[String], String) =
    datapath match {
      case "SimdLanes"      => (Seq("a", "b", "c"), "out")
      case "TreeAccumulate" => (Seq("in", "seed"), "out")
      case "Mac"            => (Seq("a", "b", "seed"), "out")
      case other            => throw new IllegalArgumentException(s"$other: no copy case")
    }
}
