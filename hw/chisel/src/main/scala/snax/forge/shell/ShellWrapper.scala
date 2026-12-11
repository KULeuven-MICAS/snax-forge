package snax.forge.shell

import scala.collection.immutable.SeqMap

import chisel3._
import chisel3.util.{Fill, RegEnable}

import snax.forge.stream.{FifoPacker, FifoSlicer}

/** The wrapper's ports but the clock and reset, named as `snax_acc_wrapper.sv.tpl` connects `<tag>_shell_wrapper` with
  * `snax_disable_csr_manager`: the CSR request and response after `snax_csr_mux_demux`, then per input port k
  * `stream2acc_<k>_{data_i,valid_i,ready_o}` and per output port `acc2stream_<k>_{data_o,valid_o,ready_i}`; then per
  * group `<group>_busy_o` and `<group>_done_o`, which snax_cluster leaves unconnected.
  *
  * @param readers
  *   the input ports' data widths, in order
  * @param writers
  *   the output ports' data widths, in order
  * @param groups
  *   the groups' names, in order
  */
class ShellPorts(val readers: Seq[Int], val writers: Seq[Int], val groups: Seq[String]) extends Record {
  val elements: SeqMap[String, Data] = SeqMap[String, Data](
    "csr_req_addr_i"  -> Input(UInt(32.W)),
    "csr_req_data_i"  -> Input(UInt(32.W)),
    "csr_req_write_i" -> Input(Bool()),
    "csr_req_valid_i" -> Input(Bool()),
    "csr_req_ready_o" -> Output(Bool()),
    "csr_rsp_data_o"  -> Output(UInt(32.W)),
    "csr_rsp_valid_o" -> Output(Bool()),
    "csr_rsp_ready_i" -> Input(Bool())
  ) ++ readers.zipWithIndex.flatMap { case (w, k) =>
    Seq(
      s"stream2acc_${k}_data_i"  -> Input(UInt(w.W)),
      s"stream2acc_${k}_valid_i" -> Input(Bool()),
      s"stream2acc_${k}_ready_o" -> Output(Bool())
    )
  } ++ writers.zipWithIndex.flatMap { case (w, k) =>
    Seq(
      s"acc2stream_${k}_data_o"  -> Output(UInt(w.W)),
      s"acc2stream_${k}_valid_o" -> Output(Bool()),
      s"acc2stream_${k}_ready_i" -> Input(Bool())
    )
  } ++ groups.flatMap(g => Seq(s"${g}_busy_o" -> Output(Bool()), s"${g}_done_o" -> Output(Bool())))

  def apply(name: String): Data = elements(name)
  def bool(name:  String): Bool = elements(name).asInstanceOf[Bool]
  def uint(name:  String): UInt = elements(name).asInstanceOf[UInt]
}

/** `<tag>_shell_wrapper`: one generated accelerator as snax_cluster instantiates it (CONTRACTS, "Accelerator RTL
  * spec"), from `accelerator.json`.
  *
  * Three modules inside: `<tag>_csr` (`AccCsr`, the CSR manager over the file's CSRs), `<tag>_ctrl` (`AccCtrl`, a
  * control unit per group) and `<tag>_datapath` (`AccDatapath`, the units' datapaths and the links' buffers). Only the
  * outer ports reach the wrapper (a link stays inside the datapath): each, `stream2acc_<k>` for the k-th entry of the
  * file's `inputs` and `acc2stream_<k>` for its `outputs`, is split, its data to its unit's datapath, its valid and
  * ready to its group's control unit. The control unit's enables go to the datapaths' pins (`en`, a plain Mac's output
  * register, is the unit's firing) and the buffers'; a scalar's pin (`k1`) takes its CSRs from `<tag>_csr` (K1, or
  * K1_HI over K1_LO at 64 bits), so the datapath sees what the program last wrote. A port's data is its lanes side by
  * side, lane i at bits `[w(i+1)-1 : wi]` for the port's w-bit dtype (num_slc = 64 / w lanes a word), at least one
  * 64-bit word (a fold's one-lane output); the streamer's packing, checked on snax_cluster's RTL.
  *
  * A set whose groups share its movers shows its movers at the wrapper in place of its groups' ports, readers then
  * writers in the file's order, each `num_channel * 64` bits (the streamer template's ports for the set's hjson), and
  * holds `<tag>_<set>_port_mux` (`PortMux`) between them and the groups' ports, its select PORT_MUX_SEL from
  * `<tag>_csr`; the groups and their control units are as in an unshared set.
  *
  * A packed outer output (`d_out` > 1 in its port) has a `FifoPacker(lanes, dtype, 1)`, `<unit>_<port>_packer`, between
  * its datapath's port and its writer, on the group's side of a shared set's mux: the group's outer handshake is the
  * packer's input, the writer's data and valid its output, its slice pointer cleared when the group's start is
  * accepted, `last` the group's `last` (its next push is the run's last result, from the counters). A filling push
  * needs no room at the writer; the port is one 64-bit word.
  *
  * A sliced outer input (`d_in` > 1 in its port) has a `FifoSlicer(1, dtype, lanes)`, `<unit>_<port>_slicer`, between
  * its reader and its datapath's port, on the group's side of a shared set's mux: the reader's data and valid are its
  * input, its pops the group's outer handshake and the datapath's data. It takes a word only while the group is busy
  * and drops what it holds when the group's start is accepted; the port is one 64-bit word.
  *
  * A broadcast input (`broadcast` in its port) is one lane a beat from its reader, or from its slicer, a `FifoSlicer(1,
  * dtype, 1)` whose r is its `d_in`: `<unit>_<port>_bcast` gives that lane to every lane of the unit's input, wires
  * only. Its port is that lane, at least one 64-bit word.
  *
  * A forked input, one reader for the heads of several chains of a group, is one `stream2acc_<k>`, its reader's: its
  * data (or its slicer's, one for the fork, named after the reader's port) goes to each unit's port and its valid to
  * each unit's handshake, and its ready is the AND of their readies, so a beat is taken only when every unit fires.
  * Each chain's sink has its own outer output, and each its packer when packed.
  *
  * A held input (`hold`), a banked unit's broadcast input read once a row, or a unit's without a bank read once every
  * HOLD_BEATS firings: its lane is kept in `<unit>_<port>_hold`, a register of the element's width loaded when the
  * control takes its beat (a row's first firing, or a firing at the unit's `hold_count` 0), and the datapath sees the
  * live lane on that firing and the held one on the others. A held link's is the same, its lane its buffer's one-lane
  * beat (`<tag>_datapath`'s `held`), taken on the control unit's `take`.
  *
  * A fork link (`fork_links`) gives a forked input's beat to its port through a `LinkBuffer` in `<tag>_datapath`, its
  * pins from the group's control unit; the port is not among the fork's at the wrapper, so the fork's ready is its
  * other units' and its control unit holds it while the buffer is full. A carried seed (`carry`) reaches the datapath
  * ANDed with its control unit's `<unit>_use_seed`, so 0 on the unit's first CARRY jobs; its reader runs every job.
  *
  * A held seed (`seed_parts` P) is kept in `<unit>_seed_reg`, P registers of a part each (its beat's 64-bit words / P,
  * its port that wide; a copied unit's beat across its copies), part p the beat's bits `[p b, (p + 1) b)` for a part of
  * b bits: its control unit's `pop` loads part `part` from the reader, and the datapath's seed is the whole register,
  * which every job's first firing takes. Loaded ahead (`seed_ahead`), the pops load `<unit>_seed_next`, the next load's
  * register, and the control unit's `swap` copies it into `<unit>_seed_reg`, the datapath's seed in that cycle being
  * the next register's.
  *
  * A drained output (`drain_parts`, P_t a type) is kept in `<unit>_<port>_drain_reg`, the widest type's beat (after a
  * typed port's retyper), loaded on its unit's push; its writer is a part wide, the beat's 64-bit words / P_0, and
  * takes part `dpart`, the beat's bits `[p b, (p + 1) b)`, while the control unit's `send` (its valid: a part in the
  * register).
  *
  * A halo (`halos`) takes its first tap's beat from its reader (or slicer) as an outer input, its ready the halo's pop
  * from the control unit, so a slicer pops on the fill's and the steady loads, never in the flush; the datapath cuts
  * the beat into the taps (`<tag>_datapath`), its `load` and `zero` from the control unit.
  *
  * A copied unit takes and gives the whole beat its ports' beat maps route (`<tag>_datapath`'s `Copies`): its port is
  * the beat's elements, at least one 64-bit word; a sliced or packed one a channel a slice of 64 / (width · d)
  * elements, one `FifoSlicer` or `FifoPacker` per channel (`<unit>_<port>_slicer_<ch>`, `_packer_<ch>`), all popping or
  * pushing together; a broadcast is its beat map's (no `_bcast` wires), and a held input keeps the whole beat.
  *
  * A port of several dtypes (`dtypes`) has a retyper between its reader or writer and its datapath's port, wires only
  * named `<unit>_<port>_retype`, under its `<PORT>_TYPE` t from `<tag>_csr`. The unit works on the widest type's beat;
  * at t = 0 the beat passes as it is. On an input at t > 0, the unit's element at `pos_0(c, l)` is the stream's element
  * `pos_t(c, l)`, sign- or zero-extended, every other element 0; on an output at t > 0, the writer's element `pos_t(c,
  * l)` is the low bits of the unit's element at `pos_0(c, l)`, every other bit 0. `pos_i` is the port's beat map at
  * type i (`beats`), lane l of copy c, or lane l alone on a unit without copies; element e of a type of w bits is the
  * beat's bits `[e w, (e + 1) w)`.
  *
  * Clock `clk_i`, reset `rst_ni` active low and asynchronous, as snax_cluster's (`RequireAsyncReset` in ReqRspManager).
  */
class ShellWrapper(spec: AcceleratorSpec) extends RawModule {
  override def desiredName: String = s"${spec.tag}_shell_wrapper"

  val clk_i  = IO(Input(Clock()))
  val rst_ni = IO(Input(Bool()))

  /** A port's data width: its stream's lanes (one for a broadcast) at its dtype's width, at least one 64-bit word, a
    * held seed's or a drained output's a part of them; a copied unit's its beat's elements, or its channels' words when
    * sliced or packed.
    */
  private def width(unit: String, brm: String): Int = {
    val u = spec.unit(unit)
    val p = u.port(brm)
    if (u.copies.nonEmpty && (p.dIn > 1 || p.dOut > 1)) channels(u, p) * 64
    else beatBits(u, p) / (p.seedParts max p.drainParts.headOption.getOrElse(1) max 1)
  }

  /** A port's whole beat: its stream's lanes, or a copied unit's beat's elements, at its dtype's width, at least one
    * 64-bit word.
    */
  private def beatBits(u: AcceleratorSpec.UnitSpec, p: AcceleratorSpec.PortSpec): Int =
    math.max(64, (if (u.copies.isEmpty) p.streamLanes else p.elements(u.copies)) * snax.forge.IntType(p.dtype).width)

  /** A copied unit's sliced or packed port: a slice of 64 / (width · d) elements a channel. */
  private def slice(p: AcceleratorSpec.PortSpec): Int = 64 / (snax.forge.IntType(p.dtype).width * (p.dIn max p.dOut))
  private def channels(u: AcceleratorSpec.UnitSpec, p: AcceleratorSpec.PortSpec): Int = {
    val n = p.elements(u.copies)
    require(n % slice(p) == 0, s"${u.name}: a beat of $n elements is not whole slices of ${slice(p)}")
    n / slice(p)
  }

  /** The sets, or one holding every port and group for a spec read without them. */
  private val sets =
    if (spec.sets.nonEmpty) spec.sets
    else Seq(AcceleratorSpec.SetSpec("", spec.inputs, spec.outputs, spec.groups.map(_.name)))

  /** The wrapper's readers (writers) in order, set after set: an unshared set's outer ports `Right((unit, port))`, a
    * shared set's movers `Left((set, mover))`.
    */
  private type Outer = Either[(AcceleratorSpec.SetSpec, AcceleratorSpec.MoverSpec), (String, String)]

  private def outer(s: AcceleratorSpec.SetSpec, movers: Seq[AcceleratorSpec.MoverSpec], ports: Seq[(String, String)]) =
    if (s.shared) movers.map(m => Left(s -> m): Outer) else ports.map(p => Right(p): Outer)

  private val readers: Seq[Outer] = sets.flatMap(s => outer(s, s.readers, s.inputs))
  private val writers: Seq[Outer] = sets.flatMap(s => outer(s, s.writers, s.outputs))

  private def widthOf(e: Outer): Int = e.fold(_._2.width, { case (u, p) => width(u, p) })

  /** The name of the group that holds `unit`. */
  private def groupOf(unit: String): String = spec.groups.find(_.units.exists(_.name == unit)).get.name

  val io = FlatIO(new ShellPorts(readers.map(widthOf), writers.map(widthOf), spec.groups.map(_.name)))

  /** A scalar pin's value: its unit's CSRs for it from `<tag>_csr`, the high word over the low (one at 32 bits or
    * fewer).
    */
  private def scalar(csr: AccCsr, u: AcceleratorSpec.UnitSpec, pin: String): UInt = {
    val all  = AccCsr.scalars(spec)
    val mine = u.pinned(pin).map(c => csr.io.scalars(all.indexOf(c)))
    require(mine.nonEmpty, s"${u.name}: pin $pin has no CSR")
    chisel3.util.Cat(mine.reverse)
  }

  withClockAndReset(clk_i, (!rst_ni).asAsyncReset) {
    val csr  = Module(new AccCsr(spec))
    val ctrl = Module(new AccCtrl(spec))
    val dp   = Module(new AccDatapath(spec))

    csr.io.req.bits.addr  := io.uint("csr_req_addr_i")
    csr.io.req.bits.data  := io.uint("csr_req_data_i")
    csr.io.req.bits.write := io.bool("csr_req_write_i")
    csr.io.req.valid      := io.bool("csr_req_valid_i")
    io("csr_req_ready_o") := csr.io.req.ready
    io("csr_rsp_data_o")  := csr.io.rsp.bits.data
    io("csr_rsp_valid_o") := csr.io.rsp.valid
    csr.io.rsp.ready      := io.bool("csr_rsp_ready_i")

    // Each shared set's mux: its movers on the wrapper's ports, its select from the csr
    val muxes = sets
      .filter(_.shared)
      .zipWithIndex
      .map { case (set, i) =>
        val m = Module(new PortMux(spec.tag, set)).suggestName(s"${set.name}_port_mux")
        m.io("sel_i") := csr.io.portMuxSel.get(i)
        for (mv <- set.movers) {
          val e: Outer = Left(set -> mv)
          if (mv.reader) {
            val k = readers.indexOf(e)
            m.io(s"${mv.name}_data_i")     := io.uint(s"stream2acc_${k}_data_i")
            m.io(s"${mv.name}_valid_i")    := io.bool(s"stream2acc_${k}_valid_i")
            io(s"stream2acc_${k}_ready_o") := m.io.bool(s"${mv.name}_ready_o")
          } else {
            val k = writers.indexOf(e)
            io(s"acc2stream_${k}_data_o")  := m.io.uint(s"${mv.name}_data_o")
            io(s"acc2stream_${k}_valid_o") := m.io.bool(s"${mv.name}_valid_o")
            m.io(s"${mv.name}_ready_i")    := io.bool(s"acc2stream_${k}_ready_i")
          }
          for (u <- mv.users)
            require(
              u.numChannel * 64 == width(u.port._1, u.port._2),
              s"${set.name}: ${u.port} of ${u.numChannel} channels, its port ${width(u.port._1, u.port._2)} bits"
            )
        }
        set.name -> m
      }
      .toMap

    /** An outer input's data, valid and ready, by its index among the file's inputs: the wrapper's port, or its mux's.
      */
    def inPort(j: Int): (UInt, Bool, Bool) = {
      val (u, p) = spec.inputs(j)
      spec.sharedSet(groupOf(u)) match {
        case Some(set) =>
          val m = muxes(set.name).io
          (m.uint(s"${u}_${p}_data_o"), m.bool(s"${u}_${p}_valid_o"), m.bool(s"${u}_${p}_ready_i"))
        case None      =>
          val k = readers.indexOf(Right(u -> p): Outer)
          (io.uint(s"stream2acc_${k}_data_i"), io.bool(s"stream2acc_${k}_valid_i"), io.bool(s"stream2acc_${k}_ready_o"))
      }
    }

    /** An outer output's data, valid and ready, by its index among the file's outputs. */
    def outPort(j: Int): (UInt, Bool, Bool) = {
      val (u, p) = spec.outputs(j)
      spec.sharedSet(groupOf(u)) match {
        case Some(set) =>
          val m = muxes(set.name).io
          (m.uint(s"${u}_${p}_data_i"), m.bool(s"${u}_${p}_valid_i"), m.bool(s"${u}_${p}_ready_o"))
        case None      =>
          val k = writers.indexOf(Right(u -> p): Outer)
          (io.uint(s"acc2stream_${k}_data_o"), io.bool(s"acc2stream_${k}_valid_o"), io.bool(s"acc2stream_${k}_ready_i"))
      }
    }

    /** A typed port's type t, its `<PORT>_TYPE` from the csr. */
    def typeOf(u: AcceleratorSpec.UnitSpec, brm: String): UInt =
      csr.io.types.get(AccCsr.types(spec).indexOf(u.typeCsr(brm).get))

    for ((g, i) <- spec.groups.zipWithIndex) {
      val c = ctrl.io.groups(i)
      c.start <> csr.io.starts(i)
      c.settings              := csr.io.settings(i)
      csr.io.busy(i)          := c.busy
      csr.io.done(i)          := c.pulse
      io(s"${g.name}_busy_o") := c.busy
      io(s"${g.name}_done_o") := c.done

      // The outer ports, unit by unit in the streamer's order: data to the unit's datapath, handshake to the group's
      // control unit (its inputs flat in unit order, its outputs its sinks'). A forked input's reader (and
      // slicer) once, its data and valid to each of its units, its ready the AND of theirs, set after the last unit
      val desc   = AccCtrl.desc(spec, g)
      var at     = 0
      val forks  = spec.forks.map(f => spec.inputs.indexOf(f.head)).toSet
      val shared = scala.collection.mutable.LinkedHashMap.empty[Int, (Data, Bool, Bool, Seq[Bool])]
      for ((u, k) <- g.units.zipWithIndex) {
        val d = dp.io.units(spec.units.indexOf(u))
        val e = c.units(k)
        // The stream's lanes into the unit's port brm: a held lane (taken when `take`) or a carried seed first
        // (below), then as they are, or a broadcast's one lane to every lane
        def feed(brm: String, x: Data, take: => Bool):                                         Unit               = {
          val p = u.port(brm)
          if (p.hold) { // NB (D190): the lane taken on a row's first firing, kept for the row's others
            val w    = snax.forge.IntType(p.dtype).width
            val t    = take
            val lane = if (u.copies.isEmpty) x.asUInt(w - 1, 0) else x.asUInt // a copied unit's whole beat
            val bits = lane.getWidth
            into(brm, Mux(t, lane, RegEnable(lane, 0.U(bits.W), t).suggestName(s"${u.name}_${brm}_hold")))
          } else if (p.carry) // NB (D192): 0 in the seed's place until the unit's CARRY-th job
            into(brm, (x.asUInt & Fill(x.getWidth, e.useSeed.get)).asTypeOf(x))
          else if (p.seedParts > 0) { // NB (D226): a part a pop into the register, the datapath's seed its whole
            val b = width(u.name, brm)
            into(
              brm,
              if (p.seedAhead) // NB (D236): the pops into the next load's register, its swap into the seed's
                ShellWrapper.seedAhead(
                  s"${u.name}_${brm}",
                  p.seedParts,
                  b,
                  x.asUInt,
                  e.pop.get,
                  e.part.get,
                  e.swap.get
                )
              else ShellWrapper.seedRegister(s"${u.name}_${brm}_reg", p.seedParts, b, x.asUInt, e.pop.get, e.part.get)
            )
          } else into(brm, x)
        }
        def into(brm: String, x: Data):                                                        Unit               = {
          val p = u.port(brm)
          if (!p.broadcast || u.copies.nonEmpty) d(brm) := x.asTypeOf(d(brm)) // a copied one: its beat map's
          else { // NB (D186): wires only, lane 0 of the stream (its one lane) on all the unit's lanes
            val bcast = Wire(chiselTypeOf(d(brm))).suggestName(s"${u.name}_${brm}_bcast")
            val lanes = bcast match {
              case v: Vec[_] => v
              case other => throw new IllegalArgumentException(s"${u.name}.$brm: a broadcast into $other")
            }
            val w     = snax.forge.IntType(p.dtype).width
            for (l <- 0 until p.lanes) lanes(l) := x.asUInt(w - 1, 0).asTypeOf(lanes(l))
            d(brm) := dontTouch(bcast) // kept by name in the SV, as the slicer and packer are
          }
        }
        // NB (D217): a copied unit's sliced input, a slicer per channel, all taking and popping together; its pops'
        // slices side by side, channel 0 lowest; `ready`, every slicer's out.ready, set by the caller
        def channelSlicers(brm: String, data: UInt, valid: Bool, readyIn: Bool, name: String): (UInt, Bool, Bool) = {
          val p       = u.port(brm)
          val n       = channels(u, p)
          val slicers = Seq.tabulate(n) { ch =>
            Module(new FifoSlicer(1, p.dtype, slice(p))).suggestName(s"${name}_slicer_$ch")
          }
          require(slicers.head.r == p.dIn, s"${u.name}.$brm: d_in ${p.dIn}, its slicers' r ${slicers.head.r}")
          val words   = data.asTypeOf(Vec(n, UInt(64.W)))
          val ready   = Wire(Bool())
          for ((x, ch) <- slicers.zipWithIndex) {
            x.io.in.bits   := VecInit(Seq(words(ch)))
            x.io.in.valid  := valid
            x.io.out.ready := ready
            x.io.enable    := c.busy
            x.io.clear     := c.start.fire
          }
          readyIn := slicers.head.io.in.ready
          (VecInit(slicers.map(_.io.out.bits.asUInt)).asUInt, slicers.head.io.out.valid, ready)
        }
        for ((j, brm) <- spec.ins(u.name)) {
          val p = u.port(brm)
          require(!p.hold || (p.broadcast && !forks(j)), s"${u.name}.$brm: a held input is a broadcast one, not forked")
          def feedIn(x: Data): Unit = feed(brm, x, c.in(at).ready)
          if (forks(j)) {
            val (data, valid, ready)  = inPort(j)
            val (bits, v, r, readies) = shared.getOrElseUpdate(
              j,
              if (p.dIn == 1) (data, valid, ready, Seq.empty)
              else if (u.copies.nonEmpty) {
                val (ru, rp)    = spec.inputs(j)
                val (b, v, out) = channelSlicers(brm, data, valid, ready, s"${ru}_${rp}")
                (b, v, out, Seq.empty)
              } else { // one slicer for the fork, named after its reader's port
                val (ru, rp) = spec.inputs(j)
                val slicer   = Module(new FifoSlicer(1, p.dtype, p.streamLanes)).suggestName(s"${ru}_${rp}_slicer")
                require(slicer.r == p.dIn, s"${u.name}.$brm: d_in ${p.dIn}, its slicer's r ${slicer.r}")
                slicer.io.in.bits  := data.asTypeOf(slicer.io.in.bits)
                slicer.io.in.valid := valid
                ready              := slicer.io.in.ready
                slicer.io.enable   := c.busy
                slicer.io.clear    := c.start.fire
                (slicer.io.out.bits, slicer.io.out.valid, slicer.io.out.ready, Seq.empty)
              }
            )
            feedIn(bits)
            c.in(at).valid := v
            shared(j) = (bits, v, r, readies :+ c.in(at).ready)
          } else if (p.dIn == 1) {
            val (data, valid, ready) = inPort(j)
            feedIn(if (p.typed) ShellWrapper.retype(u, brm, data, typeOf(u, brm), true) else data) // into the unit
            c.in(at).valid := valid
            ready          := c.in(at).ready
          } else if (u.copies.nonEmpty) {
            val (data, valid, ready) = inPort(j)
            val (bits, v, out)       = channelSlicers(brm, data, valid, ready, s"${u.name}_${brm}")
            feedIn(bits)
            c.in(at).valid := v
            out            := c.in(at).ready
          } else { // sliced: the slicer between the reader and the unit, after a shared set's mux
            val (data, valid, ready) = inPort(j)
            val slicer = Module(new FifoSlicer(1, p.dtype, p.streamLanes)).suggestName(s"${u.name}_${brm}_slicer")
            require(slicer.r == p.dIn, s"${u.name}.$brm: d_in ${p.dIn}, its slicer's r ${slicer.r}")
            slicer.io.in.bits   := data.asTypeOf(slicer.io.in.bits)
            slicer.io.in.valid  := valid
            ready               := slicer.io.in.ready
            feedIn(slicer.io.out.bits)
            c.in(at).valid      := slicer.io.out.valid
            slicer.io.out.ready := c.in(at).ready
            slicer.io.enable    := c.busy
            slicer.io.clear     := c.start.fire
          }
          at += 1
        }
        // A held link's one-lane beat from its buffer: kept in `<unit>_<port>_hold`, loaded on the control's take
        for (l <- g.links if l.to._1 == u.name && u.port(l.to._2).hold)
          feed(l.to._2, dp.io.held.get(dp.heldOf(l.name)), e.take.get)
        for ((j, brm)    <- spec.outs(u.name)) {
          require(desc.outputs.contains(k), s"${u.name}.$brm: an outer output of a unit that has an out-edge")
          val (data, valid, ready) = outPort(j)
          val p                    = u.port(brm)
          val o                    = c.output(desc.outputs.indexOf(k))
          if (p.drainParts.nonEmpty) { // NB (D237): the push into the register, a part a beat to the writer
            val beat = if (p.typed) ShellWrapper.retype(u, brm, d(brm).asUInt, typeOf(u, brm), false) else d(brm).asUInt
            val bits = beatBits(u, p)
            val reg  = RegEnable(beat.pad(bits), 0.U(bits.W), e.give).suggestName(s"${u.name}_${brm}_drain_reg")
            data    := reg.asTypeOf(Vec(p.drainParts.head, UInt(width(u.name, brm).W)))(e.dpart.get)
            valid   := o.valid
            o.ready := ready
          } else if (p.dOut == 1) {
            data  := (if (p.typed) ShellWrapper.retype(u, brm, d(brm).asUInt, typeOf(u, brm), false) else d(brm).asUInt)
            valid := o.valid
            o.ready := ready
          } else if (u.copies.nonEmpty) { // NB (D217): a packer per channel, all pushing and sending together
            val n       = channels(u, p)
            val packers = Seq.tabulate(n) { ch =>
              Module(new FifoPacker(slice(p), p.dtype, 1)).suggestName(s"${u.name}_${brm}_packer_$ch")
            }
            require(packers.head.r == p.dOut, s"${u.name}.$brm: d_out ${p.dOut}, its packers' r ${packers.head.r}")
            val slices  = d(brm).asUInt.asTypeOf(Vec(n, UInt((slice(p) * snax.forge.IntType(p.dtype).width).W)))
            for ((x, ch) <- packers.zipWithIndex) {
              x.io.in.valid  := o.valid
              x.io.in.bits   := slices(ch).asTypeOf(x.io.in.bits)
              x.io.out.ready := ready
              x.io.clear     := c.start.fire
              x.io.last      := c.lastOf(desc.outputs.indexOf(k))
            }
            o.ready := packers.head.io.in.ready
            data  := VecInit(packers.map(_.io.out.bits.asUInt)).asUInt
            valid := packers.head.io.out.valid
          } else { // packed: the packer between the port and its writer, before a shared set's mux
            val packer = Module(new FifoPacker(p.lanes, p.dtype, 1)).suggestName(s"${u.name}_${brm}_packer")
            require(packer.r == p.dOut, s"${u.name}.$brm: d_out ${p.dOut}, its packer's r ${packer.r}")
            packer.io.in.valid  := o.valid
            o.ready             := packer.io.in.ready
            packer.io.in.bits   := d(brm).asTypeOf(packer.io.in.bits)
            data                := packer.io.out.bits.asUInt
            valid               := packer.io.out.valid
            packer.io.out.ready := ready
            packer.io.clear     := c.start.fire
            packer.io.last      := c.lastOf(desc.outputs.indexOf(k))
          }
        }
        for ((name, pin) <- d.elements if !u.ports.exists(_._1 == name))
          pin := (name match {
            case "fire" | "en"                    => e.fire
            case "adv"                            => e.adv // a pipelined unit's stages move with its valid bits
            case "first"                          => e.first
            case "read"                           => e.read
            case "lane"                           => e.lane
            case "row"                            => e.row.get
            case "drain"                          => e.drain.get
            case s if u.scalars.exists(_._1 == s) => scalar(csr, u, s).asTypeOf(pin)
            case other => throw new IllegalArgumentException(s"${u.datapath}: unknown pin $other")
          })
      }

      // A forked input's ready: every unit's taking its beat
      for ((_, (_, _, ready, readies)) <- shared) ready := readies.reduce(_ && _)

      // The buffers' pins, from the group's control unit (its buffers in link order, as GroupDesc.buffers, then its
      // fork links')
      val pinned = g.links.filter(_.depth > 0).map(_.name).zip(c.links) ++
        g.forkLinks.map(_.name).zip(c.forkLinks.toSeq.flatten)
      for ((l, e) <- pinned) {
        val b = dp.io.buffers(dp.buffered(l))
        for ((name, pin) <- b.elements)
          pin := (name match {
            case "load"  => e.load
            case "wslot" => e.wslot
            case "rslot" => e.rslot
            case other   => throw new IllegalArgumentException(s"$l: unknown pin $other")
          })
      }

      // A halo's load and flush, from the group's control unit (its halos in the file's order)
      for ((h, x) <- g.halos.zipWithIndex) {
        val e = dp.io.halos.get(spec.halos.indexOf(h))
        e.load := c.halos.get(x).load
        e.zero := c.halos.get(x).zero
      }
    }
  }
}

object ShellWrapper {

  /** A held seed's register, `<unit>_<port>_reg`: `parts` registers of `bits` each, part p loaded from `x`'s low bits
    * when `pop` with `part` = p; the whole register, part 0 lowest, is the datapath's seed.
    */
  def seedRegister(name: String, parts: Int, bits: Int, x: UInt, pop: Bool, part: UInt): UInt = {
    val reg = RegInit(VecInit(Seq.fill(parts)(0.U(bits.W)))).suggestName(name)
    for (i <- 0 until parts) when(pop && part === i.U) { reg(i) := x(bits - 1, 0) }
    reg.asUInt
  }

  /** A held seed loaded ahead, `<name>_next` and `<name>_reg`: `parts` registers of `bits` each in each, part p of the
    * next loaded from `x`'s low bits when `pop` with `part` = p, the next copied into the seed's on `swap`; the seed is
    * the next's in a swap's cycle (its job's first firing takes it), else the seed's, part 0 lowest.
    */
  def seedAhead(name: String, parts: Int, bits: Int, x: UInt, pop: Bool, part: UInt, swap: Bool): UInt = {
    val next = RegInit(VecInit(Seq.fill(parts)(0.U(bits.W)))).suggestName(s"${name}_next")
    val reg  = RegEnable(next.asUInt, 0.U((parts * bits).W), swap).suggestName(s"${name}_reg")
    for (i <- 0 until parts) when(pop && part === i.U) { next(i) := x(bits - 1, 0) }
    Mux(swap, next.asUInt, reg)
  }

  /** A typed port's beat `x` at the unit's side (`in`: from the stream's) or the stream's (from the unit's) under its
    * type t: as it is at t = 0, else rebuilt element by element through the two beat maps (the wrapper's doc).
    */
  def retype(u: AcceleratorSpec.UnitSpec, brm: String, x: UInt, t: UInt, in: Boolean): UInt = {
    val p       = u.port(brm)
    val bits    = x.getWidth
    val w0      = snax.forge.IntType(p.dtype).width
    val at0     = p.positionsOf(0, u.copies)
    // NB (D231): the widest beat's element pos_0(c, l) is the narrow beat's pos_t(c, l), extended by the signedness
    val rebuilt = p.dtypes.indices.tail.map { i =>
      val ti                 = snax.forge.IntType(p.dtypes(i))
      val at                 = p.positionsOf(i, u.copies)
      val (from, to, fw, tw) = if (in) (at, at0, ti.width, w0) else (at0, at, w0, ti.width)
      val by                 = to.zip(from).toMap // an element several (c, l) share takes the same value from each
      val e                  = (0 until bits / tw).map { k =>
        by.get(k) match {
          case None    => 0.U(tw.W)
          case Some(f) =>
            val v = x(f * fw + fw - 1, f * fw)
            if (!in) v(tw - 1, 0) else if (ti.signed) v.asSInt.pad(tw).asUInt else v.pad(tw)
        }
      }
      i.U -> chisel3.util.Cat(e.reverse)
    }
    val out     = Wire(UInt(bits.W)).suggestName(s"${u.name}_${brm}_retype")
    out := chisel3.util.MuxLookup(t, x)(rebuilt)
    dontTouch(out)
  }
}
