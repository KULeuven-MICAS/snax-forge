package snax.forge.shell

import chisel3._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec

import snax.forge.{ForgeTester, LaneBits, Rand, Seeds}
import snax.forge.shell.AcceleratorSpec.{CsrSpec, MoverSpec, MuxUser, PortMuxSpec, SetSpec}

/** `PortMux`, a `RawModule`, inside a `Module` for chiseltest: its ports as they are. */
class PortMuxHarness(tag: String, set: SetSpec) extends Module {
  private val mux = Module(new PortMux(tag, set))
  val io          = IO(chiselTypeOf(mux.io))
  io <> mux.io
}

/** `<tag>_<set>_port_mux` (`PortMux`) against a model of the data-side mux as CONTRACTS, "Accelerator RTL spec" states
  * it (`Model`), never read off the Chisel.
  *
  * Per seed, `Shapes` random shared sets: 2 or 3 groups (PORT_MUX_SEL 1 or 2 bits), 1 to 3 reader and 1 to 3 writer
  * movers of 1 to 4 channels, each group a user on a mover with probability 0.6 (so some movers serve one group or
  * none), a user of 1 to its mover's channels; and the sets of the shared fixtures, dot_v1_2 (its folder's) and
  * snax-gvsoc's `forge/mvt_v1_2_2/`. Each driven `Cycles` cycles with every input random each cycle: the select over
  * all its values (2 or 3 groups, and 3 at 2 bits, which selects none), the movers' and users' data, valids and
  * readies. Every output checked each cycle; then every ready flipped and every valid checked unchanged: `valid` never
  * depends on `ready`. ds_cnn_v1_1's set (`forge/`) the same: users of other shapes on one set of movers.
  *
  * A run on a mover of more dimensions (a shared mover's user of another shape): a user of n words at stride t bytes on
  * a reader and a writer of spatial bounds 1 × 3 × k (the depthwise's window, its full-width user the other group),
  * with the strides and ENABLED_CHANNEL snax-forge's program writes (s = t, t B0, t B0 B1, all 0 for one channel; (1 <<
  * n) - 1 by 32-bit CSR). The streamer's address split is snax_cluster's AddressGenUnit, here its rule (`agu`, as
  * snax-gvsoc's `snax_agu.hpp`): channel c = i0 + B0 i1 + B0 B1 i2 at i0 s0 + i1 s1 + i2 s2, a lane off reading 0 and
  * writing nothing. Through the mux the user's word i must be memory's word at i t, and a write must change exactly
  * those words.
  */
class PortMuxSpec extends AnyFlatSpec with ForgeTester {

  private val Shapes = 20
  private val Cycles = 40

  /** What the mux gives, from its inputs: `sel`, per mover its data, valid (reader) or ready (writer), per user its
    * ready (reader) or data and valid (writer).
    */
  private class Model(set: SetSpec) {
    private val groups = set.portMux.get.groups
    private def on(sel: BigInt, u: MuxUser): Boolean = sel == groups.indexOf(u.group)

    /** Every output by its port name. */
    def outputs(sel: BigInt, in: Map[String, BigInt]): Map[String, BigInt] =
      set.movers.flatMap { m =>
        def b(x: Boolean) = if (x) BigInt(1) else BigInt(0)
        if (m.reader) {
          val users = m.users.flatMap { u =>
            val n = PortMux.user(u)
            Seq(
              s"${n}_data_o"  -> (if (on(sel, u)) in(s"${m.name}_data_i") & LaneBits.mask(u.numChannel * 64)
                                  else BigInt(0)),
              s"${n}_valid_o" -> b(in(s"${m.name}_valid_i") == 1 && on(sel, u))
            )
          }
          val ready = m.users.exists(u => on(sel, u) && in(s"${PortMux.user(u)}_ready_i") == 1)
          users :+ (s"${m.name}_ready_o" -> b(ready))
        } else {
          val picked = m.users.find(on(sel, _)).map(PortMux.user)
          Seq(
            s"${m.name}_data_o"  -> picked.map(n => in(s"${n}_data_i")).getOrElse(BigInt(0)),
            s"${m.name}_valid_o" -> b(picked.exists(n => in(s"${n}_valid_i") == 1))
          ) ++ m.users.map(u => s"${PortMux.user(u)}_ready_o" -> b(in(s"${m.name}_ready_i") == 1 && on(sel, u)))
        }
      }.toMap
  }

  /** A random shared set of `groups` groups (the doc). */
  private def shape(r: Rand): SetSpec = {
    val groups                               = Seq.tabulate(r.between(2, 3))(g => s"g$g")
    def movers(role: String, prefix: String) =
      Seq.tabulate(r.between(1, 3)) { k =>
        val nc    = r.between(1, 4)
        val users = groups.filter(_ => r.chance(0.6)).map(g => MuxUser(g, s"u${g}_$prefix$k" -> "p", r.between(1, nc)))
        MoverSpec(s"$prefix$k", role, nc, users.exists(_.numChannel < nc), users)
      }
    val bits                                 = if (groups.size <= 2) 1 else 2
    SetSpec(
      "s",
      Seq.empty,
      Seq.empty,
      groups,
      movers("read", "reader") ++ movers("write", "writer"),
      Some(PortMuxSpec(groups, CsrSpec("PORT_MUX_SEL", "rw", 0, bits)))
    )
  }

  /** `set`'s mux for `Cycles` random cycles against the model. */
  private def drive(set: SetSpec, r: Rand, clue: String): Unit = {
    val model = new Model(set)
    val width = set.portMux.get.csr.width
    test(new PortMuxHarness("t", set)) { dut =>
      val io      = dut.io
      val inputs  = io.elements.toSeq.filter { case (_, d) =>
        chisel3.reflect.DataMirror.directionOf(d) == ActualDirection.Input
      }
      val outputs = io.elements.keys.filterNot(inputs.map(_._1).toSet).toSeq
      for (c <- 0 until Cycles) {
        val sel  = BigInt(r.between(0, (1 << width) - 1))
        val in   = inputs.collect {
          case (n, d) if n != "sel_i" =>
            n -> (if (d.getWidth == 1) BigInt(if (r.chance(0.5)) 1 else 0) else r.word(d.getWidth))
        }.toMap
        io.uint("sel_i").poke(sel.U)
        for ((n, v) <- in) io.uint(n).poke(v.U)
        val want = model.outputs(sel, in)
        assert(want.keySet == outputs.toSet, s"$clue: the model's outputs ${want.keySet}, the mux's $outputs")
        for ((n, v) <- want) assert(io.uint(n).peek().litValue == v, s"$clue, cycle $c, sel $sel: $n, the model $v")
        // valid never depends on ready: flip every ready, the valids stay
        val valids = outputs.filter(_.endsWith("_valid_o"))
        for ((n, v) <- in if n.endsWith("_ready_i")) io.uint(n).poke((1 - v).U)
        for (n <- valids) assert(io.uint(n).peek().litValue == want(n), s"$clue, cycle $c: $n changed with the readies")
        dut.clock.step()
      }
    }
  }

  behavior of "<tag>_<set>_port_mux"

  for (seed <- Seeds())
    it should s"give every output as the mux's model on random shared sets (seed $seed)" in Seeds.run(seed) { r =>
      for (s <- 0 until Shapes) {
        val set = shape(r)
        drive(
          set,
          r,
          s"shape $s (${set.movers
              .map(m => s"${m.name}:${m.numChannel}:${m.users.map(u => s"${u.group}/${u.numChannel}").mkString(",")}")
              .mkString(" ")})"
        )
      }
    }

  /** AddressGenUnit's spatial split: channel `c`'s byte offset over `bounds` (fastest first) at `strides`. */
  private def agu(bounds: Seq[Int], strides: Seq[Long], c: Int): Long =
    bounds.indices.map { j => strides(j) * ((c / bounds.take(j).product) % bounds(j)) }.sum

  /** ENABLED_CHANNEL's 32-bit CSRs for a mover of `channels` with its first `n` on, the first CSR the highest word as
    * snax_cluster's streamer concatenates them (ReaderWriterIO), and channel `c`'s bit.
    */
  private def enables(channels: Int, n: Int): Seq[Long] = {
    val k = (channels + 31) / 32
    Seq.tabulate(k)(i => ((BigInt(1) << n) - 1 >> (32 * (k - 1 - i)) & LaneBits.mask(32)).toLong)
  }
  private def on(csrs: Seq[Long], c: Int): Boolean = ((csrs(csrs.size - 1 - c / 32) >> (c % 32)) & 1) == 1

  for {
    k <- Seq(3, 11)
    t <- Seq(8L, 64L)
  }
    it should s"hand a run of n words its words in order on a mover of 1 × 3 × $k at stride $t" in
      Seeds.run(Seeds().head) { r =>
        val bounds   = Seq(1, 3, k)
        val channels = bounds.product
        for (n <- (Seq(1, 2, 4, 8, 9, 32, channels) :+ r.between(1, channels)).distinct.filter(_ <= channels)) {
          val clue    = s"1 × 3 × $k, n $n, t $t"
          val strides = bounds.scanLeft(t)(_ * _).init.map(s => if (n == 1) 0L else s)
          val csrs    = enables(channels, n)
          for (c <- 0 until channels) {
            assert(on(csrs, c) == (c < n), s"$clue: channel $c's enable")
            if (c < n) assert(agu(bounds, strides, c) == (if (n == 1) 0 else c * t), s"$clue: channel $c's address")
          }
          val (full, run) = (MuxUser("g0", "dw" -> "a", channels), MuxUser("g1", "pw" -> "b", n))
          val set         = SetSpec(
            "s",
            Seq.empty,
            Seq.empty,
            Seq("g0", "g1"),
            Seq(
              MoverSpec("reader0", "read", channels, true, Seq(full, run)),
              MoverSpec("writer0", "write", channels, true, Seq(full, run))
            ),
            Some(PortMuxSpec(Seq("g0", "g1"), CsrSpec("PORT_MUX_SEL", "rw", 0, 1)))
          )
          val base        = 32L
          val mem         = Array.tabulate((base / 8 + channels * t / 8 + 8).toInt)(i => BigInt(1000 + i))
          def word(c: Int) = (base + agu(bounds, strides, c)) / 8
          test(new PortMuxHarness("t", set)) { dut =>
            val io   = dut.io
            io.uint("sel_i").poke(1.U)
            // read: the mover's beat, each lane its channel's word or 0 when off
            val beat = (0 until channels).map(c => if (on(csrs, c)) mem(word(c).toInt) else BigInt(0))
            io.uint("reader0_data_i").poke(LaneBits.pack(beat, 64).U)
            io.uint("reader0_valid_i").poke(true.B)
            val got  = io.uint(s"${PortMux.user(run)}_data_o").peek().litValue
            for (i <- 0 until n)
              assert((got >> (64 * i) & LaneBits.mask(64)) == mem(((base + i * t) / 8).toInt), s"$clue: read word $i")
            // write: the user's words on the mover's first channels, each written where its lane is on
            val words = Seq.tabulate(n)(i => BigInt(5000 + i))
            io.uint(s"${PortMux.user(run)}_data_i").poke(LaneBits.pack(words, 64).U)
            io.uint(s"${PortMux.user(run)}_valid_i").poke(true.B)
            val out   = io.uint("writer0_data_o").peek().litValue
            val after = mem.clone()
            for (c <- 0 until channels if on(csrs, c)) after(word(c).toInt) = out >> (64 * c) & LaneBits.mask(64)
            for (w <- mem.indices) {
              val at  = w * 8L - base
              val hit = at >= 0 && at % t == 0 && at / t < n
              assert(after(w) == (if (hit) BigInt(5000 + at / t) else mem(w)), s"$clue: memory word $w after the write")
            }
          }
        }
      }

  it should "give every output as the mux's model on ds_cnn_v1_1's set" in Seeds.run(Seeds().head) { r =>
    val f    = RtlFixtures.Fixture("ds_cnn_v1_1", RtlFixtures.dir.resolve("ds_cnn_v1_1"))
    val sets = f.spec.sets.filter(_.shared)
    assert(sets.size == 1, "ds_cnn_v1_1: one shared set")
    assert(
      sets.head.movers.map(m => m.numChannel -> m.users.map(_.numChannel)) ==
        Seq(9 -> Seq(8, 9, 8, 1, 1), 9 -> Seq(2, 9, 4, 1), 4 -> Seq(1, 4, 2, 1), 2 -> Seq(2, 1, 2, 1, 1)),
      "ds_cnn_v1_1's movers and their users' channels"
    )
    drive(sets.head, r, "ds_cnn_v1_1")
  }

  private lazy val shared = RtlFixtures.all.filter(_.spec.sets.exists(_.shared))

  it should "have the shared fixtures dot_v1_2 and mvt_v1_2_2" in
    assert(shared.map(_.name) == Seq("dot_v1_2", "mvt_v1_2_2"))

  for (name <- Seq("dot_v1_2", "mvt_v1_2_2"))
    it should s"give every output as the mux's model on $name's set" in Seeds.run(Seeds().head) { r =>
      val f    = RtlFixtures.all.find(_.name == name).get
      val sets = f.spec.sets.filter(_.shared)
      assert(sets.size == 1, s"$name: one shared set")
      drive(sets.head, r, name)
    }
}
