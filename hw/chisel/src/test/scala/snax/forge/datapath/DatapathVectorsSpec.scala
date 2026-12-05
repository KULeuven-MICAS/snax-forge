package snax.forge.datapath

import chisel3._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec

import snax.forge.{Datapaths, ForgeTester, LaneBits, SnaxDatapathVectors}
import snax.forge.shell.Block

/** Every catalogue datapath on snax-gvsoc's NumPy vectors (`SnaxDatapathVectors`): each test's datapath built from the
  * registry (`Datapaths`) by its params, then per step its enables and inputs poked, its output peeked before the clock
  * edge and compared lane by lane, as snax-gvsoc's `tests/snax/datapath/tb.cpp` checks its classes on the same file; a
  * step's `set` lines poke SimdLanes' scalar pins (`k`, `k1`, `k2`, `k3`, `d`, `lo`, `hi`, a CSR's value) first, and a
  * pipelined SimdLanes' `adv` takes the step's adv column, or its `en` without one. A HaloLink's output is its `taps`,
  * tap by tap, as the vectors list them. Without `SNAX_GVSOC_DATAPATH_VECTORS` the spec cancels.
  */
class DatapathVectorsSpec extends AnyFlatSpec with ForgeTester {

  /** The lanes of `d`, a Vec of Vecs (a HaloLink's taps) flattened in order. */
  private def leaves(d: Data): Seq[Data] =
    d match {
      case v: Vec[_] => v.toSeq.flatMap(x => leaves(x.asInstanceOf[Data]))
      case other => Seq(other)
    }

  private def run(t: SnaxDatapathVectors.Test): Unit =
    test(new Block(s"vectors_${t.datapath}", Datapaths(t.datapath), t.params)) { dut =>
      val io = dut.io.elements
      def bool(n: String, v: Boolean) = io.get(n).foreach(_.asInstanceOf[Bool].poke(v.B))
      def slot(n: String, v: Int)     = io.get(n).foreach(x => x.asInstanceOf[UInt].poke(v.U))
      val inputs = t.datapath match {
        case "SimdLanes" | "Mac" => Seq("a", "b", if (t.params.get("seed").exists(_.bool)) "seed" else "c")
        case "LaneAccumulate"    => Seq("a")
        case _                   => Seq("in", "seed") // a fold's seed, its second input
      }
      for ((s, k) <- t.steps.zipWithIndex) {
        bool("fire", s.fire); bool("first", s.first); bool("read", s.read); bool("en", s.en)
        bool("adv", s.adv.getOrElse(s.en))         // its adv column, or en without one
        bool("load", s.load); slot("lane", s.lane); slot("wslot", s.wslot); slot("rslot", s.rslot)
        slot("row", s.row); slot("drain", s.drain) // a bank's pins, absent without one
        for ((pin, v) <- s.sets) LaneBits.poke(io(pin), v) // a CSR slot's pin, held until set again
        for {
          (lanes, i)  <- s.ins.zipWithIndex
          d = io(inputs(i))
          (v, l) <- lanes.zipWithIndex
        }
          LaneBits.poke(LaneBits.lanes(d)(l), v)
        val out = leaves(io(if (t.datapath == "HaloLink") "taps" else "out"))
        for ((want, l) <- s.out.zipWithIndex) {
          val w = out(l).getWidth
          assert(LaneBits.peek(out(l)) == (want & LaneBits.mask(w)), s"${t.name}: step $k, lane $l")
        }
        dut.clock.step()
      }
    }

  behavior of "the datapaths on snax-gvsoc's vectors"

  SnaxDatapathVectors.all match {
    case None      =>
      it should "give every vector's output" in
        cancel(s"${SnaxDatapathVectors.Env} is not set (snax-gvsoc's tests/snax/datapath)")
    case Some(all) =>
      it should "find the vectors of every catalogue datapath" in
        assert(all.map(_.datapath).toSet == Datapaths.all.map(_.name).toSet)
      for (t <- all) it should s"give ${t.name}'s outputs (${t.datapath})" in run(t)
  }
}
