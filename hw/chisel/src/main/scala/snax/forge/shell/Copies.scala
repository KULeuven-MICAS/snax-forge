package snax.forge.shell

import scala.collection.immutable.SeqMap

import chisel3._

import snax.forge.Datapaths

/** A copied unit or link (D217): one catalogue datapath per copy, `<name>_copy`, every copy on the same pins, so the
  * copies fire in lockstep under the group's one control unit, in a module `<name>` whose IO is the datapath's with
  * each data port widened to the beat the group sees. Input `x`'s copy c lane l is element `maps(x)(c · lanes + l)` of
  * the port's beat, a wire (a shared level's copies and a broadcast's lanes fan out from one element); the output's
  * copy c lane l is its element `maps(out)(c · lanes + l)`, the copies' lanes concatenated in beat order. `maps` comes
  * from the port's beat map, or copy-major on a link (`Copies.copyMajor`), so a link joins copy c to copy c.
  *
  * @param maps
  *   per datapath data port, the beat's element of each copy's lanes, copy-major
  */
class Copies(name: String, d: Datapaths.Datapath, p: Map[String, ujson.Value], n: Int, maps: Map[String, Seq[Int]])
    extends Module {
  require(n >= 1, s"$name: $n copies")
  override def desiredName: String = name

  private val copies = Seq.tabulate(n)(c => Module(new Block(s"${name}_copy", d, p)).suggestName(s"copy_$c"))
  private val one    = copies.head.io

  private val dirs = d.ports.map(x => x.name -> x.dir).toMap

  /** A port's lanes at one copy's datapath and its lane's type: a `Vec`'s, or one lane. */
  private def lanes(x: Data): (Int, Data) =
    x match {
      case v: Vec[_] => (v.length, chiselTypeOf(v.head))
      case other => (1, chiselTypeOf(other))
    }

  /** Its IO: the datapath's, each data port the wide beat, each pin as it is. */
  class CopiesIo extends Record {
    val elements = SeqMap.from(one.elements.toSeq.map { case (k, x) =>
      if (dirs.contains(k)) {
        val (l, t) = lanes(x)
        val pos    = maps(k)
        require(pos.size == n * l, s"$name.$k: ${pos.size} places for $n copies of $l lanes")
        val wide   = Vec(pos.max + 1, t)
        k -> (if (dirs(k) == "in") Input(wide) else Output(wide))
      } else k -> Input(chiselTypeOf(x)) // a pin
    })
  }

  val io = IO(new CopiesIo)

  private def lane(x: Data, l: Int): Data =
    x match {
      case v: Vec[_] => v(l)
      case other => other
    }

  for {
    (k, x) <- one.elements
    (l, _) = lanes(x)
    pos    = maps.getOrElse(k, Nil)
  } {
    lazy val wide = io.elements(k).asInstanceOf[Vec[Data]]
    if (!dirs.contains(k)) copies.foreach(_.io.elements(k) := io.elements(k)) // a pin: every copy's
    else if (dirs(k) == "in")
      for {
        (b, c) <- copies.zipWithIndex
        i      <- 0 until l
      } lane(b.io.elements(k), i) := wide(pos(c * l + i))
    else {
      // NB (D217): an output's elements, each one copy's lane (no level shares an output)
      val by = pos.zipWithIndex.toMap
      require(by.size == pos.size && by.keys.toSet == wide.indices.toSet, s"$name.$k: its beat map $pos is not 1 to 1")
      for (e <- wide.indices) { val at = by(e); wide(e) := lane(copies(at / l).io.elements(k), at % l) }
    }
  }
}

object Copies {

  /** Copy-major places: copy c's `lanes` lanes from element c · `stored`, all at its first with `one` (a held link's
    * one-lane beat, given to every lane).
    */
  def copyMajor(n: Int, lanes: Int, stored: Int, one: Boolean = false): Seq[Int] =
    for {
      c <- 0 until n
      l <- 0 until lanes
    } yield c * stored + (if (one) 0 else l)
}
