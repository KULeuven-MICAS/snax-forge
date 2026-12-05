package snax.forge.ctrl

import chisel3._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec

import snax.forge.{ForgeTester, LaneBits, Rand, Seeds, SnaxGroupCases}
import snax.forge.SnaxGroupCases.{Case, Copied, LinkLine, Types, UnitLine}
import snax.forge.shell.AcceleratorSpec

/** A copied group under random shapes, data, valids and readies: per seed `Groups` groups, each 1 to 3 copy levels of 2
  * or 3 copies, W in 1, 2, 4 lanes of int16: `mul`, a SimdLanes add, sub or mul (at int32 for mul) of a and b, at
  * latency 0 or pipelined over 1 or 4 stages (its registers advancing on the control unit's `adv`), alone or into
  * `sum`, a TreeAccumulate of T in 1..3 beats, over a link of depth 0 or 1; JOBS in 1..4. Each port's beat map is drawn
  * gap-free: a and b each share a random set of levels (stride 0), b is a broadcast (lane stride 0) one time in three,
  * and the distributed levels and the lanes run in a random order. The group runs as `shell.ShellWrapper` wires it
  * (`CopiedGroup`: `GroupCtrl` beside `<tag>_datapath`, each unit a `Copies` module), each input valid and each output
  * ready with probability 0.7 per cycle.
  *
  * The model, written from CONTRACTS, "Accelerator RTL spec": copy c's lane l takes element `pos(c, l)` of each input
  * beat by its map; mul gives `a op b` at its op type per lane; without a fold, output beat f puts copy c's lane l at
  * its map's element; with one, each job's result per copy is the sum over its T beats and W lanes, at the sum's map's
  * element c. Every push must equal the model's next beat: J · T of them without a fold, J with one, every input beat
  * taken.
  */
class CopiesRandomSpec extends AnyFlatSpec with ForgeTester {

  private val Groups = 4

  /** A gap-free beat map over `levels`: the `shared` levels at stride 0, the lane at 0 when `bcast` (or one lane), the
    * rest in a random order.
    */
  private def drawMap(r: Rand, levels: Seq[Int], lanes: Int, shared: Set[Int], bcast: Boolean): (Seq[Int], Int) = {
    val dims    = (levels.indices.filterNot(shared).map(i => (Some(i): Option[Int]) -> levels(i)) ++
      (if (bcast || lanes == 1) Nil else Seq((None: Option[Int]) -> lanes)))
    val order   = scala.util.Random.javaRandomToRandom(new java.util.Random(r.word(31).toLong)).shuffle(dims)
    val strides = order.scanLeft(1)(_ * _._2).init
    val at      = order.map(_._1).zip(strides).toMap
    (levels.indices.map(i => at.getOrElse(Some(i), 0)), at.getOrElse(None, 0))
  }

  private def signed(v: BigInt, w: Int): BigInt = LaneBits.signed(v & LaneBits.mask(w), w)

  /** A drawn group as a copy case (no cycle lines) and its expected pushes. */
  private def draw(r: Rand): Case = {
    val levels   = Seq.fill(r.between(1, 3))(r.between(2, 3))
    val n        = levels.product
    val w        = r.pick(Seq(1, 2, 4))
    val op       = r.pick(Seq("add", "sub", "mul"))
    val at       = if (op == "mul") "int32" else "int16"
    val bits     = if (op == "mul") 32 else 16
    val fold     = r.chance(0.6)
    val t        = if (fold) r.between(1, 3) else 1
    val jobs     = r.between(1, 4)
    def shared() = levels.indices.filter(_ => r.chance(0.35)).toSet
    val aMap     = drawMap(r, levels, w, shared(), bcast = false)
    val bMap     = drawMap(r, levels, w, shared(), bcast = w > 1 && r.chance(0.33))
    val outMap   = if (fold) drawMap(r, levels, 1, Set.empty, bcast = true) else drawMap(r, levels, w, Set.empty, false)
    def pos(m: (Seq[Int], Int), lanes: Int) = AcceleratorSpec.positions(levels, m._1, m._2, lanes)
    val (pa, pb, po) = (pos(aMap, w), pos(bMap, w), pos(outMap, if (fold) 1 else w))
    val firings      = jobs * t
    def beats(p: Seq[Int]) = Seq.fill(firings)(Seq.fill(p.max + 1)(signed(r.word(16), 16)))
    val (fa, fb) = (beats(pa), beats(pb))
    // NB (D217): each copy runs the datapath on the elements its beat map gives it
    def value(f: Int, c: Int, l: Int): BigInt = {
      val (x, y) = (fa(f)(pa(c * w + l)), fb(f)(pb(c * w + l)))
      signed(op match { case "add" => x + y; case "sub" => x - y; case _ => x * y }, bits)
    }
    val results =
      if (!fold) (0 until firings).flatMap { f =>
        val out = Array.fill[BigInt](n * w)(0)
        for {
          c <- 0 until n
          l <- 0 until w
        } out(po(c * w + l)) = value(f, c, l)
        out.toSeq
      }
      else
        (0 until jobs).flatMap { j =>
          val out = Array.fill[BigInt](n)(0)
          for (c <- 0 until n)
            out(po(c)) = signed((j * t until (j + 1) * t).flatMap(f => (0 until w).map(value(f, c, _))).sum, bits)
          out.toSeq
        }
    val stages = r.pick(Seq(0, 0, 1, 4)) // a pipelined SimdLanes, its latency its stages
    val mul   = UnitLine("mul", "SimdLanes", stages, 1, 1, 1, 2)
    val sum   = UnitLine("sum", "TreeAccumulate", 1, 1, 1, t, 0)
    val types = Map("mul" -> Types(w, Seq("int16", "int16"), at, at, Some(op))) ++
      (if (fold) Map("sum" -> Types(w, Seq(at), at, at, None)) else Map.empty)
    val sink  = if (fold) "sum" else "mul"
    val maps  = Map[(String, Option[Int]), (Seq[Int], Int)](
      ("mul", Some(0)) -> aMap,
      ("mul", Some(1)) -> bMap,
      (sink, None)     -> outMap
    )
    Case(
      s"copies ${levels.mkString("x")}, W $w, $op${if (stages > 0) s" at L $stages" else ""}" +
        s"${if (fold) s", sum T $t" else ""}, JOBS $jobs",
      if (fold) Seq(mul, sum) else Seq(mul),
      if (fold) Seq(LinkLine("mul", "sum", r.between(0, 1))) else Nil,
      Seq(jobs),
      (0, "taken"),
      Nil,
      Nil,
      None,
      copied =
        Some(Copied(levels, types, maps, Map(("mul", 0) -> fa.flatten, ("mul", 1) -> fb.flatten), Map(sink -> results)))
    )
  }

  private def runGroup(c: Case, r: Rand): Unit = {
    val d    = GroupCasesSpec.desc(c)
    val spec = GroupCasesSpec.copiedSpec(c)
    val cp   = c.copied.get
    test(new CopiedGroup(spec, d)) { dut =>
      val io     = dut.io
      val ins    = spec.inputs.map { case (u, b) => spec.unit(u).port(b) }
      val feeds  = spec.inputs.indices.map(k => cp.feeds(("mul", k)))
      val elems  = ins.map(_.elements(cp.levels))
      val total  = feeds.zip(elems).map { case (f, e) => f.size / e }
      val moved  = Array.fill(ins.size)(0)
      val (u, b) = spec.outputs.head
      val out    = spec.unit(u).port(b)
      val oe     = out.elements(cp.levels)
      val want   = cp.results(u).grouped(oe).toSeq
      val sinkAt = spec.units.indexWhere(_.name == u)
      var pushed = 0
      var cycle  = 0
      io.settings.jobs.poke(c.jobs.U)
      io.start.valid.poke(true.B)
      while (pushed < want.size) {
        assert(cycle < 2000, s"${c.name}: $pushed of ${want.size} pushes after $cycle cycles")
        for (k <- ins.indices) {
          val w = snax.forge.IntType(ins(k).dtype).width
          dut.data
            .in(k)
            .poke(
              LaneBits
                .pack(
                  (0 until elems(k)).map(e =>
                    feeds(k)
                      .lift(moved(k) * elems(k) + e)
                      .getOrElse(BigInt(0))
                  ),
                  w
                )
                .U
            )
          io.in(k).valid.poke((moved(k) < total(k) && r.chance(0.7)).B)
        }
        io.out.ready.poke(r.chance(0.7).B)
        if (cycle > 0 && high(io.units(sinkAt).give)) {
          val got = dut.data.out(0).peek().litValue & LaneBits.mask(oe * snax.forge.IntType(out.dtype).width)
          val exp = LaneBits.pack(want(pushed), snax.forge.IntType(out.dtype).width)
          assert(
            got == exp,
            s"${c.name} (seed ${r.seed}): push $pushed is ${got.toString(16)}, the model's " +
              exp.toString(16)
          )
          pushed += 1
        }
        for (k <- ins.indices if high(io.in(k).valid) && high(io.in(k).ready)) moved(k) += 1
        dut.clock.step()
        io.start.valid.poke(false.B)
        cycle += 1
      }
      assert(moved.toSeq == total, s"${c.name}: every input beat taken")
    }
  }

  behavior of "a copied group under random shapes, data and stalls"

  for (seed <- Seeds())
    it should s"give the copies' model results (seed $seed)" in Seeds.run(seed) { r =>
      for (_ <- 0 until Groups) runGroup(draw(r), r)
    }
}
