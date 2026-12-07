package snax.forge.shell

import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec

import snax.forge.{ForgeTester, IntType, LaneBits, Rand, Seeds, Sink, Source}

/** A port of several element types through `<tag>_shell_wrapper`: one group of one SimdLanes unit (add, sub, min or max
  * at the widest type), its input `a` and its output `out` each with `dtypes` (the widest at 16, 32 or 64 bits and 1 to
  * 3 narrower, all signed or all unsigned), `b` of the widest type alone; the unit copied over 1 or 2 levels of 2 or 4
  * (`a` sharing some, each type its own beat map in a random order) or not copied (lane l element l), at 1 to 8 lanes
  * so every type fills whole words. Per seed, runs of random JOBS, A_TYPE and OUT_TYPE (written as the program does
  * before START, or while the previous run is busy, which the csr holds), data with junk past a narrow beat's words,
  * the streamer's gaps and stalls.
  *
  * The model, from the retyper's rule (CONTRACTS, "Accelerator RTL spec"): with a's type t, the unit's element at
  * `pos_0(c, l)` is the stream's element `pos_t(c, l)` (w_t bits at `[e w_t, (e + 1) w_t)`), sign- or zero-extended;
  * copy c's lane l gives `a op b` at the widest type; with out's type t, the writer's element `pos_t(c, l)` is the low
  * w_t bits of that result and every other bit of the beat is 0; at t = 0 both beats pass as they are.
  */
class ShellRetypeSpec extends AnyFlatSpec with ForgeTester {

  /** A drawn shape: the signedness, the types' widths (widest first) of a and out, the copy levels, the lanes, each
    * type's beat map of a and out and b's map (none without copies), the op.
    */
  private case class Shape(
    signed:  Boolean,
    aW:      Seq[Int],
    outW:    Seq[Int],
    levels:  Seq[Int],
    lanes:   Int,
    aMaps:   Seq[(Seq[Int], Int)],
    bMap:    Option[(Seq[Int], Int)],
    outMaps: Seq[(Seq[Int], Int)],
    op:      String
  ) {
    def name(w: Int): String = (if (signed) "int" else "uint") + w
    def w0:                              Int      = aW.head
    def copied:                          Boolean  = levels.nonEmpty
    def n:                               Int      = levels.product
    def pos(m: Option[(Seq[Int], Int)]): Seq[Int] =
      m.map { case (s, l) => AcceleratorSpec.positions(levels, s, l, lanes) }.getOrElse(0 until lanes)
    def aPos(t: Int): Seq[Int] = pos(aMaps.lift(t))
    def outPos(t: Int): Seq[Int] = pos(outMaps.lift(t))
    def bPos: Seq[Int] = pos(bMap)
    private def text(ms: Seq[(Seq[Int], Int)]) = ms.map(m => AcceleratorSpec.beatText(m._1, m._2)).mkString(" ")
    override def toString: String =
      s"a ${aW.map(name).mkString("/")}, out ${outW.map(name).mkString("/")}, $op, " +
        (if (copied) s"copies ${levels.mkString("x")} of $lanes lanes, a ${text(aMaps)}, out ${text(outMaps)}"
         else s"$lanes lanes")
  }

  private def shuffle[T](r: Rand, xs: Seq[T]): Seq[T] =
    scala.util.Random.javaRandomToRandom(new java.util.Random(r.word(31).toLong)).shuffle(xs)

  /** A gap-free beat map over the levels but `shared` (stride 0) and the lanes, in a random order. */
  private def drawMap(r: Rand, levels: Seq[Int], lanes: Int, shared: Set[Int]): (Seq[Int], Int) = {
    val dims    = levels.indices.filterNot(shared).map(i => (Some(i): Option[Int]) -> levels(i)) ++
      (if (lanes == 1) Nil else Seq((None: Option[Int]) -> lanes))
    val order   = shuffle(r, dims)
    val strides = order.scanLeft(1)(_ * _._2).init
    val at      = order.map(_._1).zip(strides).toMap
    (levels.indices.map(i => at.getOrElse(Some(i), 0)), at.getOrElse(None, 0))
  }

  /** The widest of 16, 32, 64 bits, then 1 to 3 narrower in decreasing order. */
  private def drawWidths(r: Rand, w0: Int): Seq[Int] = {
    val narrower = IntType.widths.filter(_ < w0)
    val some     = narrower.filter(_ => r.chance(0.5))
    w0 +: (if (some.isEmpty) Seq(r.pick(narrower)) else some).sorted.reverse
  }

  private def draw(r: Rand, copied: Boolean): Shape = {
    val signed     = r.chance(0.5)
    val w0         = r.pick(Seq(16, 32, 64))
    val (aW, outW) = (drawWidths(r, w0), drawWidths(r, w0))
    val op         = r.pick(Seq("add", "sub", "min", "max"))
    // every type's beat whole words: the distinct elements times the narrowest width a multiple of 64
    def whole(elems: Int, ws: Seq[Int]) = elems * ws.min % 64 == 0
    Iterator.continually {
      val levels = if (copied) Seq.fill(r.between(1, 2))(r.pick(Seq(2, 4))) else Seq.empty
      val lanes  = r.pick(Seq(1, 2, 4, 8))
      val shared = levels.indices.filter(_ => r.chance(0.35)).toSet
      val n      = levels.product
      val aElems = (if (copied) n / shared.toSeq.map(levels).product else 1) * lanes
      Option.when(whole(aElems, aW) && whole(n * lanes, outW) && n * lanes * w0 <= 2048) {
        if (!copied) Shape(signed, aW, outW, levels, lanes, Nil, None, Nil, op)
        else
          Shape(
            signed,
            aW,
            outW,
            levels,
            lanes,
            aW.map(_ => drawMap(r, levels, lanes, shared)),
            Some(drawMap(r, levels, lanes, Set.empty)),
            outW.map(_ => drawMap(r, levels, lanes, Set.empty)),
            op
          )
      }
    }.flatten
      .next()
  }

  private def beatJson(m: (Seq[Int], Int)): ujson.Value = ujson.Obj("copies" -> m._1, "lane" -> m._2)

  private def csr(n: String, access: String, offset: Int, width: Int): ujson.Value =
    ujson.Obj("name" -> n, "access" -> access, "offset" -> offset, "width" -> width)

  private def bits(n: Int): Int = 32 - Integer.numberOfLeadingZeros(n - 1)

  /** The unit's JSON: a, b, out, A_TYPE and OUT_TYPE after JOBS. */
  private def unitJson(s: Shape): ujson.Obj = {
    def port(name: String, ws: Seq[Int], maps: Seq[(Seq[Int], Int)]) = {
      val p = ujson.Obj(
        "port"  -> name,
        "dir"   -> (if (name == "out") "out" else "in"),
        "dtype" -> s.name(ws.head),
        "lanes" -> s.lanes
      )
      if (ws.size > 1) p("dtypes") = ws.map(s.name)
      if (maps.nonEmpty) p("beat") = beatJson(maps.head)
      if (maps.nonEmpty && ws.size > 1) p("beats") = maps.map(beatJson)
      p
    }
    val u                                                            = ujson.Obj(
      "name"     -> "acc",
      "brm"      -> "simd",
      "datapath" -> "SimdLanes",
      "ports"    -> ujson.Obj(
        "a"   -> port("a", s.aW, s.aMaps),
        "b"   -> port("b", Seq(s.w0), s.bMap.toSeq),
        "out" -> port("out", s.outW, s.outMaps)
      ),
      "opType"   -> s.name(s.w0),
      "params"   -> ujson.Obj("op" -> s.op),
      "timing"   -> ujson.Obj("latency" -> 0, "ii" -> 1, "span" -> 1),
      "csrs"     -> ujson.Arr(csr("A_TYPE", "rw", 2, bits(s.aW.size)), csr("OUT_TYPE", "rw", 3, bits(s.outW.size)))
    )
    if (s.copied) u("copies") = s.levels
    u
  }

  /** One accelerator of one group holding `unit`, its inputs a and b, its output out, the group's CSRs around the
    * unit's.
    */
  private def specJson(unit: ujson.Obj): ujson.Obj = {
    val u     = unit("name").str
    val after = 2 + unit("csrs").arr.size
    val group = ujson.Obj(
      "name"  -> u,
      "csrs"  -> ujson.Arr(
        csr("START", "rw", 0, 1),
        csr("JOBS", "rw", 1, 32),
        csr("STATUS", "ro", after, 2),
        csr("BUSY_COUNTER", "ro", after + 1, 32)
      ),
      "units" -> ujson.Arr(unit),
      "links" -> ujson.Arr()
    )
    ujson.Obj(
      "design_point" -> "retype",
      "tag"          -> "retype",
      "accelerators" -> ujson.Arr(
        ujson.Obj(
          "name"    -> u,
          "inputs"  -> ujson.Arr(s"$u.a", s"$u.b"),
          "outputs" -> ujson.Arr(s"$u.out"),
          "groups"  -> ujson.Arr(group)
        )
      )
    )
  }

  private def parse(j: ujson.Value): AcceleratorSpec = AcceleratorSpec.parse(ujson.write(j))

  /** One run: its JOBS, a's and out's types, a's and b's elements per beat. */
  private case class Run(jobs: Int, ta: Int, tout: Int, a: Seq[Seq[BigInt]], b: Seq[Seq[BigInt]])

  private def run(r: Rand, s: Shape): Unit = {
    val spec   = parse(specJson(unitJson(s)))
    val w0     = s.w0
    val width  = s.aPos(0).distinct.size * w0 // the widest beat, whole words
    val oWidth = s.outPos(0).size * w0
    val bElems = s.bPos.max + 1
    val runs   = Seq.fill(r.between(2, 4)) {
      val jobs = r.between(1, 4)
      val ta   = r.between(0, s.aW.size - 1)
      Run(
        jobs,
        ta,
        r.between(0, s.outW.size - 1),
        Seq.fill(jobs)(Seq.fill(s.aPos(ta).max + 1)(r.word(s.aW(ta)))),
        Seq.fill(jobs)(Seq.fill(bElems)(r.word(w0)))
      )
    }
    // a's beats: the type's elements, junk in the words past them
    val aBeats = runs.flatMap { x =>
      val w = s.aW(x.ta)
      x.a.map { e =>
        val low = e.size * w
        LaneBits.pack(e, w) | (if (low < width) BigInt(width - low, r.rng) << low else BigInt(0))
      }
    }
    val bBeats = runs.flatMap(_.b.map(LaneBits.pack(_, w0)))
    def value(v: BigInt, w: Int): BigInt = if (s.signed) LaneBits.signed(v, w) else v & LaneBits.mask(w)
    // NB (D231): the unit's element pos_0 is the stream's pos_t, extended by the type's signedness; the writer's
    // element pos_t the low bits of the unit's at pos_0, every other bit 0
    val want         = runs.flatMap { x =>
      val (pa0, pat, pb) = (s.aPos(0), s.aPos(x.ta), s.bPos)
      val (po0, pot)     = (s.outPos(0), s.outPos(x.tout))
      val wt             = s.outW(x.tout)
      x.a.zip(x.b).map { case (a, b) =>
        val unitA = Array.fill[BigInt](pa0.max + 1)(0)
        for (i <- pa0.indices) unitA(pa0(i)) = value(a(pat(i)), s.aW(x.ta))
        val res = pa0.indices.map { i =>
          val (p, q) = (unitA(pa0(i)), value(b(pb(i)), w0))
          (s.op match {
            case "add" => p + q
            case "sub" => p - q
            case "min" => p min q
            case _     => p max q
          }) & LaneBits.mask(w0)
        }
        val out = Array.fill[BigInt](oWidth / wt)(0)
        for (i <- res.indices) out(if (x.tout == 0) po0(i) else pot(i)) = res(i) & LaneBits.mask(wt)
        LaneBits.pack(out.toSeq, wt)
      }
    }
    val clue         = s"$s; runs ${runs.map(x => s"JOBS ${x.jobs} a ${x.ta} out ${x.tout}").mkString(", ")}"
    val (gap, stall) = (r.probability(), r.probability())
    test(new ShellHarness(spec)) { dut =>
      assert(dut.io.readers == Seq(width, math.max(64, bElems * w0)) && dut.io.writers == Seq(oWidth), clue)
      val d = new ShellDriver(
        dut,
        Seq(Source.random(aBeats, gap, r), Source.random(bBeats, gap, r)),
        Seq(Sink.random(stall, r))
      )
      def config(x: Run): Unit = {
        d.write(dut.csr("JOBS"), x.jobs)
        d.write(dut.csr("A_TYPE"), x.ta)
        d.write(dut.csr("OUT_TYPE"), x.tout)
      }
      config(runs.head)
      assert(d.read(dut.csr("A_TYPE")) == runs.head.ta && d.read(dut.csr("OUT_TYPE")) == runs.head.tout, clue)
      for ((x, i) <- runs.zipWithIndex) {
        d.write(dut.csr("START"), 1)
        // the next run's types written at once (held while this one is busy) or after it ends
        if (r.chance(0.5)) while ((d.read(dut.csr("STATUS")) & 1) != 0) {}
        runs.lift(i + 1).foreach(config)
      }
      while ((d.read(dut.csr("STATUS")) & 1) != 0) {}
      assert(d.taken == Seq(aBeats.size, bBeats.size), s"$clue: beats taken ${d.taken}")
      val got = d.outputs(0)
      assert(got.size == want.size, s"$clue: ${got.size} beats out, want ${want.size}")
      for (((g, w), k) <- got.zip(want).zipWithIndex)
        assert(g == w, s"$clue: beat $k is ${g.toString(16)}, want ${w.toString(16)}")
    }
  }

  behavior of "a port of several dtypes in the shell"

  for (seed <- Seeds()) {
    it should s"retype a and out by their TYPE CSRs on a unit without copies (seed $seed)" in Seeds.run(seed) { r =>
      for (_ <- 0 until 3) run(r, draw(r, copied = false))
    }
    it should s"retype a and out by their beat maps on a copied unit (seed $seed)" in Seeds.run(seed) { r =>
      for (_ <- 0 until 3) run(r, draw(r, copied = true))
    }
  }

  /** The contract's example, GEMM1's `mul`: copies [8, 8], 8 lanes, a at int16 and int8. */
  private val gemm = ujson.read(
    """{"name": "mul", "brm": "simd", "datapath": "SimdLanes", "opType": "int16", "params": {"op": "mul"},
      |"timing": {"latency": 0, "ii": 1, "span": 1}, "copies": [8, 8],
      |"ports": {
      | "a": {"port": "a", "dir": "in", "dtype": "int16", "dtypes": ["int16", "int8"], "lanes": 8,
      |       "beat": {"copies": [8, 0], "lane": 1},
      |       "beats": [{"copies": [8, 0], "lane": 1}, {"copies": [8, 0], "lane": 1}]},
      | "b": {"port": "b", "dir": "in", "dtype": "int16", "lanes": 8, "beat": {"copies": [0, 8], "lane": 1}},
      | "out": {"port": "out", "dir": "out", "dtype": "int16", "lanes": 8, "beat": {"copies": [64, 8], "lane": 1}}},
      |"csrs": [{"name": "A_TYPE", "access": "rw", "offset": 2, "width": 1}]}""".stripMargin
  )

  it should "read the contract's GEMM1 example: A_TYPE of 1 bit, 16 channels at int16, the int8 task's first 8" in {
    val u = parse(specJson(gemm.asInstanceOf[ujson.Obj])).unit("mul")
    val a = u.port("a")
    assert(a.typed                              && u.typeCsr("a").map(c => (c.name, c.width)).contains(("A_TYPE", 1)))
    assert(u.typeCsr("b").isEmpty               && u.typeCsr("out").isEmpty)
    assert(a.elements(u.copies) * 16 / 64 == 16 && (a.positionsOf(1, u.copies).max + 1) * 8 / 64 == 8)
  }

  /** The non-copied unit of int32 and int16 at 4 lanes, edited by `f`: the reason refused. */
  private def refused(f: ujson.Value => Unit): String = {
    val s = Shape(true, Seq(32, 16), Seq(32, 16), Nil, 4, Nil, None, Nil, "add")
    val j = specJson(unitJson(s))
    f(j("accelerators")(0)("groups")(0)("units")(0))
    intercept[IllegalArgumentException](parse(j)).getMessage
  }

  private def a(j: ujson.Value): ujson.Value = j("ports")("a")

  it should "refuse dtypes out of order, of mixed signedness, of one type, or not led by the dtype" in {
    assert(refused(j => a(j)("dtypes") = Seq("int16", "int32")).contains("widest first"))
    assert(refused(j => a(j)("dtypes") = Seq("int32", "uint16")).contains("all intN or all uintN"))
    assert(refused(j => a(j)("dtypes") = Seq("int32", "int32")).contains("strictly decreasing"))
    assert(refused(j => a(j)("dtypes") = Seq("int32")).contains("2 or more"))
    assert(refused(j => a(j)("dtype") = "int16").contains("the first the dtype"))
  }

  it should "refuse dtypes on a sliced, broadcast or held port, a TYPE CSR misplaced or too wide, beats uncopied" in {
    assert(refused(j => a(j)("d_in") = 2).contains("give it one dtype"))
    assert(refused(j => a(j)("broadcast") = true).contains("give it one dtype"))
    assert(refused(j => a(j)("hold") = true).contains("give it one dtype"))
    assert(refused(j => j("csrs") = ujson.Arr(j("csrs")(1), j("csrs")(0))).contains("in port order"))
    assert(refused(j => j("csrs")(0)("width") = 2).contains("of 1 bits"))
    assert(
      refused(j => a(j)("beats") = ujson.Arr(beatJson((Nil, 1)), beatJson((Nil, 1)))).contains("the first its beat")
    )
  }

  it should "refuse a narrow beat short of a word, and dtypes on a link, a fork or a halo" in {
    assert(refused(j => a(j)("lanes") = 2).contains("whole 64-bit words"))
    val s    = Shape(true, Seq(32, 16), Seq(32, 16), Nil, 4, Nil, None, Nil, "add")
    val spec = parse(specJson(unitJson(s)))
    val g    = spec.groups.head
    val link = AcceleratorSpec.LinkSpec("l", "acc" -> "out", "acc" -> "b", 0)
    assert(
      intercept[IllegalArgumentException](spec.copy(groups = Seq(g.copy(links = Seq(link))))).getMessage
        .contains("on a link")
    )
    assert(
      intercept[IllegalArgumentException](spec.copy(forks = Seq(Seq("acc" -> "a", "acc" -> "b")))).getMessage
        .contains("forked")
    )
    val halo = AcceleratorSpec.HaloSpec("h", Seq("acc" -> "b", "acc" -> "a"))
    assert(
      intercept[IllegalArgumentException](spec.copy(groups = Seq(g.copy(halos = Seq(halo))))).getMessage
        .contains("halo tap")
    )
  }

  it should "refuse a copied port whose first beat map is not its beat, or without beats" in {
    val s = Shape(
      false,
      Seq(16, 8),
      Seq(16, 8),
      Seq(2, 2),
      2,
      Seq((Seq(2, 4), 1), (Seq(2, 4), 1)),
      Some((Seq(2, 4), 1)),
      Seq((Seq(2, 4), 1), (Seq(4, 2), 1)),
      "add"
    )
    val j = specJson(unitJson(s))
    j("accelerators")(0)("groups")(0)("units")(0)("ports")("a")("beat") = beatJson((Seq(4, 2), 1))
    assert(intercept[IllegalArgumentException](parse(j)).getMessage.contains("the first its beat"))
    j("accelerators")(0)("groups")(0)("units")(0)("ports")("a")("beat") = beatJson((Seq(2, 4), 1))
    val out = parse(j).unit("acc").port("out")
    assert(out.positionsOf(0, Seq(2, 2)) == Seq(0, 1, 4, 5, 2, 3, 6, 7) && out.positionsOf(1, Seq(2, 2)) == (0 until 8))
    j("accelerators")(0)("groups")(0)("units")(0)("ports")("a").obj.remove("beats")
    assert(intercept[IllegalArgumentException](parse(j)).getMessage.contains("needs one beat map per dtype"))
  }
}
