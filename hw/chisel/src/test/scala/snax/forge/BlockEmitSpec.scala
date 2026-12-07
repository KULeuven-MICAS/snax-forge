package snax.forge

import java.nio.file.{Files, Path}

import scala.jdk.CollectionConverters._

import org.scalatest.flatspec.AnyFlatSpec

/** `Emit --block NAME --params JSON --out DIR`: one block of every catalogue datapath alone, all in one call as
  * gen-block makes it, each with the ports and pins `blocks.json` gives it on its params and an asynchronous reset on
  * every flop; and the refusals.
  *
  * The ports, read off the top's SystemVerilog header (`SvHeader`): `clock` and `reset`, then per live port of
  * `blocks.json` (its `when` holding on the params) `io_<port>` (a scalar) or `io_<port>_0` to `io_<port>_<lanes - 1>`
  * (a Vec of the params' lanes), or `io_<port>_<t>_<l>` for a Vec of `taps` such Vecs (`HaloLink`'s `taps`), in its
  * direction, and per live pin an input `io_<pin>`, but for a pin of no bits, which firtool leaves out: `LinkBuffer`'s
  * `wslot` and `rslot` at depth 1, `SerialAccumulate`'s `lane` at lanes 1. A registered block (all but `SimdLanes` and
  * the plain `Mac`) has every `always` block of its files on `posedge clock or posedge reset`, a flop with an
  * asynchronous reset; the others none. The stream blocks FifoPacker at its three char configs and FifoSlicer at one
  * word of int32 (1 lane), int16 (1, 2) and int8 (1, 2, 4), and at int32 the very modules `ShellWrapper` holds on a
  * packed output and a sliced input. A `Mac` without `rows` is built at rows 1.
  */
class BlockEmitSpec extends AnyFlatSpec {

  private val Lanes = 8

  /** A block: its datapath, params, the pins of no bits, and whether it holds a register. */
  case class Case(datapath: String, params: ujson.Obj, empty: Set[String], registered: Boolean) {
    val label: String = s"$datapath ${ujson.write(params)}"
  }

  private def i64(n: Int) = ujson.Arr.from(Seq.fill(n)(ujson.Str("int64")))

  /** `o` with `more` after its keys, in that order. */
  private def plus(o: ujson.Obj, more: Seq[(String, ujson.Value)]): ujson.Obj = {
    for ((k, v) <- more) o(k) = v
    o
  }

  /** A SimdLanes block at int64 and `Lanes` lanes, its params in `blocks.json`'s order (as `emitted.json` lists them):
    * each constant baked (a number) or absent (null), each CSR flag.
    */
  private def simd(
    streams: Int,
    op:      String,
    k:       ujson.Value                = ujson.Null,
    k1:      ujson.Value                = ujson.Null,
    k2:      ujson.Value                = ujson.Null,
    kCsr:    Boolean                    = false,
    k1Csr:   Boolean                    = false,
    k2Csr:   Boolean                    = false,
    k3:      ujson.Value                = ujson.Null,
    d:       ujson.Value                = ujson.Null,
    lo:      ujson.Value                = ujson.Null,
    hi:      ujson.Value                = ujson.Null,
    k3Csr:   Boolean                    = false,
    more:    Seq[(String, ujson.Value)] = Nil // stages, dCsr, loCsr, hiCsr, in blocks.json's order
  ): Case =
    Case(
      "SimdLanes",
      plus(
        ujson.Obj(
          "inTypes" -> i64(streams),
          "opType"  -> "int64",
          "outType" -> "int64",
          "lanes"   -> Lanes,
          "op"      -> op,
          "streams" -> streams,
          "k"       -> k,
          "k1"      -> k1,
          "k2"      -> k2,
          "kCsr"    -> kCsr,
          "k1Csr"   -> k1Csr,
          "k2Csr"   -> k2Csr,
          "k3"      -> k3,
          "d"       -> d,
          "lo"      -> lo,
          "hi"      -> hi,
          "k3Csr"   -> k3Csr
        ),
        more
      ),
      Set.empty,
      registered = more.exists(m => m._1 == "stages" && m._2.num > 0)
    )

  private val cases = Seq(
    simd(2, "add"),
    simd(1, "max", k          = 0),
    simd(1, "max", kCsr       = true), // the pin k
    simd(2, "axpby", k1Csr    = true, k2Csr   = true), // the pins k1 and k2
    simd(2, "axpby", k1       = 3), // no pin
    simd(3, "axpbypcz", k2    = 2, d          = 4, k3Csr = true), // the port c and the pin k3
    simd(1, "requant", d      = 1024, lo      = 0, hi    = 127),
    simd(1, "threshold", kCsr = true, hi      = 255),
    simd(2, "iexp", k1        = 11, k2        = 21, k3   = 245),
    simd(1, "recip", k        = 8388608, more = Seq("stages" -> 4)), // the pin adv
    simd(1, "recip", kCsr     = true, more    = Seq("stages" -> 1)),
    simd(2, "qmul", d         = 1024, lo      = -128, hi = 127),
    simd(2, "rqadd", more     = Seq("dCsr" -> true, "loCsr" -> true, "hiCsr" -> true)), // the pins d, lo and hi
    simd(1, "requant", lo     = 0, more       = Seq("stages" -> 2, "dCsr" -> true, "hiCsr" -> true)),
    simd(2, "add", more       = Seq("stages" -> 3))
  ) ++ Seq((false, "add"), (true, "add"), (false, "max"), (true, "max")).map { case (seed, op) =>
    Case( // seeded, the port seed
      "TreeAccumulate",
      ujson.Obj("inType" -> "int64", "outType" -> "int64", "lanes" -> Lanes, "op" -> op, "seed" -> seed),
      Set.empty,
      registered = true
    )
  } ++ Seq(
    (true, false, false, true, 1),
    (true, false, true, true, 1),
    (false, false, false, false, 1),
    (false, true, false, true, 1),
    (true, false, false, true, 4),
    (true, false, true, true, 4) // a seeded bank
  ).map { case (acc, reg, seed, registered, rows) => // seeded, the port seed; banked, the pins row and drain
    Case(
      "Mac",
      ujson.Obj(
        "inTypes"    -> i64(if (acc) 2 else 3),
        "opType"     -> "int64",
        "outType"    -> "int64",
        "lanes"      -> Lanes,
        "accumulate" -> acc,
        "regOut"     -> reg,
        "seed"       -> seed,
        "rows"       -> rows
      ),
      Set.empty,
      registered
    )
  } ++ Seq((1, false, None), (Lanes, false, None), (Lanes, true, None), (Lanes, true, Some("max"))).map {
    case (n, seed, op) =>
      Case(
        "SerialAccumulate",
        plus(
          ujson.Obj("inType" -> "int64", "outType" -> "int64", "lanes" -> n, "seed" -> seed),
          op.map(x => "op" -> ujson.Str(x)).toSeq
        ),
        if (n == 1) Set("lane") else Set.empty,
        registered = true
      )
  } ++ Seq(
    Case(
      "LaneAccumulate",
      ujson.Obj("inType" -> "int64", "outType" -> "int64", "lanes" -> Lanes),
      Set.empty,
      registered = true
    )
  ) ++ Seq(1, 2).map { d =>
    Case(
      "LinkBuffer",
      ujson.Obj("depth" -> d, "lanes" -> Lanes, "dtype" -> "int64"),
      if (d == 1) Set("wslot", "rslot") else Set.empty,
      registered = true
    )
  } ++ Seq((3, 8, "uint8"), (3, 1, "uint8"), (5, 2, "int32")).map { case (t, w, d) => // H 1, 2 and 2
    Case("HaloLink", ujson.Obj("taps" -> t, "lanes" -> w, "dtype" -> d), Set.empty, registered = true)
  }

  /** Every case through one `Emit` call, each into a folder of its own. */
  private lazy val out: Map[Case, Path] = {
    val root = Files.createTempDirectory("emit-block")
    val dirs = cases.zipWithIndex.map { case (c, i) => c -> root.resolve(s"$i-${c.datapath}") }
    Emit.main(dirs.flatMap { case (c, d) =>
      Seq("--block", c.datapath, "--params", ujson.write(c.params), "--out", d.toString)
    }.toArray)
    dirs.toMap
  }

  /** A port's or pin's name and its indices, `taps_2_7` as ("taps", Seq(2, 7)), among the datapath's names. */
  private def indexed(n: String, names: Seq[String]): (String, Seq[Int]) =
    names
      .find(b => n == b || (n.startsWith(b + "_") && n.drop(b.length + 1).split("_").forall(_.matches("\\d+"))))
      .map(b => b -> (if (n == b) Seq.empty else n.drop(b.length + 1).split("_").toSeq.map(_.toInt)))
      .getOrElse(n -> Seq.empty)

  behavior of "Emit --block"

  it should "cover every catalogue datapath" in
    assert(cases.map(_.datapath).toSet == Datapaths.all.map(_.name).toSet)

  for (c <- cases)
    it should s"give ${c.label} blocks.json's ports and pins, an async reset and its file list" in {
      val d       = Datapaths(c.datapath)
      val p       = c.params.value.toMap
      val dir     = out(c)
      val listing = ujson.read(Files.readString(dir.resolve("emitted.json")))
      val top     = listing("top").str
      assert(listing("block").str == c.datapath)
      assert(ujson.write(listing("params")) == ujson.write(c.params))
      val files   = listing("files").arr.map(f => dir.resolve(f.str)).toSeq
      assert(files.forall(Files.isRegularFile(_)) && files.contains(dir.resolve(s"sv/$top.sv")), s"$files")

      // The header, each io_ port grouped by its name without a lane index
      val ports   = SvHeader.ports(dir.resolve(s"sv/$top.sv"), top)
      assert(ports.filter(x => Set("clock", "reset")(x._1)) == Set(("clock", "input", 1), ("reset", "input", 1)))
      val io      = ports.collect { case (n, dir, _) if n.startsWith("io_") => (n.stripPrefix("io_"), dir) }
      val names   = d.ports.map(_.name) ++ d.pins.map(_.name)
      val grouped = io.groupBy { case (n, _) => indexed(n, names)._1 }
      val want    =
        d.ports.filter(x => Datapaths.holds(x.when, p)).map(x => x.name -> x.dir) ++
          d.livePins(p).map(_.name).filterNot(c.empty).map(_ -> "in")
      assert(grouped.keySet == want.map(_._1).toSet, s"$top: ${ports.toSeq.sorted}")
      for ((name, dirn) <- want) {
        val got   = grouped(name)
        assert(got.map(_._2) == Set(s"${dirn}put"), s"$name: $got")
        val idx   = got.map(x => indexed(x._1, names)._2)
        val lanes = (0 until p("lanes").num.toInt).map(Seq(_))
        val taps  = p
          .get("taps")
          .map(t =>
            for {
              k <- 0 until t.num.toInt
              l <- lanes
            } yield k +: l
          )
          .getOrElse(Nil)
        assert(idx == Set(Seq.empty) || idx == lanes.toSet || idx == taps.toSet, s"$name: $got")
      }

      // Every flop on an asynchronous reset
      val always = files
        .filter(_.toString.endsWith(".sv"))
        .flatMap(f => Files.readAllLines(f).asScala.map(_.trim).filter(_.startsWith("always")))
      if (c.registered) {
        assert(always.nonEmpty, s"$top: no flop")
        assert(always.forall(_ == "always @(posedge clock or posedge reset) begin"), s"$top: ${always.distinct}")
      } else assert(always.isEmpty, s"$top: ${always.distinct}")
    }

  /** The stream block FifoPacker at CHAR2's char configs (one lane in, one word out, d_out 2, 4, 8): its top
    * `FifoPacker_n1_<t>_w1` alone in its file, the slice counter on the asynchronous reset and the held slots on none.
    */
  private val packers = Seq("int32" -> "i32", "int16" -> "i16", "int8" -> "i8")

  private lazy val packed: Map[String, Path] = {
    val root = Files.createTempDirectory("emit-packer")
    val dirs = packers.map { case (t, _) => t -> root.resolve(t) }
    Emit.main(dirs.flatMap { case (t, d) =>
      Seq("--block", "FifoPacker", "--params", s"""{"inLanes":1,"laneType":"$t","words":1}""", "--out", d.toString)
    }.toArray)
    dirs.toMap
  }

  for ((t, tag) <- packers)
    it should s"emit FifoPacker at laneType $t alone as FifoPacker_n1_${tag}_w1" in {
      val dir     = packed(t)
      val top     = s"FifoPacker_n1_${tag}_w1"
      val listing = ujson.read(Files.readString(dir.resolve("emitted.json")))
      assert(listing("block").str == "FifoPacker")
      assert(ujson.write(listing("params")) == s"""{"inLanes":1,"laneType":"$t","words":1}""")
      assert(listing("top").str == top)
      assert(listing("modules").arr.map(_.str).toSeq == Seq(top))
      assert(listing("files").arr.map(_.str).toSeq == Seq(s"sv/$top.sv"))
      val ports   = SvHeader.ports(dir.resolve(s"sv/$top.sv"), top)
      assert(ports.filter(x => Set("clock", "reset")(x._1)) == Set(("clock", "input", 1), ("reset", "input", 1)))
      val always  = Files.readAllLines(dir.resolve(s"sv/$top.sv")).asScala.map(_.trim).filter(_.startsWith("always"))
      assert(
        always.toSet == Set("always @(posedge clock) begin", "always @(posedge clock or posedge reset) begin"),
        s"$top: $always"
      )
    }

  it should "emit FifoPacker as the module it is inside an accelerator, byte for byte" in {
    // ShellPackedSpec's accelerator: vsum_v1_1_1's sum at int32, d_out 2, its packer FifoPacker(1, int32, 1)
    val base   = shell.RtlFixtures.all.find(_.name == "vsum_v1_1_1").get.spec
    val spec   = base.copy(groups = base.groups.map { g =>
      g.copy(units = g.units.map { u =>
        u.copy(ports = u.ports.map {
          case ("out", p) => "out" -> p.copy(dtype = "int32", dOut = 2)
          case other      => other
        })
      })
    })
    val inside = Files.createTempDirectory("emit-packed-shell")
    Emit.elaborate(new shell.ShellWrapper(spec), inside, split = true)
    val name = "FifoPacker_n1_i32_w1.sv"
    assert(Files.readString(packed("int32").resolve(s"sv/$name")) == Files.readString(inside.resolve(name)))
  }

  /** The stream block FifoSlicer at one word of each narrow type and every lane count below the word's elements that
    * divides them (d_in 2 to 8): its top `FifoSlicer_w1_<t>_n<lanes>` alone in its file, the full flag and the pop
    * counter on the asynchronous reset and the held word on none.
    */
  private val slicers =
    Seq(
      ("int32", "i32", 1),
      ("int16", "i16", 1),
      ("int16", "i16", 2),
      ("int8", "i8", 1),
      ("int8", "i8", 2),
      ("int8", "i8", 4)
    )

  private lazy val sliced: Map[(String, Int), Path] = {
    val root = Files.createTempDirectory("emit-slicer")
    val dirs = slicers.map { case (t, _, n) => (t, n) -> root.resolve(s"${t}_$n") }
    Emit.main(dirs.flatMap { case ((t, n), d) =>
      Seq("--block", "FifoSlicer", "--params", s"""{"words":1,"laneType":"$t","outLanes":$n}""", "--out", d.toString)
    }.toArray)
    dirs.toMap
  }

  for ((t, tag, n) <- slicers)
    it should s"emit FifoSlicer at laneType $t, $n lane(s) alone as FifoSlicer_w1_${tag}_n$n" in {
      val dir     = sliced(t -> n)
      val top     = s"FifoSlicer_w1_${tag}_n$n"
      val listing = ujson.read(Files.readString(dir.resolve("emitted.json")))
      assert(listing("block").str == "FifoSlicer")
      assert(ujson.write(listing("params")) == s"""{"words":1,"laneType":"$t","outLanes":$n}""")
      assert(listing("top").str == top)
      assert(listing("modules").arr.map(_.str).toSeq == Seq(top))
      assert(listing("files").arr.map(_.str).toSeq == Seq(s"sv/$top.sv"))
      val ports   = SvHeader.ports(dir.resolve(s"sv/$top.sv"), top)
      assert(ports.filter(x => Set("clock", "reset")(x._1)) == Set(("clock", "input", 1), ("reset", "input", 1)))
      assert(ports.exists(_._1 == "io_enable") && ports.exists(_._1 == "io_clear"), s"$top: $ports")
      val always = Files.readAllLines(dir.resolve(s"sv/$top.sv")).asScala.map(_.trim).filter(_.startsWith("always"))
      assert(
        always.toSet == Set("always @(posedge clock) begin", "always @(posedge clock or posedge reset) begin"),
        s"$top: $always"
      )
    }

  it should "emit FifoSlicer as the module it is inside an accelerator, byte for byte" in {
    // ShellSlicedSpec's accelerator: vecadd_v1_1_w1, a and b at int32 d_in 2, each slicer FifoSlicer(1, int32, 1)
    val spec   = shell.RtlFixtures.all.find(_.name == "vecadd_v1_1_w1").get.spec
    val inside = Files.createTempDirectory("emit-sliced-shell")
    Emit.elaborate(new shell.ShellWrapper(spec), inside, split = true)
    val name = "FifoSlicer_w1_i32_n1.sv"
    assert(Files.readString(sliced("int32" -> 1).resolve(s"sv/$name")) == Files.readString(inside.resolve(name)))
  }

  it should "refuse FifoSlicer params whose outLanes does not divide the beat" in
    assertThrows[IllegalArgumentException](Emit.block("FifoSlicer", """{"words":1,"laneType":"int8","outLanes":3}"""))

  it should "refuse FifoPacker params whose inLanes does not divide the beat" in
    assertThrows[IllegalArgumentException](Emit.block("FifoPacker", """{"inLanes":3,"laneType":"int32","words":1}"""))

  private val mac = """{"inTypes":["int64","int64"],"opType":"int64","outType":"int64","lanes":8,"accumulate":true,""" +
    """"regOut":false,"seed":false"""

  it should "take a Mac without its rows at rows 1, the SV and listing of one with rows 1" in {
    val root                        = Files.createTempDirectory("emit-mac-rows")
    val (bare, given)               = (root.resolve("bare"), root.resolve("given"))
    Emit.main(
      Array(
        "--block",
        "Mac",
        "--params",
        mac + "}",
        "--out",
        bare.toString,
        "--block",
        "Mac",
        "--params",
        mac + ""","rows":1}""",
        "--out",
        given.toString
      )
    )
    def read(d: Path)               = {
      val listing = ujson.read(Files.readString(d.resolve("emitted.json")))
      (listing("params"), listing("files").arr.map(f => f.str -> Files.readString(d.resolve(f.str))).toMap)
    }
    val ((p, svBare), (q, svGiven)) = (read(bare), read(given))
    assert(p("rows").num == 1              && ujson.write(p) == ujson.write(q))
    assert(svBare.keySet == svGiven.keySet && svBare.keySet.exists(_.endsWith(".sv")))
    assert(svBare.filter(_._1.endsWith(".sv")) == svGiven.filter(_._1.endsWith(".sv")))
  }

  private val tree = """{"inType":"int64","outType":"int64","lanes":8,"op":"add","seed":false}"""

  for (
    (why, name, json) <- Seq(
      ("an unknown name", "Adder", tree),
      ("a missing param", "TreeAccumulate", """{"inType":"int64","outType":"int64","lanes":8}"""),
      ("an extra param", "TreeAccumulate", """{"inType":"int64","outType":"int64","lanes":8,"op":"add","T":4}"""),
      ("a dtype outside its type", "TreeAccumulate", tree.replace("\"inType\":\"int64\"", "\"inType\":\"int128\"")),
      ("an op outside its type", "TreeAccumulate", tree.replace("add", "mul")),
      ("lanes below its min", "TreeAccumulate", tree.replace("8", "0")),
      ("lanes that are not an int", "TreeAccumulate", tree.replace("8", "2.5")),
      ("lanes that are a bool", "SerialAccumulate", """{"inType":"int64","outType":"int64","lanes":true}"""),
      (
        "a bool that is not one",
        "Mac",
        """{"inTypes":["int64","int64"],"opType":"int64","outType":"int64","lanes":1,"accumulate":1,"regOut":false,""" +
          """"seed":false,"rows":1}"""
      ),
      ("params that are not an object", "TreeAccumulate", "[]")
    )
  )
    it should s"refuse $why" in assertThrows[IllegalArgumentException](Emit.block(name, json))
}
