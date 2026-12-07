package snax.forge

import java.nio.file.{Files, Paths}

/** snax-gvsoc's datapath vectors (`tests/snax/datapath/vectors.txt`, written from NumPy by that folder's `gen.py`; its
  * README gives the format), the numbers both sides check their datapaths on: per test a catalogue datapath, its params
  * and per step its enables, its inputs and the output its eval gives before the clock edge. Read from the folder
  * `SNAX_GVSOC_DATAPATH_VECTORS` names (e.g. `gvsoc/snax-gvsoc/tests/snax/datapath`); without it a spec cancels.
  * snax-gvsoc's `tb.cpp` reads the same file the same way.
  */
object SnaxDatapathVectors {

  val Env = "SNAX_GVSOC_DATAPATH_VECTORS"

  /** One step: fire, first, read, lane, en, load, wslot, rslot, a bank's row and drain (0 without), and a pipelined
    * SimdLanes' adv (a last column, or else en); each input's lanes; the output's lanes; the CSR slots set before it
    * (`set SLOT V` lines: SimdLanes' `k`, `k1`, `k2`, `k3`, `d`, `lo`, `hi` from their pins).
    */
  case class Step(
    fire:  Boolean,
    first: Boolean,
    read:  Boolean,
    lane:  Int,
    en:    Boolean,
    load:  Boolean,
    wslot: Int,
    rslot: Int,
    ins:   Seq[Seq[BigInt]],
    out:   Seq[BigInt],
    sets:  Seq[(String, BigInt)] = Seq.empty,
    row:   Int                   = 0,
    drain: Int                   = 0,
    adv:   Option[Boolean]       = None
  )

  case class Test(name: String, datapath: String, header: Map[String, Seq[String]], steps: Seq[Step]) {

    /** The datapath's params as the catalogue names them (`Datapaths`), from the test's header. */
    def params: Map[String, ujson.Value] = {
      def one(k: String) = header(k).head
      def baked(k: String): ujson.Value =
        header.get(k).filter(_ != Seq("csr")).map(v => ujson.Str(v.head)).getOrElse(ujson.Null)
      val ins = header("in")
      datapath match {
        case "SimdLanes"        =>
          Map(
            "inTypes" -> ujson.Arr.from(ins),
            "opType"  -> ujson.Str(one("optype")),
            "outType" -> ujson.Str(one("out")),
            "lanes"   -> ujson.Num(one("lanes").toInt),
            "op"      -> ujson.Str(one("op")),
            "streams" -> ujson.Num(ins.size),
            // one input's constant, as its decimal text: exact at every int64 (Datapaths.const)
            "k"       -> header.get("k").map(v => ujson.Str(v.head)).getOrElse(ujson.Null),
            // axpby's and axpbypcz's k1, k2 and k3: baked (decimal) or `csr`, read from its pin
            "k1"      -> baked("k1"),
            "k2"      -> baked("k2"),
            "kCsr"    -> ujson.Bool(header.contains("kcsr")),
            "k1Csr"   -> ujson.Bool(header.get("k1").contains(Seq("csr"))),
            "k2Csr"   -> ujson.Bool(header.get("k2").contains(Seq("csr"))),
            "k3"      -> baked("k3"),
            // the divisor d, the bounds lo and hi (threshold's hi): baked, or requant's, qmul's and rqadd's `csr`
            "d"       -> baked("d"),
            "lo"      -> baked("lo"),
            "hi"      -> baked("hi"),
            "k3Csr"   -> ujson.Bool(header.get("k3").contains(Seq("csr")))
          ) ++ Seq("d", "lo", "hi").collect {
            case s if header.get(s).contains(Seq("csr")) => s"${s}Csr" -> ujson.Bool(true)
          } ++ header.get("stages").map(v => "stages" -> ujson.Num(v.head.toInt)) // pipelined: its latency
        case "TreeAccumulate"   =>
          Map(
            "inType"  -> ujson.Str(ins.head),
            "outType" -> ujson.Str(one("out")),
            "lanes"   -> ujson.Num(one("lanes").toInt),
            "op"      -> ujson.Str(one("op")),
            "seed"    -> ujson.Bool(header.get("seed").contains(Seq("1")))
          )
        case "Mac"              =>
          // a seeded Mac's vectors name the seed's type too (the C++ reader needs it); the block names a and b
          val seeded = header.get("seed").contains(Seq("1"))
          Map(
            "inTypes"    -> ujson.Arr.from(if (seeded) ins.take(2) else ins),
            "opType"     -> ujson.Str(one("optype")),
            "outType"    -> ujson.Str(one("out")),
            "lanes"      -> ujson.Num(one("lanes").toInt),
            "accumulate" -> ujson.Bool(one("accumulate") == "1"),
            "regOut"     -> ujson.Bool(one("regOut") == "1"),
            "seed"       -> ujson.Bool(header.get("seed").contains(Seq("1"))),
            "rows"       -> ujson.Num(header.get("rows").fold(1)(_.head.toInt)) // a bank's, else 1
          )
        case "SerialAccumulate" =>
          Map(
            "inType"  -> ujson.Str(ins.head),
            "outType" -> ujson.Str(one("out")),
            "lanes"   -> ujson.Num(one("lanes").toInt),
            "seed"    -> ujson.Bool(header.get("seed").contains(Seq("1")))
          ) ++ header.get("op").map(v => "op" -> ujson.Str(v.head)) // add where absent
        case "LaneAccumulate"   =>
          Map(
            "inType"  -> ujson.Str(ins.head),
            "outType" -> ujson.Str(one("out")),
            "lanes"   -> ujson.Num(one("lanes").toInt)
          )
        case "LinkBuffer"       =>
          Map(
            "depth" -> ujson.Num(one("depth").toInt),
            "lanes" -> ujson.Num(one("lanes").toInt),
            "dtype" -> ujson.Str(one("out"))
          )
        case "HaloLink"         =>
          Map(
            "taps"  -> ujson.Num(one("taps").toInt),
            "lanes" -> ujson.Num(one("lanes").toInt),
            "dtype" -> ujson.Str(one("out"))
          )
        case other              => throw new IllegalArgumentException(s"$name: no datapath $other")
      }
    }
  }

  private def numbers(text: String): Seq[BigInt] = text.trim.split("\\s+").filter(_.nonEmpty).map(BigInt(_)).toSeq

  def parse(text: String): Seq[Test] = {
    var tests  = Vector.empty[Test]
    var header = Map.empty[String, Seq[String]]
    var steps  = Vector.empty[Step]
    var name   = ""
    var sets   = Vector.empty[(String, BigInt)]
    def close(): Unit = if (name.nonEmpty) tests :+= Test(name, header("datapath").head, header, steps)
    for (raw <- text.linesIterator) {
      val line = raw.takeWhile(_ != '#').trim
      if (line.nonEmpty) line.split("\\s+").toList match {
        case "test" :: n :: Nil     => close(); name = n; header = Map.empty; steps = Vector.empty
        case "set" :: k :: v :: Nil => sets :+= k  -> BigInt(v)
        case "step" :: _            =>
          val Array(head, rest) = line.stripPrefix("step").split(":", 2)
          val Array(ins, out)   = rest.split("=>", 2)
          val e                 = head.trim.split("\\s+").map(_.toInt)
          steps :+= Step(
            e(0) == 1,
            e(1) == 1,
            e(2) == 1,
            e(3),
            e(4) == 1,
            e(5) == 1,
            e(6),
            e(7),
            ins.split(";").toSeq.map(numbers),
            numbers(out),
            sets,
            if (e.length >= 10) e(8) else 0,
            if (e.length >= 10) e(9) else 0,
            Option.when(e.length % 2 == 1)(e.last == 1) // the step's adv column
          )
          sets = Vector.empty
        case k :: vs                => header += k -> vs
        case Nil                    =>
      }
    }
    close()
    tests
  }

  /** Every test of `vectors.txt` in the folder `Env` names; None when it is not set. */
  def all: Option[Seq[Test]] =
    sys.env.get(Env).map(dir => parse(Files.readString(Paths.get(dir).resolve("vectors.txt"))))
}
