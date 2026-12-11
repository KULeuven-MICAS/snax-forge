package snax.forge

import java.nio.file.Path

/** snax-gvsoc's group cases (`tests/snax/group/cases/`, the format of that folder's README), the shared half of the
  * group cross-check between snax-gvsoc and Chisel: written from the Control of CONTRACTS, "Accelerator RTL spec" by
  * that folder's `gen.py`, checked against `SnaxGroupRule` by its `tb.cpp`, and driven through `ctrl.GroupCtrl` here,
  * cycle for cycle. Read from the folder `SNAX_GVSOC_GROUP_CASES` names (e.g.
  * `gvsoc/snax-gvsoc/tests/snax/group/cases`); without it a spec cancels.
  */
object SnaxGroupCases {

  val Env = "SNAX_GVSOC_GROUP_CASES"

  /** A unit line; `seed`, its last outer input a fold's seed, one beat per job (`seed 1`); `rows`, a bank's rows (`rows
    * R`, 1 without); `holdBeats`, a unit without a bank that holds, its H (`hold_beats H`); `hold`, its outer inputs
    * read once every `rows` (or H) firings and kept (`hold J`); `parts`, its seed held in that many parts (`parts P`, 0
    * without), loaded once every `seedJobs` jobs (`seed_jobs F`), `ahead` a job ahead into a second register (`ahead
    * 1`); `drain`, its output drained in that many parts (`drain P`, 0 without).
    */
  case class UnitLine(
    name:      String,
    datapath:  String,
    latency:   Int,
    ii:        Int,
    span:      Int,
    t:         Int,
    inputs:    Int,
    seed:      Boolean     = false,
    rows:      Int         = 1,
    hold:      Seq[Int]    = Nil,
    holdBeats: Option[Int] = None,
    parts:     Int         = 0,
    seedJobs:  Int         = 1,
    ahead:     Boolean     = false,
    drain:     Int         = 0
  ) {

    /** The firings a held beat is kept: its bank's rows, or its H. */
    def period: Int = holdBeats.getOrElse(rows)
  }

  /** A cycle line: the outer inputs' valids (unit by unit; a sliced input's its reader's; a forked input's once, at its
    * first unit's place), each output's ready (`readies`, `ready` the first's); per unit fire and give; per buffer its
    * occupancy after the cycle; with `din`, per sliced input whether its slicer took a word (`took`); with `dout`,
    * whether the packer sent a word to the writer (`sent`); per halo whether its link loaded (`loads`); with `parts`,
    * per held seed in unit order whether it popped a part (`pops`); with `drain`, per drained output in unit order
    * whether it sent a part (`drains`); busy.
    */
  case class Cycle(
    valids:    Seq[Boolean],
    readies:   Seq[Boolean],
    fire:      Seq[Boolean],
    give:      Seq[Boolean],
    occupancy: Seq[Int],
    busy:      Boolean,
    sent:      Boolean      = false,
    took:      Seq[Boolean] = Seq.empty,
    loads:     Seq[Boolean] = Seq.empty,
    pops:      Seq[Boolean] = Seq.empty,
    drains:    Seq[Boolean] = Seq.empty
  ) {
    def ready: Boolean = readies.head
  }

  /** A link line: its producer's and its consumer's names, its depth; `hold`, a buffer into a bank taken once a row. */
  case class LinkLine(from: String, to: String, depth: Int, hold: Boolean = false)

  /** A fork buffer line (`forkbuf F TO depth D`): fork `fork`'s beat (its place among the fork lines) through a buffer
    * of `depth` beats into unit `to`.
    */
  case class ForkBufLine(fork: Int, to: String, depth: Int)

  /** A halo line (`halo U input J held H`, or `halo U link held H`): unit `unit`'s taps fed by its outer input `input`
    * (None: its link) through a halo link of `held` beats; its load column after the occupancies.
    */
  case class HaloLine(unit: String, input: Option[Int], held: Int)

  /** A case's own data (`lanes`, `data a`, `data b`, `sums`): the head's inputs, element i · lanes + l lane l of the
    * beat it fires i-th, and each job's expected result; `tb.cpp` checks them through the datapaths.
    */
  case class Data(lanes: Int, a: Seq[BigInt], b: Seq[BigInt], sums: Seq[BigInt])

  /** A unit's lanes and types in a copy case (`lanes U W in T... out T at T [op OP]`): one copy's lanes, its datapath
    * inputs' dtypes (its outer ones but its seed, its links', its seed last), its output's and its op's, its op.
    */
  case class Types(lanes: Int, in: Seq[String], out: String, at: String, op: Option[String])

  /** A copy case's copies (the folder README's `copies`, `lanes`, `beat`, `feed` and `result` lines): the group's
    * levels, per unit its `Types`, per outer port (unit, outer input index; `None` the output) its beat map (strides,
    * lane), per outer input the beats it moves and per unit its pushes, element by element. A port of several types
    * (`dtypes`, `tbeat`, `task`): its types widest first, its beat map at each type but the first, by type index, and
    * the run's type, its feed or result beats of that type.
    */
  case class Copied(
    levels:  Seq[Int],
    types:   Map[String, Types],
    beats:   Map[(String, Option[Int]), (Seq[Int], Int)],
    feeds:   Map[(String, Int), Seq[BigInt]],
    results: Map[String, Seq[BigInt]],
    dtypes:  Map[(String, Option[Int]), Seq[String]]               = Map.empty,
    tbeats:  Map[(String, Option[Int]), Map[Int, (Seq[Int], Int)]] = Map.empty,
    tasks:   Map[(String, Option[Int]), Int]                       = Map.empty
  ) {

    /** A port's beat maps at every type, the first its `beat`'s (one without `dtypes`). */
    def maps(port: (String, Option[Int])): Seq[(Seq[Int], Int)] =
      beats(port) +: dtypes.getOrElse(port, Nil).indices.tail.map(tbeats(port))

    /** A port's run type (0 without `dtypes`). */
    def task(port: (String, Option[Int])): Int = tasks.getOrElse(port, 0)
  }

  /** A case; `forks`, each fork's (unit, outer input) pairs, its first the reader's place (`fork U.I ...`), and
    * `forkBufs` its buffered branches (`forkbuf F TO depth D`, their occupancy after the links'); `outputs`, the sinks
    * in the order of `jobs` and the readies (`outputs U...`; none: the one sink); `jobs`, one per output; `dOut`, its
    * outer output packed that many results to a 64-bit word (`dout`, 1 without), and `words`, the words its packer
    * sends (push n's result -(n + 1)); `dIn`, per sliced input its index among the outer inputs and its pops per word
    * (`din I D`).
    */
  case class Case(
    name:     String,
    units:    Seq[UnitLine],
    links:    Seq[LinkLine],
    jobsAll:  Seq[Int],
    start:    (Int, String),
    runs:     Seq[RunLine],
    cycles:   Seq[Cycle],
    data:     Option[Data],
    dOut:     Int                     = 1,
    words:    Seq[BigInt]             = Seq.empty,
    dIn:      Seq[(Int, Int)]         = Seq.empty,
    forks:    Seq[Seq[(String, Int)]] = Seq.empty,
    outputs:  Seq[String]             = Seq.empty,
    forkBufs: Seq[ForkBufLine]        = Seq.empty,
    halos:    Seq[HaloLine]           = Seq.empty,
    copied:   Option[Copied]          = None
  ) {
    def depths: Seq[Int] = links.map(_.depth)

    /** The first output's JOBS. */
    def jobs: Int = jobsAll.head

    /** Per unit and outer input, its column among the cycle line's valids: a forked input at its first unit's. */
    def place: Seq[Seq[Int]] = {
      var at   = 0
      val cols = scala.collection.mutable.Map.empty[(String, Int), Int]
      units.map { u =>
        (0 until u.inputs).map { j =>
          val first = forks.find(_.tail.contains(u.name -> j)).map(_.head)
          first.flatMap(cols.get).getOrElse { cols(u.name -> j) = at; at += 1; at - 1 }
        }
      }
    }

    /** The cycle line's valid columns. */
    def columns: Int = place.flatten.distinct.size
  }

  /** A unit line's options after its inputs, `[seed 0|1] [rows R] [hold_beats H] [hold J]... [parts P seed_jobs F
    * [ahead 1]] [drain P]`, or None.
    */
  private case class Options(
    seed:     Boolean     = false,
    rows:     Int         = 1,
    hold:     Seq[Int]    = Nil,
    beats:    Option[Int] = None,
    parts:    Int         = 0,
    seedJobs: Int         = 1,
    ahead:    Boolean     = false,
    drain:    Int         = 0
  )
  private def options(rest: List[String]): Option[Options] = {
    val (seed, more)   = rest match {
      case "seed" :: x :: m if x == "0" || x == "1" => (x == "1", m)
      case m                                        => (false, m)
    }
    val (rows, rest2)  = more match {
      case "rows" :: r :: m if r.forall(_.isDigit) => (r.toInt, m)
      case m                                       => (1, m)
    }
    val (beats, holds) = rest2 match {
      case "hold_beats" :: h :: m if h.forall(_.isDigit) => (Some(h.toInt), m)
      case m                                             => (None, m)
    }
    val pairs          = holds.grouped(2).toList
    val (held, seeds)  = pairs.span(_.head == "hold")
    def of(k: String) = seeds.find(_.head == k).map(_(1).toInt)
    val keys = seeds.map(_.head)
    Option.when(
      pairs.forall(p => p.size == 2 && p(1).forall(_.isDigit)) &&
        Seq(Nil, List("parts", "seed_jobs"), List("parts", "seed_jobs", "ahead"))
          .exists(k => keys == k || keys == k :+ "drain")
    )(
      Options(
        seed,
        rows,
        held.map(_(1).toInt),
        beats,
        of("parts").getOrElse(0),
        of("seed_jobs").getOrElse(1),
        of("ahead").contains(1),
        of("drain").getOrElse(0)
      )
    )
  }

  def parse(path: Path): Case = {
    val (header, rows) = CaseFile.read(path)
    var units          = Vector.empty[UnitLine]
    var links          = Vector.empty[LinkLine]
    var forkBufs       = Vector.empty[ForkBufLine]
    var jobs           = Seq(1)
    var forks          = Vector.empty[Seq[(String, Int)]]
    var outputs        = Seq.empty[String]
    var start          = (-1, "")
    var runs           = Vector.empty[RunLine]
    var lanes          = 0
    var data           = Map.empty[String, Seq[BigInt]]
    var dOut           = 1
    var words          = Seq.empty[BigInt]
    var dIn            = Vector.empty[(Int, Int)]
    var halos          = Vector.empty[HaloLine]
    var levels         = Seq.empty[Int]
    var types          = Map.empty[String, Types]
    var beatMaps       = Map.empty[(String, Option[Int]), (Seq[Int], Int)]
    var feeds          = Map.empty[(String, Int), Seq[BigInt]]
    var results        = Map.empty[String, Seq[BigInt]]
    var dtypes         = Map.empty[(String, Option[Int]), Seq[String]]
    var tbeats         = Map.empty[(String, Option[Int]), Map[Int, (Seq[Int], Int)]]
    var tasks          = Map.empty[(String, Option[Int]), Int]
    def tbeat(port: (String, Option[Int]), k: String, rest: List[String]): Unit =
      tbeats += port -> (tbeats.getOrElse(port, Map.empty) + (k.toInt -> beatMap(rest)))
    def beatMap(rest: List[String]): (Seq[Int], Int) = {
      val (strides, lane) = rest.span(_ != "lane")
      require(lane.size == 2 && strides.size == levels.size, s"$path: a beat map `${rest.mkString(" ")}`")
      (strides.map(_.toInt), lane(1).toInt)
    }
    for (line <- header) line.split("\\s+").toList match {
      case "copies" :: cs if cs.nonEmpty                        => levels  = cs.map(_.toInt)
      case "lanes" :: u :: w :: "in" :: rest if levels.nonEmpty =>
        val (ins, more) = rest.span(_ != "out")
        types += u -> (more match {
          case "out" :: o :: "at" :: at :: Nil               => Types(w.toInt, ins, o, at, None)
          case "out" :: o :: "at" :: at :: "op" :: op :: Nil => Types(w.toInt, ins, o, at, Some(op))
          case _ => throw new IllegalArgumentException(s"$path: `$line` is not a lanes line")
        })
      case "beat" :: u :: "in" :: j :: rest                     => beatMaps += (u, Some(j.toInt)) -> beatMap(rest)
      case "beat" :: u :: "out" :: rest                         => beatMaps += (u, None) -> beatMap(rest)
      case "feed" :: u :: j :: vs                               => feeds += (u, j.toInt) -> vs.map(CaseFile.number)
      case "dtypes" :: u :: "in" :: j :: ts if ts.size > 1      => dtypes += (u, Some(j.toInt)) -> ts
      case "dtypes" :: u :: "out" :: ts if ts.size > 1          => dtypes += (u, None) -> ts
      case "tbeat" :: u :: "in" :: j :: k :: rest               => tbeat((u, Some(j.toInt)), k, rest)
      case "tbeat" :: u :: "out" :: k :: rest                   => tbeat((u, None), k, rest)
      case "task" :: u :: "in" :: j :: k :: Nil                 => tasks += (u, Some(j.toInt)) -> k.toInt
      case "task" :: u :: "out" :: k :: Nil                     => tasks += (u, None) -> k.toInt
      case "result" :: u :: vs                                  => results += u -> vs.map(CaseFile.number)
      case "unit" :: n :: d :: "latency" :: l :: "ii" :: ii :: "span" :: s :: "t" :: t :: "inputs" :: i :: rest
          if options(rest).nonEmpty =>
        val o = options(rest).get
        units :+= UnitLine(
          n,
          d,
          l.toInt,
          ii.toInt,
          s.toInt,
          t.toInt,
          i.toInt,
          o.seed,
          o.rows,
          o.hold,
          o.beats,
          o.parts,
          o.seedJobs,
          o.ahead,
          o.drain
        )
      case "link" :: f :: t :: "depth" :: d :: Nil              => links :+= LinkLine(f, t, d.toInt)
      case "link" :: f :: t :: "depth" :: d :: "hold" :: Nil    => links :+= LinkLine(f, t, d.toInt, hold = true)
      case "forkbuf" :: f :: t :: "depth" :: d :: Nil           => forkBufs :+= ForkBufLine(f.toInt, t, d.toInt)
      case "halo" :: u :: "input" :: j :: "held" :: h :: Nil    => halos :+= HaloLine(u, Some(j.toInt), h.toInt)
      case "halo" :: u :: "link" :: "held" :: h :: Nil          => halos :+= HaloLine(u, None, h.toInt)
      case "jobs" :: j if j.nonEmpty                            => jobs    = j.map(_.toInt)
      case "fork" :: ms if ms.nonEmpty                          =>
        forks :+= ms.map { m =>
          val Array(u, i) = m.split("\\.", 2)
          u -> i.toInt
        }
      case "outputs" :: os if os.nonEmpty                       => outputs = os
      case "start" :: c :: a :: Nil                             => start   = (c.toInt, a)
      case "expect" :: "run" :: RunLine.Fields(_, run)          => runs :+= run
      case "lanes" :: l :: Nil                                  => lanes   = l.toInt
      case "data" :: x :: vs if Set("a", "b")(x)                => data += x -> vs.map(CaseFile.number)
      case "sums" :: vs                                         => data += "sums" -> vs.map(CaseFile.number)
      case "dout" :: d :: Nil if Set("2", "4", "8")(d)          => dOut    = d.toInt
      case "words" :: ws                                   => words = ws.map(w => BigInt(w.stripPrefix("0x"), 16))
      case "din" :: i :: d :: Nil if Set("2", "4", "8")(d) => dIn :+= (i.toInt -> d.toInt)
      case _ => throw new IllegalArgumentException(s"$path: `$line` is not a header line")
    }
    require(dOut == 1 || words.nonEmpty, s"$path: dout $dOut without words")
    val buffers = links.count(_.depth > 0) + forkBufs.size
    val shape  = Case("", units, links, jobs, start, Nil, Nil, None, forks = forks, outputs = outputs)
    val ins    = shape.columns
    val outs   = outputs.size max 1
    require(jobs.size == outs, s"$path: jobs $jobs, one per output ($outs)")
    val packed = dOut > 1
    val cycles = rows.map { line =>
      val cols   = line.split("\\|").map(_.trim.split("\\s+").filter(_.nonEmpty).map(_.toInt).toSeq).toSeq
      val sliced = if (dIn.nonEmpty) 1 else 0
      val haloed = if (halos.nonEmpty) 1 else 0
      val held   = units.count(_.parts > 0)
      val popped = if (held > 0) 1 else 0
      val nDrain = units.count(_.drain > 0)
      val dcol   = if (nDrain > 0) 1 else 0
      require(
        cols.size == 2 + units.size + (if (buffers > 0) 1 else 0) + haloed + sliced + popped + dcol +
          (if (packed) 1 else 0),
        s"$path: `$line`"
      )
      require(
        held == 0 || cols(cols.size - 2 - dcol - (if (packed) 1 else 0)).size == held,
        s"$path: `$line`: $held pops"
      )
      require(nDrain == 0 || cols(cols.size - 2 - (if (packed) 1 else 0)).size == nDrain, s"$path: `$line`: drains")
      val after  = 1 + units.size + (if (buffers > 0) 1 else 0) // the load column's place
      val head   = cols.head
      val fg     = cols.slice(1, 1 + units.size)
      require(head.size == ins + outs, s"$path: `$line`: $ins valids and $outs readies")
      Cycle(
        head.take(ins).map(_ == 1),
        head.drop(ins).map(_ == 1),
        fg.map(_(0) == 1),
        fg.map(_(1) == 1),
        if (buffers > 0) cols(1 + units.size) else Seq.empty,
        cols.last.head == 1,
        packed && cols(cols.size - 2).head == 1,
        if (dIn.nonEmpty) cols(after + haloed).map(_ == 1) else Seq.empty,
        if (halos.nonEmpty) cols(after).map(_ == 1) else Seq.empty,
        if (held > 0) cols(after + haloed + sliced).map(_ == 1) else Seq.empty,
        if (nDrain > 0) cols(after + haloed + sliced + popped).map(_ == 1) else Seq.empty
      )
    }
    val own    = Option.when(lanes > 0)(Data(lanes, data("a"), data("b"), data("sums")))
    Case(
      CaseFile.name(path),
      units,
      links,
      jobs,
      start,
      runs,
      cycles,
      own,
      dOut,
      words,
      dIn,
      forks,
      outputs,
      forkBufs,
      halos,
      Option.when(levels.nonEmpty)(Copied(levels, types, beatMaps, feeds, results, dtypes, tbeats, tasks))
    )
  }

  /** Every case of the folder `Env` names (`CaseFile.all`). */
  def all: Option[Seq[Case]] = CaseFile.all(Env)(parse)
}
