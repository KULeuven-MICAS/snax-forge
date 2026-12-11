package snax.forge.shell

import java.nio.file.{Files, Path}

/** `accelerator.json` as `Emit --spec` reads it (CONTRACTS, "Accelerator RTL spec"): the one description of a design
  * point's accelerators, written by snax-forge (`snax_forge/gen/accelerator.py`) and checked by it against the datapath
  * catalogue (`hw/chisel/blocks.json`). The file nests accelerators ⊃ groups ⊃ units; the shell is one for the whole
  * design, so the reader flattens it once: the groups in CSR order across the accelerators, the outer inputs and
  * outputs set after set. Nothing is checked again here beyond what construction needs: the offsets as stored,
  * contiguous in CSR order from the shell's first CSR.
  *
  * A forked input is one entry of an accelerator's `inputs`, the list of the ports one reader feeds, the reader's
  * first: `inputs` keeps the reader's port, one per `stream2acc_<k>`, and `forks` every fork's ports; a group's
  * `fork_links` feed some of them through a buffer instead. A group of several chains has a `JOBS_<SINK>` per chain in
  * place of JOBS, in the order of their sinks.
  *
  * A set whose groups share its movers (`share_ports`) has `movers` and `port_mux`: its outer ports at the wrapper are
  * its movers, readers then writers, each `num_channel * 64` bits, in place of its groups' inputs and outputs, which
  * reach the movers through `<tag>_<set>_port_mux` (`PortMux`); its PORT_MUX_SEL is its last CSR.
  */
object AcceleratorSpec {

  /** A CSR: its offset from the shell's first CSR and its width, 1 to 32 bits (START 1, JOBS and JOB_BEATS job_width, a
    * scalar its dtype's bits, 32 a word at 64, STATUS 2, BUSY_COUNTER busy_counter_width); a read gives its bits, the
    * upper ones 0. `pin`: a scalar's datapath pin (`k1`), which the CSR drives (two at 64 bits, low word first).
    */
  case class CsrSpec(name: String, access: String, offset: Int, width: Int, pin: Option[String] = None) {
    require(1 <= width && width <= 32, s"CSR $name: width $width, must be 1 to 32")
  }

  /** A unit's BRM port: the datapath's port, its direction (`in` or `out`), its dtype (NumPy's name), its lanes;
    * `dOut`, on an outer output a packer feeds, its results per 64-bit word (`d_out`, written only when packed, else
    * 1); `dIn`, on an outer input a slicer feeds, its pops per 64-bit word (`d_in`, written only when sliced, else 1);
    * `broadcast`, an outer input whose stream is one lane, given to all its lanes (`broadcast`, written only when
    * true), its `dIn` that one lane's; `hold`, a banked unit's input read once a row and kept, or a unit's with
    * HOLD_BEATS read once every HOLD_BEATS firings (`hold`, written only when true); `carry`, a seed that is the unit's
    * own output carried, 0 on its first CARRY jobs (`carry`, written only when true); `beat`, on a copied unit, its
    * beat map: its copy strides, outermost level first, and its lane stride (`beat {copies, lane}`), lane l of the copy
    * (c_0, ...) at element l · lane + Σ c_i · copies(i) of the port's beat; `dtypes`, a port taking several element
    * types over its tasks, all signed or all unsigned, widest first (`dtypes`, written only with 2 or more; `dtype` is
    * the first, at which the unit is built), and `beats`, on a copied unit, one beat map per type in that order, the
    * first `beat` (an element counted in that type's elements); the task's type is its `<PORT>_TYPE` CSR; `seedParts`,
    * a held seed (`seed_parts`, written only when held, else 0): its beat comes in that many parts, kept in a register
    * for SEED_JOBS jobs, and `seedAhead` the next load's parts taken into a second register during the jobs before it
    * (`seed_ahead`, written only when true); `drainParts`, a drained outer output (`drain_parts`, written only when
    * drained): per type, widest first, the parts its results leave a register in, ceil(w_t / B) for its writer of B
    * 64-bit words.
    */
  case class PortSpec(
    port:       String,
    dir:        String,
    dtype:      String,
    lanes:      Int,
    dOut:       Int                     = 1,
    dIn:        Int                     = 1,
    broadcast:  Boolean                 = false,
    hold:       Boolean                 = false,
    carry:      Boolean                 = false,
    beat:       Option[(Seq[Int], Int)] = None,
    dtypes:     Seq[String]             = Seq.empty,
    beats:      Seq[(Seq[Int], Int)]    = Seq.empty,
    seedParts:  Int                     = 0,
    seedAhead:  Boolean                 = false,
    drainParts: Seq[Int]                = Seq.empty
  ) {
    require(dOut      >= 1, s"port $port: d_out $dOut, must be 1 or more")
    require(dIn       >= 1, s"port $port: d_in $dIn, must be 1 or more")
    require(dOut == 1 || dir == "out", s"port $port: d_out $dOut on an input; only an output is packed")
    require(dIn == 1 || dir == "in", s"port $port: d_in $dIn on an output; only an input is sliced")
    require(!broadcast || dir == "in", s"port $port: a broadcast output; only an input is one")
    require(seedParts >= 0, s"port $port: seed_parts $seedParts; a held seed's parts, 1 or more (absent when not held)")
    require(!seedAhead || seedParts > 0, s"port $port: seed_ahead on a seed not held; give it seed_parts")
    require(drainParts.forall(_ >= 1), s"port $port: drain_parts $drainParts; each type's parts are 1 or more")

    // Several dtypes: as the contract has them, on a port with no slicer, packer, broadcast, hold or carry
    if (dtypes.nonEmpty) {
      val ts = dtypes.map(snax.forge.IntType(_))
      require(
        ts.size > 1 && dtype == dtypes.head && ts.map(_.signed).distinct.size == 1 &&
          ts.zip(ts.tail).forall { case (a, b) => a.width > b.width },
        s"port $port: dtypes ${dtypes.mkString("[", ", ", "]")} with dtype $dtype; give 2 or more types, all intN or " +
          "all uintN, widest first with strictly decreasing widths, the first the dtype"
      )
      require(
        Seq(dIn == 1, dOut == 1, !broadcast, !hold, !carry).forall(identity),
        s"port $port: several dtypes on a sliced, packed, broadcast, held or carried port; give it one dtype"
      )
    }
    require(
      beats.isEmpty || (beats.size == dtypes.size && beats.headOption == beat),
      s"port $port: beats ${beats.map { case (s, l) => AcceleratorSpec.beatText(s, l) }.mkString(", ")}; give one " +
        "beat map per dtype, the first its beat"
    )

    /** Whether it takes several element types, a retyper between its stream and its unit. */
    def typed: Boolean = dtypes.nonEmpty

    /** Each (copy, lane)'s element of a beat of its type `i` (its `dtypes`' index): `beats(i)`'s map on a copied unit,
      * else lane l element l.
      */
    def positionsOf(i: Int, copies: Seq[Int]): Seq[Int] =
      if (i == 0 || beats.isEmpty) positions(copies)
      else AcceleratorSpec.positions(copies, beats(i)._1, beats(i)._2, lanes)

    /** The lanes its reader (or slicer) gives a beat: one for a broadcast, else its lanes. */
    def streamLanes: Int = if (broadcast) 1 else lanes

    /** Each (copy, lane)'s element of its beat, copy-major, the last level fastest, then the lane: its beat map's;
      * without one, its lanes'.
      */
    def positions(copies: Seq[Int]): Seq[Int] =
      beat match {
        case None                  => 0 until lanes
        case Some((strides, lane)) => AcceleratorSpec.positions(copies, strides, lane, lanes)
      }

    /** Its beat's elements: its beat map's on a copied unit, else its stream's lanes. */
    def elements(copies: Seq[Int]): Int = if (beat.isEmpty) streamLanes else positions(copies).max + 1

    /** Its beat's 64-bit words at its type `i` (its `dtypes`' index; 0 without), at least one. */
    def words(i: Int, copies: Seq[Int]): Int = {
      val (n, w) =
        if (i == 0) (elements(copies), snax.forge.IntType(dtype).width)
        else (positionsOf(i, copies).max + 1, snax.forge.IntType(dtypes(i)).width)
      ((n * w + 63) / 64) max 1
    }
  }

  /** Lane l of the copy (c_0, ..., c_n) at l · lane + Σ c_i · strides(i), for each copy (the last level fastest) and
    * lane in turn.
    */
  def positions(copies: Seq[Int], strides: Seq[Int], lane: Int, lanes: Int): Seq[Int] = {
    val at =
      copies.zip(strides).foldLeft(Seq(0)) { case (pos, (n, st)) => pos.flatMap(p => (0 until n).map(p + _ * st)) }
    at.flatMap(p => (0 until lanes).map(p + _ * lane))
  }

  /** A link: from a unit's output BRM port to another unit's input, `(unit, port)` each; depth 0 a wire, >= 1 a buffer
    * of that many beats (`LinkBuffer`, `<tag>_<name>`). The group's graph is checked by `ctrl.GroupDesc`.
    */
  case class LinkSpec(name: String, from: (String, String), to: (String, String), depth: Int)

  /** A fork's buffered branch: `to`, a forked port but its reader's first, fed the fork's beats through a ring of
    * `depth` beats (`LinkBuffer`, `<tag>_<name>`), one pushed each beat the fork takes (`fork_links`, written only when
    * there is one).
    */
  case class ForkLinkSpec(name: String, to: (String, String), depth: Int)

  /** A halo link: the beats reaching `taps.head` (from its reader, or a link) cut into windows for one unit's `taps`,
    * in tap order (`HaloLink`, `<tag>_<name>_halo`, `halos`, written only when there is one); the later taps are in no
    * `inputs` and on no link.
    */
  case class HaloSpec(name: String, taps: Seq[(String, String)])

  case class UnitSpec(
    name:     String,
    brm:      String,
    datapath: String,
    ports:    Seq[(String, PortSpec)],
    opType:   Option[String],
    params:   Map[String, ujson.Value],
    latency:  Int,
    ii:       Int,
    span:     Int,
    csrs:     Seq[CsrSpec],
    scalars:  Seq[(String, String)] = Seq.empty,
    copies:   Seq[Int]              = Seq.empty
  ) {
    // snax-forge's gen.beat, in its words (its gen/accelerator.py's Unit, snax-gvsoc's snax_cfg.py)
    for ((k, p) <- ports) {
      require(
        p.beat.isEmpty == copies.isEmpty && p.beat.forall(_._1.size == copies.size),
        s"gen.beat: unit $name: port $k needs a beat map with one stride per copy level (${AcceleratorSpec.list(copies)})"
      )
      for ((strides, lane) <- p.beat) {
        require(
          p.dir != "out" || !strides.zip(copies).exists { case (st, n) => st == 0 && n > 1 },
          s"gen.beat: unit $name: output $k is shared by copies ${AcceleratorSpec.list(copies)} (beat " +
            s"${AcceleratorSpec.beatText(strides, lane)}); each copy writes its own elements, so its memlet must use " +
            "every copy variable"
        )
        val pos = p.positions(copies).distinct.sorted
        require(
          pos == pos.indices,
          s"gen.beat: unit $name: port $k's beat map ${AcceleratorSpec.beatText(strides, lane)} leaves gaps in the " +
            "beat; each position takes one element"
        )
      }
    }
    for ((k, p) <- ports if p.typed) {
      val what = s"unit $name: port $k of dtypes ${p.dtypes.mkString("[", ", ", "]")}"
      require(k != "seed", s"$what is a seed; give a seed one dtype")
      require(
        p.beats.isEmpty == copies.isEmpty && p.beats.forall(_._1.size == copies.size),
        s"$what needs one beat map per dtype with one stride per copy level (${AcceleratorSpec.list(copies)}) on a " +
          "copied unit, and none without copies"
      )
      val at0 = p.positionsOf(0, copies)
      for (i <- p.dtypes.indices) {
        val at = p.positionsOf(i, copies)
        val w  = snax.forge.IntType(p.dtypes(i)).width
        require(
          at.distinct.sorted == at.distinct.indices && (p.dir != "out" || at.distinct.size == at.size),
          s"$what: its ${p.dtypes(i)} beat map leaves gaps in the beat${if (p.dir == "out") " or shares an element"
            else ""}; each position takes one element"
        )
        require(
          at.indices.forall(x => at.indices.forall(y => at0(x) != at0(y) || at(x) == at(y))),
          s"$what: its ${p.dtypes(i)} beat map splits an element its ${p.dtypes.head} map shares; share the same " +
            "levels at every dtype"
        )
        require(
          (at.max + 1) * w % 64 == 0 && (at.max + 1) * w <= (at0.max + 1) * snax.forge.IntType(p.dtype).width,
          s"$what: a ${p.dtypes(i)} beat of ${at.max + 1} elements is not whole 64-bit words within its " +
            s"${p.dtype} beat; every dtype fills whole words of the widest beat"
        )
      }
    }
    // NB (D226): a held seed as SNAX-GVSoC takes it (its snax_cfg.py's gen.hold_seed), in those words; a copied
    // unit's beat across its copies, one register
    for ((k, p) <- ports if p.seedParts > 0) {
      val bits  = p.elements(copies) * snax.forge.IntType(p.dtype).width
      val words = bits / 64
      val why   =
        if (k != "seed") Some("only a seed is held in parts")
        else if (p.carry) Some("a held seed is not also carried")
        else if (p.hold) Some("a held seed is not also held for a bank row")
        else if (rows > 1) Some(s"a held seed is not a bank's (rows $rows)")
        else if (p.dIn > 1) Some("a held seed is not sliced (d_in)")
        else if (bits % (64 * p.seedParts) != 0)
          Some(s"a held seed of $words 64-bit words in ${p.seedParts} parts; its parts must split its words evenly")
        else None
      for (w <- why) throw new IllegalArgumentException(s"gen.hold_seed: unit $name: port $k: $w")
    }
    // NB (D237): a drained output as SNAX-GVSoC takes it (its snax_cfg.py's gen.drain): a writer of B = w_0 / P_0
    // words, each type's P_t = ceil(w_t / B) parts, w_t a multiple of B or below it; a copied unit's beat across its
    // copies, one register
    for ((k, p) <- ports if p.drainParts.nonEmpty) {
      val w   = (0 until (p.dtypes.size max 1)).map(p.words(_, copies))
      val p0  = p.drainParts.head
      val b   = if (w.head % p0 == 0) w.head / p0 else 0
      val why =
        if (p.dir != "out") Some("only an output is drained")
        else if (rows > 1) Some(s"a drained output is not a bank's (rows $rows)")
        else if (ports.exists(_._2.carry)) Some("a drained output is not a carried unit's")
        else if (p.dOut > 1) Some("a drained output is not packed (d_out)")
        else if (p.drainParts.size != w.size) Some(s"drain_parts ${p.drainParts}: one per type, ${w.size}")
        else if (b == 0) Some(s"its widest beat of ${w.head} 64-bit words in $p0 parts; its parts must split its words")
        else
          w.indices.collectFirst {
            case i if p.drainParts(i) != (w(i) + b - 1) / b || (w(i) % b != 0 && w(i) > b) =>
              s"its ${p.dtypes.lift(i).getOrElse(p.dtype)} beat of ${w(i)} words in ${p.drainParts(i)} parts of $b; " +
                s"give ceil(${w(i)} / $b) parts, its words a multiple of $b or fewer"
          }
      for (x <- why) throw new IllegalArgumentException(s"gen.drain: unit $name: port $k: $x")
    }
    require(
      ports.exists(_._2.seedParts > 0) == csrs.exists(_.name == "SEED_JOBS"),
      s"unit $name: CSRs ${csrs.map(_.name).mkString(", ")}; a held seed's unit has one SEED_JOBS, any other none"
    )

    // Each typed port's <PORT>_TYPE, after the unit's other CSRs, in port order
    private val typeNames = ports.collect { case (k, p) if p.typed => s"${k.toUpperCase}_TYPE" }
    require(
      csrs.takeRight(typeNames.size).map(_.name) == typeNames,
      s"unit $name: CSRs ${csrs.map(_.name).mkString(", ")}; a port of several dtypes needs its <PORT>_TYPE after " +
        s"the unit's other CSRs, in port order (${typeNames.mkString(", ")})"
    )
    for {
      (k, p) <- ports if p.typed
      c      <- typeCsr(k)
    } {
      val bits = 32 - Integer.numberOfLeadingZeros(p.dtypes.size - 1)
      require(
        c.access == "rw" && c.pin.isEmpty && c.width == bits,
        s"unit $name: ${c.name} is ${c.access} of ${c.width} bits; make it rw of $bits bits, " +
          s"ceil(log2(${p.dtypes.size}))"
      )
    }

    /** A typed port's `<PORT>_TYPE` CSR. */
    def typeCsr(brm: String): Option[CsrSpec] =
      if (!port(brm).typed) None else csrs.find(c => c.name == s"${brm.toUpperCase}_TYPE" && c.pin.isEmpty)

    /** Its datapaths: the product of its copy levels, 1 without. */
    def nbCopies: Int = copies.product

    def port(brm: String): PortSpec = ports.find(_._1 == brm).get._2

    /** Its input (output) BRM ports in port order, outer or linked. */
    def inPorts:  Seq[String] = ports.collect { case (b, p) if p.dir == "in" => b }
    def outPorts: Seq[String] = ports.collect { case (b, p) if p.dir == "out" => b }

    /** Its T when fixed at design time: `params.T`, or 1 for a unit without a JOB_BEATS (no fold); None when the start
      * carries it (JOB_BEATS).
      */
    def fixedT: Option[Int] =
      if (csrs.exists(_.name == "JOB_BEATS")) None
      else Some(params.get("T").map(_.num.toInt).getOrElse(1))

    /** A scalar's CSRs, the pin's low word first. */
    def pinned(pin: String): Seq[CsrSpec] = csrs.filter(_.pin.contains(pin))

    /** Its bank's rows (`params.rows`; 1 without a bank). */
    def rows: Int = params.get("rows").map(_.num.toInt).getOrElse(1)

    /** Its held seed's parts, 0 when its seed is not held. */
    def seedParts: Int = ports.map(_._2.seedParts).maxOption.getOrElse(0)

    /** Whether its held seed is loaded ahead. */
    def seedAhead: Boolean = ports.exists(_._2.seedAhead)

    /** Its drained output's parts per type, widest first; empty when not drained. */
    def drainParts: Seq[Int] = ports.map(_._2.drainParts).find(_.nonEmpty).getOrElse(Seq.empty)

    /** Whether it holds without a bank: its HOLD_BEATS CSR, its held inputs kept that many firings. */
    def holdBeats: Boolean = csrs.exists(_.name == "HOLD_BEATS")
  }

  case class GroupSpec(
    name:      String,
    csrs:      Seq[CsrSpec],
    units:     Seq[UnitSpec],
    links:     Seq[LinkSpec],
    forkLinks: Seq[ForkLinkSpec] = Seq.empty,
    halos:     Seq[HaloSpec]     = Seq.empty
  ) {
    private def own(n: String): CsrSpec = csrs.find(_.name == n).get

    /** Its JOBS: JOBS, or with several chains a `JOBS_<SINK>` per chain in the order of their sinks. */
    def jobs: Seq[CsrSpec] = csrs.filter(c => c.access == "rw" && AcceleratorSpec.isJobs(c.name))

    /** Its CSRs in CSR order: START, its JOBS, its units' read-write ones, STATUS, BUSY_COUNTER. */
    def window: Seq[CsrSpec] =
      Seq(own("START")) ++ jobs ++ units.flatMap(_.csrs) ++ Seq(own("STATUS"), own("BUSY_COUNTER"))

    def csr(n: String): Option[CsrSpec] = window.find(_.name == n)

    /** Each JOB_BEATS in unit order: the control unit's `settings` after JOBS. */
    def jobBeats: Seq[CsrSpec] = units.flatMap(_.csrs.filter(_.name == "JOB_BEATS"))

    /** Each bank's ROWS, each carried seed's CARRY, each held seed's SEED_JOBS and each HOLD_BEATS in unit order: the
      * control unit's `settings` after them.
      */
    def rows:     Seq[CsrSpec] = units.flatMap(_.csrs.filter(_.name == "ROWS"))
    def carry:    Seq[CsrSpec] = units.flatMap(_.csrs.filter(_.name == "CARRY"))
    def seedJobs: Seq[CsrSpec] = units.flatMap(_.csrs.filter(_.name == "SEED_JOBS"))
    def holds:    Seq[CsrSpec] = units.flatMap(_.csrs.filter(_.name == "HOLD_BEATS"))
  }

  /** A port of a group on a shared mover: the group, the port `(unit, port)`, its channels (at most the mover's). */
  case class MuxUser(group: String, port: (String, String), numChannel: Int)

  /** A mover of a shared set: `reader<k>` or `writer<k>`, its channels, whether it has `configurable_channel`
    * (`masked`), its users, at most one per group.
    */
  case class MoverSpec(name: String, role: String, numChannel: Int, masked: Boolean, users: Seq[MuxUser]) {
    require(role == "read" || role == "write", s"mover $name: role $role")
    def reader: Boolean = role == "read"
    def width:  Int     = numChannel * 64
  }

  /** A shared set's port mux: its groups in PORT_MUX_SEL's order and PORT_MUX_SEL, the set's last CSR. */
  case class PortMuxSpec(groups: Seq[String], csr: CsrSpec)

  /** A streamer set, one of the file's accelerators: its name, its outer ports, its groups by name, and, shared, its
    * movers and port mux.
    */
  case class SetSpec(
    name:    String,
    inputs:  Seq[(String, String)],
    outputs: Seq[(String, String)],
    groups:  Seq[String],
    movers:  Seq[MoverSpec]      = Seq.empty,
    portMux: Option[PortMuxSpec] = None
  ) {
    def shared:  Boolean        = portMux.nonEmpty
    def readers: Seq[MoverSpec] = movers.filter(_.reader)
    def writers: Seq[MoverSpec] = movers.filterNot(_.reader)
  }

  /** A group's JOBS CSR: JOBS, or a chain's `JOBS_<SINK>`. */
  def isJobs(name: String): Boolean = name == "JOBS" || name.startsWith("JOBS_")

  /** A list of ints as Python writes it, `[8, 8]`, for the sentences the readers share. */
  def list(xs: Seq[Int]): String = xs.mkString("[", ", ", "]")

  /** A beat map as Python writes its tuple, `((8, 0), 1)`. */
  def beatText(strides: Seq[Int], lane: Int): String =
    s"(${if (strides.size == 1) s"(${strides.head},)" else strides.mkString("(", ", ", ")")}, $lane)"

  /** A beat map's JSON, `{copies, lane}`. */
  private def beat(b: ujson.Value): (Seq[Int], Int) = (b("copies").arr.toSeq.map(_.num.toInt), b("lane").num.toInt)

  def parse(text: String): AcceleratorSpec = {
    val d                   = ujson.read(text)
    def csr(c: ujson.Value) =
      CsrSpec(c("name").str, c("access").str, c("offset").num.toInt, c("width").num.toInt, c.obj.get("pin").map(_.str))
    def end(e: String)      = {
      val Array(u, p) = e.split("\\.", 2)
      u -> p
    }
    val accs                = d("accelerators").arr.toSeq
    // An entry: a port, or a fork's ports, the reader's first
    def entries(a: ujson.Value, key: String): Seq[Seq[(String, String)]] =
      a(key).arr.toSeq.map {
        case ujson.Arr(ports) => ports.toSeq.map(e => end(e.str))
        case e                => Seq(end(e.str))
      }
    def outer(key: String) = accs.flatMap(entries(_, key).map(_.head))
    val spec    = AcceleratorSpec(
      d("design_point").str,
      d("tag").str,
      outer("inputs"),
      outer("outputs"),
      accs.flatMap(_("groups").arr.toSeq).map { g =>
        GroupSpec(
          g("name").str,
          g("csrs").arr.toSeq.map(csr),
          g("units").arr.toSeq.map { u =>
            UnitSpec(
              u("name").str,
              u("brm").str,
              u("datapath").str,
              u("ports").obj.toSeq.map { case (k, p) =>
                k -> PortSpec(
                  p("port").str,
                  p("dir").str,
                  p("dtype").str,
                  p("lanes").num.toInt,
                  p.obj.get("d_out").map(_.num.toInt).getOrElse(1),
                  p.obj.get("d_in").map(_.num.toInt).getOrElse(1),
                  p.obj.get("broadcast").exists(_.bool),
                  p.obj.get("hold").exists(_.bool),
                  p.obj.get("carry").exists(_.bool),
                  p.obj.get("beat").map(beat),
                  p.obj.get("dtypes").map(_.arr.toSeq.map(_.str)).getOrElse(Seq.empty),
                  p.obj.get("beats").map(_.arr.toSeq.map(beat)).getOrElse(Seq.empty),
                  p.obj.get("seed_parts").map(_.num.toInt).getOrElse(0),
                  p.obj.get("seed_ahead").exists(_.bool),
                  p.obj.get("drain_parts").map(_.arr.toSeq.map(_.num.toInt)).getOrElse(Seq.empty)
                )
              },
              u.obj.get("opType").map(_.str),
              u("params").obj.toMap,
              u("timing")("latency").num.toInt,
              u("timing")("ii").num.toInt,
              u("timing")("span").num.toInt,
              u("csrs").arr.toSeq.map(csr),
              u.obj.get("scalars").map(_.obj.toSeq.map { case (k, v) => k -> v.str }).getOrElse(Seq.empty),
              u.obj.get("copies").map(_.arr.toSeq.map(_.num.toInt)).getOrElse(Seq.empty)
            )
          },
          g("links").arr.toSeq.map { l =>
            LinkSpec(l("name").str, end(l("from").str), end(l("to").str), l("depth").num.toInt)
          },
          g.obj.get("fork_links").map(_.arr.toSeq).getOrElse(Seq.empty).map { l =>
            ForkLinkSpec(l("name").str, end(l("to").str), l("depth").num.toInt)
          },
          g.obj.get("halos").map(_.arr.toSeq).getOrElse(Seq.empty).map { h =>
            HaloSpec(h("name").str, h("taps").arr.toSeq.map(t => end(t.str)))
          }
        )
      },
      accs.map { a =>
        val movers = a.obj.get("movers").map(_.arr.toSeq).getOrElse(Seq.empty).map { m =>
          MoverSpec(
            m("name").str,
            m("role").str,
            m("num_channel").num.toInt,
            m("masked").bool,
            m("users").arr.toSeq.map(u => MuxUser(u("group").str, end(u("port").str), u("num_channel").num.toInt))
          )
        }
        val mux    = a.obj.get("port_mux").map(x => PortMuxSpec(x("groups").arr.toSeq.map(_.str), csr(x("csr"))))
        require(movers.isEmpty == mux.isEmpty, s"set ${a("name").str}: movers and port_mux come together")
        SetSpec(
          a("name").str,
          entries(a, "inputs").map(_.head),
          entries(a, "outputs").map(_.head),
          a("groups").arr.toSeq.map(_("name").str),
          movers,
          mux
        )
      },
      accs.flatMap(entries(_, "inputs").filter(_.size > 1))
    )
    for (g <- spec.groups) {
      for (l <- g.links if spec.unit(l.from._1).port(l.from._2).drainParts.nonEmpty)
        throw new IllegalArgumentException(
          s"gen.drain: unit ${l.from._1}: port ${l.from._2} is drained but goes over link ${l.name}; a drained " +
            "output is its writer's"
        )
      val copied = g.units.map(u => s"'${u.name}': ${list(u.copies)}").mkString("{", ", ", "}")
      require(
        g.units.map(_.copies).distinct.size == 1,
        s"gen.group: group ${g.name}'s units are copied $copied; the units of a group are copied alike, a link " +
          "joining copy c of one unit to copy c of the next"
      )
      for {
        h <- g.halos
        u = g.units.find(_.name == h.taps.head._1).get if u.copies.nonEmpty
      }
        throw new IllegalArgumentException(
          s"gen.halo: group ${g.name}'s halo ${h.name}: unit ${u.name} has copies ${list(u.copies)}; a halo on a " +
            "copied unit is not modelled yet: make the spatial maps around its lanes temporal (interchange_map), or " +
            "drop the halo (unhalo_read)"
        )
    }
    val offsets = spec.csrs.map(_.offset)
    require(offsets == offsets.indices, s"CSR offsets $offsets in CSR order are not contiguous from 0")
    spec.jobWidth
    spec.busyCounterWidth
    spec
  }

  def load(path: Path): AcceleratorSpec = parse(Files.readString(path))
}

/** The design's accelerators, flattened (the companion's doc): every group in CSR order, every outer port set after
  * set.
  */
case class AcceleratorSpec(
  designPoint: String,
  tag:         String,
  inputs:      Seq[(String, String)],
  outputs:     Seq[(String, String)],
  groups:      Seq[AcceleratorSpec.GroupSpec],
  sets:        Seq[AcceleratorSpec.SetSpec] = Seq.empty,
  forks:       Seq[Seq[(String, String)]]   = Seq.empty
) {
  for {
    g      <- groups
    u      <- g.units
    (k, p) <- u.ports if p.typed
  } {
    val end = u.name -> k
    require(
      !g.links.exists(l => l.from == end || l.to == end) && !forks.exists(_.contains(end)) &&
        !g.halos.exists(_.taps.contains(end)),
      s"unit ${u.name}: port $k of dtypes ${p.dtypes.mkString("[", ", ", "]")} is on a link, forked or a halo tap; " +
        "give it one dtype"
    )
  }

  /** The shared sets' PORT_MUX_SEL CSRs, in set order. */
  def portMuxCsrs: Seq[AcceleratorSpec.CsrSpec] = sets.flatMap(_.portMux.map(_.csr))

  /** Every CSR in CSR order: the groups' windows and each shared set's PORT_MUX_SEL after its last group's. */
  def csrs: Seq[AcceleratorSpec.CsrSpec] = (groups.flatMap(_.window) ++ portMuxCsrs).sortBy(_.offset)

  private def width(what: String, names: String => Boolean): Int = {
    val ws = csrs.filter(c => names(c.name)).map(_.width).distinct
    require(ws.size == 1, s"$what: widths $ws, one width for all")
    ws.head
  }

  /** job_width: the width of every JOBS and JOB_BEATS, one for all, and of the control units' counters. */
  lazy val jobWidth: Int = width("JOBS and JOB_BEATS", n => AcceleratorSpec.isJobs(n) || n == "JOB_BEATS")

  /** busy_counter_width: every BUSY_COUNTER's width. */
  lazy val busyCounterWidth: Int = width("BUSY_COUNTER", _ == "BUSY_COUNTER")

  /** The widest CSR a read can give: the width of `<tag>_csr`'s kept answer. */
  def readWidth: Int = csrs.map(_.width).max

  def units: Seq[AcceleratorSpec.UnitSpec] = groups.flatMap(_.units)

  def unit(name: String): AcceleratorSpec.UnitSpec = units.find(_.name == name).get

  /** Every group's halos; a halo's H, the beats its link holds: ⌈(T − 1) / W⌉, W its first tap's lanes. */
  lazy val halos:                        Seq[AcceleratorSpec.HaloSpec] = groups.flatMap(_.halos)
  def held(h: AcceleratorSpec.HaloSpec): Int                           = {
    val lanes = unit(h.taps.head._1).port(h.taps.head._2).lanes
    (h.taps.size - 1 + lanes - 1) / lanes
  }

  /** The forked ports a fork link feeds, through its buffer. */
  lazy val buffered: Set[(String, String)] = groups.flatMap(_.forkLinks.map(_.to)).toSet

  /** A forked port but its fork's first, to the first's: the ports that take their reader's beat (not through a fork
    * link's buffer).
    */
  lazy val forked: Map[(String, String), (String, String)] =
    forks.flatMap(f => f.tail.filterNot(buffered).map(_ -> f.head)).toMap

  /** The unit's outer input BRM ports in its port order, each with the index of its reader among the outer inputs (a
    * forked port its fork's reader's).
    */
  def ins(unit: String): Seq[(Int, String)] = {
    val own    = inputs.zipWithIndex.collect { case ((u, p), k) if u == unit => k -> p }
    val shared = forked.toSeq.collect { case ((u, p), r) if u == unit => inputs.indexOf(r) -> p }
    val ports  = this.unit(unit).inPorts
    (own ++ shared).sortBy(x => ports.indexOf(x._2))
  }
  def outs(unit: String): Seq[(Int, String)] = outputs.zipWithIndex.collect { case ((u, p), k) if u == unit => k -> p }

  /** The set that holds group `g`'s ports, when it shares its movers. */
  def sharedSet(g: String): Option[AcceleratorSpec.SetSpec] = sets.find(s => s.shared && s.groups.contains(g))
}
