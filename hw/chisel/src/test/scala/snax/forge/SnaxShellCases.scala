package snax.forge

import java.nio.file.Path

/** snax-gvsoc's `SnaxShell` cases, the hand-worked half of the shell cross-check between snax-gvsoc and Chisel, as
  * `SnaxUnitCases` is the unit's.
  *
  * The case files (`tests/snax/shell/cases/`, one `.txt` each, in that folder's `tb.cpp` format: header lines, then
  * `cycles` and one line per cycle; the folder's README) are worked by hand from `SnaxShell`'s rule
  * (`snax/snax_shell.hpp`, one group's CSRs); snax-gvsoc's `tb.cpp` steps the rule with the unit's against them, and
  * `ShellCasesSpec` drives a Chisel shell wrapper through the same files. They are read from the folder
  * `SNAX_GVSOC_SHELL_CASES` names (e.g. `gvsoc/snax-gvsoc/tests/snax/shell/cases`); without it a spec cancels (the
  * submodule not checked out). CI's chisel job sets it to the submodule's cases.
  */
object SnaxShellCases {

  val Env = "SNAX_GVSOC_SHELL_CASES"

  /** A cycle's CSR access: a write of `value` to `offset`, a read of `offset`, none, or the write of an earlier line
    * still held.
    */
  sealed trait Access
  case class Write(offset: Int, value: BigInt) extends Access
  case class Read(offset: Int)                 extends Access
  case object NoAccess                         extends Access
  case object Held                             extends Access

  /** One cycle line: each input's valid, the output's ready, the access, its expected result (a write's answer cycle, a
    * read's value; None for `-` and `.`) and the expected STATUS (bit 0 busy, bit 1 done).
    */
  case class Cycle(valids: Seq[Boolean], ready: Boolean, access: Access, result: Option[BigInt], status: Int)

  /** A case: the group's read-write CSRs (`csrs`: START, JOBS, the units'; STATUS and BUSY_COUNTER follow), its unit
    * and the widths (`job_width` for JOBS and JOB_BEATS, `busy_counter_width` for BUSY_COUNTER; 32 by default); a
    * unit's scalar CSR (any other name, `K1`, `K1_LO`, `K1_HI`) has its own width (`NAME:W`, `scalarWidths`, else
    * job_width); `words`, the words each started run sends the unit (JOBS, the JOB_BEATS or 1, the scalars), which
    * snax-gvsoc's tb checks. A halo case (`halo T W`) is the row blur's group, W uint8 lanes fed through a halo link of
    * T taps from its one reader, through a slicer of `din` pops a word when above 1; `data` the source's elements in
    * stream order, `outs` each pushed beat's W elements.
    */
  case class Case(
    name:             String,
    csrs:             Seq[String],
    latency:          Int,
    ii:               Int,
    inputs:           Int,
    cycles:           Seq[Cycle],
    jobWidth:         Int                = 32,
    busyCounterWidth: Int                = 32,
    scalarWidths:     Map[String, Int]   = Map.empty,
    words:            Seq[Seq[BigInt]]   = Seq.empty,
    halo:             Option[(Int, Int)] = None,
    din:              Int                = 1,
    data:             Seq[BigInt]        = Seq.empty,
    outs:             Seq[BigInt]        = Seq.empty
  ) {

    /** The unit's scalar CSRs: every read-write CSR but START, JOBS and JOB_BEATS, in CSR order. */
    def scalars: Seq[String] = csrs.drop(2).filter(_ != "JOB_BEATS")

    def status:  Int = csrs.size
    def counter: Int = csrs.size + 1
  }

  private def bit(path: Path, line: String, token: String): Boolean =
    token match {
      case "0" => false
      case "1" => true
      case _   => throw new IllegalArgumentException(s"$path: `$line`: $token is not 0 or 1")
    }

  def parse(path: Path): Case = {
    val (header, rows)   = CaseFile.read(path)
    var csrs             = Seq("START", "JOBS")
    var latency          = 0
    var ii               = 1
    var inputs           = 2
    var jobWidth         = 32
    var busyCounterWidth = 32
    var scalarWidths     = Map.empty[String, Int]
    var words            = Seq.empty[Seq[BigInt]]
    var halo             = Option.empty[(Int, Int)]
    var din              = 1
    var data, outs       = Seq.empty[BigInt]
    for (line <- header) line.split("\\s+").toList match {
      case "csrs" :: "START" :: "JOBS" :: rest =>
        val named = rest.map(_.split(":", 2).toList)
        csrs         = Seq("START", "JOBS") ++ named.map(_.head)
        scalarWidths = named.collect { case n :: w :: Nil => n -> w.toInt }.toMap
      case "words" :: ws if ws.size >= 2 => words :+= ws.map(CaseFile.number)
      case "latency" :: n :: Nil               => latency          = n.toInt
      case "ii" :: n :: Nil                    => ii               = n.toInt
      case "inputs" :: n :: Nil                => inputs           = n.toInt
      case "job_width" :: n :: Nil             => jobWidth         = n.toInt
      case "busy_counter_width" :: n :: Nil    => busyCounterWidth = n.toInt
      case "halo" :: t :: w :: Nil             => halo             = Some(t.toInt -> w.toInt)
      case "din" :: d :: Nil                   => din              = d.toInt
      case "data" :: vs                        => data             = vs.map(CaseFile.number)
      case "outs" :: vs                        => outs             = vs.map(CaseFile.number)
      case _ => throw new IllegalArgumentException(s"$path: `$line` is not a header line")
    }
    val cycles = rows.map { line =>
      val t = line.split("\\s+").toList
      require(t.size >= inputs + 4, s"$path: `$line` is too short")
      val valids           = t.take(inputs).map(bit(path, line, _))
      val ready            = bit(path, line, t(inputs))
      val (access, rest)   = t.drop(inputs + 1) match {
        case "w" :: o :: v :: r => (Write(o.toInt, CaseFile.number(v)), r)
        case "r" :: o :: r      => (Read(o.toInt), r)
        case "-" :: r           => (NoAccess, r)
        case "." :: r           => (Held, r)
        case _                  => throw new IllegalArgumentException(s"$path: `$line`: no access column")
      }
      val (result, status) = rest match {
        case r :: s :: Nil =>
          val res = access match {
            case NoAccess | Held =>
              require(r == "-", s"$path: `$line`: `-` and `.` have no result")
              None
            case _               => Some(CaseFile.number(r))
          }
          (res, s.toInt)
        case _ => throw new IllegalArgumentException(s"$path: `$line`: a result and a STATUS column expected")
      }
      Cycle(valids, ready, access, result, status)
    }
    Case(
      CaseFile.name(path),
      csrs,
      latency,
      ii,
      inputs,
      cycles,
      jobWidth,
      busyCounterWidth,
      scalarWidths,
      words,
      halo,
      din,
      data,
      outs
    )
  }

  /** Every case of the folder `Env` names (`CaseFile.all`). */
  def all: Option[Seq[Case]] = CaseFile.all(Env)(parse)
}
