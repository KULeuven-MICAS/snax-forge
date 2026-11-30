package snax.forge.shell

import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec

import snax.forge.{ForgeTester, Sink, SnaxShellCases, Source}
import snax.forge.SnaxShellCases._
import snax.forge.shell.AcceleratorSpec.CsrSpec

/** The shell cross-check (CONTRACTS, "Accelerator RTL spec"): a group's CSRs in `<tag>_shell_wrapper` (`<tag>_csr`, the
  * group's `<tag>_<group>_ctrl` and its datapath) driven through snax-gvsoc's `SnaxShell` cases (`SnaxShellCases`, read
  * from `SNAX_GVSOC_SHELL_CASES`), which snax-gvsoc's `tb.cpp` checks `snax_shell.hpp`'s rule against.
  *
  * A case's `csrs` line and unit pick the wrapper: `START JOBS` with an SimdLanes unit (L 0, two inputs) is vecadd's
  * (START 0, JOBS 1, STATUS 2, BUSY_COUNTER 3); `START JOBS JOB_BEATS` with a fold (L 1, one input) is vsum's
  * (TreeAccumulate, one lane: START 0, JOBS 1, JOB_BEATS 2, STATUS 3, BUSY_COUNTER 4). Its `job_width` and
  * `busy_counter_width` lines set the widths of JOBS and JOB_BEATS and of BUSY_COUNTER in the wrapper's description.
  * `START JOBS` with three inputs is vecadd's turned into a three-input unit (`threeInputs`): a port `c` read by a
  * third reader, op axpbypcz, d 1. `START JOBS` and a unit's scalar CSRs (`K1`, `K1_LO K1_HI`, `K2`, each `NAME:W`)
  * with an SimdLanes unit is vecadd's turned into axpy's unit (`axpyScalars`): op axpby, its slots read from those CSRs
  * (pin `k1` or `k2`), at their width's type (64 bits for `_LO`/`_HI`), the CSRs after JOBS; with a fold, vsum's with
  * those CSRs after its JOB_BEATS, plain registers (`foldScalars`). The `words` lines are snax-gvsoc's message to its
  * group; here the pins follow the CSRs, which `ShellScalarSpec` checks through the datapath.
  *
  * Each case drives the wrapper cycle by cycle: each input offers a beat from the cycles its valid column is 1 (a
  * Decoupled valid stays up until its beat is taken, so a case may not drop it before), the output is ready as the case
  * says, and the cycle's access is offered to the CSR port (`ShellDriver`; a held write offered again on each `.`
  * line). Every access's result is compared, a write's cycle it was taken in (the CSR manager answers a write when it
  * takes it) and a read's value, and every cycle the STATUS column against the group's pins: bit 0 its `busy` pin, bit
  * 1 done as the pins and the accepted starts give it (set from a cycle the `done` pin is high, the done pulse
  * registered, until the cycle after an accepted start after it). A halo case (`halo T W`) drives the row blur's
  * wrapper (`rowBlur`) the same way, its reader giving the case's `data`, and compares every pushed element with its
  * `outs`. Without the variable the test is canceled.
  */
class ShellCasesSpec extends AnyFlatSpec with ForgeTester {

  private def fixture(c: Case): RtlFixtures.Fixture = {
    val name =
      if (
        c.csrs.take(2) == Seq("START", "JOBS") && !c.csrs.contains("JOB_BEATS") && c.latency == 0 && c.ii == 1 &&
        Seq(2, 3).contains(c.inputs)
      ) "vecadd_v1"
      else if (c.csrs.take(3) == Seq("START", "JOBS", "JOB_BEATS") && c.latency == 1 && c.ii == 1 && c.inputs == 1)
        "vsum_v1"
      else fail(s"${c.name}: no wrapper for csrs ${c.csrs.mkString(" ")}, L ${c.latency}, II ${c.ii}, ${c.inputs} in")
    RtlFixtures.all.find(_.name == name).get
  }

  /** vecadd's description with a third input: the unit's port `c` after `b`, at `a`'s type and lanes, on a third reader
    * after the others (its set's too); op axpbypcz, `(a + b + c) // 1`. Two inputs leave it as it is.
    */
  private def threeInputs(spec: AcceleratorSpec, c: Case): AcceleratorSpec = {
    if (c.inputs != 3) return spec
    val g    = spec.groups.head
    val u    = g.units.head
    val a    = u.port("a")
    val unit = u.copy(
      ports  = u.ports.flatMap { case (b, x) => if (b == "b") Seq(b -> x, "c" -> a.copy(port = "c")) else Seq(b -> x) },
      params = Map("op" -> ujson.Str("axpbypcz"), "d" -> ujson.Num(1))
    )
    val c3   = u.name -> "c"
    spec.copy(
      inputs = spec.inputs :+ c3,
      groups = Seq(g.copy(units = Seq(unit))),
      sets   = spec.sets.map(s => s.copy(inputs = s.inputs :+ c3))
    )
  }

  /** vecadd's description as axpy's with the case's scalar CSRs: op axpby, each CSR's pin its slot (`K1_LO` gives
    * `k1`), the slots at the opType of the widest (int64 for a 64-bit scalar), every port at it; STATUS and
    * BUSY_COUNTER after them.
    */
  private def axpyScalars(spec: AcceleratorSpec, c: Case): AcceleratorSpec = {
    if (c.scalars.isEmpty) return spec
    if (c.csrs.contains("JOB_BEATS")) return foldScalars(spec, c)
    def slot(n: String) = n.stripSuffix("_LO").stripSuffix("_HI").toLowerCase
    val wide  = c.scalars.exists(n => n.endsWith("_LO") || n.endsWith("_HI"))
    val bits  = if (wide) 64 else c.scalars.map(n => c.scalarWidths.getOrElse(n, c.jobWidth)).max.max(8)
    val dtype = s"int${Seq(8, 16, 32, 64).find(_ >= bits).get}"
    val g     = spec.groups.head
    val u     = g.units.head
    val own   = c.scalars.zipWithIndex.map { case (n, i) =>
      CsrSpec(n, "rw", 2 + i, c.scalarWidths.getOrElse(n, c.jobWidth), Some(slot(n)))
    }
    val k     = c.scalars.size
    val unit  = u.copy(
      ports   = u.ports.map { case (b, x) => b -> x.copy(dtype = dtype) },
      opType  = Some(dtype),
      params  = Map("op" -> ujson.Str("axpby")),
      csrs    = own,
      scalars = c.scalars.map(slot).distinct.map(_ -> dtype)
    )
    val csrs  = g.csrs.map(x => if (x.access == "ro") x.copy(offset = x.offset + k) else x)
    spec.copy(groups = Seq(g.copy(csrs = csrs, units = Seq(unit))))
  }

  /** vsum's description with the case's scalar CSRs after its JOB_BEATS, plain registers with no pin (TreeAccumulate
    * has no slot): the case checks their writes and reads, held while the group is busy; STATUS and BUSY_COUNTER after
    * them.
    */
  private def foldScalars(spec: AcceleratorSpec, c: Case): AcceleratorSpec = {
    val g    = spec.groups.head
    val u    = g.units.head
    val at   = u.csrs.map(_.offset).max + 1
    val own  = c.scalars.zipWithIndex.map { case (n, i) =>
      CsrSpec(n, "rw", at + i, c.scalarWidths.getOrElse(n, c.jobWidth))
    }
    val k    = c.scalars.size
    val csrs = g.csrs.map(x => if (x.access == "ro") x.copy(offset = x.offset + k) else x)
    spec.copy(groups = Seq(g.copy(csrs = csrs, units = Seq(u.copy(csrs = u.csrs ++ own)))))
  }

  /** The fixture's description at the case's widths. */
  private def widths(spec: AcceleratorSpec, c: Case): AcceleratorSpec = {
    def w(x: CsrSpec) =
      x.name match {
        case "JOBS" | "JOB_BEATS" => x.copy(width = c.jobWidth)
        case n if x.pin.nonEmpty  => x.copy(width = c.scalarWidths.getOrElse(n, c.jobWidth))
        case "BUSY_COUNTER"       => x.copy(width = c.busyCounterWidth)
        case _                    => x
      }
    spec.copy(groups =
      spec.groups.map(g => g.copy(csrs = g.csrs.map(w), units = g.units.map(u => u.copy(csrs = u.csrs.map(w)))))
    )
  }

  /** A halo case's group, snax-forge's `blur_rows_v1` as `accelerator.json` gives it: one SimdLanes unit of W uint8
    * lanes, `(a + 2 b + c) >> 2` at uint16, its taps `a`, `b`, `c` from a halo link `Y` on its reader (through a slicer
    * of `din` pops a word above 1), its output one beat a push (no packer).
    */
  private def rowBlur(c: Case): AcceleratorSpec = {
    val (taps, w) = c.halo.get
    val names     = "abcdefgh".take(taps).map(_.toString)
    val din       = if (c.din > 1) s""", "d_in": ${c.din}""" else ""
    val ports     = names.zipWithIndex.map { case (n, i) =>
      s""""$n": {"port": "$n", "dir": "in", "dtype": "uint8", "lanes": $w${if (i == 0) din else ""}}"""
    }
    AcceleratorSpec.parse(s"""{"design_point": "case", "tag": "case_blur", "accelerators": [{
      "name": "rowblur", "inputs": ["rowblur.a"], "outputs": ["rowblur.out"], "groups": [{"name": "rowblur",
      "csrs": [{"name": "START", "access": "rw", "offset": 0, "width": 1},
        {"name": "JOBS", "access": "rw", "offset": 1, "width": ${c.jobWidth}},
        {"name": "STATUS", "access": "ro", "offset": 2, "width": 2},
        {"name": "BUSY_COUNTER", "access": "ro", "offset": 3, "width": ${c.busyCounterWidth}}],
      "units": [{"name": "rowblur", "brm": "simd", "datapath": "SimdLanes",
        "ports": {${ports.mkString(", ")}, "out": {"port": "out", "dir": "out", "dtype": "uint8", "lanes": $w}},
        "opType": "uint16", "params": {"op": "axpbypcz", "k2": 2, "d": 4},
        "timing": {"latency": 0, "ii": 1, "span": 1}, "csrs": []}],
      "links": [], "halos": [{"name": "Y", "taps": [${names.map(n => s""""rowblur.$n"""").mkString(", ")}]}]}]}]}""")
  }

  behavior of "a group's CSRs in the shell wrapper against SnaxShell's cases"

  private def run(c: Case): Unit = {
    val f    = if (c.halo.isEmpty) Some(fixture(c)) else None
    val spec = f.map(x => widths(axpyScalars(threeInputs(x.spec, c), c), c)).getOrElse(rowBlur(c))
    val name = f.map(_.name).getOrElse("the row blur")
    // A halo case's source: its elements, W (or a word's 8 through a slicer) a beat, low element first
    val per  = c.halo.map(_._2 * c.din).getOrElse(1)
    def beat(i: Int): BigInt =
      (0 until per).map(e => c.data.lift(i * per + e).getOrElse(BigInt(0)) << (8 * e)).foldLeft(BigInt(0))(_ | _)
    test(new ShellHarness(spec)) { dut =>
      val g       = spec.groups.head
      assert(g.window.map(_.name).take(c.csrs.size) == c.csrs, s"${c.name}: $name's CSRs")
      val sources = (0 until c.inputs).map { k =>
        if (c.halo.isEmpty) new Source(1 << 20, _ => BigInt(0), t => c.cycles(t).valids(k))
        else new Source(c.data.size / per, beat, t => c.cycles(t).valids(k))
      }
      val sinks   = dut.io.writers.map(_ => new Sink(t => c.cycles(t).ready))
      val d       = new ShellDriver(dut, sources, sinks)

      var lastDone   = -1 // the last cycle the done pin was high
      var lastAccept = -1 // the last cycle a start was accepted
      // The write in flight: the cycle it was first offered, its access and the cycle the case answers it in
      var pending: Option[(Int, Write, BigInt)] = None
      for ((cyc, i) <- c.cycles.zipWithIndex) {
        val clue      = s"${c.name}, cycle $i"
        // The clue of an assert is built before the check, so it may not read a pending that is None
        def heldSince = pending.map(_._1).getOrElse(-1)
        for ((src, k) <- sources.zipWithIndex)
          assert(!src.valid || cyc.valids(k), s"$clue: input $k's valid drops before its beat is taken")
        val req  = cyc.access match {
          case Write(o, v) =>
            assert(pending.isEmpty, s"$clue: a write while the one of cycle $heldSince is held")
            Some((o, v, true))
          case Held        =>
            val (_, w, _) = pending.getOrElse(fail(s"$clue: `.` with no held write: it was answered by then"))
            Some((w.offset, w.value, true))
          case Read(o)     =>
            assert(pending.isEmpty, s"$clue: a read while the write of cycle $heldSince is held")
            Some((o, BigInt(0), false))
          case NoAccess    =>
            assert(pending.isEmpty, s"$clue: no access while the write of cycle $heldSince is held")
            None
        }
        val busy = dut.io.bool(s"${g.name}_busy_o").peek().litToBoolean
        if (dut.io.bool(s"${g.name}_done_o").peek().litToBoolean) lastDone = i
        val done            = lastDone >= 0 && lastAccept < lastDone
        val status          = (if (busy) 1 else 0) | (if (done) 2 else 0)
        val (accepted, rsp) = d.tick(req)
        assert(status == cyc.status, s"$clue: STATUS from the pins $status, the case says ${cyc.status}")
        def start(w: Write) = w.offset == 0 && w.value.testBit(0)
        cyc.access match {
          case w: Write =>
            val expected = cyc.result.get
            if (accepted) {
              assert(expected == i, s"$clue: write taken in cycle $i, the case says $expected")
              if (start(w)) lastAccept = i
            } else pending = Some((i, w, expected))
          case Held =>
            val (offered, w, expected) = pending.get
            if (accepted) {
              assert(expected == i, s"$clue: the write of cycle $offered taken in cycle $i, the case says $expected")
              if (start(w)) lastAccept = i
              pending                  = None
            }
          case Read(o) =>
            assert(accepted, s"$clue: read $o not taken")
            val got = rsp.getOrElse(fail(s"$clue: read $o taken but not answered"))
            assert(cyc.result.contains(got), s"$clue: read $o gives $got, the case says ${cyc.result.mkString}")
          case NoAccess =>
        }
      }
      pending.foreach { case (offered, _, expected) =>
        fail(s"${c.name}: the write of cycle $offered still held after the last cycle (the case: taken in $expected)")
      }
      for ((_, w)   <- c.halo) { // each pushed beat's W elements, the row blur's
        val got = d.outputs.head.flatMap(b => (0 until w).map(e => (b >> (8 * e)) & 0xff))
        assert(got == c.outs, s"${c.name}: the pushed elements")
      }
    }
  }

  SnaxShellCases.all match {
    case None      =>
      it should "give every SnaxShell case's results and STATUS" in
        cancel(s"${SnaxShellCases.Env} is not set (snax-gvsoc's tests/snax/shell/cases)")
    case Some(all) =>
      it should "find SnaxShell's cases" in assert(all.nonEmpty, s"no case in ${sys.env(SnaxShellCases.Env)}")
      for (c <- all) it should s"give ${c.name}'s results and STATUS" in run(c)
  }
}
