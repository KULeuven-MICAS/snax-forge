package snax.forge.shell

import java.nio.file.{Files, Path}

import scala.jdk.CollectionConverters._

import org.scalatest.flatspec.AnyFlatSpec

import snax.forge.{Emit, SvHeader}

/** Every fixture through `Emit --spec accelerator.json` once, and three checks on what it wrote.
  *
  * The ports: `<tag>_shell_wrapper` has exactly the ports `snax_acc_wrapper.sv.tpl` connects with
  * `snax_disable_csr_manager` (snax_cluster `hw/templates/`, at 05615e4), for the fixture's streamer hjson, and per
  * group `<group>_busy_o` and `<group>_done_o`, which the template leaves unconnected. The template's ports, read off
  * its `snax_disable_csr_manager` branch: `clk_i`, `rst_ni`; per writer mover k (`data_writer_params`)
  * `acc2stream_<k>_data_o` of `num_channel[k] * tcdm_data_width` bits, `_valid_o`, `_ready_i`; per reader mover k
  * `stream2acc_<k>_data_i`, `_valid_i`, `_ready_o`; then `csr_req_addr_i`, `csr_req_data_i` (`RegAddrWidth`,
  * `RegDataWidth`: 32), `csr_req_write_i`, `csr_req_valid_i`, `csr_req_ready_o`, `csr_rsp_data_o` (32),
  * `csr_rsp_valid_o`, `csr_rsp_ready_i`. `tcdm_data_width` is the cluster's `data_width`, 64 on snax_forge. No fixture
  * has reader-writer movers. The wrapper's ports are read from the emitted SystemVerilog's module header (`SvHeader`).
  *
  * The hierarchy is `bundle.json`'s `modules` (CONTRACTS, "Bundle"; snax-forge's `snax_forge/gen/bundle.py`,
  * `module_tree`, which writes it from `accelerator.json` without elaborating): `<tag>_shell_wrapper` holds
  * `<tag>_csr`, `<tag>_ctrl` and `<tag>_datapath`; `<tag>_csr` its `<tag>_peripherals`; `<tag>_ctrl` a
  * `<tag>_<group>_ctrl` per group; `<tag>_datapath` a `<tag>_<unit>` per unit, then a `<tag>_<link>` per buffer and per
  * fork link, group by group; each `<tag>_<unit>` its one catalogue datapath. Read off each module's instances in the
  * SystemVerilog (firtool's ` <module> <instance> (` lines); mvt_v5_sequential's (two accelerators), matvec_acc_v2's
  * (two groups), dot 4's (a wire) and mvt_v6's (a buffer) among them. A set whose groups share its movers shows its
  * movers at the wrapper (its hjson's `num_channel` are the movers') and adds `<tag>_<set>_port_mux`, which holds no
  * module, after `<tag>_datapath`: dot_v1_2's and mvt_v1_2_2's. bicg_v4_1's two chains on a forked A have one reader
  * for A and an output per chain; atax_v4's A is forked to its Mac through a fork link, `<tag>_A`.
  *
  * `emitted.json` lists a file for every module the wrapper reaches, each file exists, and `sv/` holds those only.
  */
class ShellEmitSpec extends AnyFlatSpec {

  private val TcdmDataWidth = 64

  type Ports = SvHeader.Ports

  def template(f: RtlFixtures.Fixture): Ports = {
    val clock   = Set(("clk_i", "input", 1), ("rst_ni", "input", 1))
    val writers = f.numCh("data_writer_params").zipWithIndex.flatMap { case (n, k) =>
      Seq(
        (s"acc2stream_${k}_data_o", "output", n * TcdmDataWidth),
        (s"acc2stream_${k}_valid_o", "output", 1),
        (s"acc2stream_${k}_ready_i", "input", 1)
      )
    }
    val readers = f.numCh("data_reader_params").zipWithIndex.flatMap { case (n, k) =>
      Seq(
        (s"stream2acc_${k}_data_i", "input", n * TcdmDataWidth),
        (s"stream2acc_${k}_valid_i", "input", 1),
        (s"stream2acc_${k}_ready_o", "output", 1)
      )
    }
    val csr     = Set(
      ("csr_req_addr_i", "input", 32),
      ("csr_req_data_i", "input", 32),
      ("csr_req_write_i", "input", 1),
      ("csr_req_valid_i", "input", 1),
      ("csr_req_ready_o", "output", 1),
      ("csr_rsp_data_o", "output", 32),
      ("csr_rsp_valid_o", "output", 1),
      ("csr_rsp_ready_i", "input", 1)
    )
    val pins = f.spec.groups.flatMap(g => Seq((s"${g.name}_busy_o", "output", 1), (s"${g.name}_done_o", "output", 1)))
    clock ++ writers ++ readers ++ csr ++ pins
  }

  /** The ports of `module`'s header in `file`. */
  def header(file: Path, module: String): Ports = SvHeader.ports(file, module)

  private val Instance = raw"  (\w+) \w+ \(".r

  /** The modules `module` instantiates, in order, read off `sv/<module>.sv`. */
  def children(sv: Path, module: String): Seq[String] =
    Files.readAllLines(sv.resolve(s"$module.sv")).asScala.toSeq.collect { case Instance(m) => m }

  /** `bundle.py`'s `module_tree`: then each stream block once, unit by unit, a sliced input's `FifoSlicer` (its out
    * lanes the stream's, one for a broadcast) and a packed output's `FifoPacker`.
    */
  def tree(spec: AcceleratorSpec): Seq[(String, Seq[String])] = {
    val t      = spec.tag
    val blocks = spec.groups.flatMap(_.units).flatMap { u =>
      val ports = u.ports.map(_._2)
      (ports.filter(_.dir == "in") ++ ports.filter(_.dir == "out")).flatMap { p =>
        val w    = snax.forge.IntType(p.dtype).tag
        // a copied unit's: one a channel, a slice of 64 / (width · d) elements (D217)
        val part = 64 / snax.forge.IntType(p.dtype).width / (p.dIn max p.dOut)
        Option.when(p.dIn > 1)(s"FifoSlicer_w1_${w}_n${if (u.copies.nonEmpty) part else p.streamLanes}") ++
          Option.when(p.dOut > 1)(s"FifoPacker_n${if (u.copies.nonEmpty) part else p.lanes}_${w}_w1")
      }
    }
    Seq(
      s"${t}_csr"      -> Seq(s"${t}_peripherals"),
      s"${t}_ctrl"     -> spec.groups.map(g => s"${t}_${g.name}_ctrl"),
      s"${t}_datapath" -> spec.groups.flatMap { g =>
        g.units.map(u => s"${t}_${u.name}") ++ g.links.filter(_.depth > 0).map(l => s"${t}_${l.name}") ++
          g.forkLinks.map(l => s"${t}_${l.name}") ++ g.halos.map(h => s"${t}_${h.name}_halo")
      }
    ) ++ spec.sets.filter(_.shared).map(s => s"${t}_${s.name}_port_mux" -> Seq.empty) ++
      blocks.distinct.map(_ -> Seq.empty)
  }

  behavior of "Emit --spec"

  for (f <- RtlFixtures.all)
    it should s"give ${f.name} the template's ports, bundle.json's hierarchy and its file list" in {
      val out  = Files.createTempDirectory(s"emit-${f.name}")
      val done = Emit.emitSpec(f.file("accelerator.json"), out)
      val sv   = out.resolve("sv")
      assert(done.top == s"${f.spec.tag}_shell_wrapper")

      val got  = header(sv.resolve(s"${done.top}.sv"), done.top)
      val want = template(f)
      assert(
        got == want,
        s"\nonly the wrapper: ${(got -- want).toSeq.sorted}\nonly the template: ${(want -- got).toSeq.sorted}"
      )

      val modules = tree(f.spec)
      assert(children(sv, done.top).distinct == modules.map(_._1), s"${done.top}") // a stream block's module once
      for ((m, kids) <- modules) assert(children(sv, m) == kids, s"$m")
      for (u         <- f.spec.units) { // a copied unit a datapath per copy, one module (D217)
        val kids = children(sv, s"${f.spec.tag}_${u.name}")
        if (u.copies.isEmpty) assert(kids.size == 1, s"${u.name}: one datapath")
        else assert(kids == Seq.fill(u.nbCopies)(s"${f.spec.tag}_${u.name}_copy"), s"${u.name}: a datapath per copy")
      }
      assert(modules.flatMap { case (m, k) => m +: k }.forall(done.modules.contains), s"emitted.json: ${done.modules}")

      def reach(m: String): Seq[String] = m +: children(sv, m).distinct.flatMap(reach)
      val listed = ujson.read(Files.readString(out.resolve("emitted.json")))("files").arr.map(_.str).toSet
      assert(listed.forall(p => Files.isRegularFile(out.resolve(p))), s"emitted.json: $listed")
      assert(reach(done.top).distinct.forall(m => listed(s"sv/$m.sv")), s"emitted.json: $listed")
      val svs    = Files.list(sv).iterator.asScala.map(p => s"sv/${p.getFileName}").filter(_.endsWith(".sv")).toSet
      assert(svs == listed, s"sv/ holds ${svs -- listed} besides emitted.json's files")
    }

  it should "have the fixtures of two accelerators, two groups in one, a wire, a buffer, shared movers and forks" in
    assert(
      Set("mvt_v5_sequential", "matvec_acc_v2", "dot_v4", "mvt_v6", "mvt_v1_2_2", "bicg_v4_1", "atax_v4")
        .subsetOf(RtlFixtures.all.map(_.name).toSet)
    )
}
